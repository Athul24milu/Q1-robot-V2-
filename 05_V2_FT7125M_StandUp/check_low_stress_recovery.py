"""Fast (~10s) comparison of fall recovery stress on 14-DOF V2 (2.20x ankle = 2.024 Nm!):
  1) Exact A_OLD (snappy 1.0x gains, 1.0x timing, 1.65x vs 2.20x ankle) with matching IMU rise gain
  2) Alt-B: Slow cosine-stretched SOFT-GAIN stand-up (gs=0.45..0.65, ds=1.0..1.6)
  3) Alt-B+: Same slow soft stand-up with gentler shoulder/elbow gains (cuts sp=59% / el=43%!)
  4) Alt-D: Asymmetric Roll-to-Side-Sit -> Kneel/Squat check (genuinely different path!)
  5) Check PRONE, LEFT_SIDE, RIGHT_SIDE end-to-end with the winning soft recovery!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
R09 = json.loads((DIR / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR / "ALL_FALLS_PASS.json").read_text())
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
JKEYS = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]

def patch(ap_ratio=2.20, gs=1.0, arm_gs=None, arm_t=0.92):
    if arm_gs is None: arm_gs = gs
    ap_tau = round(0.92 * ap_ratio, 3)
    def p(j, lo, hi, tau, kp_g, kv_g, g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * g
        m.actuator_biasprm[aid, 1] = -kp_g * g
        m.actuator_biasprm[aid, 2] = -kv_g * (0.7 + 0.3 * g)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36, gs); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36, gs)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38, gs); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38, gs)
    p("L_ankle_pitch", -55, 34.4, ap_tau, 20, 0.25, gs); p("R_ankle_pitch", -34.4, 55, ap_tau, 20, 0.25, gs)
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30, gs);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30, gs)
    p("L_shoulder_pitch", -165, 100, arm_t, 16, 0.20, arm_gs); p("R_shoulder_pitch", -100, 165, arm_t, 16, 0.20, arm_gs)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20, arm_gs);     p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20, arm_gs)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20, arm_gs);   p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20, arm_gs)

def sym2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lv, rv in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lv), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rv), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def imu_pitch_wy():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2, 0]), float(R[2, 2])), float(d.qvel[4])

def heading_dx():
    R = d.xmat[1].reshape(3, 3)
    fwd = np.array([R[0, 0], R[1, 0]]); fwd /= (np.linalg.norm(fwd) + 1e-9)
    return float(np.dot(d.subtree_com[1, :2] - d.geom_xpos[sole_id, :2], fwd)) * 1000.0

def run_sup(ws, ap_ratio=2.20, gs=1.0, arm_gs=None, ds=1.0, rise_s=1.9, imu_kp=1.05, cosine=False,
            arm_relax_rise=False, asym_init=None, z0=0.08, roll_seq=None):
    patch(ap_ratio=ap_ratio, gs=gs, arm_gs=arm_gs)
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    eul = asym_init if asym_init else (0, -90, 0)
    c0 = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86]) if asym_init else c_sup0
    q = Rotation.from_euler("xyz", eul, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z0]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)

    sq = np.zeros(m.nu); pk = np.zeros(m.nu); sat = np.zeros(m.nu); ns_tot = 0; t_tot = 0.0
    def rec():
        nonlocal ns_tot
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq[:] += fs*fs; np.maximum(pk, fs, out=pk); sat[:] += (fs >= 0.98); ns_tot += 1

    prv = c0.copy()
    if roll_seq is not None:
        for dur, (vl, vr) in roll_seq:
            tgt = asym2c(vl, vr); ns = max(1, int(round(dur*1.1 / dt)))
            for si in range(ns):
                a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); t_tot+=dt; rec()
            prv = tgt.copy()
        for si in range(int(0.5/dt)):
            a=(si+1)/int(0.5/dt); s=a*a*(3-2*a); d.ctrl[:]=prv+(c_sup0-prv)*s; mujoco.mj_step(m,d); t_tot+=dt; rec()
        for _ in range(int(0.9/dt)): d.ctrl[:]=c_sup0; mujoco.mj_step(m,d); t_tot+=dt; rec()
        prv = c_sup0.copy()

    caught = False
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0] * ds, 0.16, 3.0))
        tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns
            s = a*a*(3 - 2*a) if cosine else (0.5*a + 0.5*a*a*(3 - 2*a))
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d); t_tot += dt; rec()
            bz = float(d.xpos[1,2])*1000.0; pitch, wy = imu_pitch_wy()
            if wi >= 4 and bz > 155.0 and abs(math.degrees(pitch)) < 20.0 and -35.0 < heading_dx() < 55.0 and abs(wy) < 2.5:
                caught = True; break
        if caught: break
        prv = tgt.copy()

    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    kp_hold = float(np.clip(kp_now, 55.0, 115.0))
    n_rise = int(round(rise_s / dt))
    for si in range(n_rise):
        a = (si + 1) / n_rise; s = a*a*(3 - 2*a)
        kp_t = kp_hold * (1.0 - s)
        sp_cmd = -min(45.0, kp_t*0.40) if arm_relax_rise else -min(95.0, kp_t*0.85)
        ep_cmd = max(45.0, 86-kp_t*0.30) if arm_relax_rise else max(25.0, 86-kp_t*0.50)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52), sp_cmd, 12, ep_cmd])
        if si < int(0.18 / dt):
            b = (si + 1) / int(0.18 / dt); cmd = c_start*(1-b) + cmd*b
        pitch, wy = imu_pitch_wy()
        corr = imu_kp * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t_tot += dt; rec()

    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy(); pitch, wy = imu_pitch_wy()
        corr = imu_kp * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t_tot += dt; rec()
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))

    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    rms = np.sqrt(sq / max(1, ns_tot)) * 100.0; sat_p = sat / max(1, ns_tot) * 100.0
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])),1) for k in JKEYS}
    sat_d = {k: round(float(0.5*(sat_p[IDX[f"L_{k}_servo"]]+sat_p[IDX[f"R_{k}_servo"]])),1) for k in JKEYS}
    return dict(ok=(min_z>250 and max_tl<10), t=round(t_tot,1), end=f"{ez:.0f}mm/{et:.1f}°",
                avgRMS=round(float(np.mean(list(rms_d.values()))),1),
                avgSat=round(float(np.mean(list(sat_d.values()))),1),
                maxSat=round(max(sat_d.values()),1), rms=rms_d, sat=sat_d)

ws = R09["w_fix"] + R09["w_opt"]
print("=== 1) BASELINE (EXACT R09) vs SOFT-GAIN SLOW RECOVERY (2.20x ANKLE) ===", flush=True)
tests = [
    ("OLD_1.65x_fast",       dict(ap_ratio=1.65, gs=1.00, ds=1.0, rise_s=1.9, cosine=False)),
    ("OLD_2.20x_fast",       dict(ap_ratio=2.20, gs=1.00, ds=1.0, rise_s=1.9, cosine=False)),
    ("SOFT_gs0.60_ds1.0",    dict(ap_ratio=2.20, gs=0.60, ds=1.0, rise_s=2.4, cosine=True)),
    ("SOFT_gs0.55_ds1.4",    dict(ap_ratio=2.20, gs=0.55, ds=1.4, rise_s=2.8, cosine=True)),
    ("SOFT_gs0.50_ds1.2",    dict(ap_ratio=2.20, gs=0.50, ds=1.2, rise_s=2.8, cosine=True)),
    ("SOFT_gs0.45_ds1.0",    dict(ap_ratio=2.20, gs=0.45, ds=1.0, rise_s=2.8, cosine=True)),
    ("SOFT_arm0.40_ds1.0",   dict(ap_ratio=2.20, gs=0.60, arm_gs=0.40, ds=1.0, rise_s=2.8, cosine=True, arm_relax_rise=True)),
    ("SOFT_arm0.35_ds1.2",   dict(ap_ratio=2.20, gs=0.55, arm_gs=0.35, ds=1.2, rise_s=2.8, cosine=True, arm_relax_rise=True)),
    ("SOFT_arm0.30_ds1.0",   dict(ap_ratio=2.20, gs=0.55, arm_gs=0.30, ds=1.0, rise_s=2.8, cosine=True, arm_relax_rise=True)),
    ("SOFT_relax_gs0.50",    dict(ap_ratio=2.20, gs=0.50, arm_gs=0.40, ds=1.0, rise_s=3.0, cosine=True, arm_relax_rise=True)),
]
best = None
for lbl, kw in tests:
    r = run_sup(ws, **kw)
    print(f"  {lbl:20s} | ok={str(r['ok']):5s} t={r['t']:4.1f}s end={r['end']:11s} | avgRMS={r['avgRMS']:4.1f}% avgSat={r['avgSat']:4.1f}% maxSat={r['maxSat']:4.1f}% | hp={r['rms']['hip_pitch']:4.1f}% kp={r['rms']['knee_pitch']:4.1f}% ap={r['rms']['ankle_pitch']:4.1f}% hr={r['rms']['hip_roll']:4.1f}% sp={r['rms']['shoulder_pitch']:4.1f}% el={r['rms']['elbow_pitch']:4.1f}%", flush=True)
    if r["ok"] and (best is None or r["avgRMS"] < best[0]):
        best = (r["avgRMS"], lbl, kw, r)

print("\n=== 2) VERIFY BEST LOW-STRESS RECOVERY ON ALL 4 FALLS (SUPINE, L_SIDE, R_SIDE, PRONE)! ===", flush=True)
if best:
    _, lbl, kw, _ = best
    print(f"  Testing winner [{lbl}] ({kw}):", flush=True)
    f4 = json.loads((DIR / "FINAL_4OF4_VERIFIED.json").read_text())
    r_sup = run_sup(ws, **kw)
    r_ls  = run_sup(ws, asym_init=(90,0,0), z0=0.11, roll_seq=AF["left_side"]["roll_seq"], **kw)
    r_rs  = run_sup(ws, asym_init=(-90,0,0), z0=0.11, roll_seq=AF["right_side"]["roll_seq"], **kw)
    r_pr  = run_sup(ws, asym_init=(0,90,0), z0=0.10, roll_seq=f4["prone_roll_seq"], **kw)
    for fn, rr in (("SUPINE", r_sup), ("LEFT_SIDE", r_ls), ("RIGHT_SIDE", r_rs), ("PRONE", r_pr)):
        print(f"    {fn:10s}: ok={str(rr['ok']):5s} t={rr['t']:4.1f}s end={rr['end']:11s} avgRMS={rr['avgRMS']:4.1f}% avgSat={rr['avgSat']:4.1f}% maxSat={rr['maxSat']:4.1f}%", flush=True)
    (DIR / "LOW_STRESS_RECOVERY_WINNER.json").write_text(json.dumps(dict(winner=lbl, kw=kw, supine=r_sup, left_side=r_ls, right_side=r_rs, prone=r_pr), indent=2))
    print("Saved LOW_STRESS_RECOVERY_WINNER.json", flush=True)
