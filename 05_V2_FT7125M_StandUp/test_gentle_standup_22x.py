"""Part 2: Measure exact stress of current snappy SUPINE_092_SOFT stand-up (with 2.20x ankle!),
then discover & optimize a GENUINELY DIFFERENT, LOW-STRESS fall recovery from SUPINE:
  - Baseline (A): Current snappy W1-W6 back-bridge pop (0.33s whip!)
  - Alt (B)     : Slow-motion smooth cosine-stretched back-bridge (1.6x, 2.0x, 2.4x slower!)
  - Alt (C)     : Forward Arm-Momentum Rocking Tuck -> Deep Squat -> Calm IMU Rise
                  (NO back-bridge whip! Uses slow heel tuck + forward arm swing momentum
                  to roll gently onto flat soles, then slow 2.5s calm squat rise!)
  - Alt (D)     : Side-Tuck / Asymmetric Half-Kneel (leans gently onto L shoulder/elbow to
                  tuck legs under with 1 arm pushing, then rises smoothly to deep squat!)
Measures EXACT per-joint RMS%, Peak%, Saturation% (time >= 98%), and total recovery time!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
R09 = json.loads((DIR / "SUPINE_092_SOFT.json").read_text())
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
JKEYS = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]

def patch(ap_ratio=2.20, gain_scale=1.0, arm_t=0.92):
    ap_tau = round(0.92 * ap_ratio, 3)
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * gain_scale
        m.actuator_biasprm[aid, 1] = -kp_g * gain_scale
        m.actuator_biasprm[aid, 2] = -kv_g * (0.7 + 0.3 * gain_scale)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, ap_tau, 20, 0.25); p("R_ankle_pitch", -34.4, 55, ap_tau, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30)
    p("L_shoulder_pitch", -165, 100, arm_t, 16, 0.20); p("R_shoulder_pitch", -100, 165, arm_t, 16, 0.20)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20);     p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20);   p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20)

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

def imu_pitch_wy():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2, 0]), float(R[2, 2])), float(d.qvel[4])

def heading_dx():
    R = d.xmat[1].reshape(3, 3)
    fwd = np.array([R[0, 0], R[1, 0]]); fwd /= (np.linalg.norm(fwd) + 1e-9)
    return float(np.dot(d.subtree_com[1, :2] - d.geom_xpos[sole_id, :2], fwd)) * 1000.0

def run_seq(ws, ap_ratio=2.20, gain_scale=1.0, rise_s=2.2, dur_scale=1.0, cosine=False, catch_on=True, asym_roll=None):
    patch(ap_ratio=ap_ratio, gain_scale=gain_scale)
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_sup0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_sup0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)

    sq = np.zeros(m.nu); pk = np.zeros(m.nu); sat = np.zeros(m.nu); nstep = 0
    def rec():
        nonlocal nstep
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq[:] += fs*fs; np.maximum(pk, fs, out=pk); sat[:] += (fs >= 0.98)
        nstep += 1

    prv = c_sup0.copy(); caught = False; max_bz_pre = 0.0; min_p_pre = 999.0; t_tot = 0.0
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0] * dur_scale, 0.16, 3.0))
        tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns
            s = a*a*(3 - 2*a) if cosine else (0.5*a + 0.5*a*a*(3 - 2*a))
            d.ctrl[:] = prv + (tgt - prv) * s
            mujoco.mj_step(m, d); t_tot += dt; rec()
            bz = float(d.xpos[1,2])*1000.0; pitch, wy = imu_pitch_wy(); pt_d = math.degrees(pitch)
            max_bz_pre = max(max_bz_pre, bz); min_p_pre = min(min_p_pre, abs(pt_d))
            if catch_on and wi >= len(ws) - 2 and bz > 155.0 and abs(pt_d) < 22.0 and -40.0 < heading_dx() < 60.0 and abs(wy) < 2.8:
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
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.22 / dt):
            b = (si + 1) / int(0.22 / dt); cmd = c_start*(1-b) + cmd*b
        pitch, wy = imu_pitch_wy()
        corr = 0.95 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.48, 0.48)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.48, 0.48)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.40 * corr, -0.32, 0.32)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.40 * corr, -0.32, 0.32)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t_tot += dt; rec()

    min_z = 999.0; max_tl = 0.0
    for _ in range(int(1.8 / dt)):
        cmd = c_home.copy()
        pitch, wy = imu_pitch_wy()
        corr = 0.95 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.42, 0.42)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.42, 0.42)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30 * corr, -0.22, 0.22)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30 * corr, -0.22, 0.22)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t_tot += dt; rec()
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))

    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (min_z > 250.0 and max_tl < 10.0)
    rms = np.sqrt(sq / max(1, nstep)) * 100.0
    sat_p = sat / max(1, nstep) * 100.0
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])),1) for k in JKEYS}
    sat_d = {k: round(float(0.5*(sat_p[IDX[f"L_{k}_servo"]]+sat_p[IDX[f"R_{k}_servo"]])),1) for k in JKEYS}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])),1) for k in JKEYS}
    return dict(ok=ok, caught=caught, t=round(t_tot,2), end_z=round(ez,1), end_tl=round(et,2),
                max_bz_pre=round(max_bz_pre,1), avg_rms=round(float(np.mean(list(rms_d.values()))),1),
                avg_sat=round(float(np.mean(list(sat_d.values()))),1), max_sat=round(max(sat_d.values()),1),
                rms=rms_d, sat=sat_d, pk=pk_d)

ws_old = R09["w_fix"] + R09["w_opt"]

print("=== 1) BASELINE & SLOW-STRETCHED VERSIONS OF CURRENT BACK-BRIDGE RECOVERY ===", flush=True)
for lbl, apr, gs, ds, rs, cos in [
    ("A_OLD_1.65x_fast",     1.65, 1.00, 1.00, 1.9, False),
    ("A_OLD_2.20x_fast",     2.20, 1.00, 1.00, 1.9, False),
    ("B_SOFT_1.3x_gs0.75",   2.20, 0.75, 1.30, 2.6, True),
    ("B_SOFT_1.6x_gs0.70",   2.20, 0.70, 1.60, 3.0, True),
    ("B_SOFT_2.0x_gs0.65",   2.20, 0.65, 2.00, 3.2, True),
    ("B_SOFT_1.4x_gs0.55",   2.20, 0.55, 1.40, 2.8, True),
    ("B_SOFT_1.0x_gs0.60",   2.20, 0.60, 1.00, 2.8, True),
]:
    r = run_seq(ws_old, ap_ratio=apr, gain_scale=gs, rise_s=rs, dur_scale=ds, cosine=cos)
    print(f"  {lbl:20s} | ok={str(r['ok']):5s} t={r['t']:4.1f}s end={r['end_z']:.0f}mm/{r['end_tl']:.1f}° | avgRMS={r['avg_rms']:4.1f}% avgSat={r['avg_sat']:4.1f}% maxSat={r['max_sat']:4.1f}% | hp={r['rms']['hip_pitch']:4.1f}% kp={r['rms']['knee_pitch']:4.1f}% ap={r['rms']['ankle_pitch']:4.1f}% sp={r['rms']['shoulder_pitch']:4.1f}% el={r['rms']['elbow_pitch']:4.1f}%", flush=True)

print("\n=== 2) ALTERNATIVE RECOVERY C: ARM-MOMENTUM ROCK-TO-SQUAT (NO BACK-BRIDGE WHIP!) ===", flush=True)
# Different biomechanical strategy!
# Instead of arching backward into a strenuous back-bridge (sp=+90°, hp=+46°),
# keep legs TUCKED close to chest & swing BOTH ARMS smoothly from overhead (+110°) FORWARD (-105°)
# while rocking onto flat soles -> gentle deep squat (115°) -> slow 3.0s rise (gs=0.60)!
def eval_rock_tuck(params, gain_scale=0.65, rise_s=3.0):
    # 5 keyframes: [dur, hp, hr, kp, ap, sp, sr, ep]
    ws_c = [
        [params[0], params[1],  8.0,  20.0,  -20.0,  100.0, 14.0,  35.0], # 1: gentle reach overhead + prep knees
        [params[2], params[3], 10.0, 128.0,  -50.0,  105.0, 16.0,  55.0], # 2: fold knees tight to chest (flat feet tucked!)
        [params[4], params[5], 10.0, 128.0,  -52.0,  -95.0, 16.0,  35.0], # 3: slow forward arm sweep rock onto soles!
        [params[6], params[7],  8.0, 118.0,  -52.0, -110.0, 10.0,  30.0], # 4: hold forward counterbalance squat
        [params[8], params[9],  8.0,  95.0,  -48.0,  -92.0, 10.0,  35.0], # 5: transition gently into 06_DeepSquat IMU rise
    ]
    return run_seq(ws_c, ap_ratio=2.20, gain_scale=gain_scale, rise_s=rise_s, dur_scale=1.0, cosine=True), ws_c

LO = np.array([0.45, -75, 0.55, -105, 0.45, -105, 0.40, -90, 0.35, -70])
HI = np.array([1.20, -20, 1.30,  -70, 1.15,  -40, 1.00, -45, 0.90, -30])
rng = np.random.default_rng(23)
mu = np.array([0.85, -45, 0.95, -92, 0.68, -88, 0.60, -68, 0.50, -52])
sd = np.array([0.20,  15, 0.20,  10, 0.18,  16, 0.15,  12, 0.15,  10])
best_s = -1e9; best_p = mu.copy(); best_r = None; t0 = time.time()
for it in range(10):
    cand = np.clip(rng.normal(mu, sd, size=(20, len(mu))), LO, HI); cand[0] = best_p
    sc = []
    for c in cand:
        r, _ = eval_rock_tuck(c, gain_scale=0.65, rise_s=3.0)
        # Reward passing AND crushing avg_rms + avg_sat!
        s = (120.0 if r["ok"] else 0.0) + (r["max_bz_pre"] * 0.25) - (r["avg_rms"] * 1.4) - (r["avg_sat"] * 1.6) - (r["end_tl"] * 0.5)
        sc.append(s)
        if s > best_s: best_s = s; best_p = c.copy(); best_r = r
    el = cand[np.argsort(sc)[::-1][:5]]
    mu = 0.65 * el.mean(axis=0) + 0.35 * mu
    sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.04)
    if it in (0, 4, 9):
        print(f"  [Alt-C rock] it={it+1}/10 ({time.time()-t0:.1f}s) ok={best_r['ok']} maxZpre={best_r['max_bz_pre']:.0f}mm end={best_r['end_z']:.0f}/{best_r['end_tl']:.1f}° avgRMS={best_r['avg_rms']:.1f}% avgSat={best_r['avg_sat']:.1f}%", flush=True)

rc, ws_c = eval_rock_tuck(best_p, gain_scale=0.65, rise_s=3.0)
print(f"  ALT-C BEST: {json.dumps(rc)}", flush=True)

# Also compare exact Alt-B slow-soft winner (lowest avgRMS that passes!)
best_b = None
for gs in (0.50, 0.55, 0.60, 0.65, 0.70):
    for ds in (1.0, 1.2, 1.4, 1.6):
        rb = run_seq(ws_old, ap_ratio=2.20, gain_scale=gs, rise_s=3.0, dur_scale=ds, cosine=True)
        if rb["ok"] and (best_b is None or rb["avg_rms"] < best_b[0]):
            best_b = (rb["avg_rms"], gs, ds, rb)
if best_b:
    print(f"\n  ALT-B BEST SLOW BACK-BRIDGE (gs={best_b[1]}, ds={best_b[2]}): {json.dumps(best_b[3])}", flush=True)

out = dict(alt_c_best=rc, alt_c_ws=ws_c, alt_b_best=(dict(gs=best_b[1], ds=best_b[2], res=best_b[3]) if best_b else None))
(DIR / "GENTLE_STANDUP_RESULTS.json").write_text(json.dumps(out, indent=2))
print("Saved GENTLE_STANDUP_RESULTS.json", flush=True)
