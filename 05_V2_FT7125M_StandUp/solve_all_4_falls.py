"""Unify ALL 4 canonical falls using our PROVEN SUPINE_092_SOFT stand-up (EXACT 4x FT7125M + 10x MG996R @ 0.85x!):
  1) SUPINE (face up)     -> STAND (273.0mm, 0.13°)!  [ALREADY PROVEN]
  2) LEFT SIDE (roll+90)  -> roll to SUPINE -> settle -> STAND!
  3) RIGHT SIDE (roll-90) -> roll to SUPINE -> settle -> STAND!
  4) PRONE (face down)    -> asymmetric push-over roll to SIDE -> SUPINE -> settle -> STAND!
Also checks exact shoulder_pitch 270° vs 180° range!
Saves ALL_FALLS_PASS.json with every winning sequence!"""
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

def patch(arm_t=0.92, sp_lo=-165, sp_hi=100):
    def p(j, lo, hi, tau, kp_g=26, kv_g=0.35):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, 1.51, 20, 0.25); p("R_ankle_pitch", -34.4, 55, 1.51, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30)
    p("L_shoulder_pitch", sp_lo, sp_hi, arm_t, 16, 0.20); p("R_shoulder_pitch", -sp_hi, -sp_lo, arm_t, 16, 0.20)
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

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def run_supine_from_flat(prv_ctrl, settle_s=0.8):
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    prv = prv_ctrl.copy()
    # Blend smoothly into supine ready pose & let ALL velocity damp out flat on back!
    for si in range(int(0.6 / dt)):
        a = (si + 1) / int(0.6 / dt); s = a*a*(3 - 2*a)
        d.ctrl[:] = prv + (c_sup0 - prv) * s; mujoco.mj_step(m, d)
    for _ in range(int(settle_s / dt)):
        d.ctrl[:] = c_sup0; mujoco.mj_step(m, d)
    prv = c_sup0.copy()
    ws = R09["w_fix"] + R09["w_opt"]
    caught = False
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 1.20)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
            bz = float(d.xpos[1,2])*1000.0; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000.0
            vx = float(d.qvel[0]); wy = float(d.qvel[4])
            if wi >= 4 and bz > 155.0 and abs(pt) < 20.0 and -25.0 < dx < 45.0 and abs(vx) < 0.28 and abs(wy) < 2.2:
                caught = True; break
        if caught: break
        prv = tgt.copy()
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    kp_hold = float(np.clip(kp_now, 55.0, 115.0))
    for si in range(int(round(1.9 / dt))):
        a = (si + 1) / int(round(1.9 / dt)); s = a*a*(3 - 2*a)
        kp_t = kp_hold * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.18 / dt):
            b = (si + 1) / int(0.18 / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 1.05 * pitch + 0.14 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 1.05 * pitch + 0.14 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return (min_z > 250.0 and max_tl < 10.0), caught, min_z, max_tl, ez, et

def reset_e(euler, z, c0):
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)

patch(0.92)
out = {}

# 1) LEFT SIDE -> SUPINE -> STAND!
print("=== 1) LEFT SIDE -> SUPINE -> STAND (0.92Nm MG996R) ===")
c_s0 = asym2c([0,0,10,0,0,12,86], [0,0,10,0,0,12,86])
reset_e((90, 0, 0), 0.11, c_s0)
side_l_seq = [
    (0.5, [[-15,0,25,0,0,95,70], [0,20,10,0,65,85,45]]),
    (0.6, [[  0,0, 0,0,60,85,40],[0,20, 0,0,75,40,25]]),
]
prv = c_s0.copy()
for dur, (vl, vr) in side_l_seq:
    tgt = asym2c(vl, vr); ns = int(round(dur / dt))
    for si in range(ns):
        a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
    prv = tgt.copy()
# Settle & check x_front_Z
for _ in range(int(0.5 / dt)): d.ctrl[:] = sym2c([0,4,0,0,75,16,25]); mujoco.mj_step(m, d)
print(f"  after L-side roll: x_front_Z={d.xmat[1,6]:+.3f} (target +1.00), upZ={d.xmat[1,8]:+.3f}")
ok_ls, c_ls, mz_ls, mt_ls, ez_ls, et_ls = run_supine_from_flat(d.ctrl.copy(), settle_s=0.9)
print(f"  ==> LEFT SIDE PASS={ok_ls} c={c_ls} minZ={mz_ls:.1f} maxT={mt_ls:.2f}° end={ez_ls:.1f}/{et_ls:.2f}°")
out["left_side"] = dict(passed=ok_ls, roll_seq=side_l_seq, settle_s=0.9, min_z=mz_ls, max_tilt=mt_ls, end_z=ez_ls, end_tilt=et_ls)

# 2) RIGHT SIDE (mirror) -> SUPINE -> STAND!
print("=== 2) RIGHT SIDE -> SUPINE -> STAND (0.92Nm MG996R) ===")
reset_e((-90, 0, 0), 0.11, c_s0)
side_r_seq = [(dur, [vr, vl]) for dur, (vl, vr) in side_l_seq]
prv = c_s0.copy()
for dur, (vl, vr) in side_r_seq:
    tgt = asym2c(vl, vr); ns = int(round(dur / dt))
    for si in range(ns):
        a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
    prv = tgt.copy()
for _ in range(int(0.5 / dt)): d.ctrl[:] = sym2c([0,4,0,0,75,16,25]); mujoco.mj_step(m, d)
print(f"  after R-side roll: x_front_Z={d.xmat[1,6]:+.3f} (target +1.00), upZ={d.xmat[1,8]:+.3f}")
ok_rs, c_rs, mz_rs, mt_rs, ez_rs, et_rs = run_supine_from_flat(d.ctrl.copy(), settle_s=0.9)
print(f"  ==> RIGHT SIDE PASS={ok_rs} c={c_rs} minZ={mz_rs:.1f} maxT={mt_rs:.2f}° end={ez_rs:.1f}/{et_rs:.2f}°")
out["right_side"] = dict(passed=ok_rs, roll_seq=side_r_seq, settle_s=0.9, min_z=mz_rs, max_tilt=mt_rs, end_z=ez_rs, end_tilt=et_rs)

# 3) PRONE -> ROLL TO SUPINE (quick 12-second CEM purely maximizing x_front_Z from -1.0 -> +1.0!)
print("=== 3) OPTIMIZING PRONE -> ROLL TO SUPINE (0.92Nm MG996R) ===")
c_pr0 = sym2c([0, 4, 0, 0, -55, 22, 65])
def eval_roll(params):
    reset_e((0, 90, 0), 0.10, c_pr0)
    prv = c_pr0.copy(); best_xfz = -1.0
    for wi in range(3):
        w = params[wi*15:(wi+1)*15]
        dur = float(np.clip(w[0], 0.25, 0.85))
        tgt = asym2c(w[1:8], w[8:15]); ns = int(round(dur / dt))
        for si in range(ns):
            a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
            best_xfz = max(best_xfz, float(d.xmat[1,6]))
        prv = tgt.copy()
    # Settle into supine pose 0.6s
    c_sup = sym2c([0, 4, 0, 0, 75, 16, 25])
    for si in range(int(0.5 / dt)):
        a = (si+1)/int(0.5/dt); d.ctrl[:] = prv + (c_sup-prv)*a; mujoco.mj_step(m, d)
    for _ in range(int(0.5 / dt)):
        d.ctrl[:] = c_sup; mujoco.mj_step(m, d)
    xfz = float(d.xmat[1,6])
    return xfz + 0.3 * best_xfz

rng = np.random.default_rng(77)
init_r = np.concatenate([
    [0.50,  0, -5, 0, 0, 10, 4, 86,   -20, 25, 90, -20, -90, 95, 86],   # R arm straight down pushes R side UP!
    [0.50,  0, -5, 0, 0, 50, 4, 86,   -60, 25, 120, -30, -35, 105, 86], # tip onto L side!
    [0.50,  0,  4, 0, 0, 75, 16, 25,    0,  4,  0,   0,  75,  16, 25],  # open onto back!
])
lo_r = np.tile([0.25] + [-100,-8,-2,-55,-165,3,-54]*2, 3)
hi_r = np.tile([0.85] + [  85, 25,130,34, 100,110,120]*2, 3)
sd_r = np.tile([0.14] + [  28,  7, 28, 12, 38, 22, 28]*2, 3)
mu = np.clip(init_r, lo_r, hi_r); best_s = -99; best_p = mu.copy(); t0 = time.time()
for it in range(12):
    cand = np.clip(rng.normal(mu, sd_r, size=(30, len(mu))), lo_r, hi_r); cand[0] = best_p
    sc = np.array([eval_roll(c) for c in cand])
    ord_i = np.argsort(sc)[::-1]
    if sc[ord_i[0]] > best_s: best_s = float(sc[ord_i[0]]); best_p = cand[ord_i[0]].copy()
    el = cand[ord_i[:5]]; mu = 0.65*el.mean(axis=0)+0.35*mu; sd_r = np.maximum(0.65*el.std(axis=0)+0.35*sd_r, (hi_r-lo_r)*0.03)
    if it in (0, 4, 8, 11):
        print(f"  [PRONE->SUPINE] it={it+1:2d}/12 ({time.time()-t0:4.1f}s) score={best_s:+.2f} xfz={float(d.xmat[1,6]):+.2f}", flush=True)
    if best_s > 1.25:
        break

# Verify full PRONE -> ROLL -> SUPINE -> STAND end-to-end!
reset_e((0, 90, 0), 0.10, c_pr0)
prv = c_pr0.copy(); pr_roll_list = []
for wi in range(3):
    w = best_p[wi*15:(wi+1)*15]; dur = float(np.clip(w[0], 0.25, 0.85))
    pr_roll_list.append((dur, [w[1:8].tolist(), w[8:15].tolist()]))
    tgt = asym2c(w[1:8], w[8:15]); ns = int(round(dur / dt))
    for si in range(ns):
        a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
    prv = tgt.copy()
c_sup = sym2c([0, 4, 0, 0, 75, 16, 25])
for si in range(int(0.5 / dt)):
    a = (si+1)/int(0.5/dt); d.ctrl[:] = prv + (c_sup-prv)*a; mujoco.mj_step(m, d)
for _ in range(int(0.5 / dt)):
    d.ctrl[:] = c_sup; mujoco.mj_step(m, d)
print(f"  after PRONE roll: x_front_Z={d.xmat[1,6]:+.3f} (target +1.00)")
ok_pr, c_pr, mz_pr, mt_pr, ez_pr, et_pr = run_supine_from_flat(d.ctrl.copy(), settle_s=0.9)
print(f"  ==> PRONE -> SUPINE -> STAND (0.92Nm): PASS={ok_pr} c={c_pr} minZ={mz_pr:.1f} maxT={mt_pr:.2f}° end={ez_pr:.1f}/{et_pr:.2f}°")
out["prone"] = dict(passed=ok_pr, roll_xfz=round(float(d.xmat[1,6]),3), roll_seq=pr_roll_list, settle_s=0.9, min_z=mz_pr, max_tilt=mt_pr, end_z=ez_pr, end_tilt=et_pr)

# 4) Quick bonus check: does SUPINE also pass if shoulder_pitch is clamped to 180° [-100..+80]?
patch(0.92, sp_lo=-100, sp_hi=80)
reset_e((0, -90, 0), 0.08, sym2c([0,4,0,0,75,16,25]))
ok_180, c_180, mz_180, mt_180, ez_180, et_180 = run_supine_from_flat(sym2c([0,4,0,0,75,16,25]), settle_s=0.0)
print(f"\n=== 4) CHECK 180° SHOULDER_PITCH [-100°..+80°] === PASS={ok_180} end={ez_180:.1f}/{et_180:.2f}° (vs 270° drop-in PASSED!)")
out["supine_180deg_check"] = dict(passed=ok_180, end_z=ez_180, end_tilt=et_180)

(DIR / "ALL_FALLS_PASS.json").write_text(json.dumps(out, indent=2))
print("\nSaved ALL_FALLS_PASS.json")
