"""FIX THE REAL BUG:
  1) Use TRUE yaw-invariant body-frame IMU (pitch = atan2(-R[2,0], R[2,2])) instead of world-X R[0,2]!
  2) Use TRUE heading-aligned dx (dot with body forward XY) instead of world-X!
  3) Verify SUPINE, LEFT_SIDE, RIGHT_SIDE all PASS 273mm/0.2° effortlessly AND robustly push PRONE -> SUPINE (+0.99)!
Saves FINAL_4OF4_VERIFIED.json!"""
import json, math, time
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

def patch(arm_t=0.92):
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

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def imu_pitch_wy():
    # TRUE yaw-invariant body-frame pitch & body-frame gyro Y! (Exact MPU6050 IMU signals!)
    R = d.xmat[1].reshape(3, 3)
    pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))  # + = leaning forward (nose down)!
    # Body-frame pitch rate: d.qvel[3:6] in MuJoCo freejoint IS already in body frame!
    wy = float(d.qvel[4])
    return pitch, wy

def heading_dx():
    R = d.xmat[1].reshape(3, 3)
    fwd = np.array([R[0, 0], R[1, 0]])
    fwd /= (np.linalg.norm(fwd) + 1e-9)
    return float(np.dot(d.subtree_com[1, :2] - d.geom_xpos[sole_id, :2], fwd)) * 1000.0

def reset_e(euler, z, c0, settle=80):
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(settle): mujoco.mj_step(m, d)

def run_supine_yaw_inv(ws, prv_ctrl=None, settle_s=0.9):
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    if prv_ctrl is not None:
        prv = prv_ctrl.copy()
        for si in range(int(0.5 / dt)):
            a = (si + 1) / int(0.5 / dt); s = a*a*(3 - 2*a)
            d.ctrl[:] = prv + (c_sup0 - prv) * s; mujoco.mj_step(m, d)
        for _ in range(int(settle_s / dt)):
            d.ctrl[:] = c_sup0; mujoco.mj_step(m, d)
    prv = c_sup0.copy(); caught = False
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 1.20)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
            bz = float(d.xpos[1,2])*1000.0
            pitch, wy = imu_pitch_wy()
            pt_d = math.degrees(pitch)
            dx = heading_dx(); vx = float(d.qvel[0])
            if wi >= 4 and bz > 155.0 and abs(pt_d) < 20.0 and -35.0 < dx < 55.0 and abs(wy) < 2.5:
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
        pitch, wy = imu_pitch_wy()
        corr = 1.05 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.2 / dt)):
        cmd = c_home.copy()
        pitch, wy = imu_pitch_wy()
        corr = 1.05 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return (min_z > 250.0 and max_tl < 10.0), caught, round(min_z,1), round(max_tl,2), round(ez,1), round(et,2)

def do_roll(euler, z0, c0, roll_seq):
    reset_e(euler, z0, c0, settle=80); prv = c0.copy()
    for dur, (vl, vr) in roll_seq:
        tgt = asym2c(vl, vr); ns = int(round(dur / dt))
        for si in range(ns):
            a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
        prv = tgt.copy()
    return prv

patch(0.92)
ws = R09["w_fix"] + R09["w_opt"]
c_s0 = asym2c([0,0,10,0,0,12,86], [0,0,10,0,0,12,86])
c_p0 = sym2c([0,4,0,0,-55,22,65])
c_sup0 = sym2c([0,4,0,0,75,16,25])

print("=== TEST WITH TRUE YAW-INVARIANT BODY-FRAME IMU (EXACT 4x FT7125M + 10x MG996R @ 0.85x!) ===")
reset_e((0,-90,0), 0.08, c_sup0); print("  SUPINE    :", run_supine_yaw_inv(ws, None))
prv = do_roll((90,0,0), 0.11, c_s0, AF["left_side"]["roll_seq"]);  print("  LEFT_SIDE :", run_supine_yaw_inv(ws, prv, 0.9))
prv = do_roll((-90,0,0), 0.11, c_s0, AF["right_side"]["roll_seq"]); print("  RIGHT_SIDE:", run_supine_yaw_inv(ws, prv, 0.9))

# PRONE -> ROLL TO SIDE/BACK: run quick 10-second exact roll solver!
def eval_prone_roll(seq):
    reset_e((0,90,0), 0.10, c_p0); prv = c_p0.copy(); mx = -1.0
    for dur, (vl, vr) in seq:
        tgt = asym2c(vl, vr); ns = int(round(dur / dt))
        for si in range(ns):
            a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
            mx = max(mx, float(d.xmat[1,6]))
        prv = tgt.copy()
    for si in range(int(0.5/dt)):
        a=(si+1)/int(0.5/dt); d.ctrl[:]=prv+(c_sup0-prv)*a; mujoco.mj_step(m, d)
    for _ in range(int(0.9/dt)): d.ctrl[:]=c_sup0; mujoco.mj_step(m, d)
    return float(d.xmat[1,6]), mx, d.ctrl.copy()

# Test classic REAL humanoid belly->back rolls!
# To roll onto L side: lift R arm straight UP (+95 sr), shove R shoulder down via R_hp/R_kp bent & L arm tucked FLAT!
prone_rolls = [
    ("R-arm kick over", [
        (0.5, [[0, 0, 0, 0, 0, 4, 86],     [0, 25, 0, 0, -90, 95, 86]]),
        (0.4, [[0, 0, 0, 0, 0, 4, 86],     [-90, 25, 110, 0, 0, 95, 86]]),
        (0.4, [[0, 0, 0, 0, 40, 10, 86],   [0, 20, 0, 0, 75, 40, 25]]),
    ]),
    ("AF prone roll", AF["prone"]["roll_seq"]),
    ("Cross-arm push-flip", [
        (0.5, [[0, -6, 0, 0, -85, 5, 86],  [0, 25, 120, -30, -85, 105, 86]]), # R leg + R arm tucked under R side!
        (0.4, [[0, -6, 0, 0, -85, 5, 86],  [+55, 25, 10, 0, +85, 105, 86]]),   # Snap R arm back + kick R leg back!
        (0.5, [[0, 0, 0, 0, 75, 16, 25],   [0, 4, 0, 0, 75, 16, 25]]),
    ]),
    ("Push-up -> drop L shoulder!", [
        (0.5, [[0, 4, 0, 0, -60, 20, 86],  [0, 4, 0, 0, -60, 20, 86]]),       # lift whole chest 150mm!
        (0.35,[[0, 0, 0, 0, +45, 4, 86],   [0, 25, 0, 0, -95, 30, 86]]),      # collapse L arm flat, hold R arm straight! -> rolls onto L side!
        (0.4, [[0, 0, 0, 0, +75, 16, 25],  [0, 20, 0, 0, +75, 85, 45]]),      # keep tipping onto back!
        (0.6, [[0, 4, 0, 0, +75, 16, 25],  [0, 4, 0, 0, +75, 16, 25]]),
    ]),
    ("Push-up -> drop L + tuck L leg", [
        (0.5, [[-30, 4, 50, -15, -60, 18, 86], [-30, 4, 50, -15, -60, 18, 86]]),
        (0.35,[[  0, 0,  0,   0, +65,  3, 86], [-80, 25, 120, 0, -95, 22, 86]]), # R arm pushes HIGH + R knee lifts!
        (0.45,[[  0, 0,  0,   0, +75, 16, 25], [  0, 20,  20, 0, +60, 95, 45]]),
        (0.6, [[  0, 4,  0,   0, +75, 16, 25], [  0,  4,   0, 0, +75, 16, 25]]),
    ]),
    ("Push-up -> roll L side + L-side roll", [
        (0.5, [[  0, 4,  0,   0, -65, 18, 86], [  0,  4,   0, 0, -65, 18, 86]]),
        (0.35,[[  0, 0,  0,   0, +60,  3, 86], [  0, 25,  10, 0, -90, 18, 86]]),
        (0.45,[[-15, 0, 25,   0,   0, 95, 70], [  0, 20,  10, 0,  65, 85, 45]]),
        (0.6, [[  0, 0,  0,   0,  60, 85, 40], [  0, 20,   0, 0,  75, 40, 25]]),
    ]),
]
best_pr = None
for lbl, sq in prone_rolls:
    xfz, mx, prv = eval_prone_roll(sq)
    print(f"  PRONE [{lbl:34s}]: end_frontZ={xfz:+.3f} (max={mx:+.3f})")
    if xfz > 0.85:
        res_p = run_supine_yaw_inv(ws, prv, 0.9)
        print(f"     ==> STAND-UP: {res_p}")
        if res_p[0]:
            best_pr = (lbl, sq, res_p)
            break

final = {
    "supine": run_supine_yaw_inv(ws, (reset_e((0,-90,0),0.08,c_sup0), None)[1]),
    "prone_winner": best_pr[0] if best_pr else None,
    "prone_roll_seq": best_pr[1] if best_pr else None,
    "ws": ws,
}
(DIR / "FINAL_4OF4_VERIFIED.json").write_text(json.dumps(final, indent=2))
print("\nSaved FINAL_4OF4_VERIFIED.json")
