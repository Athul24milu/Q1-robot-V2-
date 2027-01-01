"""End-to-end verification (NO snapshot shortcuts!) of SUPINE_092_SOFT.json + exact min/max joint range audit
+ test SIDE-FALL -> ROLL -> SUPINE -> STAND and PRONE-FALL -> ROLL -> SUPINE -> STAND!"""
import json, math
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

def run_supine_sequence(prev_ctrl, track_limits=False):
    ws = R09["w_fix"] + R09["w_opt"]
    q_min = np.full(m.nu, +999.0); q_max = np.full(m.nu, -999.0)
    pk_nm = np.zeros(m.nu); pk_pct = np.zeros(m.nu)
    def rec():
        for i in range(m.nu):
            qd = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]])
            q_min[i] = min(q_min[i], qd); q_max[i] = max(q_max[i], qd)
            f = abs(float(d.actuator_force[i]))
            pk_nm[i] = max(pk_nm[i], f)
            pk_pct[i] = max(pk_pct[i], f / float(m.actuator_forcerange[i,1]))
    # Optional blend into supine start pose [0, 4, 0, 0, 75, 16, 25]
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    prv = prev_ctrl.copy()
    if np.linalg.norm(prv - c_sup0) > 0.05:
        for si in range(int(0.6 / dt)):
            a = (si + 1) / int(0.6 / dt); s = a*a*(3 - 2*a)
            d.ctrl[:] = prv + (c_sup0 - prv) * s; mujoco.mj_step(m, d); rec()
        prv = c_sup0.copy()
        for _ in range(int(0.3 / dt)):
            d.ctrl[:] = c_sup0; mujoco.mj_step(m, d); rec()
    caught = False
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 1.20)); tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d); rec()
            bz = float(d.xpos[1,2])*1000.0; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000.0
            vx = float(d.qvel[0]); wy = float(d.qvel[4])
            if wi >= 4 and bz > 155.0 and abs(pt) < 20.0 and -25.0 < dx < 45.0 and abs(vx) < 0.28 and abs(wy) < 2.2:
                caught = True; break
        if caught: break
        prv = tgt.copy()
    # Rise with IMU!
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
        mujoco.mj_step(m, d); rec()
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.5 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 1.05 * pitch + 0.14 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); rec()
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (min_z > 250.0 and max_tl < 10.0)
    if track_limits:
        print("  EXACT JOINT ANGLES USED (LEFT SIDE) & SPAN:")
        for nm in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"):
            i = IDX[f"L_{nm}_servo"]
            print(f"    {nm:16s}: [{q_min[i]:+6.1f}°, {q_max[i]:+6.1f}°]  span={q_max[i]-q_min[i]:5.1f}°  peak={pk_nm[i]:.2f}Nm ({pk_pct[i]*100:3.0f}%)")
    return ok, caught, min_z, max_tl, ez, et

# 1) VERIFY SUPINE END-TO-END (arm = 0.92 Nm MG996R!)
patch(0.92)
print("=== 1) VERIFY SUPINE_092_SOFT.json END-TO-END (0.92Nm MG996R ARMS!) ===")
c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(70): mujoco.mj_step(m, d)
ok, c, mz, mt, ez, et = run_supine_sequence(c0, track_limits=True)
print(f"  ==> SUPINE 0.92Nm: PASS={ok} caught={c} minZ={mz:.1f}mm maxTilt={mt:.2f}° end={ez:.1f}mm/{et:.2f}°\n")

# 2) TEST SIDE FALL (left side, roll=+90°) -> ROLL TO BACK (SUPINE) -> STAND!
print("=== 2) VERIFY LEFT-SIDE FALL -> ROLL TO SUPINE -> STAND (0.92Nm MG996R!) ===")
c_side0 = asym2c([0, 0, 10, 0, 0, 12, 86], [0, 0, 10, 0, 0, 12, 86])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (90, 0, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.11]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_side0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_side0[i]
mujoco.mj_forward(m, d)
for _ in range(80): mujoco.mj_step(m, d)
# Roll onto back: shove L arm outward (sr=+90) & swing R arm across/up (+45 sp, +90 sr) + bend L knee
roll_side = [
    (0.5, asym2c([-15, 0, 25, 0, 0, 95, 70], [0, 20, 10, 0, 65, 85, 45])),
    (0.6, asym2c([  0, 0,  0, 0, 60, 85, 40], [0, 20,  0, 0, 75, 40, 25])),
    (0.7, sym2c([0, 4, 0, 0, 75, 16, 25])),
]
prv = c_side0.copy()
for dur, tgt in roll_side:
    ns = int(round(dur / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
    prv = tgt.copy()
# Check torso pitch/roll (want pitch ~ -90°, roll ~ 0°!)
p_mid = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
print(f"  after side-roll: Z={d.xpos[1,2]*1000:.1f}mm upZ={d.xmat[1,8]:+.2f} x_front_Z={d.xmat[1,6]:+.2f} (SUPINE wants x_front_Z ≈ +1.0!)")
ok2, c2, mz2, mt2, ez2, et2 = run_supine_sequence(prv)
print(f"  ==> LEFT SIDE -> SUPINE -> STAND (0.92Nm): PASS={ok2} caught={c2} minZ={mz2:.1f}mm maxTilt={mt2:.2f}° end={ez2:.1f}mm/{et2:.2f}°\n")

# 3) TEST PRONE FALL (face down, pitch=+90°) -> ROLL TO SIDE -> BACK (SUPINE) -> STAND!
print("=== 3) VERIFY PRONE FALL -> ROLL TO SUPINE -> STAND (0.92Nm MG996R!) ===")
def try_prone_roll(lbl, roll_seq):
    c_pr0 = sym2c([0, 4, 0, 0, -55, 22, 65])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_pr0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_pr0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)
    prv = c_pr0.copy()
    for dur, tgt in roll_seq:
        ns = int(round(dur / dt))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3 - 2*a)
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
        prv = tgt.copy()
    # Settle 0.6s flat
    for _ in range(int(0.6 / dt)):
        d.ctrl[:] = prv; mujoco.mj_step(m, d)
    xfz = float(d.xmat[1,6])  # +1 = face up (SUPINE), -1 = face down (PRONE)!
    print(f"  [{lbl}] after roll: Z={d.xpos[1,2]*1000:.1f}mm x_front_Z={xfz:+.2f} (+1=SUPINE!)")
    if xfz > 0.7:
        ok3, c3, mz3, mt3, ez3, et3 = run_supine_sequence(prv)
        print(f"  ==> {lbl}: PASS={ok3} caught={c3} minZ={mz3:.1f}mm maxTilt={mt3:.2f}° end={ez3:.1f}mm/{et3:.2f}°")
        return ok3
    return False

# Tuck L arm flat to body, push R arm out+down while bending R knee & lifting R hip roll!
r_seq1 = [
    (0.5, asym2c([0, 0, 0, 0, 20, 5, 86],     [-50, 25, 115, -35, -75, 100, 30])),
    (0.5, asym2c([0, 0, 0, 0, 60, 5, 86],     [-70, 25, 125, -45, -15, 105, 86])),
    (0.5, asym2c([0, 0, 0, 0, 75, 16, 40],    [ 20, 20,  10,   0,  85,  90, 86])),
    (0.7, sym2c([0, 4, 0, 0, 75, 16, 25])),
]
r_seq2 = [
    (0.5, asym2c([0, 0, 0, 0, 40, 5, 86],     [-85, 25, 125, -30, -90, 105, 10])),
    (0.4, asym2c([15, 0, 10, 0, 60, 5, 86],   [-100, 25, 120, -40, 60, 110, 86])),
    (0.5, asym2c([0, 0, 0, 0, 75, 16, 25],    [ 0, 15,  0,   0,  75,  60, 25])),
    (0.7, sym2c([0, 4, 0, 0, 75, 16, 25])),
]
# Dynamic R-leg whip over L leg (classic judo/humanoid belly->back roll!):
r_seq3 = [
    (0.45, asym2c([0, -6, 0, 0, 30, 5, 86],   [-85, 25, 120, -20, -85, 110, 86])),
    (0.35, asym2c([0, -6, 0, 0, 55, 5, 86],   [+70, 25,  95,   0, -140, 110, 86])),
    (0.50, asym2c([0, 0, 0, 0, 75, 16, 25],   [  0, 10,   0,   0,  75,  30, 25])),
    (0.70, sym2c([0, 4, 0, 0, 75, 16, 25])),
]
# Classic OP3 / NAO prone->supine: bend L knee & arm tuck, shove R arm straight down at side + kick R leg sideways!
r_seq4 = [
    (0.5, asym2c([ 0, -8,  0, 0,  80,  4, 86], [ 0, 25,  15, 0, -85, 110, 86])),
    (0.5, asym2c([ 0, -8,  0, 0,  80,  4, 86], [-95, 25, 125, 0, -90,  95, 40])),
    (0.4, asym2c([ 0, -8,  0, 0,  80,  4, 86], [+60, 25,  10, 0, -160, 110, 86])),
    (0.5, asym2c([ 0,  0,  0, 0,  75, 16, 25], [  0,  4,   0, 0,  75,  16, 25])),
    (0.7, sym2c([0, 4, 0, 0, 75, 16, 25])),
]
for nm, sq in [("roll1", r_seq1), ("roll2", r_seq2), ("roll3", r_seq3), ("roll4", r_seq4)]:
    if try_prone_roll(nm, sq):
        break
