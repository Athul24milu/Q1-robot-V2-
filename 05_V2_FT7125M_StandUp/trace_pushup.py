"""1-second diagnostic: print actual qpos[sp], qpos[ep], contacts, and forces during straight-arm push-back!"""
import math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch(arm_tau, sp_lo=-165):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -100, 85, 2.08); p("R_hip_pitch", -85, 100, 2.08)
    p("L_knee_pitch", -2, 130, 2.71); p("R_knee_pitch", -130, 2, 2.71)
    p("L_ankle_pitch", -55, 34.4, 1.51); p("R_ankle_pitch", -34.4, 55, 1.51)
    p("L_shoulder_pitch", sp_lo, 55, arm_tau); p("R_shoulder_pitch", -55, -sp_lo, arm_tau)
    p("L_shoulder_roll", 3, 95, arm_tau); p("R_shoulder_roll", -95, -3, arm_tau)
    p("L_elbow_pitch", -54.4, 120, arm_tau); p("R_elbow_pitch", -120, 54.4, arm_tau)

def v2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

# Notice: from sp=-40, ep=86, let's check world position of L_elbow_pitch and hand tip!
# Remember: when base is prone (+90 deg pitch), base +Z points +X, base +X points -Z (DOWN).
# So pushing straight down = base +X = sp=-90, ep=86? Wait check!
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.15]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
elb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_elbow_pitch")
print("=== CHECK HAND POS WITH ep=+86 (STRAIGHT ARM) vs ep=0 (90-DEG BENT) ===")
for sp in (-160, -135, -110, -90, -60, -40, 0):
    c = v2c([0, 0, 0, 0, sp, 10, 86])
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c[i]
    mujoco.mj_forward(m, d)
    h = (d.xpos[elb] + d.xmat[elb].reshape(3,3) @ np.array([0.117, 0, -0.008])) * 1000
    print(f"  sp={sp:+4d} ep=+86: hand=({h[0]:+4.0f}, {h[2]:+4.0f}) mm")

# Now start from sp=-90, ep=+86 (straight-arm plank) and push backward!
print("\n=== TRACE FROM STRAIGHT-ARM PUSH-UP PLANK (arm_tau=2.5 Nm) ===")
patch(2.5)
seq = [
    (0.5, [-100, 12, 130, -55, -80, 14, 86], "plank tuck"),
    (1.0, [-100, 12, 130, -55, -115, 12, 86], "push sp->-115"),
    (1.0, [-100, 12, 130, -55, -140, 12, 86], "push sp->-140"),
    (1.0, [-100, 12, 130, -55, -160, 12, 86], "push sp->-160"),
]
c0 = v2c([0, 4, 0, 0, -80, 14, 86])
mujoco.mj_resetData(m, d)
d.qpos[0:3] = [0, 0, 0.22]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(100): mujoco.mj_step(m, d)
prev = c0.copy()
for dur, v, note in seq:
    tgt = v2c(v); ns = int(round(dur / dt))
    for s_i in range(ns):
        a = (s_i+1)/ns; s = a*a*(3-2*a)
        d.ctrl[:] = prev + (tgt - prev)*s
        mujoco.mj_step(m, d)
    prev = tgt.copy()
    sp_q = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX['L_shoulder_pitch_servo'],0]]])
    hp_q = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX['L_hip_pitch_servo'],0]]])
    kp_q = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX['L_knee_pitch_servo'],0]]])
    bz = d.xpos[1,2]*1000; tilt = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
    f_sp = d.actuator_force[IDX['L_shoulder_pitch_servo']]
    f_hp = d.actuator_force[IDX['L_hip_pitch_servo']]
    print(f"  {note:16s}: Z={bz:5.1f} tilt={tilt:5.1f}° | q_sp={sp_q:+6.1f} (tgt {v[4]:+4d}, F={f_sp:+.2f}) | q_hp={hp_q:+6.1f} (F={f_hp:+.2f}) | q_kp={kp_q:+5.1f}")
    # list contacting geom pairs
    pairs = set()
    for ci in range(d.ncon):
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[ci].geom1)
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, d.contact[ci].geom2)
        pairs.add(f"{g1}<->{g2}")
    print(f"     contacts: {sorted(pairs)}")

# AND TEST: What if we drop from tilt=50° down to 0°? Check exact physics of deep squat rising!
print("\n=== TEST: CAN FT7125M RISE FROM DEEP SQUAT (hp=-100, kp=130, ap=-55, theta=+25°)? ===")
for arm_tau in (0.92,):
    patch(arm_tau)
    mujoco.mj_resetData(m, d)
    q2 = Rotation.from_euler("xyz", (0, 22, 0), degrees=True).as_quat()
    c_sq = v2c([-100, 14, 130, -55, -100, 12, 30])
    d.qpos[0:3] = [0, 0, 0.20]; d.qpos[3:7] = [q2[3], q2[0], q2[1], q2[2]]
    d.ctrl[:] = c_sq
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_sq[i]
    mujoco.mj_forward(m, d)
    for _ in range(150): mujoco.mj_step(m, d)
    print(f"  settled deep squat: Z={d.xpos[1,2]*1000:.1f}mm tilt={math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1))):.1f}°")
    prev = c_sq.copy()
    pk = np.zeros(m.nu)
    for dur, v in [(1.0, [-60, 8, 100, -40, -60, 12, 50]), (1.0, [-20, 2, 35, -15, -20, 11, 80]), (1.2, [0, 0, 0, 0, 0, 11, 86]), (1.5, [0, 0, 0, 0, 0, 11, 86])]:
        tgt = v2c(v); ns = int(round(dur / dt))
        for s_i in range(ns):
            a = (s_i+1)/ns; s = a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev)*s
            mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()
        print(f"    -> Z={d.xpos[1,2]*1000:.1f}mm tilt={math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1))):.1f}°")
    print(f"  peaks: hp={pk[0]*100:.0f}% hr={pk[1]*100:.0f}% kp={pk[2]*100:.0f}% ap={pk[3]*100:.0f}% sp={pk[4]*100:.0f}%")
