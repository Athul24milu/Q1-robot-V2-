"""2-second physics test: STRAIGHT-ARM PUSH-BACK (keep ep=+80..86 straight, NEVER collapse elbow!)
  Phase 1: arms straight down at sides under chest (sp=-45, ep=86) -> lift knees/tuck toes under
  Phase 2: sweep straight arms FORWARD (sp=-45 -> -95 -> -135 -> -160) => pushes torso UP & BACK onto flat soles!
  Phase 3: once CoM is over soles, keep arms forward counter-balance & extend knees+hips with FT7125Ms!"""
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

def patch(hp_l, kp_l, ap_l, sp_lo, sp_t, sr_t, el_t, hp_t=2.08, kp_t=2.71, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
    p("L_shoulder_pitch", sp_lo, 55, sp_t); p("R_shoulder_pitch", -55, -sp_lo, sp_t)
    p("L_shoulder_roll", 3, 95, sr_t); p("R_shoulder_roll", -95, -3, sr_t)
    p("L_elbow_pitch", -54.4, 120, el_t); p("R_elbow_pitch", -120, 54.4, el_t)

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

def test(label, seq, verbose=False):
    c0 = v2c(seq[0][1])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(100): mujoco.mj_step(m, d)
    prev = c0.copy(); t = 0.0; pk = np.zeros(m.nu); min_tilt = 180.0; bt_z = 0.0; bt_t = 0.0
    for dur, v, note in seq:
        tgt = v2c(v); ns = max(1, int(round(dur / dt)))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            bz = float(d.xpos[1,2])*1000; tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
            if bz > 130 and tilt < min_tilt:
                min_tilt = tilt; bt_z = bz; bt_t = t
            for i in range(m.nu):
                pk[i] = max(pk[i], abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i,1]))
        prev = tgt.copy()
        if verbose:
            bz = float(d.xpos[1,2])*1000; tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
            print(f"    t={t:4.1f}s {note:28s} -> Z={bz:5.1f}mm tilt={tilt:5.1f}°")
    ez = float(d.xpos[1,2])*1000; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (ez > 240 and et < 18)
    print(f"{label:38s} | {'PASS!!' if ok else 'no    '} | endZ={ez:5.1f} tilt={et:5.1f}° | best(Z>130) {bt_z:5.1f}mm {bt_t:4.1f}s tilt={min_tilt:4.1f}° | hp={pk[0]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}% sr={pk[5]*100:3.0f}% el={pk[6]*100:3.0f}%")
    return ok

def make_seq(hp_l, kp_l, ap_l, sp_push, tuck_first=True, sp_hold=-110):
    if tuck_first:
        return [
            (0.4, [  0,  4,   0,   0, -40, 14, 86], "start hands under"),
            (0.8, [-hp_l, 12, kp_l, -ap_l, -55, 14, 86], "tuck legs + press arms"),
            (0.9, [-hp_l, 12, kp_l, -ap_l, -100, 12, 86], "straight-arm shove 1"),
            (0.9, [-hp_l, 12, kp_l, -ap_l, sp_push, 10, 86], "straight-arm shove 2!"),
            (0.9, [-hp_l, 12, kp_l, -ap_l, sp_hold, 10, 75], "hold deep squat"),
            (1.0, [-55,   8,  92, -38, -65, 10, 75], "rise mid-squat"),
            (1.0, [-20,   3,  34, -15, -20, 10, 82], "almost upright"),
            (1.0, [  0,   0,   0,   0,   0, 11, 86], "home stance"),
            (1.5, [  0,   0,   0,   0,   0, 11, 86], "hold"),
        ]
    else:
        return [
            (0.4, [  0,  4,   0,   0, -40, 14, 86], "hands under"),
            (0.8, [-hp_l, 10, kp_l, -ap_l, -45, 12, 86], "tuck under"),
            (0.8, [-hp_l, 12, kp_l, -ap_l, sp_push, 10, 86], "push torso back"),
            (1.0, [-60,   8, 100, -42, -90, 10, 70], "rise squat"),
            (1.0, [  0,   0,   0,   0,   0, 11, 86], "stand"),
            (1.5, [  0,   0,   0,   0,   0, 11, 86], "hold"),
        ]

for name, hp_l, kp_l, ap_l, sp_lo, sp_t in [
    ("V2 hp85  sp=-125 0.92Nm", 85, 122, 50, -125, 0.92),
    ("V2 hp85  sp=-165 0.92Nm", 85, 122, 50, -165, 0.92),
    ("W  hp100 sp=-165 0.92Nm", 100, 130, 55, -165, 0.92),
    ("W  hp100 sp=-165 1.50Nm", 100, 130, 55, -165, 1.50),
    ("W  hp100 sp=-165 2.08Nm", 100, 130, 55, -165, 2.08),
    ("W  hp100 sp=-165 3.00Nm", 100, 130, 55, -165, 3.00),
]:
    patch(hp_l, kp_l, ap_l, sp_lo, sp_t, sp_t, sp_t)
    test(name, make_seq(hp_l, kp_l, ap_l, sp_lo))

print("\nVERBOSE CHECK (W hp100 sp=-165 0.92Nm):")
patch(100, 130, 55, -165, 0.92, 0.92, 0.92)
test("W hp100 sp=-165 0.92Nm", make_seq(100, 130, 55, -165), verbose=True)

print("\nVERBOSE CHECK (W hp100 sp=-165 2.08Nm):")
patch(100, 130, 55, -165, 2.08, 2.08, 2.08)
test("W hp100 sp=-165 2.08Nm", make_seq(100, 130, 55, -165), verbose=True)

print("\nTEST FAST DYNAMIC PUSH (W hp100 sp=-165, short 0.35s push!):")
for sp_t in (0.92, 1.50, 2.08):
    patch(100, 130, 55, -165, sp_t, sp_t, sp_t)
    fast = [
        (0.4, [  0,  4,   0,   0, -40, 14, 86], "hands under"),
        (0.7, [-100, 12, 130, -55, -60, 14, 86], "tuck tight"),
        (0.35,[-100, 12, 130, -55, -165, 10, 86], "SNAP shove back!"),
        (0.8, [-100, 12, 130, -55, -110, 10, 70], "catch deep squat"),
        (1.0, [-55,   8,  92, -38, -65, 10, 75], "rise squat"),
        (1.0, [  0,   0,   0,   0,   0, 11, 86], "stand"),
        (1.5, [  0,   0,   0,   0,   0, 11, 86], "hold"),
    ]
    test(f"FAST hp100 arm={sp_t:.2f}Nm", fast, verbose=(sp_t==0.92 or sp_t==2.08))
