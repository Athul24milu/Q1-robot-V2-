"""2-second diagnostic: print exact torso roll/pitch/z/qvel right BEFORE W1 for all 4 falls
and see if exact imu-leveling or +0.5s flat roll reset makes ALL 4/4 identical -> 4/4 PASS!"""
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

def reset_e(euler, z, c0):
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)

def do_roll(euler, z0, c0, roll_seq):
    reset_e(euler, z0, c0); prv = c0.copy()
    for dur, (vl, vr) in roll_seq:
        tgt = asym2c(vl, vr); ns = int(round(dur / dt))
        for si in range(ns):
            a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
        prv = tgt.copy()
    return prv

def state_str():
    xfz = d.xmat[1,6]; y_z = d.xmat[1,7]; upz = d.xmat[1,8]
    return f"Z={d.xpos[1,2]*1000:5.1f}mm  frontZ={xfz:+.4f} sideZ={y_z:+.4f} upZ={upz:+.4f} | vel={np.linalg.norm(d.qvel[:6]):.3f}"

patch(0.92)
c_s0 = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86])
c_p0 = sym2c([0,4,0,0,-55,22,65])
c_sup0 = sym2c([0,4,0,0,75,16,25])

for name, prep in [
    ("SUPINE",     lambda: (reset_e((0,-90,0), 0.08, c_sup0), c_sup0)[1]),
    ("LEFT_SIDE",  lambda: do_roll((90,0,0), 0.11, c_s0, AF["left_side"]["roll_seq"])),
    ("RIGHT_SIDE", lambda: do_roll((-90,0,0), 0.11, c_s0, AF["right_side"]["roll_seq"])),
    ("PRONE",      lambda: do_roll((0,90,0), 0.10, c_p0, AF["prone"]["roll_seq"])),
]:
    prv = prep()
    for si in range(int(0.5 / dt)):
        a = (si + 1) / int(0.5 / dt); s = a*a*(3 - 2*a)
        d.ctrl[:] = prv + (c_sup0 - prv) * s; mujoco.mj_step(m, d)
    for _ in range(int(0.9 / dt)):
        d.ctrl[:] = c_sup0; mujoco.mj_step(m, d)
    print(f"PRE-W1 {name:11s}: {state_str()}")
    # Run W1..W6 and print W5 & W6!
    ws = R09["w_fix"] + R09["w_opt"]; prv = c_sup0.copy()
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 1.20)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
        prv = tgt.copy()
        if wi in (4, 5):
            pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
            dx = (d.subtree_com[1,0]-d.geom_xpos[sole_id,0])*1000
            print(f"   W{wi+1}: Z={d.xpos[1,2]*1000:5.1f} p={pt:+5.1f}° dx={dx:+5.1f} sideZ={d.xmat[1,7]:+.3f}")
    # Also check: why did PRONE differ? Print q_sp/q_ep at PRE-W1!
    if name in ("SUPINE", "PRONE"):
        qd = {k: round(math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX[f"L_{k}_servo"],0]]]),1) for k in ("hip_pitch","knee_pitch","shoulder_pitch","elbow_pitch")}
        print(f"   (post-W6 q={qd})")
