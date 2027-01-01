"""Verify ALL 4/4 FALLS (SUPINE, LEFT SIDE, RIGHT SIDE, PRONE) pass cleanly with EXACT 4x FT7125M + 10x MG996R (0.85x)!
Tests a brief flat-back settle pose before running SUPINE_092_SOFT so residual roll/velocity from rolling vanishes."""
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
    for _ in range(80): mujoco.mj_step(m, d)

def run_supine(prv_ctrl, settle_s=1.2, flat_home_s=0.0):
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    prv = prv_ctrl.copy()
    if flat_home_s > 0:
        c_flat = sym2c([0, 4, 0, 0, 0, 14, 86])
        for si in range(int(0.5 / dt)):
            a = (si+1)/int(0.5/dt); d.ctrl[:] = prv + (c_flat-prv)*a; mujoco.mj_step(m, d)
        for _ in range(int(flat_home_s / dt)):
            d.ctrl[:] = c_flat; mujoco.mj_step(m, d)
        prv = c_flat.copy()
    for si in range(int(0.5 / dt)):
        a = (si + 1) / int(0.5 / dt); s = a*a*(3 - 2*a)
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

def do_roll(euler, z0, c0, roll_seq):
    reset_e(euler, z0, c0)
    prv = c0.copy()
    for dur, (vl, vr) in roll_seq:
        tgt = asym2c(vl, vr); ns = int(round(dur / dt))
        for si in range(ns):
            a = (si+1)/ns; s = a*a*(3-2*a); d.ctrl[:] = prv + (tgt-prv)*s; mujoco.mj_step(m, d)
        prv = tgt.copy()
    return prv

patch(0.92)
c_s0 = asym2c([0,0,10,0,0,12,86], [0,0,10,0,0,12,86])
c_p0 = sym2c([0, 4, 0, 0, -55, 22, 65])
c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])

cases = [
    ("SUPINE",     lambda: (reset_e((0, -90, 0), 0.08, c_sup0), c_sup0)[1]),
    ("LEFT_SIDE",  lambda: do_roll((90, 0, 0), 0.11, c_s0, AF["left_side"]["roll_seq"])),
    ("RIGHT_SIDE", lambda: do_roll((-90, 0, 0), 0.11, c_s0, AF["right_side"]["roll_seq"])),
    ("PRONE",      lambda: do_roll((0, 90, 0), 0.10, c_p0, AF["prone"]["roll_seq"])),
]

winners = {}
for name, prep in cases:
    print(f"\n=== {name} ===")
    for fs, ss in [(0.0, 0.9), (0.0, 1.5), (0.5, 0.8), (0.8, 1.2), (1.0, 1.5)]:
        prv = prep()
        ok, c, mz, mt, ez, et = run_supine(prv, settle_s=ss, flat_home_s=fs)
        print(f"  flat={fs:.1f}s settle={ss:.1f}s -> PASS={str(ok):5s} c={str(c):5s} minZ={mz:5.1f} maxT={mt:5.2f}° end={ez:5.1f}/{et:5.2f}°")
        if ok and name not in winners:
            winners[name] = dict(flat_home_s=fs, settle_s=ss, caught=c, min_z=round(mz,1), max_tilt=round(mt,2), end_z=round(ez,1), end_tilt=round(et,2))
            break

print(f"\nSUMMARY: {len(winners)}/4 PASSED!! -> {list(winners.keys())}")
(DIR / "VERIFIED_4OF4.json").write_text(json.dumps(winners, indent=2))
