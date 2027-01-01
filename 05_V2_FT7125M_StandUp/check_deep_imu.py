"""Check if adding hip_pitch balance to IMU lets Q1 V2 stand from kp=115/125 (Z=155mm!) AND check prone -> kp=125 transition!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, arm_t=0.92, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, 2.08); p("R_hip_pitch", -85, hp_l, 2.08)
    p("L_knee_pitch", -2, kp_l, 2.71); p("R_knee_pitch", -kp_l, 2, 2.71)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
    p("L_shoulder_pitch", sp_lo, 55, arm_t); p("R_shoulder_pitch", -55, -sp_lo, arm_t)
    p("L_shoulder_roll", 3, 95, arm_t); p("R_shoulder_roll", -95, -3, arm_t)
    p("L_elbow_pitch", -54.4, 120, arm_t); p("R_elbow_pitch", -120, 54.4, arm_t)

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

# Proven balanced points from fast_squat_check.py (plus kp=115, 125)
CURVE = [
    (125, -100.0, 20.0, -45.0, 20.0, 155.0),
    (115,  -64.0, 12.8, -55.0,  4.0, 177.4),
    (100,  -50.0, 10.0, -50.0,  0.0, 201.8),
    ( 80,  -40.0,  8.0, -40.0,  0.0, 229.2),
    ( 60,  -32.0,  6.4, -30.0,  2.0, 250.6),
    ( 40,  -15.0,  3.0, -25.0,  0.0, 264.7),
    ( 20,   -7.0,  1.4, -15.0,  2.0, 272.3),
    (  0,    0.0,  0.0,   0.0,  0.0, 274.2),
]

patch()
for start_kp in (100, 115, 125):
    pts = [p for p in CURVE if p[0] <= start_kp]
    kp0, hp0, hr0, ap0, th0, bz0 = pts[0]
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, th0, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, bz0/1000.0 + 0.002]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    sp0 = -min(115.0, kp0 * 0.9); ep0 = max(15.0, 86.0 - kp0 * 0.55)
    c0 = v2c([hp0, hr0, kp0, ap0, sp0, 12, ep0])
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(60): mujoco.mj_step(m, d)
    pk = np.zeros(m.nu)
    for ip in range(1, len(pts)):
        kp1, hp1, hr1, ap1, th1, _ = pts[ip]
        c_prev = d.ctrl.copy()
        sp1 = -min(115.0, kp1 * 0.9); ep1 = max(15.0, 86.0 - kp1 * 0.55)
        c_tgt = v2c([hp1, hr1, kp1, ap1, sp1, 12, ep1])
        ns = int(round(0.8 / dt))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3-2*a)
            cmd = c_prev + (c_tgt - c_prev) * s
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            wy = float(d.qvel[4])
            corr = 0.85 * (pitch - math.radians(th1)) + 0.10 * wy
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
            # Also hip + arm pitch stabilization when deep!
            cmd[IDX["L_hip_pitch_servo"]] += np.clip(0.35 * corr, -0.20, 0.20)
            cmd[IDX["R_hip_pitch_servo"]] -= np.clip(0.35 * corr, -0.20, 0.20)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    c_home = v2c([0, 0, 0, 0, 0, 11, 86])
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.85 * pitch + 0.10 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = d.xpos[1,2]*1000; et = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
    print(f"IMU(ap+hp) kp={start_kp:3d}: {'PASS STANDING!!' if (ez>250 and et<10) else 'fall'} | endZ={ez:5.1f}mm tilt={et:4.1f}° | hp={pk[0]*100:3.0f}% hr={pk[1]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}%")
    if ez > 250 and et < 10 and start_kp == 100:
        (DIR / "squat_imu_curve.json").write_text(json.dumps({"curve": pts}, indent=2))
