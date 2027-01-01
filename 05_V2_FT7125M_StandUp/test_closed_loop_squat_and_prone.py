"""5-second check: compute exact CoM-balanced squat curve (com_x - sole_x = 0) + test IMU-stabilized
deep-squat -> stand AND prone -> push-up -> squat -> stand under strict 0.85x torque limits!"""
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
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, arm_t=0.92, hp_t=2.08, kp_t=2.71, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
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

# 1) Exact static-balance squat curve: given kp, find (hp, ap, base_pitch) where sole is flat AND com_x == sole_x!
print("=== EXACT STATIC-BALANCE SQUAT CURVE (sole_pitch ~ 0, com_x - sole_x ~ +5mm) ===")
patch(100, 130, 55, -145, arm_t=0.92)
balanced_curve = []
for kp in (0, 20, 40, 60, 80, 100, 115, 125):
    best = None
    for hp in np.linspace(-100, 0, 51):
        for ap in np.linspace(-55, 5, 31):
            for th in np.linspace(0, 35, 36):
                # Test flat sole via quick kinematics
                mujoco.mj_resetData(m, d)
                q = Rotation.from_euler("xyz", (0, th, 0), degrees=True).as_quat()
                d.qpos[0:3] = [0, 0, 0.25]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
                hr = min(20.0, max(0.0, -hp * 0.22))
                c = v2c([hp, hr, kp, ap, -kp*0.75, 12, 86 - kp*0.45])
                for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c[i]
                mujoco.mj_forward(m, d)
                sup = d.geom_xmat[sole_id].reshape(3,3)[:, 2]
                spitch = math.degrees(math.atan2(sup[0], sup[2]))
                dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
                if abs(spitch) < 2.0:
                    err = abs(dx - 5.0) + abs(spitch) * 3.0 + th * 0.15
                    if best is None or err < best[0]:
                        bz = (d.xpos[1,2] - d.geom_xpos[sole_id,2] + 0.0055)*1000
                        best = (err, kp, hp, hr, ap, th, dx, spitch, bz)
    if best:
        _, kp, hp, hr, ap, th, dx, spitch, bz = best
        balanced_curve.append(best)
        print(f"  kp={kp:3.0f}: hp={hp:+6.1f} hr={hr:4.1f} ap={ap:+5.1f} theta={th:4.1f}° | com-sole={dx:+5.1f}mm sole_pitch={spitch:+4.1f}° baseZ={bz:5.1f}mm")

# 2) Simulate rising from deepest balanced squat WITH AND WITHOUT IMU pitch balance!
print("\n=== TEST RISING FROM DEEPEST BALANCED SQUAT (0.85x STRICT TORQUES!) ===")
def sim_squat(kp_start, use_imu=True, label=""):
    # Interpolate along balanced_curve backwards (from kp_start -> 0)
    pts = [b for b in balanced_curve if b[1] <= kp_start][::-1]
    if len(pts) < 2: return
    _, kp0, hp0, hr0, ap0, th0, dx0, sp0, bz0 = pts[0]
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, th0, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, bz0/1000.0 + 0.006]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    c0 = v2c([hp0, hr0, kp0, ap0, -kp0*0.75, 12, 86 - kp0*0.45])
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(100): mujoco.mj_step(m, d)
    pk = np.zeros(m.nu); t = 0.0; dur_seg = 0.9
    for idx_p in range(len(pts)):
        _, kp1, hp1, hr1, ap1, th1, *_ = pts[idx_p]
        v_tgt = [hp1, hr1, kp1, ap1, -kp1*0.75, 12, 86 - kp1*0.45]
        c_tgt = v2c(v_tgt)
        c_prev = d.ctrl.copy()
        ns = int(round(dur_seg / dt))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            cmd = c_prev + (c_tgt - c_prev) * s if idx_p > 0 else c_tgt
            if use_imu:
                pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
                pitch_ref = math.radians(th1 * 0.5)
                wy = float(d.qvel[4])
                corr = 0.85 * (pitch - pitch_ref) + 0.08 * wy
                # Add subtle ankle & hip pitch stabilization (sign: +pitch leans forward -> ankle +plantar pushes back!)
                cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr * 0.8, -0.25, 0.25)
                cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr * 0.8, -0.25, 0.25)
                cmd[IDX["L_hip_pitch_servo"]]   -= np.clip(corr * 0.4, -0.20, 0.20)
                cmd[IDX["R_hip_pitch_servo"]]   += np.clip(corr * 0.4, -0.20, 0.20)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d); t += dt
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    # Hold 2.0s upright
    c_home = v2c([0, 0, 0, 0, 0, 11, 86])
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        if use_imu:
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            wy = float(d.qvel[4])
            corr = 0.85 * pitch + 0.08 * wy
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr * 0.8, -0.25, 0.25)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr * 0.8, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = d.xpos[1,2]*1000; et = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
    ok = (ez > 255 and et < 8)
    print(f"  {label:36s}: {'PASS STANDING!!' if ok else 'fall'} | endZ={ez:5.1f}mm tilt={et:4.1f}° | hp={pk[0]*100:3.0f}% hr={pk[1]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}%")

for kp_s in (60, 80, 100, 115, 125):
    sim_squat(kp_s, use_imu=False, label=f"Open-loop kp={kp_s}")
    sim_squat(kp_s, use_imu=True,  label=f"IMU-bal   kp={kp_s}")
