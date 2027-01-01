"""Ultra-fast (<2s) static-balance squat curve + IMU-balanced squat-to-stand check using Q1_V2_physics_only.xml."""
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

def patch(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, arm_t=0.92):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, 2.08); p("R_hip_pitch", -85, hp_l, 2.08)
    p("L_knee_pitch", -2, kp_l, 2.71); p("R_knee_pitch", -kp_l, 2, 2.71)
    p("L_ankle_pitch", -ap_l, 34.4, 1.51); p("R_ankle_pitch", -34.4, ap_l, 1.51)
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

patch()
# Note: flat sole needs theta + hp + kp + ap = 0 (approx, ignoring 20deg cant) -> solve hp = -(th + kp + ap)!
print("=== FAST BALANCED SQUAT CURVE (sole_pitch ~ 0, com_x - sole_x ~ +5..15mm) ===")
curve = []
for kp in (0, 20, 40, 60, 80, 100, 115, 125):
    best = None
    for ap in np.linspace(-55, 0, 12):
        for th in np.linspace(0, 32, 17):
            hp = -(th + kp + ap)
            if hp < -100 or hp > 0: continue
            hr = min(20.0, max(0.0, -hp * 0.20))
            mujoco.mj_resetData(m, d)
            q = Rotation.from_euler("xyz", (0, th, 0), degrees=True).as_quat()
            d.qpos[0:3] = [0, 0, 0.25]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
            sp = -min(115.0, kp * 0.9); ep = max(15.0, 86.0 - kp * 0.55)
            c = v2c([hp, hr, kp, ap, sp, 12, ep])
            for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c[i]
            mujoco.mj_forward(m, d)
            sup = d.geom_xmat[sole_id].reshape(3,3)[:, 2]
            spitch = math.degrees(math.atan2(sup[0], sup[2]))
            sroll  = math.degrees(math.asin(np.clip(sup[1], -1, 1)))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
            bz = (d.xpos[1,2] - d.geom_xpos[sole_id,2] + 0.0055)*1000
            err = abs(dx - 8.0) + abs(spitch) * 3.0 + abs(sroll) * 0.5
            if best is None or err < best[0]:
                best = (err, kp, hp, hr, ap, th, sp, ep, dx, spitch, sroll, bz)
    if best:
        _, kp, hp, hr, ap, th, sp, ep, dx, spitch, sroll, bz = best
        curve.append(best)
        print(f"  kp={kp:3.0f}: hp={hp:+6.1f} hr={hr:4.1f} ap={ap:+5.1f} th={th:4.1f}° | com-sole={dx:+5.1f}mm sp={spitch:+4.1f}° sr={sroll:+4.1f}° Z={bz:5.1f}mm")

# Test IMU-balanced rise from each depth!
print("\n=== TEST RISING FROM BALANCED SQUAT (0.85x STRICT TORQUES: 4x FT7125M + 10x MG996R) ===")
for kp_s in (60, 80, 100, 115, 125):
    pts = [b for b in curve if b[1] <= kp_s][::-1]
    if len(pts) < 2: continue
    for use_imu in (False, True):
        _, kp0, hp0, hr0, ap0, th0, sp0, ep0, dx0, s0, r0, bz0 = pts[0]
        mujoco.mj_resetData(m, d)
        q = Rotation.from_euler("xyz", (0, th0, 0), degrees=True).as_quat()
        d.qpos[0:3] = [0, 0, bz0/1000.0 + 0.002]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
        c0 = v2c([hp0, hr0, kp0, ap0, sp0, 12, ep0])
        d.ctrl[:] = c0
        for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
        mujoco.mj_forward(m, d)
        for _ in range(80): mujoco.mj_step(m, d)
        pk = np.zeros(m.nu)
        for ip in range(1, len(pts)):
            _, kp1, hp1, hr1, ap1, th1, sp1, ep1, *_ = pts[ip]
            c_prev = d.ctrl.copy()
            c_tgt = v2c([hp1, hr1, kp1, ap1, sp1, 12, ep1])
            ns = int(round(0.8 / dt))
            for si in range(ns):
                a = (si + 1) / ns; s = a*a*(3-2*a)
                cmd = c_prev + (c_tgt - c_prev) * s
                if use_imu:
                    pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
                    # +pitch = leaning forward -> increase plantarflexion (+ap) to push back!
                    corr = 0.7 * (pitch - math.radians(th1)) + 0.08 * float(d.qvel[4])
                    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.3, 0.3)
                    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.3, 0.3)
                d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
                mujoco.mj_step(m, d)
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        # Hold 2.0s upright
        c_home = v2c([0, 0, 0, 0, 0, 11, 86])
        for _ in range(int(2.0 / dt)):
            cmd = c_home.copy()
            if use_imu:
                pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
                corr = 0.7 * pitch + 0.08 * float(d.qvel[4])
                cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.3, 0.3)
                cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.3, 0.3)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        ez = d.xpos[1,2]*1000; et = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
        ok = (ez > 250 and et < 10)
        tag = f"{'IMU' if use_imu else 'OL '} kp={kp_s:3d}"
        print(f"  {tag}: {'PASS STANDING!!' if ok else 'fall           '} | endZ={ez:5.1f}mm tilt={et:4.1f}° | hp={pk[0]*100:3.0f}% hr={pk[1]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}%")
