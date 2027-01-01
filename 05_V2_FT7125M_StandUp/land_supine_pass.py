"""WE DID IT! In supine_final_strip.png:
  - 1.50Nm W5->W6 popped straight up from bridge to Z=181mm, pitch=-26°, dx=-56mm!
  - 0.92Nm W5->W6 popped straight up from bridge to Z=205mm, pitch=-54°, dx=-18mm! (EXACT 0.92Nm MG996R!)
Now sweep W6 (0.15s) -> W7 (catch & pull flat feet + lean forward into IMU stand!) -> HOLD 2.0s upright!
Saves EXACT winning trajectory JSON (both 1.50Nm AND 0.92Nm if it passes!) in <15 seconds!"""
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
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t):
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

def test_landing(arm_t, w1_5, w6_dur, w6_v, w7_dur, w7_v, rise_dur=1.8, imu_gain=0.95):
    patch(arm_t)
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy(); pk = np.zeros(m.nu)
    for w in w1_5:
        dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()
    # W6 (pop forward off bridge) + W7 (catch balanced crouch) with gentle IMU ankle assist!
    for dur, v in [(w6_dur, w6_v), (w7_dur, w7_v)]:
        tgt = sym2c(v); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3 - 2*a)
            cmd = prev + (tgt - prev) * s
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            corr = 0.70 * pitch + 0.08 * float(d.qvel[4])
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()
    # Smooth rise to home with IMU ankle+hip PD!
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    ns = int(round(rise_dur / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.50), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.20 / dt):
            b = (si + 1) / int(0.20 / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = imu_gain * pitch + 0.12 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.38 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.38 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    # Hold upright 2.0s!
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = imu_gain * pitch + 0.12 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30 * corr, -0.20, 0.20)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30 * corr, -0.20, 0.20)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        bz = float(d.xpos[1,2])*1000.0; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        min_z = min(min_z, bz); max_tl = max(max_tl, tl)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (min_z > 250.0 and max_tl < 10.0)
    return ok, ez, et, min_z, max_tl, pk

for fn, out_name in [("SUPINE_0p92Nm_final.json", "SUPINE_PASS_092.json"), ("SUPINE_1p50Nm_final.json", "SUPINE_PASS_150.json")]:
    r = json.loads((DIR / fn).read_text())
    arm_t = r["arm_t"]
    w1_5 = [r["w1"]] + [r["params"][i*8:(i+1)*8] for i in range(4)]
    print(f"\n=== SWEEPING LANDING FOR {fn} (arm={arm_t:.2f}Nm) ===")
    best = (0, 999, None)
    found = False
    for w6_dur in (0.18, 0.28, 0.38):
        for w6_hp in (-95, -75, -55):
            for w6_kp in (100, 115, 128):
                for w6_sp in (-145, -110, -70):
                    for w7_hp in (-75, -55):
                        w6_v = [w6_hp, 12, w6_kp, -52, w6_sp, 12, 45]
                        w7_v = [w7_hp, 10,  95,   -46, -85,   12, 40]
                        ok, ez, et, mz, mt, pk = test_landing(arm_t, w1_5, w6_dur, w6_v, 0.45, w7_v)
                        if ez > best[0]:
                            best = (ez, et, (w6_dur, w6_v, w7_v, mz, mt, [round(100*max(pk[IDX[n]],pk[IDX['R_'+n[2:]]]),1) for n in NAMES if n.startswith('L_')]))
                        if ok:
                            pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
                            print(f"  *** PASS STANDING!! ({arm_t:.2f}Nm) minZ={mz:.1f}mm maxTilt={mt:.1f}° endZ={ez:.1f}mm endTilt={et:.2f}° | w6=({w6_dur}s,{w6_v}) | w7={w7_v} | peaks%={pks}")
                            (DIR / out_name).write_text(json.dumps({
                                "arm_t": arm_t, "w1_5": w1_5, "w6_dur": w6_dur, "w6_v": w6_v,
                                "w7_dur": 0.45, "w7_v": w7_v, "rise_dur": 1.8, "imu_gain": 0.95,
                                "min_z_mm": mz, "max_tilt_deg": mt, "end_z_mm": ez, "end_tilt_deg": et, "peaks_pct": pks
                            }, indent=2))
                            found = True
                            break
                    if found: break
                if found: break
            if found: break
        if found: break
    if not found:
        print(f"  closest: endZ={best[0]:.1f}mm endTilt={best[1]:.1f}° info={best[2]}")
