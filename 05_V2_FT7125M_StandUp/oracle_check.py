"""Oracle feasibility check: find the EXACT MINIMUM torque & joint range for Q1 to stand up from
PRONE and SUPINE! Uses fast Q1_V2_physics_only.xml.
Also tests a DIRECT 6-step PIKE -> HAND-LAUNCH -> SQUAT -> IMU STAND from PRONE and
a BACK-ROLL / SIT-UP -> SQUAT -> IMU STAND from SUPINE!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch(hp_lo=-100, kp_hi=130, ap_lo=-55, sp_lo=-165, sp_hi=100, arm_t=0.92, leg_hp=2.08, leg_kp=2.71, leg_ap=1.51, hr_t=2.29):
    def p(j, lo, hi, tau, kp_g=28.0, kv_g=0.35):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", hp_lo, 95, leg_hp, 28, 0.36); p("R_hip_pitch", -95, -hp_lo, leg_hp, 28, 0.36)
    p("L_knee_pitch", -2, kp_hi, leg_kp, 30, 0.38); p("R_knee_pitch", -kp_hi, 2, leg_kp, 30, 0.38)
    p("L_ankle_pitch", ap_lo, 40, leg_ap, 20, 0.28); p("R_ankle_pitch", -40, -ap_lo, leg_ap, 20, 0.28)
    p("L_hip_roll", -10, 25, hr_t, 22, 0.30);       p("R_hip_roll", -25, 10, hr_t, 22, 0.30)
    p("L_shoulder_pitch", sp_lo, sp_hi, arm_t, 18, 0.22); p("R_shoulder_pitch", -sp_hi, -sp_lo, arm_t, 18, 0.22)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20);        p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20);      p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20)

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

def imu_rise(pk):
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy()
    c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    ns = int(round((2.0 if kp_now > 70 else 1.3) / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        cmd = sym2c([-min(64, kp_t*0.54), min(16, kp_t*0.14), kp_t, -min(55, kp_t*0.50), -min(95, kp_t*0.85), 12, max(25, 86-kp_t*0.50)])
        if si < int(0.25 / dt):
            b = (si + 1) / int(0.25 / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.38*corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.38*corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
    for _ in range(int(1.6 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return ez, et, (ez > 250.0 and et < 12.0)

def run_oracle(label, euler, z0, v0, seq, catch_tilt=40.0):
    c0 = sym2c(v0)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z0]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(60): mujoco.mj_step(m, d)
    prev = c0.copy(); pk = np.zeros(m.nu); t = 0.0; caught = False
    for dur, v, note in seq:
        tgt = sym2c(v); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns
            d.ctrl[:] = prev + (tgt - prev) * a
            mujoco.mj_step(m, d); t += dt
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
            bz = float(d.xpos[1,2]); upz = float(d.xmat[1,8]); tl = math.degrees(math.acos(np.clip(upz,-1,1)))
            if t > 0.45 and bz > 0.145 and tl < catch_tilt:
                caught = True; break
        if caught: break
        prev = tgt.copy()
    pre_z = float(d.xpos[1,2])*1000; pre_t = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ez, et, ok = imu_rise(pk) if (caught or (pre_z > 130 and pre_t < 50)) else (pre_z, pre_t, False)
    jmax = {n[:-6]: round(max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 2) for n in NAMES if n.startswith("L_")}
    print(f"{label:38s} | {'PASS!!' if ok else 'no    '} | pre={pre_z:5.1f}mm/{pre_t:4.1f}° (catch={str(caught):5s}) -> end={ez:5.1f}mm/{et:4.1f}°")
    if ok or pre_t < 48:
        print(f"   REAL PEAK TORQUES (N·m): {jmax}")
    return ok, jmax

# ORACLE 1: Classic **A-FRAME -> HAND-LAUNCH -> SQUAT** (PRONE!)
# Step 1: straight-leg pike (hp=-95, kp=15, ap=-25) -> butt at 234mm!
# Step 2: SNAP knees deep (-115, 130, -55) while SHOVING hands STRAIGHT DOWN/BACK -> torso pops UP!
print("=== ORACLE 1: UNLIMITED 10Nm PRONE (FIND IF GEOMETRY WORKS + EXACT N·m NEEDED!) ===")
for hp_lo, kp_hi, ap_lo, tag in [(-100, 130, -55, "hp-100 kp130 ap-55"), (-125, 145, -70, "hp-125 kp145 ap-70")]:
    patch(hp_lo=hp_lo, kp_hi=kp_hi, ap_lo=ap_lo, sp_lo=-170, sp_hi=100, arm_t=10.0, leg_hp=10.0, leg_kp=10.0, leg_ap=10.0, hr_t=10.0)
    # Test pure **explosive push-off** from pike!
    run_oracle(f"PRONE pike-pop {tag}", (0, 90, 0), 0.10, [0,4,0,0,-55,20,65], [
        (0.5, [hp_lo, 14, 15, -30, -65, 14, 86], "A-frame pike 235mm"),
        (0.4, [hp_lo, 16, kp_hi, ap_lo, -95, 12, 86], "drop hips back on heels"),
        (0.25,[hp_lo, 16, kp_hi, ap_lo, -155, 10, 86], "EXPLOSIVE hand shove!"),
        (0.35,[-85,   14, 115, ap_lo, -135, 10, 45], "catch squat"),
        (0.5, [-60,   12,  95, -45, -85, 10, 45], "settle"),
    ])
    # Test **straight-arm walk-back -> push off**!
    run_oracle(f"PRONE deep-sit {tag}", (0, 90, 0), 0.10, [0,4,0,0,-65,18,86], [
        (0.5, [-95, 18, 125, ap_lo, -80, 14, 86], "bear tuck"),
        (0.4, [hp_lo, 20, kp_hi, ap_lo, -110, 12, 86], "press back"),
        (0.22,[hp_lo, 20, kp_hi, ap_lo, -168, 10, 86], "SNAP launch!"),
        (0.30,[-65, 14, 115, ap_lo, -115, 10, 40], "pull chest up"),
        (0.45,[-50, 10,  95, -45, -75, 10, 40], "settle"),
    ])
    # Test **SUPER FAST 0.15s hand-push from hands-and-knees straight up to vertical!**
    run_oracle(f"PRONE fast-hop {tag}", (0, 90, 0), 0.10, [0,4,0,0,-65,18,86], [
        (0.5, [-90, 12, 20, -25, -75, 14, 86], "tall pike"),
        (0.18,[-110, 16, 120, ap_lo, -165, 10, 86], "SNAP shove+tuck!"),
        (0.25,[-75, 14, 115, ap_lo, -110, 10, 35], "arms pull fwd"),
        (0.45,[-55, 10,  95, -45, -70, 10, 40], "settle"),
    ])

# ORACLE 2: UNLIMITED 10Nm SUPINE (CANDLE ROLL -> SNAP TO FEET!)
print("\n=== ORACLE 2: UNLIMITED 10Nm SUPINE (CANDLE ROCK -> SNAP TO FEET!) ===")
for hp_lo, kp_hi, ap_lo, tag in [(-100, 130, -55, "hp-100 kp130 ap-55"), (-125, 145, -70, "hp-125 kp145 ap-70")]:
    patch(hp_lo=hp_lo, kp_hi=kp_hi, ap_lo=ap_lo, sp_lo=-170, sp_hi=100, arm_t=10.0, leg_hp=10.0, leg_kp=10.0, leg_ap=10.0, hr_t=10.0)
    run_oracle(f"SUPINE rock-up {tag}", (0, -90, 0), 0.08, [0,4,0,0,75,14,86], [
        (0.45,[hp_lo, 10, 10, -10, 90, 14, 86], "kick legs overhead!"),
        (0.30,[hp_lo, 16, kp_hi, ap_lo, 95, 12, 86], "tuck tight"),
        (0.25,[hp_lo, 16, kp_hi, ap_lo, -140, 10, 60], "WHIP arms fwd!"),
        (0.35,[-70, 14, 115, ap_lo, -115, 10, 35], "pull torso fwd"),
        (0.50,[-55, 10,  95, -45, -75, 10, 40], "settle"),
    ])
    # Pure **hands-behind-head BACK BRIDGE -> PUSH UP!**
    run_oracle(f"SUPINE sit-snap {tag}", (0, -90, 0), 0.08, [0,4,0,0,70,14,86], [
        (0.5, [-95, 14, kp_hi, ap_lo, -20, 14, 86], "feet flat, arms up"),
        (0.25,[hp_lo, 16, kp_hi, ap_lo, -155, 10, 86], "slam arms fwd!"),
        (0.4, [-65, 14, 115, ap_lo, -110, 10, 35], "sit forward!"),
    ])
    # Pure **arm-behind-head PUSH UP (like gymnastic crab/roll over!)**
    run_oracle(f"SUPINE crab-push {tag}", (0, -90, 0), 0.08, [0,4,0,0,75,14,86], [
        (0.5, [-85, 12, kp_hi, ap_lo, 85, 14, 40], "plant hands behind head"),
        (0.4, [-85, 12, kp_hi, ap_lo, 20, 14, 86], "press torso off floor!"),
        (0.35,[-95, 14, kp_hi, ap_lo, -110, 12, 86], "whip torso fwd!"),
        (0.45,[-65, 14, 115, ap_lo, -110, 10, 35], "deep squat"),
    ])
