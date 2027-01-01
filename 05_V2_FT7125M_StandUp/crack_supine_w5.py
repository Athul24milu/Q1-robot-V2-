"""Test the exact fix spotted in sit_strip.png (W5 straightened hp to -16.9° instead of folding hp=-100° to pull chest over flat soles!).
Tests BOTH 0.92Nm MG996R arms AND 1.50Nm / 1.80Nm leveraged arms (all shell-safe, 4x FT7125M + 10x MG996R)!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
RES = json.loads((DIR / "supine_sit_stand_results.json").read_text())
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t, hp_lo=-100, kp_hi=130, ap_lo=-55, sp_lo=-165, sp_hi=100, hp_t=2.08):
    def p(j, lo, hi, tau, kp_g=26, kv_g=0.35):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", hp_lo, 85, hp_t, 26, 0.35); p("R_hip_pitch", -85, -hp_lo, hp_t, 26, 0.35)
    p("L_knee_pitch", -2, kp_hi, 2.71, 28, 0.38); p("R_knee_pitch", -kp_hi, 2, 2.71, 28, 0.38)
    p("L_ankle_pitch", ap_lo, 34.4, 1.51, 18, 0.25); p("R_ankle_pitch", -34.4, -ap_lo, 1.51, 18, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 20, 0.30);     p("R_hip_roll", -25, 8, 2.29, 20, 0.30)
    p("L_shoulder_pitch", sp_lo, sp_hi, arm_t, 14, 0.18); p("R_shoulder_pitch", -sp_hi, -sp_lo, arm_t, 14, 0.18)
    p("L_shoulder_roll", 3, 110, arm_t, 14, 0.18);        p("R_shoulder_roll", -110, -3, arm_t, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, arm_t, 14, 0.18);      p("R_elbow_pitch", -120, 54.4, arm_t, 14, 0.18)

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
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    ns = int(round((2.2 if kp_now > 75 else 1.4) / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.50), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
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
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    for _ in range(int(1.8 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30*corr, -0.20, 0.20)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30*corr, -0.20, 0.20)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return ez, et, (ez > 250.0 and et < 12.0)

def run_test(label, arm_t, hp_lo, kp_hi, ap_lo, ws, catch_tilt=42.0):
    patch(arm_t=arm_t, hp_lo=hp_lo, kp_hi=kp_hi, ap_lo=ap_lo)
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy(); pk = np.zeros(m.nu); caught = False
    for wi, w in enumerate(ws):
        dur = float(w[0]); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
            bz = float(d.xpos[1,2]); tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
            if wi >= 3 and bz > 0.135 and tl < catch_tilt and abs(dx) < 55:
                caught = True; break
        if caught: break
        prev = tgt.copy()
    pz = float(d.xpos[1,2])*1000; pt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    pdx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
    ez, et, ok = imu_rise(pk) if (caught or (pz > 125 and pt < 48)) else (pz, pt, False)
    print(f"{label:38s} | {'PASS!!' if ok else 'no    '} | pre={pz:5.1f}mm/{pt:4.1f}° dx={pdx:+5.1f} (c={str(caught):5s}) -> end={ez:5.1f}mm/{et:4.1f}° | hp={pk[0]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}% el={pk[6]*100:3.0f}%")
    return ok, ez, et

# Grab the AWESOME base W1..W4 from SIT_1.50Nm and SIT_0.92Nm and sweep W5 (keeping hp tightly folded!)
base_15 = [RES["SIT_1.50Nm_lever"]["w1"]] + [RES["SIT_1.50Nm_lever"]["params"][i*8:(i+1)*8] for i in range(3)]
base_09 = [RES["SIT_0.92Nm_MG996R"]["w1"]] + [RES["SIT_0.92Nm_MG996R"]["params"][i*8:(i+1)*8] for i in range(3)]

# Sweep W5 = fold hp TIGHT (-100/-115/-125) + shove hands off floor forward (-95..-145) + ap (-55..-65)!
print("=== SWEEP FORWARD-FOLD W5 FROM SIT_1.50Nm W1..W4 (FEET FLAT, Z=141mm!) ===")
for hp_lo, kp_hi, ap_lo in [(-100, 130, -55), (-115, 138, -62), (-125, 145, -68)]:
    for sp_w5 in (-65, -95, -125):
        for w5_hp in (hp_lo, hp_lo + 15):
            for w5_kp in (115, 125):
                ws = base_15 + [
                    [0.35, w5_hp, 14, w5_kp, ap_lo, sp_w5, 12, 40],
                    [0.50, -64,   13, 115,   -55,   -95,   12, 30],
                ]
                ok, *_ = run_test(f"1.50Nm lim{hp_lo} w5hp={w5_hp} kp={w5_kp} sp={sp_w5}", 1.50, hp_lo, kp_hi, ap_lo, ws)
                if ok:
                    (DIR / "SUPINE_WINNER.json").write_text(json.dumps({"arm_t": 1.50, "hp_lo": hp_lo, "kp_hi": kp_hi, "ap_lo": ap_lo, "ws": ws}, indent=2))
                    print("  >>> SAVED SUPINE_WINNER.json !!")
                    break
            if ok: break
        if ok: break
    if ok: break

print("\n=== SWEEP SAME WITH EXACT 0.92Nm MG996R ARMS ===")
for hp_lo, kp_hi, ap_lo in [(-100, 130, -55), (-115, 138, -62)]:
    for sp_w5 in (-65, -95, -125):
        for w5_kp in (115, 125):
            ws = base_09 + [
                [0.45, hp_lo, 14, w5_kp, ap_lo, sp_w5, 12, 40],
                [0.50, -64,   13, 115,   -55,   -95,   12, 30],
            ]
            ok, *_ = run_test(f"0.92Nm lim{hp_lo} kp={w5_kp} sp={sp_w5}", 0.92, hp_lo, kp_hi, ap_lo, ws)
            if ok:
                (DIR / "SUPINE_WINNER_092.json").write_text(json.dumps({"arm_t": 0.92, "hp_lo": hp_lo, "kp_hi": kp_hi, "ap_lo": ap_lo, "ws": ws}, indent=2))
                print("  >>> SAVED SUPINE_WINNER_092.json !!")
                break
        if ok: break
    if ok: break
