"""AT +0.28s..+0.32s, SUPINE_1p50Nm hits Z=178.5->163.6mm, pitch=-14.7°, dx=-10.5mm (DEAD CENTER OVER FEET!)
Fire the PROVEN IMU(ap+hp) deep-squat rise RIGHT at t=+0.26s..+0.34s (BEFORE it bounces backward!)
AND test the EXACT same trigger on SUPINE_0p92Nm (exact 0.92Nm MG996R arms)!"""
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

def run_boom(fn, trigger_t, rise_dur, kp_gain, kd_gain, hip_gain, blend_s=0.15, sp_ref=-95.0, out_save=None):
    r = json.loads((DIR / fn).read_text())
    arm_t = r["arm_t"]; patch(arm_t)
    ws = [r["w1"]] + [r["params"][i*8:(i+1)*8] for i in range(5)]
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy(); pk = np.zeros(m.nu)
    for w in ws[:5]:
        dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()
    # Run W6 up to trigger_t!
    w6 = ws[5]; tgt6 = sym2c(w6[1:]); dur6 = float(np.clip(w6[0], 0.16, 0.90))
    for si in range(int(round(trigger_t / dt))):
        if si < int(round(dur6 / dt)):
            a = (si + 1) / int(round(dur6 / dt)); s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt6 - prev) * s
        else:
            d.ctrl[:] = tgt6
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    # Immediately fire IMU deep-squat catcher + smooth rise!
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    ns = int(round(rise_dur / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        # Note: lean torso forward (+5°) while rising if negative pitch!
        hp_t = -min(64.0, kp_t * 0.54)
        ap_t = -min(55.0, kp_t * 0.52)
        hr_t =  min(16.0, kp_t * 0.14)
        sp_t =  sp_ref * (kp_t / max(kp_now, 1.0))
        ep_t =  86.0 - 48.0 * (kp_t / max(kp_now, 1.0))
        cmd = sym2c([hp_t, hr_t, kp_t, ap_t, sp_t, 12, ep_t])
        if blend_s > 0 and si < int(blend_s / dt):
            b = (si + 1) / int(blend_s / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = kp_gain * pitch + kd_gain * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(hip_gain * corr, -0.45, 0.45)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(hip_gain * corr, -0.45, 0.45)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    # Hold upright 2.5s!
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.5 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = kp_gain * pitch + kd_gain * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        bz = float(d.xpos[1,2])*1000.0; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        min_z = min(min_z, bz); max_tl = max(max_tl, tl)
        for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (min_z > 250.0 and max_tl < 10.0)
    if ok and out_save:
        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
        (DIR / out_save).write_text(json.dumps({
            "src_json": fn, "arm_t": arm_t, "trigger_t": trigger_t, "rise_dur": rise_dur,
            "kp_gain": kp_gain, "kd_gain": kd_gain, "hip_gain": hip_gain,
            "blend_s": blend_s, "sp_ref": sp_ref,
            "min_z_mm": round(min_z,1), "max_tilt_deg": round(max_tl,2),
            "end_z_mm": round(ez,1), "end_tilt_deg": round(et,2), "peaks_pct": pks
        }, indent=2))
    return ok, ez, et, min_z, max_tl, pk

print("=== SWEEP BOOM TRIGGER ON SUPINE_1p50Nm (Z=178.5mm, p=-14.7°, dx=-10.5mm!) ===")
best = (0, 999)
found = False
for trig in (0.16, 0.20, 0.24, 0.28, 0.32):
    for rd in (1.2, 1.8, 2.4):
        for kpg in (0.9, 1.4, 2.0):
            for hg in (0.35, 0.65, 1.0):
                for bs in (0.05, 0.18):
                    ok, ez, et, mz, mt, pk = run_boom("SUPINE_1p50Nm_final.json", trig, rd, kpg, 0.14, hg, bs, -105.0, "SUPINE_150_WINNER.json")
                    if ez > best[0]: best = (ez, et, trig, rd, kpg, hg, bs)
                    if ok:
                        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
                        print(f"  *** BOOOOOM!! SUPINE 1.50Nm PASS STANDING!! trig={trig}s rd={rd} kp={kpg} hg={hg} bs={bs} | minZ={mz:.1f} maxTilt={mt:.1f}° end={ez:.1f}mm/{et:.2f}° | peaks%={pks}")
                        found = True; break
                if found: break
            if found: break
        if found: break
    if found: break
if not found:
    print("  closest 1.50Nm:", best)

print("\n=== SWEEP BOOM TRIGGER ON SUPINE_0p92Nm (EXACT 0.92Nm MG996R ARMS!) ===")
best09 = (0, 999); found09 = False
for trig in (0.16, 0.22, 0.28, 0.36):
    for rd in (1.4, 2.0):
        for kpg in (1.0, 1.6, 2.2):
            for hg in (0.4, 0.8):
                ok, ez, et, mz, mt, pk = run_boom("SUPINE_0p92Nm_final.json", trig, rd, kpg, 0.14, hg, 0.10, -110.0, "SUPINE_092_WINNER.json")
                if ez > best09[0]: best09 = (ez, et, trig, rd, kpg, hg)
                if ok:
                    pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
                    print(f"  *** BOOOOOM!! SUPINE 0.92Nm (EXACT MG996R!) PASS STANDING!! trig={trig}s rd={rd} kp={kpg} hg={hg} | minZ={mz:.1f} maxTilt={mt:.1f}° end={ez:.1f}mm/{et:.2f}° | peaks%={pks}")
                    found09 = True; break
            if found09: break
        if found09: break
    if found09: break
if not found09:
    print("  closest 0.92Nm:", best09)
