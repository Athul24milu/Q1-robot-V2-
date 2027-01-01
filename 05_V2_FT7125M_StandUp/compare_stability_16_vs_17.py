"""Objective physics robustness & stability test comparing:
  - 10_BASE      : 1.65x ankle, ±8.6° arm, locked 82° elbow, sr_sway=1.4
  - 16_ARMS      : 1.65x ankle, ±18° arm, 56°–84° elbow, sr_sway=1.4
  - 17_SIMPLE    : 2.20x ankle, ±12° arm, 66°–82° elbow, sr_sway=0.0
  - 16_ON_2.2x   : 2.20x ankle, ±18° arm, 56°–84° elbow, sr_sway=1.4 (best of both?)
  - 17_WITH_SR   : 2.20x ankle, ±12° arm, 66°–82° elbow, sr_sway=1.4
Measures:
  1) 20s nominal walk (avgRoll, maxRoll, rollStd, maxPitch, pitchStd, avgZ, zRipple)
  2) Ground friction sweep (0.45, 0.60, 0.75, 0.95, 1.25)
  3) Push disturbance tolerance (+Y/-Y lateral & +X/-X fwd/back impulses at t=4.0s for 0.10s!)
  4) Slight floor tilt / initial lean (±2°, ±4° pitch/roll at t=0.5s!)"""
import json, math
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
base_fric = m.geom_friction[g_id].copy()

WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]

def patch_gear(ap_ratio=1.65):
    ap_tau = round(0.92 * ap_ratio, 3)
    def p(j, lo, hi, tau, kp_g=26, kv_g=0.35):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, ap_tau, 20, 0.25); p("R_ankle_pitch", -34.4, 55, ap_tau, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def run_trial(cfg, dur_s=12.0, fric=0.95, push_fx=0.0, push_fy=0.0, push_t=4.0, push_dur=0.10):
    ap_ratio, arm_sw, el_base, el_amp, sr_k = cfg
    patch_gear(ap_ratio)
    m.geom_friction[g_id, 0] = fric
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = P[:11]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.225, 0.2742 - 0.00058 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0.0, 14.0, el_base],
                    [hp0, hr_base, crouch, ap0, 0.0, 14.0, el_base])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt)); fell = False
    rolls = []; pitches = []; zs = []; tilts = []; yaws = []
    for _ in range(ns):
        ramp = min(1.0, t / 0.7)
        cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
        bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
        swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
        swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp
        l_hp = hp0 - stride * swL - 0.60 * lift * bL; r_hp = hp0 - stride * swR - 0.60 * lift * bR
        l_kp = np.clip(crouch + lift * bL, 0, 125);   r_kp = np.clip(crouch + lift * bR, 0, 125)
        l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
        r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
        sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
        sr_l = 14.0 + max(0.0, -sway_deg) * sr_k
        sr_r = 14.0 + max(0.0,  sway_deg) * sr_k
        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, arm_sw*swL, sr_l, el_base+el_amp*swL],
                     [r_hp, hr_base, r_kp, r_ap, arm_sw*swR, sr_r, el_base+el_amp*swR])
        sw_rad = math.radians(sway_deg)
        cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        if push_t <= t < push_t + push_dur:
            d.xfrc_applied[1, 0] = push_fx
            d.xfrc_applied[1, 1] = push_fy
        else:
            d.xfrc_applied[1, :3] = 0.0
        mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3,3)
        rolls.append(math.degrees(math.atan2(float(R[2,1]), float(R[2,2]))))
        pitches.append(math.degrees(math.atan2(-float(R[2,0]), float(R[2,2]))))
        yaws.append(math.degrees(math.atan2(float(R[1,0]), float(R[0,0]))))
        zs.append(float(d.xpos[1,2])*1000.0)
        tl = math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1)))
        tilts.append(tl)
        if zs[-1] < 200 or tl > 32: fell = True; break

    d.xfrc_applied[1, :3] = 0.0
    m.geom_friction[g_id] = base_fric
    return (not fell), round(t,1), np.array(rolls), np.array(pitches), np.array(zs), np.array(tilts), np.array(yaws), float(d.xpos[1,0]), float(d.xpos[1,1])

cfgs = {
    "10_BASE":    (1.65,  8.6, 82.0,  0.0, 1.4),
    "16_ARMS":    (1.65, 18.0, 70.0, 14.0, 1.4),
    "17_SIMPLE":  (2.20, 12.0, 74.0,  8.0, 0.0),
    "16_ON_2.2x": (2.20, 18.0, 70.0, 14.0, 1.4),
    "17_WITH_SR": (2.20, 12.0, 74.0,  8.0, 1.4),
}

print("=== 1) NOMINAL 20s POSTURE / WOBBLE / YAW (mu=0.95) ===", flush=True)
for nm, cfg in cfgs.items():
    ok, t, rr, pp, zz, tl, yw, dx, dy = run_trial(cfg, dur_s=20.0)
    print(f"  {nm:11s} | ok={ok} X={dx:.2f}m Y={dy:+.2f}m yawEnd={yw[-1]:+5.1f}° | roll: avg|R|={np.mean(np.abs(rr)):.2f}° max={np.max(np.abs(rr)):.2f}° std={np.std(rr):.2f}° | pitch: avg={np.mean(pp):+.2f}° max={np.max(np.abs(pp)):.2f}° std={np.std(pp):.2f}° | Z_std={np.std(zz):.1f}mm", flush=True)

print("\n=== 2) GROUND FRICTION SWEEP (12s, PASS/fail_time) ===", flush=True)
frics = [0.40, 0.55, 0.70, 0.85, 0.95, 1.25]
print("  cfg         " + " ".join(f" mu={f:.2f}" for f in frics), flush=True)
for nm, cfg in cfgs.items():
    cols = []
    for f in frics:
        ok, t, *_ = run_trial(cfg, dur_s=12.0, fric=f)
        cols.append("   PASS " if ok else f"  f@{t:3.1f}s")
    print(f"  {nm:11s} " + " ".join(cols), flush=True)

print("\n=== 3) PUSH-RECOVERY TOLERANCE (0.10s torso push at t=4.0s, max surviving N) ===", flush=True)
for nm, cfg in cfgs.items():
    res = {}
    for dname, fx, fy in (("+X",1,0),("-X",-1,0),("+Y",0,1),("-Y",0,-1)):
        mx = 0.0
        for N in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
            ok, *_ = run_trial(cfg, dur_s=7.5, push_fx=fx*N, push_fy=fy*N, push_t=4.0, push_dur=0.10)
            if ok: mx = N
            else: break
        res[dname] = mx
    print(f"  {nm:11s} | +X(fwd)={res['+X']:4.1f}N  -X(back)={res['-X']:4.1f}N  +Y(left)={res['+Y']:4.1f}N  -Y(right)={res['-Y']:4.1f}N  | sum={sum(res.values()):4.1f}N", flush=True)
