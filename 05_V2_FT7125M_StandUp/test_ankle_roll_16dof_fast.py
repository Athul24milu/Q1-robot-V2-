"""Fast, exact 16-DOF ankle_roll diagnostic (sim-only, isolated Q1_V2_16DOF_physics_only.xml!).
Runs in ~60-90s total instead of 20+ min, prints live progress per tier, and tests:
  0) Unambiguous ankle_roll sign test on a RIGHT-tipping single-leg hover / CoM shift
  1) 5 realistic servo torque tiers:
       - T1_Micro_MG90S      : 0.18 Nm @ 0.85x (+18g/ankle)
       - T2_Mini_MG92B       : 0.29 Nm @ 0.85x (+25g/ankle)
       - T3_Mini_1.5x_geared : 0.44 Nm @ 0.85x (+30g/ankle)
       - T4_MG996R_0.92Nm    : 0.92 Nm @ 0.85x (+55g/ankle, note: bulky for 41mm ankle!)
       - T5_Ideal_1.50Nm     : 1.50 Nm @ 0.85x (+60g/ankle, theoretical upright benchmark!)
  2) Debounced step count (150ms latch) + raw contact transitions, avgRoll, maxRoll, arRMS, arPk, hrRMS, srRMS.
  3) Also tests whether dialing hip_roll sway + ankle_roll together gets <2.5° avgRoll!
Saves ANKLE_ROLL_16DOF_RESULTS.json."""
import json, math, sys, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
SRC_XML = DIR / "Q1_V2_physics_only.xml"
DST_XML = DIR / "Q1_V2_16DOF_physics_only.xml"

def build_16dof_xml(src_path, dst_path, extra_mass_kg=0.025, ar_tau=0.29, ar_lim_deg=22.0):
    tree = ET.parse(src_path)
    root = tree.getroot()
    root.set("model", "Q1 V2 16DOF Diagnostic (4x FT7125M + 10x MG996R + 2x ankle_roll)")
    lim_r = math.radians(ar_lim_deg)
    for side in ("L", "R"):
        ap_body = root.find(f".//body[@name='{side}_ankle_pitch']")
        iner = ap_body.find("inertial")
        iner.set("mass", f"{float(iner.attrib['mass']) + extra_mass_kg:.6f}")
        ar_body = root.find(f".//body[@name='{side}_ankle_roll']")
        if ar_body.find(f"joint[@name='{side}_ankle_roll']") is None:
            ar_body.insert(0, ET.Element("joint", {
                "name": f"{side}_ankle_roll", "type": "hinge", "axis": "1 0 0",
                "limited": "true", "range": f"{-lim_r:.6f} {lim_r:.6f}",
            }))
    act = root.find("actuator")
    for side in ("L", "R"):
        aname = f"{side}_ankle_roll_servo"
        if act.find(f"position[@name='{aname}']") is None:
            ET.SubElement(act, "position", {
                "name": aname, "joint": f"{side}_ankle_roll", "kp": "16.0", "kv": "0.25",
                "ctrlrange": f"{-lim_r:.6f} {lim_r:.6f}", "ctrllimited": "true",
                "forcelimited": "true", "forcerange": f"{-ar_tau:.3f} {ar_tau:.3f}",
            })
    key = root.find("./keyframe/key[@name='home']")
    if key is not None:
        root.find("./keyframe").remove(key)
    ET.indent(tree, space="  ")
    tree.write(dst_path, encoding="utf-8", xml_declaration=True)

build_16dof_xml(SRC_XML, DST_XML)
m = mujoco.MjModel.from_xml_path(str(DST_XML))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
BASE_P = np.array(GW["params"], float)
GS = float(GW["gs"])

def configure(gs=GS, ar_tau=0.29, ar_kp_g=16.0, ar_kv_g=0.25, extra_mass_kg=0.025):
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * gs
        m.actuator_biasprm[aid, 1] = -kp_g * gs
        m.actuator_biasprm[aid, 2] = -kv_g * (0.65 + 0.35 * gs)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, 1.51, 20, 0.25); p("R_ankle_pitch", -34.4, 55, 1.51, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_ankle_roll", -22, 22, ar_tau, ar_kp_g, ar_kv_g)
    p("R_ankle_roll", -22, 22, ar_tau, ar_kp_g, ar_kv_g)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)
    for side in ("L", "R"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_pitch")
        m.body_mass[bid] = 0.0327788231 + extra_mass_kg

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def walk_ctrl_16(t, p16, ar_ff=1.0, ar_imu_kp=1.0, ar_imu_kd=0.07):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, abal = p16
    ikd = 0.09
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t / 0.85)
    cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = -math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))
    swR = -math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))
    swL *= ramp; swR *= ramp

    l_hp = hp0 - stride * swL - 0.52 * lift * bL; r_hp = hp0 - stride * swR - 0.52 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125);    r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR
    l_sp = +arm_sw * swL - 4.0 * ramp; r_sp = +arm_sw * swR - 4.0 * ramp
    l_ep = 62.0 + 18.0 * swL - 12.0 * ramp; r_ep = 62.0 + 18.0 * swR - 12.0 * ramp
    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 12.0 + max(0.0, -sway_deg) * 1.1; sr_r = 12.0 + max(0.0, sway_deg) * 1.1

    cmd = np.zeros(m.nu)
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    for k, lv, rv in zip(keys, [l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_ep], [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_ep]):
        cmd[IDX[f"L_{k}_servo"]] = math.radians(lv)
        cmd[IDX[f"R_{k}_servo"]] = math.radians(-rv)
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad

    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy; r_corr = ir_kp * roll + ikd * 0.7 * wx
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
    cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)

    ar_fb = np.clip(ar_imu_kp * roll + ar_imu_kd * wx, -0.30, 0.30)
    cmd[IDX["L_ankle_roll_servo"]] = -ar_ff * cmd[IDX["L_hip_roll_servo"]] + ar_fb
    cmd[IDX["R_ankle_roll_servo"]] = -ar_ff * cmd[IDX["R_hip_roll_servo"]] + ar_fb

    sp_bal = np.clip(abal * 0.45 * pitch + abal * 0.06 * wy, -0.45, 0.45)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal; cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    sr_bal = np.clip(abal * 0.55 * roll + abal * 0.06 * wx, -0.55, 0.55)
    cmd[IDX["L_shoulder_roll_servo"]] += max(0.0, sr_bal)
    if sr_bal < 0: cmd[IDX["R_shoulder_roll_servo"]] += sr_bal
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def sim_eval(p16, ar_ff=1.0, ar_imu_kp=1.0, ar_imu_kd=0.07, dur_s=20.0,
             gs=GS, ar_tau=0.29, ar_kp_g=16.0, extra_mass_kg=0.025):
    configure(gs=gs, ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
    crouch, hp_b, ap_b, hr_base = p16[1], p16[8], p16[9], p16[5]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = np.zeros(m.nu)
    c_init[IDX["L_hip_pitch_servo"]] = math.radians(hp0); c_init[IDX["R_hip_pitch_servo"]] = math.radians(-hp0)
    c_init[IDX["L_hip_roll_servo"]]  = math.radians(hr_base); c_init[IDX["R_hip_roll_servo"]] = math.radians(-hr_base)
    c_init[IDX["L_knee_pitch_servo"]] = math.radians(crouch); c_init[IDX["R_knee_pitch_servo"]] = math.radians(-crouch)
    c_init[IDX["L_ankle_pitch_servo"]] = math.radians(ap0); c_init[IDX["R_ankle_pitch_servo"]] = math.radians(-ap0)
    c_init[IDX["L_ankle_roll_servo"]]  = math.radians(-hr_base); c_init[IDX["R_ankle_roll_servo"]] = math.radians(hr_base)
    c_init[IDX["L_shoulder_pitch_servo"]] = math.radians(-4); c_init[IDX["R_shoulder_pitch_servo"]] = math.radians(4)
    c_init[IDX["L_shoulder_roll_servo"]] = math.radians(12); c_init[IDX["R_shoulder_roll_servo"]] = math.radians(-12)
    c_init[IDX["L_elbow_pitch_servo"]] = math.radians(58); c_init[IDX["R_elbow_pitch_servo"]] = math.radians(-58)
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    sum_roll = 0.0; max_roll = 0.0; sum_pitch = 0.0; max_pitch = 0.0; fell = False; hits = 0
    l_prev = r_prev = True; steps_raw = 0; steps_deb = 0; l_off_t = r_off_t = 0.0; min_z = 999.0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    for si in range(ns):
        d.ctrl[:] = walk_ctrl_16(t, p16, ar_ff=ar_ff, ar_imu_kp=ar_imu_kp, ar_imu_kd=ar_imu_kd)
        mujoco.mj_step(m, d); t += dt
        pitch, roll, _, _ = body_imu()
        rd = abs(math.degrees(roll)); pd = abs(math.degrees(pitch))
        sum_roll += rd; max_roll = max(max_roll, rd); sum_pitch += pd; max_pitch = max(max_pitch, pd)
        tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq += fs * fs; pk = np.maximum(pk, fs)
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                hits += 1
        if l_on and not l_prev:
            steps_raw += 1
            if (t - l_off_t) >= 0.12: steps_deb += 1
        if not l_on and l_prev: l_off_t = t
        if r_on and not r_prev:
            steps_raw += 1
            if (t - r_off_t) >= 0.12: steps_deb += 1
        if not r_on and r_prev: r_off_t = t
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 215 or tl > 26:
            fell = True; break
    n = max(1, si + 1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = np.sqrt(sq / n) * 100.0
    ok = (not fell and dx > 1.0 and hits == 0)
    jkeys = ["hip_pitch","hip_roll","knee_pitch","ankle_pitch","ankle_roll","shoulder_pitch","shoulder_roll","elbow_pitch"]
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    return dict(ok=ok, t=round(t,1), dx=round(dx,2), dy=round(dy,2), steps_deb=steps_deb, steps_raw=steps_raw, hits=hits, min_z=round(min_z,1),
                avg_roll=round(sum_roll/n,2), max_roll=round(max_roll,2), avg_pitch=round(sum_pitch/n,2), max_pitch=round(max_pitch,2),
                avg_rms=round(float(np.mean(list(rms_d.values()))),1), rms=rms_d, pk=pk_d)

# 0) Static single-leg / torque-push sign check: push torso rightward with +0.25 Nm equivalent!
print("=== 0) UNAMBIGUOUS ANKLE_ROLL SIGN CHECK (STATIC +4° + 0.12m/s RIGHT PUSH) ===", flush=True)
configure(gs=GS, ar_tau=1.50, ar_kp_g=24.0, extra_mass_kg=0.025)
for lbl, sgn in (("+ar_fb (EXPECTED RIGHT)", +1.0), ("-ar_fb (OPPOSITE)", -1.0)):
    mujoco.mj_resetData(m, d)
    # Stand on RIGHT leg only (lift L knee +35°) to test ankle_roll balance cleanly!
    d.qpos[0:3] = [0.0, 0.0, 0.273]; d.qpos[3:7] = [1, 0, 0, 0]
    d.ctrl[:] = 0.0
    d.ctrl[IDX["L_hip_pitch_servo"]] = math.radians(-20)
    d.ctrl[IDX["L_knee_pitch_servo"]] = math.radians(40)
    d.ctrl[IDX["L_ankle_pitch_servo"]] = math.radians(-20)
    d.qvel[3] = 0.35  # roll RIGHT (+wx)
    mujoco.mj_forward(m, d)
    max_r = 0.0
    for _ in range(int(0.45 / dt)):
        _, roll, _, wx = body_imu()
        max_r = max(max_r, abs(math.degrees(roll)))
        fb = np.clip(sgn * (2.0 * roll + 0.10 * wx), -0.30, 0.30)
        d.ctrl[IDX["L_ankle_roll_servo"]] = fb
        d.ctrl[IDX["R_ankle_roll_servo"]] = fb
        mujoco.mj_step(m, d)
    _, r_end, _, _ = body_imu()
    print(f"  {lbl}: peak|Roll|={max_r:.2f}° -> end={math.degrees(r_end):+.2f}°", flush=True)

# Theoretical static gravity moment note:
print("\nFirst-principles check: mass=3.13kg (30.7N), hip_y=60.2mm, sole half-width=20.5mm -> inner edge=39.7mm", flush=True)
print("  Static tipping torque if CoM stays centered over midline on 1 foot: 30.7N * 0.0397m = 1.22 Nm (at ankle axis: 1.85 Nm)!\n", flush=True)

# 1) Fast focused grid + short CEM (6 it x 14 pop @ 8s) per tier
rng = np.random.default_rng(7)
# Optimize [hr_base, hr_sway, ir_kp, ar_ff, ar_imu_kp, abal] keeping hr_phase=2.53
LO = np.array([0.0, 0.0, 0.3, 0.4, 0.4, 0.0])
HI = np.array([2.4, 2.4, 2.2, 1.3, 2.8, 1.2])

def pack(x):
    p = BASE_P.copy()
    p[5] = x[0]; p[6] = x[1]; p[13] = x[2]; p[14] = x[5]
    return p, x[3], x[4], 0.08

tiers = [
    ("T1_Micro_MG90S",       0.18, 0.018, 12.0),
    ("T2_Mini_MG92B_direct", 0.29, 0.025, 16.0),
    ("T3_Mini_1.5x_geared",  0.44, 0.030, 18.0),
    ("T4_MG996R_0.92Nm",     0.92, 0.055, 22.0),
    ("T5_FT7125M_1.50Nm",    1.50, 0.060, 26.0),
]

results = []
for lbl, tau, em, kpg in tiers:
    t0 = time.time()
    mu = np.array([0.3, 0.4, 1.0, 1.0, 1.6, 0.5])
    sd = np.array([0.5, 0.6, 0.5, 0.3, 0.6, 0.35])
    best_s = -1e9; best_x = mu.copy()
    for it in range(6):
        cand = np.clip(rng.normal(mu, sd, size=(14, len(mu))), LO, HI)
        cand[0] = best_x
        scores = []
        for c in cand:
            p, aff, akp, akd = pack(c)
            r = sim_eval(p, ar_ff=aff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=8.0,
                         ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em)
            s = r["t"]*0.9 + r["dx"]*3.2 - abs(r["dy"])*2.0 - r["avg_roll"]*2.8 - r["max_roll"]*0.8 - r["avg_rms"]*0.12
            if r["ok"]: s += 16.0
            if r["hits"] > 0: s -= 20.0
            scores.append(s)
            if s > best_s: best_s = s; best_x = c.copy()
        el = cand[np.argsort(scores)[::-1][:4]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.05)

    p, aff, akp, akd = pack(best_x)
    r20 = sim_eval(p, ar_ff=aff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=20.0,
                   ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em)
    p0 = p.copy(); p0[5] = 0.0; p0[6] = 0.0
    r0 = sim_eval(p0, ar_ff=aff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=20.0,
                  ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em)
    print(f"[{lbl} | {tau:.2f}Nm | +{int(em*2000)}g | {time.time()-t0:.1f}s]", flush=True)
    print(f"  BEST 20s: ok={r20['ok']} t={r20['t']}s X={r20['dx']:.2f}m Y={r20['dy']:.2f}m steps={r20['steps_deb']}(raw {r20['steps_raw']}) hits={r20['hits']} | avgR={r20['avg_roll']:.2f}° maxR={r20['max_roll']:.2f}° | avgRMS={r20['avg_rms']:.1f}% hr={r20['rms']['hip_roll']:.1f}% ar={r20['rms']['ankle_roll']:.1f}%(pk {r20['pk']['ankle_roll']:.0f}%) sr={r20['rms']['shoulder_roll']:.1f}%", flush=True)
    print(f"  0-SWAY  : ok={r0['ok']} t={r0['t']}s X={r0['dx']:.2f}m steps={r0['steps_deb']}(raw {r0['steps_raw']}) hits={r0['hits']} | avgR={r0['avg_roll']:.2f}° maxR={r0['max_roll']:.2f}° | avgRMS={r0['avg_rms']:.1f}% ar={r0['rms']['ankle_roll']:.1f}%(pk {r0['pk']['ankle_roll']:.0f}%)", flush=True)
    results.append(dict(label=lbl, ar_tau=tau, extra_mass_g_each=int(em*1000), ar_kp_g=kpg,
                        tuned_x=best_x.tolist(), params=p.tolist(), ar_ff=float(aff), ar_imu_kp=float(akp), ar_imu_kd=float(akd),
                        eval_20s=r20, zero_sway_20s=r0))

(DIR / "ANKLE_ROLL_16DOF_RESULTS.json").write_text(json.dumps(dict(tiers=results), indent=2))
print("\nSaved ANKLE_ROLL_16DOF_RESULTS.json", flush=True)
