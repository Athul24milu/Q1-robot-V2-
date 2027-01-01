"""Diagnostic sim-only test: Add 2x extra ankle_roll servos (14 DOF -> 16 DOF) to an ISOLATED clone
of Q1_V2_physics_only.xml (Q1_V2_16DOF_physics_only.xml) — NEVER touches Q1_V2_FT7125M.xml or V1!

Tests whether active ankle_roll (flat-foot roll tracking + IMU roll torque) eliminates the ~5°
locked-ankle lateral lean and gets Q1 V2 walking truly upright (<2-3° avgRoll) at low motor stress!
Models REALISTIC added servo mass + torque tiers:
  - Tier 1 (micro metal-gear, e.g. MG90S class): +18g/ankle (+36g total), 0.18 Nm @ 0.85x (direct)
  - Tier 2 (compact mini metal-gear, e.g. MG92B/ES08MAII/PDI-1181MG): +25g/ankle (+50g), 0.29 Nm @ 0.85x
  - Tier 3 (mini + 1.5x linkage OR larger 10kg mini servo): +30g/ankle (+60g), 0.44 Nm @ 0.85x
  - Tier 4 (full MG996R class - note: too bulky for 41mm narrow ankle!): +55g/ankle (+110g), 0.92 Nm @ 0.85x
Saves ANKLE_ROLL_16DOF_RESULTS.json (and best params for optional diagnostic video render)."""
import json, math, time, xml.etree.ElementTree as ET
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
        # Add realistic servo mass to parent ankle_pitch body (housing sits above/inside lower shin/ankle!)
        ap_body = root.find(f".//body[@name='{side}_ankle_pitch']")
        iner = ap_body.find("inertial")
        old_m = float(iner.attrib["mass"])
        iner.set("mass", f"{old_m + extra_mass_kg:.6f}")

        # Add ankle_roll hinge joint (axis="1 0 0", same frame as hip_roll!)
        ar_body = root.find(f".//body[@name='{side}_ankle_roll']")
        if ar_body.find(f"joint[@name='{side}_ankle_roll']") is None:
            j = ET.Element("joint", {
                "name": f"{side}_ankle_roll",
                "type": "hinge",
                "axis": "1 0 0",
                "limited": "true",
                "range": f"{-lim_r:.6f} {lim_r:.6f}",
            })
            ar_body.insert(0, j)

    act = root.find("actuator")
    for side in ("L", "R"):
        aname = f"{side}_ankle_roll_servo"
        if act.find(f"position[@name='{aname}']") is None:
            ET.SubElement(act, "position", {
                "name": aname,
                "joint": f"{side}_ankle_roll",
                "kp": "14.0",
                "kv": "0.22",
                "ctrlrange": f"{-lim_r:.6f} {lim_r:.6f}",
                "ctrllimited": "true",
                "forcelimited": "true",
                "forcerange": f"{-ar_tau:.3f} {ar_tau:.3f}",
            })

    # Update home keyframe qpos/ctrl sizes (21 -> 23 qpos, 14 -> 16 ctrl)
    key = root.find("./keyframe/key[@name='home']")
    if key is not None:
        # Insert 0.0 after L_ankle_pitch (index 7+3=10 -> after index 10 -> insert at 11) and R_ankle_pitch
        # Let's just remove old keyframe so XML loads cleanly with fresh zero qpos!
        kf = root.find("./keyframe")
        kf.remove(key)

    ET.indent(tree, space="  ")
    tree.write(dst_path, encoding="utf-8", xml_declaration=True)

# Build initial diagnostic XML (Tier 2 mini servo baseline)
build_16dof_xml(SRC_XML, DST_XML, extra_mass_kg=0.025, ar_tau=0.29, ar_lim_deg=22.0)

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
    # Adjust body mass cleanly too
    for side in ("L", "R"):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_pitch")
        m.body_mass[bid] = 0.0327788231 + extra_mass_kg

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def walk_ctrl_16(t, p16, ar_ff=1.0, ar_imu_kp=1.0, ar_imu_kd=0.07, ar_sway_bias=0.0):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, abal = p16
    ikd = 0.09
    hp0 = -0.52 * crouch + hp_b
    ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t / 0.85)
    cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = -math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))
    swR = -math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))
    swL *= ramp; swR *= ramp

    l_hp = hp0 - stride * swL - 0.52 * lift * bL
    r_hp = hp0 - stride * swR - 0.52 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125)
    r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR
    l_sp = +arm_sw * swL - 4.0 * ramp
    r_sp = +arm_sw * swR - 4.0 * ramp
    l_ep = 62.0 + 18.0 * swL - 12.0 * ramp
    r_ep = 62.0 + 18.0 * swR - 12.0 * ramp
    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 12.0 + max(0.0, -sway_deg) * 1.1
    sr_r = 12.0 + max(0.0,  sway_deg) * 1.1

    cmd = np.zeros(m.nu)
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    vl = [l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_ep]
    vr = [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_ep]
    for k, lv, rv in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        cmd[li] = math.radians(lv); cmd[ri] = math.radians(-rv)
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad
    cmd[IDX["R_hip_roll_servo"]] += sw_rad

    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy
    r_corr = ir_kp * roll  + ikd * 0.7 * wx
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
    cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)

    # ACTIVE ANKLE ROLL!
    # Right-hand rule around +X (X=fwd, Y=left, Z=up):
    #   +hip_roll rotates leg toward +Y (LEFT), so -hip_roll keeps sole parallel to ground!
    #   When torso tilts RIGHT (roll > 0), q_ankle_roll = q_foot - q_shank < 0.
    #   Commanding +ar_fb pushes the RIGHT edge of the sole into the floor (+tau_foot),
    #   giving a -tau_shank reaction torque that tilts the torso back LEFT to 0°!
    ar_fb = np.clip(ar_imu_kp * roll + ar_imu_kd * wx, -0.28, 0.28)
    cmd[IDX["L_ankle_roll_servo"]] = -ar_ff * cmd[IDX["L_hip_roll_servo"]] + ar_fb - math.radians(ar_sway_bias) * ramp
    cmd[IDX["R_ankle_roll_servo"]] = -ar_ff * cmd[IDX["R_hip_roll_servo"]] + ar_fb + math.radians(ar_sway_bias) * ramp

    sp_bal = np.clip(abal * 0.45 * pitch + abal * 0.06 * wy, -0.45, 0.45)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal
    cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    sr_bal = np.clip(abal * 0.55 * roll + abal * 0.06 * wx, -0.55, 0.55)
    cmd[IDX["L_shoulder_roll_servo"]] += max(0.0, sr_bal)
    if sr_bal < 0: cmd[IDX["R_shoulder_roll_servo"]] += sr_bal
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def sim_eval(p16, ar_ff=1.0, ar_imu_kp=1.0, ar_imu_kd=0.07, ar_sway_bias=0.0, dur_s=20.0,
             gs=GS, ar_tau=0.29, ar_kp_g=16.0, extra_mass_kg=0.025):
    configure(gs=gs, ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
    crouch, hp_b, ap_b, hr_base = p16[1], p16[8], p16[9], p16[5]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = walk_ctrl_16(0.0, p16, ar_ff=ar_ff, ar_imu_kp=0.0, ar_imu_kd=0.0)
    # Zero init cleanly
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
    sum_roll = 0.0; max_roll = 0.0; max_pitch = 0.0; fell = False; hits = 0
    l_prev = r_prev = True; steps = 0; min_z = 999.0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    for si in range(ns):
        d.ctrl[:] = walk_ctrl_16(t, p16, ar_ff=ar_ff, ar_imu_kp=ar_imu_kp, ar_imu_kd=ar_imu_kd, ar_sway_bias=ar_sway_bias)
        mujoco.mj_step(m, d); t += dt
        pitch, roll, _, _ = body_imu()
        rd = abs(math.degrees(roll)); pd = abs(math.degrees(pitch))
        sum_roll += rd; max_roll = max(max_roll, rd); max_pitch = max(max_pitch, pd)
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
        if l_on and not l_prev: steps += 1
        if r_on and not r_prev: steps += 1
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 215 or tl > 26:
            fell = True; break
    n = max(1, si + 1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = np.sqrt(sq / n) * 100.0
    ok = (not fell and dx > 1.0 and hits == 0)
    jkeys = ["hip_pitch","hip_roll","knee_pitch","ankle_pitch","ankle_roll","shoulder_pitch","shoulder_roll","elbow_pitch"]
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    return dict(ok=ok, t=round(t,1), dx=round(dx,2), dy=round(dy,2), steps=steps, hits=hits, min_z=round(min_z,1),
                avg_roll=round(sum_roll/n,2), max_roll=round(max_roll,2), max_pitch=round(max_pitch,2),
                avg_rms=round(float(np.mean(list(rms_d.values()))),1), rms=rms_d, pk=pk_d)

def sign_sanity_check():
    """Verify ankle_roll feedback sign on a static 4° rightward tip (roll > 0)."""
    configure(gs=GS, ar_tau=0.44, ar_kp_g=18.0, extra_mass_kg=0.025)
    for label, kp_sign in (("+ar_fb (expected RIGHT sign)", +1.5), ("-ar_fb (wrong sign)", -1.5)):
        mujoco.mj_resetData(m, d)
        # 4 deg tilt around +X (rightward lean)
        ang = math.radians(4.0)
        d.qpos[0:3] = [0.0, 0.0, 0.273]
        d.qpos[3:7] = [math.cos(ang/2), math.sin(ang/2), 0.0, 0.0]
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)
        for _ in range(int(0.4 / dt)):
            _, roll, _, wx = body_imu()
            fb = np.clip(kp_sign * roll + (0.08 if kp_sign > 0 else -0.08) * wx, -0.25, 0.25)
            d.ctrl[:] = 0.0
            d.ctrl[IDX["L_ankle_roll_servo"]] = fb
            d.ctrl[IDX["R_ankle_roll_servo"]] = fb
            mujoco.mj_step(m, d)
        _, roll_end, _, _ = body_imu()
        print(f"  SIGN CHECK {label}: start=+4.00° -> end={math.degrees(roll_end):+.2f}°")

print("=== 0) PHYSICS SIGN SANITY CHECK ===")
sign_sanity_check()

print("\n=== 1) 16-DOF SWEEP ACROSS REALISTIC ANKLE_ROLL SERVO TIERS (20.0s, 1.10 Hz) ===")
# First find best controller params on Tier 2 (0.29 Nm mini servo) with CEM (fast!)
rng = np.random.default_rng(7)
# Optimize 7 upright-walk params: [hr_base, hr_sway, hr_phase, ir_kp, ar_ff, ar_imu_kp, ar_imu_kd]
# Keep freq=1.10, gentle crouch/stride/arms from GENTLE_STROLL_WINNER!
def pack(x):
    p = BASE_P.copy()
    p[5] = x[0]; p[6] = x[1]; p[7] = x[2]; p[13] = x[3]
    return p, x[4], x[5], x[6]

LO = np.array([0.0, 0.0, -3.14, 0.4, 0.4, 0.3, 0.02])
HI = np.array([2.5, 2.5, +3.14, 2.2, 1.2, 2.5, 0.16])

def cem_tune(label, ar_tau, extra_mass_kg, ar_kp_g, n_it=12, pop=26):
    t0 = time.time()
    mu = np.array([0.4, 0.6, 2.5, 1.2, 1.0, 1.4, 0.08])
    sd = np.array([0.6, 0.8, 1.2, 0.4, 0.25, 0.5, 0.04])
    best_s = -1e9; best_x = mu.copy(); best_r = None
    for it in range(n_it):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), LO, HI)
        cand[0] = best_x
        scores = []
        for c in cand:
            p, ar_ff, akp, akd = pack(c)
            r = sim_eval(p, ar_ff=ar_ff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=10.0,
                         ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
            # Strongly reward: survive 10s, forward progress, ULTRA-LOW avg_roll & max_roll, LOW RMS!
            s = (r["t"] * 0.8) + (r["dx"] * 3.0) - abs(r["dy"]) * 2.0 - r["avg_roll"] * 2.5 - r["max_roll"] * 0.7 - r["avg_rms"] * 0.15
            if r["ok"]: s += 14.0
            if r["hits"] > 0: s -= 20.0
            scores.append(s)
            if s > best_s:
                best_s = s; best_x = c.copy(); best_r = r
        ord_i = np.argsort(scores)[::-1]
        el = cand[ord_i[:5]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.04)
        if it in (0, 5, 11):
            print(f"  [{label}] it={it+1:2d}/{n_it} ({time.time()-t0:4.1f}s) best_ok={best_r['ok']} X={best_r['dx']:.2f}m avgR={best_r['avg_roll']:.2f}° maxR={best_r['max_roll']:.2f}° arRMS={best_r['rms']['ankle_roll']:.1f}%", flush=True)
    # Full 20s verification!
    p, ar_ff, akp, akd = pack(best_x)
    r20 = sim_eval(p, ar_ff=ar_ff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=20.0,
                   ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
    # Also test pure ZERO sway (hr_base=0, hr_sway=0) for direct apples-to-apples physics check!
    p0 = p.copy(); p0[5] = 0.0; p0[6] = 0.0
    r0 = sim_eval(p0, ar_ff=ar_ff, ar_imu_kp=akp, ar_imu_kd=akd, dur_s=20.0,
                  ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
    print(f"\n[{label} | tau={ar_tau:.2f}Nm | +{int(extra_mass_kg*1000*2)}g | {time.time()-t0:.1f}s]")
    print(f"  BEST 20s: ok={r20['ok']} X={r20['dx']:.2f}m Y={r20['dy']:.2f}m steps={r20['steps']} hits={r20['hits']} | avgRoll={r20['avg_roll']:.2f}° maxRoll={r20['max_roll']:.2f}° maxP={r20['max_pitch']:.1f}° | avgRMS={r20['avg_rms']:.1f}% hrRMS={r20['rms']['hip_roll']:.1f}% arRMS={r20['rms']['ankle_roll']:.1f}% arPk={r20['pk']['ankle_roll']:.0f}%")
    print(f"  x={np.round(best_x, 3).tolist()}")
    print(f"  0-SWAY  : ok={r0['ok']} t={r0['t']:.1f}s X={r0['dx']:.2f}m hits={r0['hits']} | avgRoll={r0['avg_roll']:.2f}° maxRoll={r0['max_roll']:.2f}° | avgRMS={r0['avg_rms']:.1f}% hrRMS={r0['rms']['hip_roll']:.1f}% arRMS={r0['rms']['ankle_roll']:.1f}% arPk={r0['pk']['ankle_roll']:.0f}%")
    return dict(label=label, ar_tau=ar_tau, extra_mass_g_each=int(extra_mass_kg*1000), ar_kp_g=ar_kp_g,
                tuned_x=best_x.tolist(), params=p.tolist(), ar_ff=float(ar_ff), ar_imu_kp=float(akp), ar_imu_kd=float(akd),
                eval_20s=r20, zero_sway_20s=r0)

tiers = [
    ("T1_Micro_MG90S",       0.18, 0.018, 12.0),
    ("T2_Mini_MG92B_direct", 0.29, 0.025, 16.0),
    ("T3_Mini_1.5x_geared",  0.44, 0.030, 18.0),
    ("T4_MG996R_ref_only",   0.92, 0.055, 22.0),
]
results = []
for lbl, tau, em, kpg in tiers:
    results.append(cem_tune(lbl, tau, em, kpg))

out = dict(total_model_note="Isolated 16-DOF sim only; Q1_V2_FT7125M.xml & V1 untouched!", tiers=results)
(DIR / "ANKLE_ROLL_16DOF_RESULTS.json").write_text(json.dumps(out, indent=2))
print("\nSaved ANKLE_ROLL_16DOF_RESULTS.json")
