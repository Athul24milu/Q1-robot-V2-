"""Test small, natural arm + elbow swing added onto the EXACT open-loop CPG legs of
10_WALK_V2_OpenLoop_NoIMU_PASS.mp4 (ZERO changes to any leg parameter, NO IMU, 14-DOF V2!).
Verifies exact baseline vs small arm/elbow combos over 10s, 15s, and 20s!"""
import json, math
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]

def patch_walk():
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
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

patch_walk()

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

def eval_combo(arm_sw, el_base, el_amp, dur_s=20.0, sp_bias=0.0):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, _, _, _, _ = P
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.225, 0.2742 - 0.00058 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, sp_bias, 14, el_base], [hp0, hr_base, crouch, ap0, sp_bias, 14, el_base])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    max_tilt = 0.0; sum_roll = 0.0; max_roll = 0.0; min_z = 999.0; fell = False; hits = 0
    l_prev = r_prev = True; steps = 0; l_off = r_off = 0.0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    for si in range(ns):
        ramp = min(1.0, t / 0.7)
        cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
        bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
        swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
        swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp
        # EXACT UNCHANGED LEG MOTION FROM 10_WALK_V2_OpenLoop_NoIMU_PASS.mp4!
        l_hp = hp0 - stride * swL - 0.60 * lift * bL; r_hp = hp0 - stride * swR - 0.60 * lift * bR
        l_kp = np.clip(crouch + lift * bL, 0, 125);   r_kp = np.clip(crouch + lift * bR, 0, 125)
        l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
        r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
        sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
        sr_l = 14.0 + max(0.0, -sway_deg) * 1.4; sr_r = 14.0 + max(0.0, sway_deg) * 1.4

        # Small opposite-phase arm swing + small gentle elbow bend (smaller elbow angle = bends UP fwd!)
        # When swL = +1 (L leg fwd, L arm BACK): elbow relaxes slightly (el_base + el_amp).
        # When swL = -1 (L leg back, L arm FWD): elbow bends slightly up (el_base - el_amp).
        l_sp = arm_sw * swL + sp_bias * ramp
        r_sp = arm_sw * swR + sp_bias * ramp
        l_el = el_base + el_amp * swL
        r_el = el_base + el_amp * swR

        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_el],
                     [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_el])
        sw_rad = math.radians(sway_deg)
        cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3, 3)
        rd = abs(math.degrees(math.atan2(float(R[2,1]), float(R[2,2]))))
        tl = math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1)))
        sum_roll += rd; max_roll = max(max_roll, rd); max_tilt = max(max_tilt, tl)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq += fs*fs; pk = np.maximum(pk, fs)
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                hits += 1
        if l_on and not l_prev and (t - l_off) >= 0.12: steps += 1
        if not l_on and l_prev: l_off = t
        if r_on and not r_prev and (t - r_off) >= 0.12: steps += 1
        if not r_on and r_prev: r_off = t
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 200 or tl > 32:
            fell = True; break

    n = max(1, si+1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = np.sqrt(sq / n) * 100.0
    jkeys = ["hip_pitch","hip_roll","knee_pitch","ankle_pitch","shoulder_pitch","shoulder_roll","elbow_pitch"]
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    return dict(ok=(not fell and hits == 0), t=round(t,1), dx=round(dx,3), dy=round(dy,3), v=round(dx/t,3),
                steps=steps, hits=hits, min_z=round(min_z,1), avg_roll=round(sum_roll/n,2), max_roll=round(max_roll,2),
                max_tilt=round(max_tilt,2), avg_rms=round(float(np.mean(list(rms_d.values()))),1), rms=rms_d, pk=pk_d)

combos = [
    ("BASE_10 (as-is)", 8.596439261724955, 82.0,  0.0,  0.0),
    ("A_gentle_14_e10", 14.0,              74.0, 10.0, -2.0),
    ("B_gentle_16_e12", 16.0,              72.0, 12.0, -2.0),
    ("C_gentle_18_e14", 18.0,              70.0, 14.0, -2.0),
    ("D_subtle_12_e10", 12.0,              76.0, 10.0,  0.0),
    ("E_crisp_18_e16",  18.0,              68.0, 16.0, -3.0),
    ("F_mid_15_e15",    15.0,              70.0, 15.0, -2.0),
]
print("=== OPEN-LOOP WALK 10 LEGS + SMALL ARM/ELBOW SWING (NO IMU, 20.0s) ===")
out = {}
for lbl, asw, eb, ea, sb in combos:
    r10 = eval_combo(asw, eb, ea, dur_s=10.0, sp_bias=sb)
    r20 = eval_combo(asw, eb, ea, dur_s=20.0, sp_bias=sb)
    tag = "PASS" if (r10["ok"] and r20["ok"]) else "FAIL"
    print(f"  {tag} {lbl:16s} | 10s: X={r10['dx']:+.2f}m Y={r10['dy']:+.2f}m maxT={r10['max_tilt']:4.1f}° | 20s: ok={r20['ok']} t={r20['t']:4.1f}s X={r20['dx']:+.2f}m Y={r20['dy']:+.2f}m v={r20['v']:.2f} steps={r20['steps']} hits={r20['hits']} maxT={r20['max_tilt']:4.1f}° avgR={r20['avg_roll']:.1f}° avgRMS={r20['avg_rms']:.1f}% sp={r20['rms']['shoulder_pitch']:.1f}% el={r20['rms']['elbow_pitch']:.1f}% (elPk {r20['pk']['elbow_pitch']:.0f}%)")
    out[lbl] = dict(arm_sw=asw, el_base=eb, el_amp=ea, sp_bias=sb, r10=r10, r20=r20)
(DIR / "WALK10_ARMS_RESULTS.json").write_text(json.dumps(out, indent=2))
print("Saved WALK10_ARMS_RESULTS.json")
