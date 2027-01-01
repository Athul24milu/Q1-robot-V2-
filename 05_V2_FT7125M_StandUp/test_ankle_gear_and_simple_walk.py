"""Analyze why ankle_pitch has the highest stress in Walk 10/16, test higher ankle_pitch gearing
(1.65x -> 1.85x, 2.00x, 2.20x, 2.40x) WITH realistic travel/speed checks, and test SIMPLIFIED
open-loop walking (no IMU, no ankle_push, gentler crouch/cadence, subtle small arm+elbow!).
Runs in ~25s on Q1_V2_physics_only.xml (leaves Q1_V2_FT7125M.xml & V1 untouched)."""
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
BASE_P = list(WR["params"])

# Base MG996R realistic 0.85x torque at 6V = 0.92 Nm -> 1.65x = 1.51 Nm
MG996R_085 = 0.92

def patch_gear(ap_ratio=1.65):
    ap_tau = round(MG996R_085 * ap_ratio, 3)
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
    return ap_tau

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

def eval_cfg(ap_ratio=1.65, freq=None, crouch=None, stride=None, lift=None, a_push=None,
             hr_sway=None, ap_b=None, hp_b=None, arm_sw=12.0, el_base=74.0, el_amp=8.0,
             sr_sway_k=0.0, dur_s=20.0):
    ap_tau = patch_gear(ap_ratio)
    p = list(BASE_P)
    if freq   is not None: p[0] = freq
    if crouch is not None: p[1] = crouch
    if stride is not None: p[2] = stride
    if lift   is not None: p[3] = lift
    if hr_sway is not None: p[6] = hr_sway
    if hp_b   is not None: p[8] = hp_b
    if ap_b   is not None: p[9] = ap_b
    if a_push is not None: p[10] = a_push
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = p[:11]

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

    t = 0.0; ns = int(round(dur_s / dt)); hits = 0; steps = 0; l_prev = r_prev = True; l_off = r_off = 0.0
    max_t = 0.0; max_r = 0.0; sum_r = 0.0; fell = False; ap_max_spd = 0.0; ap_sat_cnt = 0; ap_peak_nm = 0.0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    l_ap_vad = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "L_ankle_pitch")]
    l_ap_aid = IDX["L_ankle_pitch_servo"]
    r_ap_aid = IDX["R_ankle_pitch_servo"]
    for si in range(ns):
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
        sr_l = 14.0 + max(0.0, -sway_deg) * sr_sway_k
        sr_r = 14.0 + max(0.0,  sway_deg) * sr_sway_k
        l_sp = arm_sw * swL; r_sp = arm_sw * swR
        l_el = el_base + el_amp * swL; r_el = el_base + el_amp * swR
        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_el],
                     [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_el])
        sw_rad = math.radians(sway_deg)
        cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3,3)
        rd = abs(math.degrees(math.atan2(float(R[2,1]), float(R[2,2]))))
        tl = math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1)))
        sum_r += rd; max_r = max(max_r, rd); max_t = max(max_t, tl)
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq += fs*fs; pk = np.maximum(pk, fs)
        ap_f = max(abs(float(d.actuator_force[l_ap_aid])), abs(float(d.actuator_force[r_ap_aid])))
        ap_peak_nm = max(ap_peak_nm, ap_f)
        if ap_f >= 0.98 * ap_tau: ap_sat_cnt += 1
        ap_max_spd = max(ap_max_spd, abs(math.degrees(float(d.qvel[l_ap_vad]))))
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)): hits += 1
        if l_on and not l_prev and (t - l_off) >= 0.12: steps += 1
        if not l_on and l_prev: l_off = t
        if r_on and not r_prev and (t - r_off) >= 0.12: steps += 1
        if not r_on and r_prev: r_off = t
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 200 or tl > 32: fell = True; break

    n = max(1, si+1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = np.sqrt(sq / n) * 100.0
    jkeys = ["hip_pitch","hip_roll","knee_pitch","ankle_pitch","shoulder_pitch","shoulder_roll","elbow_pitch"]
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    return dict(ok=(not fell and hits == 0 and dx > 1.5), ap_ratio=ap_ratio, ap_tau=ap_tau, t=round(t,1),
                dx=round(dx,2), dy=round(dy,2), v=round(dx/t,2), steps=steps, hits=hits,
                avgR=round(sum_r/n,1), maxT=round(max_t,1), ap_sat_pct=round(100*ap_sat_cnt/n,1),
                ap_peak_nm=round(ap_peak_nm,2), ap_max_spd_dps=round(ap_max_spd,0),
                avgRMS=round(float(np.mean(list(rms_d.values()))),1), rms=rms_d, pk=pk_d)

print("1) ANKLE_PITCH GEARING SWEEP (EXACT WALK 10 LEGS + SUBTLE 12°/74±8° ARMS, 20s):")
print("   (Required shell range = -55°..+34.4° = 89.4°; 180° MG996R allows <=2.0x; 270° drop-in allows <=3.0x)")
for r in (1.65, 1.85, 2.00, 2.20, 2.40):
    res = eval_cfg(ap_ratio=r, arm_sw=12.0, el_base=74.0, el_amp=8.0, sr_sway_k=0.0)
    print(f"   ratio={r:.2f}x ({res['ap_tau']:.2f}Nm) | ok={res['ok']} X={res['dx']:.2f}m Y={res['dy']:+.2f}m maxT={res['maxT']:.1f}° | apRMS={res['rms']['ankle_pitch']:4.1f}% apPk={res['pk']['ankle_pitch']:5.1f}% ({res['ap_peak_nm']:.2f}Nm) sat={res['ap_sat_pct']:4.1f}% apSpd={res['ap_max_spd_dps']:.0f}°/s | hp={res['rms']['hip_pitch']:.1f}% sp={res['rms']['shoulder_pitch']:.1f}% el={res['rms']['elbow_pitch']:.1f}%")

print("\n2) SIMPLIFYING WALKING (NO IMU, NO SHOULDER-ROLL SWAY, SUBTLE 12°/74±8° ARMS, ap=2.0x vs 1.65x):")
tests = [
    ("W10_orig_1.65x",        dict(ap_ratio=1.65, sr_sway_k=1.4, arm_sw=8.6, el_base=82, el_amp=0)),
    ("Simple_noPush_1.65x",   dict(ap_ratio=1.65, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_noPush_2.0x",    dict(ap_ratio=2.00, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_crouch24_1.65x", dict(ap_ratio=1.65, crouch=24.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_crouch24_2.0x",  dict(ap_ratio=2.00, crouch=24.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_crouch26_f1.5",  dict(ap_ratio=2.00, freq=1.50, crouch=26.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_crouch22_ap-4",  dict(ap_ratio=2.00, crouch=22.0, ap_b=-4.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_crouch18_ap-3",  dict(ap_ratio=2.00, crouch=18.0, ap_b=-3.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_f1.35_cr24",     dict(ap_ratio=2.00, freq=1.35, crouch=24.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_f1.50_orig_cr",  dict(ap_ratio=2.00, freq=1.50, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_noPush_2.2x",    dict(ap_ratio=2.20, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
    ("Simple_cr24_ap-3_2.2x", dict(ap_ratio=2.20, crouch=24.0, ap_b=-3.0, a_push=0.0, sr_sway_k=0.0, arm_sw=12, el_base=74, el_amp=8)),
]
out = {}
for lbl, kw in tests:
    r = eval_cfg(**kw)
    tag = "PASS" if r["ok"] else "fail"
    print(f"   {tag} {lbl:22s} | t={r['t']:4.1f}s X={r['dx']:4.2f}m Y={r['dy']:+.2f}m maxT={r['maxT']:4.1f}° avgR={r['avgR']:3.1f}° | ap={r['rms']['ankle_pitch']:4.1f}%(pk {r['pk']['ankle_pitch']:5.1f}%, sat {r['ap_sat_pct']:4.1f}%) hp={r['rms']['hip_pitch']:4.1f}% hr={r['rms']['hip_roll']:4.1f}% kp={r['rms']['knee_pitch']:4.1f}% avgRMS={r['avgRMS']:4.1f}%")
    out[lbl] = r
(DIR / "SIMPLE_WALK_ANKLE_GEAR_RESULTS.json").write_text(json.dumps(out, indent=2))
print("Saved SIMPLE_WALK_ANKLE_GEAR_RESULTS.json")
