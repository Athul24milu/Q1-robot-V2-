"""Test softening ankle_pitch software PD (kp down, kv up) on 17_WITH_SR (2.20x ankle,
2.024 Nm, calm ±12° arm, 66°–82° elbow, sr_k=1.4) + also test 17_SIMPLE (sr_k=0.0)!
Target: keep 2.20x's 0.0% overload & 18N push recovery WHILE cutting pitch std back down to <=1.7°!"""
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

def patch_soft(ap_ratio=2.20, ap_kp=14.0, ap_kv=0.45):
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
    p("L_ankle_pitch", -55, 34.4, ap_tau, ap_kp, ap_kv); p("R_ankle_pitch", -34.4, 55, ap_tau, ap_kp, ap_kv)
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

def run_trial(ap_ratio, ap_kp, ap_kv, sr_k=1.4, arm_sw=12.0, el_base=74.0, el_amp=8.0,
              dur_s=20.0, fric=0.95, push_fx=0.0, push_fy=0.0, push_t=4.0, push_dur=0.10, measure=False):
    ap_tau = patch_soft(ap_ratio, ap_kp, ap_kv)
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
    rolls, pitches, yaws = [], [], []
    sq = np.zeros(m.nu); pk = np.zeros(m.nu); ap_sat = 0
    l_ap_id = IDX["L_ankle_pitch_servo"]; r_ap_id = IDX["R_ankle_pitch_servo"]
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
            d.xfrc_applied[1, 0] = push_fx; d.xfrc_applied[1, 1] = push_fy
        else:
            d.xfrc_applied[1, :3] = 0.0
        mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3,3)
        rolls.append(math.degrees(math.atan2(float(R[2,1]), float(R[2,2]))))
        pitches.append(math.degrees(math.atan2(-float(R[2,0]), float(R[2,2]))))
        yaws.append(math.degrees(math.atan2(float(R[1,0]), float(R[0,0]))))
        tl = math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1)))
        if measure:
            fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
            sq += fs*fs; pk = np.maximum(pk, fs)
            if max(fs[l_ap_id], fs[r_ap_id]) >= 0.98: ap_sat += 1
        if float(d.xpos[1,2])*1000 < 200 or tl > 32: fell = True; break

    d.xfrc_applied[1, :3] = 0.0; m.geom_friction[g_id] = base_fric
    n = max(1, len(rolls)); rms = np.sqrt(sq / n) * 100.0
    return dict(ok=(not fell), t=round(t,1), dx=round(float(d.xpos[1,0]),2), dy=round(float(d.xpos[1,1]),2),
                yaw=round(yaws[-1],1), avgR=round(float(np.mean(np.abs(rolls))),2), maxR=round(float(np.max(np.abs(rolls))),2),
                p_std=round(float(np.std(pitches)),2), p_max=round(float(np.max(np.abs(pitches))),2),
                ap_rms=round(float(0.5*(rms[l_ap_id]+rms[r_ap_id])),1), ap_pk=round(float(100*max(pk[l_ap_id],pk[r_ap_id])),1),
                ap_sat=round(100*ap_sat/n,2), hp_rms=round(float(0.5*(rms[IDX['L_hip_pitch_servo']]+rms[IDX['R_hip_pitch_servo']])),1),
                avg_rms=round(float(np.mean(rms)),1))

print("=== PART 1: SOFTENED ANKLE_PITCH PD SWEEP (2.20x, 2.024Nm, ±12° arm, 66°–82° el, 20s) ===", flush=True)
grid = [
    ("16_REF_1.65x",      1.65, 20.0, 0.25, 1.4, 18.0, 70.0, 14.0),
    ("17_REF_2.2x_sr0",   2.20, 20.0, 0.25, 0.0, 12.0, 74.0,  8.0),
    ("2.2x_kp20_kv025",   2.20, 20.0, 0.25, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp16_kv035",   2.20, 16.0, 0.35, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp14_kv040",   2.20, 14.0, 0.40, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp12_kv045",   2.20, 12.0, 0.45, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp10_kv050",   2.20, 10.0, 0.50, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp14_kv055",   2.20, 14.0, 0.55, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp12_kv060",   2.20, 12.0, 0.60, 1.4, 12.0, 74.0,  8.0),
    ("2.2x_kp16_kv055_0", 2.20, 16.0, 0.55, 0.0, 12.0, 74.0,  8.0),
]
rows = []
for lbl, r, kp, kv, srk, asw, eb, ea in grid:
    res = run_trial(r, kp, kv, sr_k=srk, arm_sw=asw, el_base=eb, el_amp=ea, dur_s=20.0, measure=True)
    # Check slick floor mu=0.40 quickly too
    ok_f = run_trial(r, kp, kv, sr_k=srk, arm_sw=asw, el_base=eb, el_amp=ea, dur_s=10.0, fric=0.40)["ok"]
    print(f"  {lbl:18s} | ok={str(res['ok']):5s} f0.4={str(ok_f):5s} X={res['dx']:.2f}m Y={res['dy']:+.2f}m yaw={res['yaw']:+4.1f}° | pStd={res['p_std']:.2f}° pMax={res['p_max']:.2f}° rMax={res['maxR']:.2f}° | ap={res['ap_rms']:4.1f}%(pk {res['ap_pk']:5.1f}%, sat {res['ap_sat']:4.1f}%) hp={res['hp_rms']:4.1f}% avg={res['avg_rms']:4.1f}%", flush=True)
    rows.append((lbl, r, kp, kv, srk, asw, eb, ea, res, ok_f))

# Push test top 3 candidates with lowest pStd + 0.0% sat!
print("\n=== PUSH CHECK ON TOP SOFT 2.20x CANDIDATES (0.10s @ t=4.0s) ===", flush=True)
cands = [x for x in rows if x[1] == 2.20 and x[8]["ok"] and x[8]["ap_sat"] == 0.0 and x[9]]
cands.sort(key=lambda x: x[8]["p_std"])
for lbl, r, kp, kv, srk, asw, eb, ea, res, _ in cands[:4]:
    pt = {}
    for dn, fx, fy in (("+X",1,0),("-X",-1,0),("+Y",0,1),("-Y",0,-1)):
        mx = 0.0
        for N in (1.0, 2.0, 3.0, 4.0, 6.0):
            if run_trial(r, kp, kv, sr_k=srk, arm_sw=asw, el_base=eb, el_amp=ea, dur_s=7.5, push_fx=fx*N, push_fy=fy*N)["ok"]:
                mx = N
            else:
                break
        pt[dn] = mx
    print(f"  {lbl:18s} | pStd={res['p_std']:.2f}° ap={res['ap_rms']:.1f}%(pk {res['ap_pk']:.1f}%, sat 0%) | push: +X={pt['+X']:.0f}N -X={pt['-X']:.0f}N +Y={pt['+Y']:.0f}N -Y={pt['-Y']:.0f}N (sum={sum(pt.values()):.0f}N)", flush=True)

(DIR / "SOFT_ANKLE_22X_RESULTS.json").write_text(json.dumps([{"label":x[0],"ap_ratio":x[1],"ap_kp":x[2],"ap_kv":x[3],"sr_k":x[4],"res":x[8],"fric_040_ok":x[9]} for x in rows], indent=2))
print("Saved SOFT_ANKLE_22X_RESULTS.json", flush=True)
