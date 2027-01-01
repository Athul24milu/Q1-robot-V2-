"""Comprehensive Extra-Weight Headroom Stress Test for Q1 V2 No-Bowden (ZERO RL training!).
Tests Walk 18 (6 cases: nom_20s, mu=0.40, ±4N fwd/bwd push, +6N/-3N lat push)
AND ALL 4/4 Fall Recoveries (SUPINE, LEFT_SIDE, RIGHT_SIDE, PRONE using V2_NOBOWDEN_PRONE_WINNER.json!)
across:
  - Uniform per-part mass & inertia scaling: +0%, +10%, +15%, +20%, +25%, +30%, +40%
  - REALISTIC_HEAVY (+690 g localized to spine/head/battery/ears/bosses/feet/arms = 3.817 kg)
  - TOP_HEAVY (+250 g on base/head/battery only = 3.377 kg)
  - HEAVY_LEGS (+100 g/shin + +80 g/foot = 3.487 kg)
  - Gain compensation check (+20%, +25%, +30% with gs=1.15/1.25 walk & gentle rise trim, SAME torque limits!)
Saves 06_Q1_V2_NoBowden_CAD/V2_WEIGHT_HEADROOM_RESULTS.json and weight_headroom_chart.png."""
import json, math, time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

t0 = time.time()
ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
DIR5 = ROOT / "05_V2_FT7125M_StandUp"
DIR6 = ROOT / "06_Q1_V2_NoBowden_CAD"
SCR = Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch")

R09 = json.loads((DIR5 / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR5 / "ALL_FALLS_PASS.json").read_text())
PW  = json.loads((DIR6 / "V2_NOBOWDEN_PRONE_WINNER.json").read_text())
WR  = json.loads((DIR5 / "WALK_V2_RESULTS.json").read_text())
P   = WR["params"]
ws  = R09["w_fix"] + R09["w_opt"]

XML_PATH = str(DIR6 / "Q1_V2_NoBowden.xml")
m = mujoco.MjModel.from_xml_path(XML_PATH)
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
BNAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
BIDX = {n: i for i, n in enumerate(BNAMES)}
g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

BASE_MASS = m.body_mass.copy()
BASE_INERTIA = m.body_inertia.copy()
BASE_FRIC = m.geom_friction[g_id].copy()
BASE_TOTAL_KG = float(BASE_MASS.sum())

def reset_mass():
    m.body_mass[:] = BASE_MASS
    m.body_inertia[:] = BASE_INERTIA

def apply_uniform(mult):
    reset_mass()
    for i in range(1, m.nbody):
        m.body_mass[i] = BASE_MASS[i] * mult
        m.body_inertia[i] = BASE_INERTIA[i] * mult

def apply_extra_grams(g_map):
    reset_mass()
    for nm, add_g in g_map.items():
        bi = BIDX[nm]
        sc = (BASE_MASS[bi] + add_g / 1000.0) / BASE_MASS[bi]
        m.body_mass[bi] = BASE_MASS[bi] * sc
        m.body_inertia[bi] = BASE_INERTIA[bi] * sc

def patch_gains(gs=1.0, arm_gs=None, ap_kp=16.0, ap_kv=0.55):
    if arm_gs is None: arm_gs = gs
    def p(j, lo, hi, tau, kp_g, kv_g, g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * g
        m.actuator_biasprm[aid, 1] = -kp_g * g
        m.actuator_biasprm[aid, 2] = -kv_g * (0.7 + 0.3 * g)
    p("L_hip_pitch", -100, 85, 2.30, 28, 0.36, gs); p("R_hip_pitch", -85, 100, 2.30, 28, 0.36, gs)
    p("L_knee_pitch", -2, 130, 1.84, 30, 0.38, gs); p("R_knee_pitch", -130, 2, 1.84, 30, 0.38, gs)
    p("L_ankle_pitch", -55, 34.4, 1.84, ap_kp, ap_kv, gs); p("R_ankle_pitch", -34.4, 55, 1.84, ap_kp, ap_kv, gs)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32, gs); p("R_hip_roll", -25, 8, 2.29, 24, 0.32, gs)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18, arm_gs); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18, arm_gs)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18, arm_gs); p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18, arm_gs)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18, arm_gs); p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18, arm_gs)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lv, rv in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lv), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rv), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c
def sym2c(v): return asym2c(v, v)
def smooth_bell(ph01, duty): return 0.0 if (ph01 < 0 or ph01 > duty) else 0.5*(1 - math.cos(2*math.pi*ph01/duty))
def imu_pitch_wy():
    R = d.xmat[1].reshape(3,3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), float(d.qvel[4])
def heading_dx():
    R = d.xmat[1].reshape(3,3); fwd = np.array([R[0,0], R[1,0]]); fwd /= (np.linalg.norm(fwd)+1e-9)
    return float(np.dot(d.subtree_com[1,:2] - d.geom_xpos[sole_id,:2], fwd))*1000.0

def run_walk(fric=0.95, dur_s=20.0, push_fx=0.0, push_fy=0.0, walk_gs=1.0, ap_kp=16.0):
    patch_gains(gs=walk_gs, ap_kp=ap_kp, ap_kv=0.55)
    m.geom_friction[g_id, 0] = fric
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = P[:11]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52*crouch + hp_b; ap0 = -0.48*crouch + ap_b
    d.qpos[0:3] = [0, 0, max(0.225, 0.2742 - 0.00058*crouch)]; d.qpos[3:7] = [1,0,0,0]
    c0 = sym2c([hp0, hr_base, crouch, ap0, 0, 14, 74]); d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4/dt)): mujoco.mj_step(m, d)
    t = 0.0; sq = np.zeros(m.nu); pk = np.zeros(m.nu); sat = np.zeros(m.nu); fell = False; pitches = []; rolls = []
    for _ in range(int(round(dur_s/dt))):
        ramp = min(1.0, t/0.7); cyc = (t*freq)%1.0; ph = 2*math.pi*cyc; cycR = (cyc-0.5)%1.0
        bL = smooth_bell(cyc,duty)*ramp; bR = smooth_bell(cycR,duty)*ramp
        swL = (-math.cos(math.pi*cyc/max(duty,0.2)) if cyc<duty else math.cos(math.pi*(cyc-duty)/(1-duty)))*ramp
        swR = (-math.cos(math.pi*cycR/max(duty,0.2)) if cycR<duty else math.cos(math.pi*(cycR-duty)/(1-duty)))*ramp
        l_hp = hp0 - stride*swL - 0.60*lift*bL; r_hp = hp0 - stride*swR - 0.60*lift*bR
        l_kp = np.clip(crouch + lift*bL, 0, 125); r_kp = np.clip(crouch + lift*bR, 0, 125)
        l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push*swL*(1-bL)
        r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push*swR*(1-bR)
        sw = math.sin(ph + hr_ph)*hr_sway*ramp
        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, 12*swL, 14, 74+8*swL],
                     [r_hp, hr_base, r_kp, r_ap, 12*swR, 14, 74+8*swR])
        cmd[IDX["L_hip_roll_servo"]] += math.radians(sw); cmd[IDX["R_hip_roll_servo"]] += math.radians(sw)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        if 4.0 <= t < 4.10: d.xfrc_applied[1,0] = push_fx; d.xfrc_applied[1,1] = push_fy
        else: d.xfrc_applied[1,:3] = 0.0
        mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3,3)
        pitches.append(math.degrees(math.atan2(-float(R[2,0]), float(R[2,2]))))
        rolls.append(abs(math.degrees(math.atan2(float(R[2,1]), float(R[2,2])))))
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq += fs*fs; pk = np.maximum(pk, fs); sat += (fs >= 0.98)
        if float(d.xpos[1,2])*1000 < 200 or math.degrees(math.acos(np.clip(float(R[2,2]),-1,1))) > 32:
            fell = True; break
    d.xfrc_applied[1,:3] = 0.0; m.geom_friction[g_id] = BASE_FRIC
    n = max(1, len(pitches)); rms = np.sqrt(sq/n)*100; satp = 100*sat/n
    return dict(ok=bool(not fell), t=round(t,1), X=round(float(d.xpos[1,0]),2),
                pStd=round(float(np.std(pitches)),2), avgRoll=round(float(np.mean(rolls)),2),
                avgRMS=round(float(rms.mean()),1),
                hpRMS=round(float(rms[IDX['L_hip_pitch_servo']]),1),
                kpRMS=round(float(rms[IDX['L_knee_pitch_servo']]),1),
                apRMS=round(float(rms[IDX['L_ankle_pitch_servo']]),1),
                hrRMS=round(float(rms[IDX['L_hip_roll_servo']]),1),
                apPk=round(float(pk[IDX['L_ankle_pitch_servo']]*100),1),
                hpPk=round(float(pk[IDX['L_hip_pitch_servo']]*100),1),
                kpPk=round(float(pk[IDX['L_knee_pitch_servo']]*100),1),
                maxSat=round(float(satp.max()),1))

def run_fall(name, init_euler, z0, c0, roll_seq, settle_s, gs=0.55, arm_gs=0.30, roll_gs=0.55, roll_arm_gs=0.55, rise_s=2.8, roll_scale=1.0):
    c_sup0 = sym2c([0,4,0,0,75,16,25])
    patch_gains(gs=roll_gs, arm_gs=roll_arm_gs, ap_kp=20.0, ap_kv=0.25)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", init_euler, degrees=True).as_quat()
    d.qpos[0:3] = [0,0,z0]; d.qpos[3:7] = [q[3],q[0],q[1],q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)
    sq = np.zeros(m.nu); sat = np.zeros(m.nu); n = 0; t = 0.0
    def rec():
        nonlocal n
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq[:] += fs*fs; sat[:] += (fs >= 0.98); n += 1
    prv = c0.copy()
    if roll_seq:
        for dur, (vl, vr) in roll_seq:
            tgt = asym2c(vl, vr); ns = max(1, int(round(dur*roll_scale/dt)))
            for si in range(ns):
                a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); t+=dt; rec()
            prv = tgt.copy()
        for si in range(int(0.5/dt)):
            a=(si+1)/int(0.5/dt); s=a*a*(3-2*a); d.ctrl[:]=prv+(c_sup0-prv)*s; mujoco.mj_step(m,d); t+=dt; rec()
        for _ in range(int(round(settle_s/dt))):
            d.ctrl[:]=c_sup0; mujoco.mj_step(m,d); t+=dt; rec()
        prv = c_sup0.copy()
    patch_gains(gs=gs, arm_gs=arm_gs, ap_kp=20.0, ap_kv=0.25)
    caught = False
    for wi, w in enumerate(ws):
        tgt = sym2c(w[1:]); ns = max(1, int(round(w[0]/dt)))
        for si in range(ns):
            a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); t+=dt; rec()
            if wi>=4 and d.xpos[1,2]*1000>155 and abs(math.degrees(imu_pitch_wy()[0]))<20 and -35<heading_dx()<55 and abs(imu_pitch_wy()[1])<2.5:
                caught=True; break
        if caught: break
        prv = tgt.copy()
    kp0 = float(np.clip(max(0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"],0]]])), 55, 115))
    cs = d.ctrl.copy(); ch = sym2c([0,0,0,0,0,11,86]); nr = int(round(rise_s/dt))
    for si in range(nr):
        a=(si+1)/nr; s=a*a*(3-2*a); kp=kp0*(1-s)
        cmd = sym2c([-min(64,kp*0.54), min(16,kp*0.14), kp, -min(55,kp*0.52), -min(45,kp*0.40), 12, max(45,86-kp*0.30)])
        if si < int(0.18/dt): b=(si+1)/int(0.18/dt); cmd=cs*(1-b)+cmd*b
        pr, wy = imu_pitch_wy(); corr = 1.05*pr + 0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.5,0.5); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.5,0.5)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.42*corr,-0.35,0.35); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.42*corr,-0.35,0.35)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); t+=dt; rec()
    mz=999.0; mt=0.0
    for _ in range(int(2.2/dt)):
        cmd = ch.copy(); pr, wy = imu_pitch_wy(); corr = 1.05*pr + 0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.45,0.45); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.45,0.45)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.32*corr,-0.25,0.25); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.32*corr,-0.25,0.25)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); t+=dt; rec()
        bz = float(d.xpos[1,2])*1000.0; tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        mz = min(mz, bz); mt = max(mt, tilt)
    rms = np.sqrt(sq/max(1,n))*100; satp = 100*sat/max(1,n)
    return dict(name=name, ok=bool(mz>250 and mt<10), minZ=round(mz,1), maxTilt=round(mt,2), t_s=round(t,1),
                avgRMS=round(float(rms.mean()),1), maxSat=round(float(satp.max()),1),
                hpRMS=round(float(rms[IDX['L_hip_pitch_servo']]),1),
                kpRMS=round(float(rms[IDX['L_knee_pitch_servo']]),1),
                apRMS=round(float(rms[IDX['L_ankle_pitch_servo']]),1))

c_sup0 = sym2c([0,4,0,0,75,16,25])
c_s0   = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86])
c_p0   = sym2c([0,4,0,0,-55,22,65])

WALK_CASES = [
    ("nom_20s", 0.95, 0, 0),
    ("mu_0.40", 0.40, 0, 0),
    ("push_fwd_+4N", 0.95, 4, 0),
    ("push_bwd_-4N", 0.95, -4, 0),
    ("push_lat_+6N", 0.95, 0, 6),
    ("push_lat_-3N", 0.95, 0, -3),
]
def run_suite(label, walk_gs=1.0, rise_gs=0.55, prone_rgs=None):
    if prone_rgs is None: prone_rgs = PW.get("roll_gs", 0.85)
    tot_kg = float(m.body_mass.sum())
    pct = (tot_kg / BASE_TOTAL_KG - 1.0) * 100.0
    w_res = {}
    for wlbl, fr, fx, fy in WALK_CASES:
        w_res[wlbl] = run_walk(fric=fr, dur_s=20.0, push_fx=fx, push_fy=fy, walk_gs=walk_gs)
    f_res = {}
    for flbl, eul, z0, c0, rseq, ss, rgs, rags, rsc in [
        ("SUPINE",     (0,-90,0), 0.08, c_sup0, None,                       0.0, rise_gs, 0.30, 1.0),
        ("LEFT_SIDE",  (90, 0,0), 0.11, c_s0,   AF["left_side"]["roll_seq"],  0.9, rise_gs, 0.30, 1.1),
        ("RIGHT_SIDE", (-90,0,0), 0.11, c_s0,   AF["right_side"]["roll_seq"], 0.9, rise_gs, 0.30, 1.1),
        ("PRONE_V2",   (0, 90,0), 0.10, c_p0,   PW["roll_seq"],               2.3, prone_rgs, prone_rgs, 1.0),
    ]:
        f_res[flbl] = run_fall(flbl, eul, z0, c0, rseq, ss, gs=rise_gs, arm_gs=0.30, roll_gs=rgs, roll_arm_gs=rags, rise_s=2.8, roll_scale=rsc)
    wp = sum(1 for r in w_res.values() if r["ok"])
    fp = sum(1 for r in f_res.values() if r["ok"])
    wn = w_res["nom_20s"]
    fs_max = max(r["maxSat"] for r in f_res.values())
    print(f"[{label:18s}] {tot_kg:.3f}kg ({pct:+5.1f}%) | WALK {wp}/6 (X={wn['X']:.2f}m pStd={wn['pStd']:.2f}° avgRMS={wn['avgRMS']:.1f}% apPk={wn['apPk']:.0f}%) | FALL {fp}/4 (maxSat={fs_max:.1f}%)", flush=True)
    for k, r in f_res.items():
        if not r["ok"]:
            print(f"    FAIL {k}: minZ={r['minZ']}mm maxTilt={r['maxTilt']}° maxSat={r['maxSat']}%", flush=True)
    for k, r in w_res.items():
        if not r["ok"]:
            print(f"    FAIL WALK {k}: t={r['t']}s X={r['X']}m pStd={r['pStd']}°", flush=True)
    return dict(label=label, mass_kg=round(tot_kg, 4), added_g=round((tot_kg-BASE_TOTAL_KG)*1000, 1),
                pct=round(pct, 1), walk_gs=walk_gs, rise_gs=rise_gs,
                walk_pass=f"{wp}/6", fall_pass=f"{fp}/4", walk=w_res, falls=f_res)

SCENARIOS = [
    ("BASE_0pct",        lambda: apply_uniform(1.00), 1.00, 0.55, None),
    ("UNIFORM_+10pct",   lambda: apply_uniform(1.10), 1.00, 0.55, None),
    ("UNIFORM_+15pct",   lambda: apply_uniform(1.15), 1.00, 0.55, None),
    ("UNIFORM_+20pct",   lambda: apply_uniform(1.20), 1.00, 0.55, None),
    ("UNIFORM_+25pct",   lambda: apply_uniform(1.25), 1.00, 0.55, None),
    ("UNIFORM_+30pct",   lambda: apply_uniform(1.30), 1.00, 0.55, None),
    ("UNIFORM_+40pct",   lambda: apply_uniform(1.40), 1.00, 0.55, None),
    ("REALISTIC_HEAVY",  lambda: apply_extra_grams({
        "base": 240,
        "L_hip_pitch": 20, "R_hip_pitch": 20,
        "L_hip_roll": 55,  "R_hip_roll": 55,
        "L_knee_pitch": 65,"R_knee_pitch": 65,
        "L_ankle_pitch": 10,"R_ankle_pitch": 10,
        "L_ankle_roll": 55,"R_ankle_roll": 55,
        "L_shoulder_pitch": 15, "R_shoulder_pitch": 15,
        "L_shoulder_roll": 15,  "R_shoulder_roll": 15,
        "L_elbow_pitch": 20,    "R_elbow_pitch": 20,
    }), 1.00, 0.55, None),
    ("TOP_HEAVY_+250g",  lambda: apply_extra_grams({"base": 250}), 1.00, 0.55, None),
    ("HEAVY_LEGS_+360g", lambda: apply_extra_grams({
        "L_knee_pitch": 100, "R_knee_pitch": 100,
        "L_ankle_roll": 80,  "R_ankle_roll": 80,
    }), 1.00, 0.55, None),
    # Gain-compensated tests for heavier builds (SAME real servo torque caps!)
    ("COMP_+20%_gs1.2",  lambda: apply_uniform(1.20), 1.20, 0.65, 0.95),
    ("COMP_+25%_gs1.25", lambda: apply_uniform(1.25), 1.25, 0.70, 1.00),
    ("COMP_+30%_gs1.3",  lambda: apply_uniform(1.30), 1.30, 0.72, 1.00),
]

all_out = []
print(f"Running Q1 V2 Extra-Weight Headroom Sweep ({len(SCENARIOS)} scenarios × 10 physics sims = {len(SCENARIOS)*10} runs)...", flush=True)
print(f"Baseline mass: {BASE_TOTAL_KG:.4f} kg (FT7125M cap=2.30 Nm, DEAO cap=1.84 Nm, hip_roll=2.29 Nm, MG996R=0.92 Nm)\n", flush=True)
for lbl, fn, wgs, rgs, prgs in SCENARIOS:
    fn()
    all_out.append(run_suite(lbl, walk_gs=wgs, rise_gs=rgs, prone_rgs=prgs))

# Save JSON
out_json = DIR6 / "V2_WEIGHT_HEADROOM_RESULTS.json"
out_json.write_text(json.dumps({
    "baseline_mass_kg": round(BASE_TOTAL_KG, 4),
    "torque_limits_nm": {"hip_pitch_FT7125M": 2.30, "knee_DEAO": 1.84, "ankle_DEAO": 1.84, "hip_roll": 2.29, "arms_MG996R": 0.92},
    "note": "Deterministic controller & V2_NOBOWDEN_PRONE_WINNER stress sweep (NO RL training started; Q1_V2_NoBowden.xml untouched).",
    "scenarios": all_out,
}, indent=2))
print(f"\nSaved {out_json.name} in {time.time()-t0:.1f}s")

# Plot clean engineering chart!
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
unif = [s for s in all_out if s["label"].startswith("BASE_") or s["label"].startswith("UNIFORM_")]
xs = [s["pct"] for s in unif]
walk_ok = [int(s["walk_pass"].split("/")[0]) for s in unif]
fall_ok = [int(s["fall_pass"].split("/")[0]) for s in unif]
w_rms = [s["walk"]["nom_20s"]["avgRMS"] for s in unif]
w_appk = [s["walk"]["nom_20s"]["apPk"] for s in unif]
w_pstd = [s["walk"]["nom_20s"]["pStd"] for s in unif]
f_sat = [max(r["maxSat"] for r in s["falls"].values()) for s in unif]
f_rms = [max(r["avgRMS"] for r in s["falls"].values()) for s in unif]

fig, axs = plt.subplots(1, 3, figsize=(15, 4.7), dpi=140)
fig.suptitle("Q1 V2 No-Bowden — Extra Weight Headroom Sweep (3.13 kg → 4.38 kg, Unchanged Torque Limits)", fontsize=12, fontweight="bold")
axs[0].plot(xs, walk_ok, "o-", color="#1e64a8", lw=2.4, label="Walk 18 (out of 6)")
axs[0].plot(xs, fall_ok, "s-", color="#148c5a", lw=2.4, label="Falls (out of 4)")
axs[0].set_ylim(-0.3, 6.6); axs[0].set_title("Pass Rate vs Added Weight"); axs[0].set_xlabel("Added Mass (%)"); axs[0].set_ylabel("Tests Passed"); axs[0].grid(True, alpha=0.3); axs[0].legend()

axs[1].plot(xs, w_rms, "o-", color="#1e64a8", lw=2.2, label="Walk Avg RMS %")
axs[1].plot(xs, w_appk, "^--", color="#c22e2e", lw=2.0, label="Ankle Peak % (nom)")
axs[1].plot(xs, w_pstd, "d:", color="#d98218", lw=2.0, label="Pitch Std (°)")
axs[1].axhline(100, color="#c22e2e", ls=":", lw=1, alpha=0.6)
axs[1].set_title("Walk 18 Effort & Stability"); axs[1].set_xlabel("Added Mass (%)"); axs[1].set_ylabel("% / deg"); axs[1].grid(True, alpha=0.3); axs[1].legend(fontsize=8.5)

axs[2].plot(xs, f_rms, "o-", color="#148c5a", lw=2.2, label="Worst Fall Avg RMS %")
axs[2].plot(xs, f_sat, "s--", color="#c22e2e", lw=2.2, label="Worst Fall MaxSat %")
axs[2].set_title("4/4 Fall Recovery Effort & Saturation"); axs[2].set_xlabel("Added Mass (%)"); axs[2].set_ylabel("%"); axs[2].grid(True, alpha=0.3); axs[2].legend(fontsize=8.5)

# Highlight REALISTIC_HEAVY (+22.1%) vertical band
for ax in axs:
    ax.axvline(22.1, color="#6b4fa8", ls="--", lw=1.4, alpha=0.75)
    ax.text(22.6, ax.get_ylim()[1]*0.90, "Realistic\n+690g", fontsize=7.5, color="#553b8a", va="top")

plt.tight_layout(rect=[0, 0, 1, 0.94])
ch = SCR / "weight_headroom_chart.png"
fig.savefig(ch)
print(f"Saved chart: {ch}")
