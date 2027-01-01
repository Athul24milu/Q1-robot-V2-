"""Follow-up: Find exact gain-compensated & true torque-limited headroom for Walk 18 (6/6) + 4/4 Falls!
Does NOT touch Q1_V2_NoBowden.xml, V1 files, or start RL training — pure deterministic physics test!"""
import json, math, sys, time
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

m = mujoco.MjModel.from_xml_path(str(DIR6 / "Q1_V2_NoBowden.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
BNAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
BIDX = {n: i for i, n in enumerate(BNAMES)}
g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
BASE_MASS = m.body_mass.copy(); BASE_INERTIA = m.body_inertia.copy(); BASE_FRIC = m.geom_friction[g_id].copy()
BASE_KG = float(BASE_MASS.sum())

def set_uniform(mult):
    for i in range(1, m.nbody):
        m.body_mass[i] = BASE_MASS[i] * mult
        m.body_inertia[i] = BASE_INERTIA[i] * mult

def set_extra_g(g_map):
    m.body_mass[:] = BASE_MASS; m.body_inertia[:] = BASE_INERTIA
    for nm, add_g in g_map.items():
        bi = BIDX[nm]; sc = (BASE_MASS[bi] + add_g/1000.0)/BASE_MASS[bi]
        m.body_mass[bi] = BASE_MASS[bi]*sc; m.body_inertia[bi] = BASE_INERTIA[bi]*sc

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

def run_fall(init_euler, z0, c0, roll_seq, settle_s, gs, arm_gs, rgs, rags, rise_s=2.8, rsc=1.0):
    c_sup0 = sym2c([0,4,0,0,75,16,25])
    patch_gains(gs=rgs, arm_gs=rags, ap_kp=20.0, ap_kv=0.25)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", init_euler, degrees=True).as_quat()
    d.qpos[0:3]=[0,0,z0]; d.qpos[3:7]=[q[3],q[0],q[1],q[2]]; d.ctrl[:]=c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)
    sq = np.zeros(m.nu); sat = np.zeros(m.nu); pk = np.zeros(m.nu); n = 0; t = 0.0
    def rec():
        nonlocal n
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq[:] += fs*fs; pk[:] = np.maximum(pk, fs); sat[:] += (fs >= 0.98); n += 1
    prv = c0.copy()
    if roll_seq:
        for dur, (vl, vr) in roll_seq:
            tgt = asym2c(vl, vr); ns = max(1, int(round(dur*rsc/dt)))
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
        mz = min(mz, float(d.xpos[1,2])*1000.0); mt = max(mt, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    return (mz>250 and mt<10), round(mz,1), round(mt,2), round(float(np.sqrt(sq/max(1,n)).mean()*100),1), round(float((100*sat/max(1,n)).max()),1), round(float(pk[IDX["L_hip_pitch_servo"]]*100),0), round(float(pk[IDX["L_knee_pitch_servo"]]*100),0), round(float(pk[IDX["L_ankle_pitch_servo"]]*100),0), caught

def run_walk_suite(wgs):
    m.geom_friction[g_id, 0] = 0.95
    ok_cnt = 0; fails = []; nom = None
    for wlbl, fr, fx, fy in [("nom",0.95,0,0),("mu04",0.40,0,0),("f+4",0.95,4,0),("b-4",0.95,-4,0),("l+6",0.95,0,6),("l-3",0.95,0,-3)]:
        patch_gains(gs=wgs, ap_kp=16.0, ap_kv=0.55)
        m.geom_friction[g_id, 0] = fr
        freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = P[:11]
        mujoco.mj_resetData(m, d)
        hp0 = -0.52*crouch + hp_b; ap0 = -0.48*crouch + ap_b
        d.qpos[0:3] = [0, 0, max(0.225, 0.2742 - 0.00058*crouch)]; d.qpos[3:7] = [1,0,0,0]
        c0 = sym2c([hp0, hr_base, crouch, ap0, 0, 14, 74]); d.ctrl[:] = c0
        for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
        mujoco.mj_forward(m, d)
        for _ in range(int(0.4/dt)): mujoco.mj_step(m, d)
        t=0.0; sq=np.zeros(m.nu); fell=False; pitches=[]
        for _ in range(int(round(20.0/dt))):
            ramp = min(1.0, t/0.7); cyc=(t*freq)%1.0; ph=2*math.pi*cyc; cycR=(cyc-0.5)%1.0
            bL=smooth_bell(cyc,duty)*ramp; bR=smooth_bell(cycR,duty)*ramp
            swL=(-math.cos(math.pi*cyc/max(duty,0.2)) if cyc<duty else math.cos(math.pi*(cyc-duty)/(1-duty)))*ramp
            swR=(-math.cos(math.pi*cycR/max(duty,0.2)) if cycR<duty else math.cos(math.pi*(cycR-duty)/(1-duty)))*ramp
            l_hp=hp0-stride*swL-0.60*lift*bL; r_hp=hp0-stride*swR-0.60*lift*bR
            l_kp=np.clip(crouch+lift*bL,0,125); r_kp=np.clip(crouch+lift*bR,0,125)
            l_ap=-(l_hp-hp_b)-l_kp+ap_b+a_push*swL*(1-bL); r_ap=-(r_hp-hp_b)-r_kp+ap_b+a_push*swR*(1-bR)
            sw=math.sin(ph+hr_ph)*hr_sway*ramp
            cmd=asym2c([l_hp,hr_base,l_kp,l_ap,12*swL,14,74+8*swL],[r_hp,hr_base,r_kp,r_ap,12*swR,14,74+8*swR])
            cmd[IDX["L_hip_roll_servo"]]+=math.radians(sw); cmd[IDX["R_hip_roll_servo"]]+=math.radians(sw)
            d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            if 4.0<=t<4.10: d.xfrc_applied[1,0]=fx; d.xfrc_applied[1,1]=fy
            else: d.xfrc_applied[1,:3]=0.0
            mujoco.mj_step(m, d); t+=dt
            R=d.xmat[1].reshape(3,3)
            pitches.append(math.degrees(math.atan2(-float(R[2,0]), float(R[2,2]))))
            fs = np.abs(d.actuator_force)/m.actuator_forcerange[:,1]; sq += fs*fs
            if float(d.xpos[1,2])*1000<200 or math.degrees(math.acos(np.clip(float(R[2,2]),-1,1)))>32:
                fell=True; break
        d.xfrc_applied[1,:3]=0.0; m.geom_friction[g_id]=BASE_FRIC
        if not fell: ok_cnt += 1
        else: fails.append(wlbl)
        if wlbl=="nom": nom=(round(float(d.xpos[1,0]),2), round(float(np.std(pitches)),2), round(float(np.sqrt(sq/max(1,len(pitches))).mean()*100),1))
    return ok_cnt, fails, nom

c_sup0 = sym2c([0,4,0,0,75,16,25])
c_s0   = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86])
c_p0   = sym2c([0,4,0,0,-55,22,65])

print("=== FINDING MINIMUM GAIN-COMPENSATED STIFFNESS THAT PASSES WALK 6/6 & FALLS 4/4 (SAME TORQUE CAPS!) ===")
# Test SUPINE first across gs_rise = 0.55..1.40 for +10%, +15%, +20%, +25%, +30%, +40%, REALISTIC_HEAVY!
targets = [
    ("BASE_0%",        lambda: set_uniform(1.00)),
    ("+10%_3.44kg",    lambda: set_uniform(1.10)),
    ("+15%_3.60kg",    lambda: set_uniform(1.15)),
    ("+20%_3.75kg",    lambda: set_uniform(1.20)),
    ("+25%_3.91kg",    lambda: set_uniform(1.25)),
    ("+30%_4.07kg",    lambda: set_uniform(1.30)),
    ("+40%_4.38kg",    lambda: set_uniform(1.40)),
    ("REALISTIC_+690g",lambda: set_extra_g({
        "base":240,"L_hip_pitch":20,"R_hip_pitch":20,"L_hip_roll":55,"R_hip_roll":55,
        "L_knee_pitch":65,"R_knee_pitch":65,"L_ankle_pitch":10,"R_ankle_pitch":10,
        "L_ankle_roll":55,"R_ankle_roll":55,"L_shoulder_pitch":15,"R_shoulder_pitch":15,
        "L_shoulder_roll":15,"R_shoulder_roll":15,"L_elbow_pitch":20,"R_elbow_pitch":20,
    })),
    ("TOP_+250g",      lambda: set_extra_g({"base":250})),
    ("LEGS_+360g",     lambda: set_extra_g({"L_knee_pitch":100,"R_knee_pitch":100,"L_ankle_roll":80,"R_ankle_roll":80})),
]

summary = []
for lbl, fn in targets:
    fn()
    tot = float(m.body_mass.sum())
    pct = (tot / BASE_KG - 1.0) * 100.0
    # 1) Find best walk_gs in [1.0, 1.15, 1.25, 1.35, 1.50, 1.70]
    best_w = None
    for wgs in [1.0, 1.15, 1.25, 1.35, 1.50, 1.70, 2.00]:
        wc, wf, nom = run_walk_suite(wgs)
        if best_w is None or wc > best_w[0]:
            best_w = (wc, wgs, wf, nom)
        if wc == 6:
            break
    # 2) Find lowest rise_gs / arm_gs that passes SUPINE (then verify ALL 4/4!)
    best_f = None
    for rgs, ags in [(0.55,0.30),(0.75,0.45),(0.90,0.55),(1.05,0.65),(1.25,0.80),(1.50,1.00),(1.80,1.20)]:
        ok_s, mz_s, mt_s, rms_s, sat_s, hp, kp, ap, cgt = run_fall((0,-90,0), 0.08, c_sup0, None, 0.0, rgs, ags, rgs, ags)
        if ok_s:
            # Test full 4/4!
            f_map = {"SUPINE": (ok_s, mz_s, mt_s, rms_s, sat_s, hp, kp, ap)}
            for flbl, eul, z0, c0, rseq, ss, rr, ra, rsc in [
                ("LEFT_SIDE",  (90, 0,0), 0.11, c_s0, AF["left_side"]["roll_seq"],  0.9, rgs, ags, 1.1),
                ("RIGHT_SIDE", (-90,0,0), 0.11, c_s0, AF["right_side"]["roll_seq"], 0.9, rgs, ags, 1.1),
                ("PRONE_V2",   (0, 90,0), 0.10, c_p0, PW["roll_seq"],               2.3, max(0.85, rgs), max(0.85, ags), 1.0),
            ]:
                ok_, mz_, mt_, rm_, sa_, h_, k_, a_, _ = run_fall(eul, z0, c0, rseq, ss, rgs, ags, rr, ra, rsc=rsc)
                f_map[flbl] = (ok_, mz_, mt_, rm_, sa_, h_, k_, a_)
            fc = sum(1 for v in f_map.values() if v[0])
            if best_f is None or fc > best_f[0]:
                best_f = (fc, rgs, ags, f_map)
            if fc == 4:
                break
    # Note if SUPINE failed for all gains
    wc, wgs, wf, nom = best_w
    if best_f is not None:
        fc, rgs, ags, fmap = best_f
        ff = [k for k,v in fmap.items() if not v[0]]
        mx_sat = max(v[4] for v in fmap.values())
        mx_rms = max(v[3] for v in fmap.values())
        print(f"  {lbl:16s} {tot:.3f}kg ({pct:+5.1f}%) | WALK {wc}/6 @gs={wgs:.2f} (X={nom[0]}m p={nom[1]}° rms={nom[2]}% fail={wf}) | FALL {fc}/4 @rgs={rgs:.2f}/ags={ags:.2f} (rms={mx_rms}% sat={mx_sat}% fail={ff})", flush=True)
        summary.append(dict(label=lbl, mass_kg=round(tot,3), pct=round(pct,1), walk=f"{wc}/6", walk_gs=wgs, walk_fails=wf, walk_nom=nom,
                            fall=f"{fc}/4", rise_gs=rgs, arm_gs=ags, fall_fails=ff, fall_worst_rms=mx_rms, fall_worst_sat=mx_sat))
    else:
        print(f"  {lbl:16s} {tot:.3f}kg ({pct:+5.1f}%) | WALK {wc}/6 @gs={wgs:.2f} (X={nom[0]}m p={nom[1]}° rms={nom[2]}% fail={wf}) | FALL 0/4 (SUPINE failed even @rgs=1.80!)", flush=True)
        summary.append(dict(label=lbl, mass_kg=round(tot,3), pct=round(pct,1), walk=f"{wc}/6", walk_gs=wgs, walk_fails=wf, walk_nom=nom,
                            fall="0/4", rise_gs=None, arm_gs=None, fall_fails=["ALL"]))

# Save combined compensated results!
out = DIR6 / "V2_WEIGHT_HEADROOM_COMPENSATED.json"
out.write_text(json.dumps({"baseline_kg": round(BASE_KG, 4), "note": "Same torque caps (FT7125M=2.30, DEAO=1.84, hip_roll=2.29, MG996R=0.92 Nm). Zero RL training.", "results": summary}, indent=2))
print(f"\nDone in {time.time()-t0:.1f}s -> {out.name}")
