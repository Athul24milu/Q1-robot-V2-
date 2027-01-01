"""Verify Walk 18 (20s + mu=0.40 + push) AND ALL 4 FALLS (SUPINE, LEFT_SIDE, RIGHT_SIDE, PRONE)
using the EXACT Q1_V2_NoBowden.xml drivetrain (2x FT7125M hip + 4x DEAO 20kg knee/ankle + 8x MG996R)!
Uses exact 07_PRONE timing (c_p0, z0=0.10, settle_s=2.3s) and soft recovery 19 gains."""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
DIR5 = ROOT / "tests_data"
DIR6 = ROOT
R09 = json.loads((DIR5 / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR5 / "ALL_FALLS_PASS.json").read_text())
WR  = json.loads((DIR5 / "WALK_V2_RESULTS.json").read_text())
P   = WR["params"]
ws  = R09["w_fix"] + R09["w_opt"]

m = mujoco.MjModel.from_xml_path(str(DIR6 / "Q1_V2_NoBowden.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
base_fric = m.geom_friction[g_id].copy()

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

def smooth_bell(ph01, duty):
    return 0.0 if (ph01 < 0 or ph01 > duty) else 0.5*(1 - math.cos(2*math.pi*ph01/duty))

def imu_pitch_wy():
    R = d.xmat[1].reshape(3,3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), float(d.qvel[4])

def heading_dx():
    R = d.xmat[1].reshape(3,3); fwd = np.array([R[0,0], R[1,0]]); fwd /= (np.linalg.norm(fwd)+1e-9)
    return float(np.dot(d.subtree_com[1,:2] - d.geom_xpos[sole_id,:2], fwd))*1000.0

def run_walk(fric=0.95, dur_s=20.0, push_fx=0.0, push_fy=0.0):
    patch_gains(gs=1.0, ap_kp=16.0, ap_kv=0.55)
    m.geom_friction[g_id, 0] = fric
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = P[:11]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52*crouch + hp_b; ap0 = -0.48*crouch + ap_b
    d.qpos[0:3] = [0, 0, max(0.225, 0.2742 - 0.00058*crouch)]; d.qpos[3:7] = [1,0,0,0]
    c0 = sym2c([hp0, hr_base, crouch, ap0, 0, 14, 74]); d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4/dt)): mujoco.mj_step(m, d)
    t = 0.0; sq = np.zeros(m.nu); pk = np.zeros(m.nu); fell = False; pitches = []; rolls = []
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
        sq += fs*fs; pk = np.maximum(pk, fs)
        if float(d.xpos[1,2])*1000 < 200 or math.degrees(math.acos(np.clip(float(R[2,2]),-1,1))) > 32:
            fell = True; break
    d.xfrc_applied[1,:3] = 0.0; m.geom_friction[g_id] = base_fric
    n = max(1, len(pitches)); rms = np.sqrt(sq/n)*100
    return dict(ok=bool(not fell), X=round(float(d.xpos[1,0]),2), pStd=round(float(np.std(pitches)),2),
                avgRoll=round(float(np.mean(rolls)),2), avgRMS=round(float(rms.mean()),1),
                hpRMS=round(float(rms[IDX['L_hip_pitch_servo']]),1), kpRMS=round(float(rms[IDX['L_knee_pitch_servo']]),1),
                apRMS=round(float(rms[IDX['L_ankle_pitch_servo']]),1), apPk=round(float(pk[IDX['L_ankle_pitch_servo']]*100),1))

def run_fall(name, init_euler, z0, c0, roll_seq, settle_s, gs=0.55, arm_gs=0.30, roll_gs=0.55, roll_arm_gs=0.55, rise_s=2.8, roll_scale=1.0):
    c_sup0 = sym2c([0,4,0,0,75,16,25])
    # Roll phase (use slightly firmer gain during initial prone flip if needed, else soft 0.55!)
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
    # Soft cosine rise phase (exact Recovery 19 gains!)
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
                avgRMS=round(float(rms.mean()),1), avgSat=round(float(satp.mean()),1), maxSat=round(float(satp.max()),1),
                hpRMS=round(float(rms[IDX['L_hip_pitch_servo']]),1), kpRMS=round(float(rms[IDX['L_knee_pitch_servo']]),1))

c_sup0 = sym2c([0,4,0,0,75,16,25])
c_s0   = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86])
c_p0   = sym2c([0,4,0,0,-55,22,65])

res = {"walk": {}, "falls": {}}
for lbl, fr, fx, fy in [("nom_20s", 0.95, 0, 0), ("mu_0.40", 0.40, 0, 0),
                        ("push_fwd_+4N", 0.95, 4, 0), ("push_bwd_-4N", 0.95, -4, 0),
                        ("push_lat_+6N", 0.95, 0, 6), ("push_lat_-3N", 0.95, 0, -3)]:
    r = run_walk(fric=fr, dur_s=20.0, push_fx=fx, push_fy=fy)
    res["walk"][lbl] = r
    print(f"WALK {lbl:14s}: ok={r['ok']} X={r['X']}m pStd={r['pStd']}° avgRoll={r['avgRoll']}° avgRMS={r['avgRMS']}% (hp={r['hpRMS']} kp={r['kpRMS']} ap={r['apRMS']}/{r['apPk']}%)", flush=True)

for lbl, eul, z0, c0, rseq, ss, rgs, rags, rsc in [
    ("SUPINE",     (0,-90,0), 0.08, c_sup0, None,                       0.0, 0.55, 0.30, 1.0),
    ("LEFT_SIDE",  (90, 0,0), 0.11, c_s0,   AF["left_side"]["roll_seq"],  0.9, 0.55, 0.30, 1.1),
    ("RIGHT_SIDE", (-90,0,0), 0.11, c_s0,   AF["right_side"]["roll_seq"], 0.9, 0.55, 0.30, 1.1),
    ("PRONE_soft", (0, 90,0), 0.10, c_p0,   AF["prone"]["roll_seq"],      2.3, 0.55, 0.30, 1.0),
    ("PRONE_firm", (0, 90,0), 0.10, c_p0,   AF["prone"]["roll_seq"],      2.3, 1.00, 1.00, 1.0),
]:
    r = run_fall(lbl, eul, z0, c0, rseq, ss, gs=0.55, arm_gs=0.30, roll_gs=rgs, roll_arm_gs=rags, rise_s=2.8, roll_scale=rsc)
    res["falls"][lbl] = r
    print(f"FALL {lbl:12s}: ok={r['ok']} minZ={r['minZ']}mm maxTilt={r['maxTilt']}° t={r['t_s']}s avgRMS={r['avgRMS']}% maxSat={r['maxSat']}% (hp={r['hpRMS']} kp={r['kpRMS']})", flush=True)

(DIR6 / "V2_NOBOWDEN_SIM_VERIFICATION.json").write_text(json.dumps(res, indent=2))
print("\nSaved V2_NOBOWDEN_SIM_VERIFICATION.json", flush=True)
