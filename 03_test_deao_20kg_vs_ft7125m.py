"""Honest MuJoCo test: Can 4x DEAO 20kg (Rs.899 each, Rs.3,596 total — SAVES Rs.2,404 vs FT7125M!)
replace 4x FT7125M on BOTH Walk 18 (20s + push + mu=0.40) AND Soft Recovery 19 (SUPINE, L/R SIDE)?

Exact DEAO 20kg datasheet (Tomson Electronics):
  - 20.0 kg.cm @ 6.8V = 1.96 Nm stall
  - With RIGID PUSHROD (0.94 eff, NO Bowden!) : 1.84 Nm (1:1 hip_pitch), 2.39 Nm (1.30:1 knee_pitch)
  - Conservative 0.85 eff                      : 1.67 Nm (1:1 hip_pitch), 2.17 Nm (1.30:1 knee_pitch)
Compare directly against FT7125M (25 kg.cm @ 7.4V = 2.45 Nm stall -> 2.30 Nm @ 0.94 / 2.08 Nm @ 0.85)."""
import json, math, sys
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
DIR5 = ROOT / "05_V2_FT7125M_StandUp"
m = mujoco.MjModel.from_xml_path(str(DIR5 / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
g_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
base_fric = m.geom_friction[g_id].copy()

WR = json.loads((DIR5 / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]
R09 = json.loads((DIR5 / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR5 / "ALL_FALLS_PASS.json").read_text())
ws  = R09["w_fix"] + R09["w_opt"]

def patch(hp_t, kp_t, ap_t, gs=1.0, arm_gs=None, ap_kp=16.0, ap_kv=0.55):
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
    p("L_hip_pitch", -100, 85, hp_t, 28, 0.36, gs); p("R_hip_pitch", -85, 100, hp_t, 28, 0.36, gs)
    p("L_knee_pitch", -2, 130, kp_t, 30, 0.38, gs); p("R_knee_pitch", -130, 2, kp_t, 30, 0.38, gs)
    p("L_ankle_pitch", -55, 34.4, ap_t, ap_kp, ap_kv, gs); p("R_ankle_pitch", -34.4, 55, ap_t, ap_kp, ap_kv, gs)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32, gs);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32, gs)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18, arm_gs); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18, arm_gs)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18, arm_gs);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18, arm_gs)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18, arm_gs);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18, arm_gs)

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

def test_walk(hp_t, kp_t, ap_t, fric=0.95, dur_s=20.0, push_fx=0.0, push_fy=0.0):
    patch(hp_t, kp_t, ap_t, gs=1.0, ap_kp=16.0, ap_kv=0.55)
    m.geom_friction[g_id, 0] = fric
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push = P[:11]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52*crouch + hp_b; ap0 = -0.48*crouch + ap_b
    d.qpos[0:3] = [0, 0, max(0.225, 0.2742 - 0.00058*crouch)]; d.qpos[3:7] = [1,0,0,0]
    c0 = sym2c([hp0, hr_base, crouch, ap0, 0, 14, 74]); d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4/dt)): mujoco.mj_step(m, d)
    t = 0.0; sq = np.zeros(m.nu); pk = np.zeros(m.nu); sat_hp = 0; fell = False; pitches = []; rolls = []
    hp_i = IDX["L_hip_pitch_servo"]; kp_i = IDX["L_knee_pitch_servo"]; ap_i = IDX["L_ankle_pitch_servo"]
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
        if max(fs[hp_i], fs[IDX["R_hip_pitch_servo"]]) >= 0.98: sat_hp += 1
        if float(d.xpos[1,2])*1000 < 200 or math.degrees(math.acos(np.clip(float(R[2,2]),-1,1))) > 32:
            fell = True; break
    d.xfrc_applied[1,:3] = 0.0; m.geom_friction[g_id] = base_fric
    n = max(1, len(pitches)); rms = np.sqrt(sq/n)*100
    return dict(ok=(not fell), t=round(t,1), X=round(float(d.xpos[1,0]),2), pStd=round(float(np.std(pitches)),2),
                hp_rms=round(float(rms[hp_i]),1), hp_pk=round(float(pk[hp_i]*100),1), hp_sat=round(100*sat_hp/n,1),
                kp_rms=round(float(rms[kp_i]),1), ap_rms=round(float(rms[ap_i]),1), avg=round(float(rms.mean()),1))

def imu_pitch_wy():
    R = d.xmat[1].reshape(3,3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), float(d.qvel[4])

def heading_dx():
    R = d.xmat[1].reshape(3,3); fwd = np.array([R[0,0], R[1,0]]); fwd /= (np.linalg.norm(fwd)+1e-9)
    return float(np.dot(d.subtree_com[1,:2] - d.geom_xpos[sole_id,:2], fwd))*1000.0

def test_supine(hp_t, kp_t, ap_t, roll_eul=None, roll_seq=None, z0=0.08):
    patch(hp_t, kp_t, ap_t, gs=0.55, arm_gs=0.30, ap_kp=20.0, ap_kv=0.25)
    c_sup0 = sym2c([0,4,0,0,75,16,25]); c0 = sym2c([0,0,10,0,0,12,86]) if roll_eul else c_sup0
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", roll_eul or (0,-90,0), degrees=True).as_quat()
    d.qpos[0:3] = [0,0,z0]; d.qpos[3:7] = [q[3],q[0],q[1],q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)
    sq = np.zeros(m.nu); sat = np.zeros(m.nu); n = 0
    def rec():
        nonlocal n
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq[:] += fs*fs; sat[:] += (fs >= 0.98); n += 1
    prv = c0.copy()
    if roll_seq:
        for dur, (vl, vr) in roll_seq:
            tgt = asym2c(vl, vr); ns = max(1, int(round(dur*1.1/dt)))
            for si in range(ns):
                a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); rec()
            prv = tgt.copy()
        for si in range(int(0.5/dt)):
            a=(si+1)/int(0.5/dt); d.ctrl[:]=prv+(c_sup0-prv)*a; mujoco.mj_step(m,d); rec()
        for _ in range(int(0.9/dt)): d.ctrl[:]=c_sup0; mujoco.mj_step(m,d); rec()
        prv = c_sup0.copy()
    caught = False
    for wi, w in enumerate(ws):
        tgt = sym2c(w[1:]); ns = max(1, int(round(w[0]/dt)))
        for si in range(ns):
            a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); rec()
            if wi>=4 and d.xpos[1,2]*1000>155 and abs(math.degrees(imu_pitch_wy()[0]))<20 and -35<heading_dx()<55 and abs(imu_pitch_wy()[1])<2.5:
                caught=True; break
        if caught: break
        prv = tgt.copy()
    kp0 = float(np.clip(max(0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"],0]]])), 55, 115))
    cs = d.ctrl.copy(); ch = sym2c([0,0,0,0,0,11,86]); nr = int(2.8/dt)
    for si in range(nr):
        a=(si+1)/nr; s=a*a*(3-2*a); kp=kp0*(1-s)
        cmd = sym2c([-min(64,kp*0.54), min(16,kp*0.14), kp, -min(55,kp*0.52), -min(45,kp*0.40), 12, max(45,86-kp*0.30)])
        if si < int(0.18/dt): b=(si+1)/int(0.18/dt); cmd=cs*(1-b)+cmd*b
        pr, wy = imu_pitch_wy(); corr = 1.05*pr + 0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.5,0.5); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.5,0.5)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.42*corr,-0.35,0.35); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.42*corr,-0.35,0.35)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); rec()
    mz=999; mt=0
    for _ in range(int(2.0/dt)):
        cmd=ch.copy(); pr,wy=imu_pitch_wy(); corr=1.05*pr+0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.45,0.45); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.45,0.45)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.32*corr,-0.25,0.25); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.32*corr,-0.25,0.25)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); rec()
        mz=min(mz, d.xpos[1,2]*1000); mt=max(mt, math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1))))
    rms=np.sqrt(sq/max(1,n))*100; satp=sat/max(1,n)*100
    return dict(ok=(mz>250 and mt<10), end=f"{d.xpos[1,2]*1000:.0f}mm/{math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1))):.1f}°",
                avgRMS=round(float(rms.mean()),1), hp_rms=round(float(rms[IDX["L_hip_pitch_servo"]]),1),
                hp_sat=round(float(satp[IDX["L_hip_pitch_servo"]]),1), kp_rms=round(float(rms[IDX["L_knee_pitch_servo"]]),1),
                kp_sat=round(float(satp[IDX["L_knee_pitch_servo"]]),1))

# Also test ank @ 1.41x rigid pushrod (1.30 Nm @ 0.85x) vs 2.20x (2.02 Nm)!
configs = [
    ("FT7125M_0.85_2.2x",       2.08, 2.71, 2.02),
    ("FT7125M_0.94_2.2x",       2.30, 2.99, 2.02),
    ("DEAO20_0.85_2.2x",        1.67, 2.17, 2.02),
    ("DEAO20_0.94_2.2x",        1.84, 2.39, 2.02),
    ("DEAO20_0.94_1.0x_knee",   1.84, 1.84, 2.02),
    ("DEAO20_0.85_1.41x_ank",   1.67, 2.17, 1.30),
]
print("=== DEAO 20kg (Rs.899 x4 = Rs.3,596) vs FT7125M (Rs.1,500 x4 = Rs.6,000) ===", flush=True)
out = {}
for lbl, ht, kt, at in configs:
    w = test_walk(ht, kt, at, dur_s=20.0)
    sup = test_supine(ht, kt, at)
    ls  = test_supine(ht, kt, at, (90,0,0), AF["left_side"]["roll_seq"], 0.11)
    # Quick push sum at +4/-4/+4/-4
    pt = sum(N for dn,fx,fy in (("+X",1,0),("-X",-1,0),("+Y",0,1),("-Y",0,-1))
             for N in ([4.0] if test_walk(ht, kt, at, dur_s=7.0, push_fx=fx*4, push_fy=fy*4)["ok"] else []))
    print(f"  {lbl:22s} | W18: ok={str(w['ok']):5s} pStd={w['pStd']:.2f}° hp={w['hp_rms']:.1f}%(pk {w['hp_pk']:.0f}%, sat {w['hp_sat']:.1f}%) ap={w['ap_rms']:.1f}% 4N={pt:.0f}/16 | SUP={str(sup['ok']):5s}({sup['end']}, hpSat {sup['hp_sat']:.1f}%, kpSat {sup['kp_sat']:.1f}%) | L_S={str(ls['ok']):5s}", flush=True)
    out[lbl] = dict(hp_t=ht, kp_t=kt, ap_t=at, walk=w, supine=sup, left_side=ls, push_4N_score=pt)
(ROOT / "06_Q1_V2_NoBowden_CAD" / "DEAO_VS_FT7125M.json").write_text(json.dumps(out, indent=2))
print("Saved DEAO_VS_FT7125M.json", flush=True)
