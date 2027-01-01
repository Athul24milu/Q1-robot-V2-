"""Fix PRONE -> SUPINE roll specifically for Q1_V2_NoBowden.xml (2x FT7125M hip + 4x DEAO 20kg knee/ankle!)
and verify ALL 4/4 falls (SUPINE, LEFT_SIDE, RIGHT_SIDE, PRONE) PASS standing 273mm / <1°!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D5 = ROOT / "05_V2_FT7125M_StandUp"
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
AF = json.loads((D5 / "ALL_FALLS_PASS.json").read_text())
R09 = json.loads((D5 / "SUPINE_092_SOFT.json").read_text())
ws = R09["w_fix"] + R09["w_opt"]

m = mujoco.MjModel.from_xml_path(str(D6 / "Q1_V2_NoBowden.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(gs=1.0, arm_gs=None, ap_kp=20.0, ap_kv=0.25):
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
    p("L_shoulder_pitch", -165, 100, 0.92, 16, 0.20, arm_gs); p("R_shoulder_pitch", -100, 165, 0.92, 16, 0.20, arm_gs)
    p("L_shoulder_roll", 3, 110, 0.92, 16, 0.20, arm_gs); p("R_shoulder_roll", -110, -3, 0.92, 16, 0.20, arm_gs)
    p("L_elbow_pitch", -54.4, 120, 0.92, 16, 0.20, arm_gs); p("R_elbow_pitch", -120, 54.4, 0.92, 16, 0.20, arm_gs)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lv, rv in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lv), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rv), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c
def sym2c(v): return asym2c(v, v)

def eval_prone_roll(seq, gs=0.85, arm_gs=0.85):
    patch(gs=gs, arm_gs=arm_gs)
    c_p0 = sym2c([0, 4, 0, 0, -55, 22, 65]); c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d); q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_p0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_p0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)
    prv = c_p0.copy()
    for dur, (vl, vr) in seq:
        tgt = asym2c(vl, vr); ns = max(1, int(round(dur/dt)))
        for si in range(ns):
            a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d)
        prv = tgt.copy()
    for si in range(int(0.5/dt)):
        a=(si+1)/int(0.5/dt); s=a*a*(3-2*a); d.ctrl[:]=prv+(c_sup0-prv)*s; mujoco.mj_step(m,d)
    for _ in range(int(0.9/dt)): d.ctrl[:]=c_sup0; mujoco.mj_step(m,d)
    R = d.xmat[1].reshape(3,3)
    return float(R[2,0]), float(R[2,2])  # want R[2,0] >= +0.95 (SUPINE!)

# Note: First check why AF['prone']['roll_seq'] got frontZ=-1.000! Try flipping roll_seq duration/signs OR checking roll to side -> supine!
print("Testing AF prone roll variations (gains, speed, arm_gs):")
for gs in (0.7, 1.0):
    for scale in (0.65, 0.80, 0.90, 1.0, 1.15, 1.35):
        s_mod = [(dur*scale, pair) for dur, pair in AF["prone"]["roll_seq"]]
        fz, r22 = eval_prone_roll(s_mod, gs=gs, arm_gs=gs)
        if fz > 0.2:
            print(f"  HIT! gs={gs} scale={scale}: frontZ={fz:+.3f} R22={r22:+.3f}")
# If not, run a 6-second clean physics-based roll search (push R arm out as pivot, tuck L arm, bend R knee & swing L leg over!)
fz0, _ = eval_prone_roll(AF["prone"]["roll_seq"], gs=1.0, arm_gs=1.0)
print(f"Baseline AF prone: frontZ={fz0:+.3f}")
if fz0 < 0.90:
    print("Running fast 15s asymmetric PRONE->SUPINE roll search (2x FT7125M + 4x DEAO 20kg)...")
    rng = np.random.default_rng(7)
    def rand_seq():
        return [
            (float(rng.uniform(0.35, 0.75)),
             ([float(rng.uniform(-60,15)), float(rng.uniform(-8,20)), float(rng.uniform(0,25)), float(rng.uniform(-25,15)),
               float(rng.uniform(-120,30)), float(rng.uniform(5,45)), float(rng.uniform(20,100))],
              [float(rng.uniform(-60,15)), float(rng.uniform(-5,25)), float(rng.uniform(60,125)), float(rng.uniform(-35,15)),
               float(rng.uniform(-155,-40)), float(rng.uniform(45,105)), float(rng.uniform(20,95))])),
            (float(rng.uniform(0.35, 0.75)),
             ([float(rng.uniform(-40,30)), float(rng.uniform(-8,22)), float(rng.uniform(0,55)), float(rng.uniform(-25,20)),
               float(rng.uniform(20,95)), float(rng.uniform(10,55)), float(rng.uniform(0,90))],
              [float(rng.uniform(-75,0)), float(rng.uniform(5,25)), float(rng.uniform(50,125)), float(rng.uniform(-30,20)),
               float(rng.uniform(-160,-60)), float(rng.uniform(55,108)), float(rng.uniform(20,100))])),
            (float(rng.uniform(0.35, 0.70)),
             ([float(rng.uniform(-20,35)), float(rng.uniform(-6,20)), float(rng.uniform(0,45)), float(rng.uniform(-25,25)),
               float(rng.uniform(40,98)), float(rng.uniform(8,40)), float(rng.uniform(-20,40))],
              [float(rng.uniform(-55,20)), float(rng.uniform(-6,22)), float(rng.uniform(0,50)), float(rng.uniform(-25,30)),
               float(rng.uniform(40,98)), float(rng.uniform(8,40)), float(rng.uniform(-20,40))])),
        ]
    # Also seed straight deterministic human-like roll + 240 mutated trials!
    seeds = [
        [(0.55, ([-10, 0, 5, 0, -90, 12, 10], [-45, 22, 115, -25, -155, 85, 70])),
         (0.55, ([15, 0, 15, 0, 75, 20, 20],  [-55, 25, 115, -20, -155, 95, 80])),
         (0.50, ([0, 4, 0, 0, 75, 16, 25],    [0, 4, 0, 0, 75, 16, 25]))],
        [(0.60, ([-25, 0, 0, 0, 85, 12, 0],   [-50, 24, 120, -30, -150, 90, 80])),
         (0.60, ([25, 0, 30, 0, 85, 18, 0],   [-60, 24, 120, -25, -150, 100, 90])),
         (0.50, ([0, 4, 0, 0, 75, 16, 25],    [0, 4, 0, 0, 75, 16, 25]))],
    ] + [AF["prone"]["roll_seq"]]
    best = (-2.0, None, 1.0)
    # Also mutate AF['prone']['roll_seq']!
    def mutate(seq, sig=14.0):
        out = []
        for dur, (vl, vr) in seq:
            out.append((float(np.clip(dur + rng.normal(0, 0.08), 0.25, 0.90)),
                        ([float(x + rng.normal(0, sig)) for x in vl],
                         [float(x + rng.normal(0, sig)) for x in vr])))
        return out
    t0 = time.time()
    for s in seeds:
        fz, _ = eval_prone_roll(s, gs=0.85, arm_gs=0.85)
        if fz > best[0]: best = (fz, s, 0.85)
    for k in range(320):
        if best[0] >= 0.98: break
        cand = mutate(best[1], sig=18.0 if k % 3 else 8.0) if (k % 2 == 0 and best[0] > -0.8) else rand_seq()
        fz, _ = eval_prone_roll(cand, gs=0.85, arm_gs=0.85)
        if fz > best[0]:
            best = (fz, cand, 0.85)
            print(f"  [{k:3d}] new best frontZ={fz:+.3f} ({time.time()-t0:.1f}s)", flush=True)
    # Verify full PRONE -> SUPINE -> STAND!
    if best[0] >= 0.85:
        print(f"  Testing FULL STAND-UP from best PRONE roll (frontZ={best[0]:+.3f})...")
        def full_prone(seq, rgs=0.85):
            patch(gs=rgs, arm_gs=rgs)
            c_p0 = sym2c([0, 4, 0, 0, -55, 22, 65]); c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
            mujoco.mj_resetData(m, d); q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
            d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_p0
            for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_p0[i]
            mujoco.mj_forward(m, d)
            for _ in range(80): mujoco.mj_step(m, d)
            sq = np.zeros(m.nu); sat = np.zeros(m.nu); n = 0
            def rec():
                nonlocal n
                fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
                sq[:] += fs*fs; sat[:] += (fs >= 0.98); n += 1
            prv = c_p0.copy()
            for dur, (vl, vr) in seq:
                tgt = asym2c(vl, vr); ns = max(1, int(round(dur/dt)))
                for si in range(ns): a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); rec()
                prv = tgt.copy()
            for si in range(int(0.5/dt)): a=(si+1)/int(0.5/dt); s=a*a*(3-2*a); d.ctrl[:]=prv+(c_sup0-prv)*s; mujoco.mj_step(m,d); rec()
            for _ in range(int(0.9/dt)): d.ctrl[:]=c_sup0; mujoco.mj_step(m,d); rec()
            prv = c_sup0.copy()
            patch(gs=0.55, arm_gs=0.30)
            def ipw():
                R = d.xmat[1].reshape(3,3)
                return math.atan2(-float(R[2,0]), float(R[2,2])), float(d.qvel[4])
            def hdx():
                R = d.xmat[1].reshape(3,3); f = np.array([R[0,0], R[1,0]]); f /= (np.linalg.norm(f)+1e-9)
                return float(np.dot(d.subtree_com[1,:2] - d.geom_xpos[sole_id,:2], f))*1000.0
            caught = False
            for wi, w in enumerate(ws):
                tgt = sym2c(w[1:]); ns = max(1, int(round(w[0]/dt)))
                for si in range(ns):
                    a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; mujoco.mj_step(m,d); rec()
                    if wi>=4 and d.xpos[1,2]*1000>155 and abs(math.degrees(ipw()[0]))<20 and -35<hdx()<55 and abs(ipw()[1])<2.5:
                        caught=True; break
                if caught: break
                prv = tgt.copy()
            kp0 = float(np.clip(max(0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"],0]]])), 55, 115))
            cs = d.ctrl.copy(); ch = sym2c([0,0,0,0,0,11,86]); nr = int(2.8/dt)
            for si in range(nr):
                a=(si+1)/nr; s=a*a*(3-2*a); kp=kp0*(1-s)
                cmd = sym2c([-min(64,kp*0.54), min(16,kp*0.14), kp, -min(55,kp*0.52), -min(45,kp*0.40), 12, max(45,86-kp*0.30)])
                if si < int(0.18/dt): b=(si+1)/int(0.18/dt); cmd=cs*(1-b)+cmd*b
                pr, wy = ipw(); corr = 1.05*pr + 0.14*wy
                cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.5,0.5); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.5,0.5)
                cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.42*corr,-0.35,0.35); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.42*corr,-0.35,0.35)
                d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); rec()
            mz=999.0; mt=0.0
            for _ in range(int(2.2/dt)):
                cmd = ch.copy(); pr, wy = ipw(); corr = 1.05*pr + 0.14*wy
                cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.45,0.45); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.45,0.45)
                cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.32*corr,-0.25,0.25); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.32*corr,-0.25,0.25)
                d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); mujoco.mj_step(m,d); rec()
                bz=float(d.xpos[1,2])*1000; tilt=math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
                mz=min(mz,bz); mt=max(mt,tilt)
            rms = np.sqrt(sq/max(1,n))*100; satp = 100*sat/max(1,n)
            return dict(ok=bool(mz>250 and mt<10), minZ=round(mz,1), maxTilt=round(mt,2),
                        avgRMS=round(float(rms.mean()),1), maxSat=round(float(satp.max()),1),
                        hpRMS=round(float(rms[IDX['L_hip_pitch_servo']]),1), kpRMS=round(float(rms[IDX['L_knee_pitch_servo']]),1))
        res_p = full_prone(best[1], rgs=0.85)
        print(f"  FULL PRONE RESULT: {res_p}")
        (D6 / "V2_NOBOWDEN_PRONE_WINNER.json").write_text(json.dumps({"roll_seq": best[1], "roll_frontZ": round(best[0],3), "roll_gs": 0.85, "result": res_p}, indent=2))
    else:
        print(f"  No hit >= 0.85 yet (best={best[0]:+.3f})")
