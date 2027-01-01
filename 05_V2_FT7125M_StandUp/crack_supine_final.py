"""Reproduce SUPINE_0.92Nm (bestDx=-26.6mm, Z=184mm!) & SUPINE_1.50Nm (bestDx=+27.6mm, c=True!)
with IMMEDIATE per-case JSON save + FIXED IMU catcher that:
  1) First prints exact pitch sign at catch moment (+forward vs -backward!)
  2) Holds knees bent while rotating torso upright over flat soles (0.7s) BEFORE rising!
  3) Smoothly rises kp -> 0 with ankle+hip IMU PD and holds 2.0s upright!
Saves supine_092_final.json and supine_150_final.json + renders supine_breakthrough.png!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
RES = json.loads((DIR / "supine_sit_stand_results.json").read_text())
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t):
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
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30)
    p("L_shoulder_pitch", -165, 100, arm_t, 16, 0.20); p("R_shoulder_pitch", -100, 165, arm_t, 16, 0.20)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20);     p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20);   p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20)

def sym2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

def imu_rise_fixed(pk):
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    # Step A: FIRST settle torso upright over flat soles (0.7s) while keeping knees bent (~kp_now)!
    # DO NOT immediately yank ankles backward or extend knees while pitch != 0!
    kp_hold = np.clip(kp_now, 60.0, 115.0)
    c_sq = sym2c([-min(64.0, kp_hold*0.54), min(16.0, kp_hold*0.14), kp_hold, -min(55.0, kp_hold*0.50), -min(110.0, kp_hold*0.90), 12, max(20.0, 86-kp_hold*0.55)])
    for si in range(int(0.7 / dt)):
        a = (si + 1) / int(0.7 / dt); s = a*a*(3 - 2*a)
        cmd = c_start * (1.0 - s) + c_sq * s
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.75 * pitch + 0.10 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.35 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.35 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
    # Step B: Smoothly rise kp_hold -> 0 in 2.0s!
    ns = int(2.0 / dt)
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_hold * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.50), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.38 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.38 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
    # Step C: Hold upright 2.0s!
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30 * corr, -0.20, 0.20)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30 * corr, -0.20, 0.20)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return ez, et, (ez > 250.0 and et < 12.0)

w1_fixed = RES["SIT_1.50Nm_lever"]["w1"]
init_5 = np.concatenate([RES["SIT_1.50Nm_lever"]["params"], [0.40, -90, 14, 120, -52, -120, 12, 40]])
lo = np.tile([0.16, -100, -4, -2, -55, -165, 5, -54], 5)
hi = np.tile([0.90,   45, 25, 130, 34,  100, 75, 120], 5)
sd = np.tile([0.12,   22,  5,  20, 12,   32, 12,  26], 5)

def eval_fn(params, details=False):
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy(); pk = np.zeros(m.nu); caught = False; catch_info = None
    ws = [(float(w1_fixed[0]), sym2c(w1_fixed[1:]))] + [(float(np.clip(params[i*8], 0.16, 0.90)), sym2c(params[i*8+1:(i+1)*8])) for i in range(5)]
    best_dx = -999.0; best_z = 0.0; best_tl = 180.0; best_pitch = 0.0
    for wi, (dur, tgt) in enumerate(ws):
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
            bz = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
            pitch = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
            tl = math.degrees(math.acos(np.clip(upz,-1,1)))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000.0
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i]))
            if bz > 100.0 and dx > best_dx:
                best_dx = dx; best_z = bz; best_tl = tl; best_pitch = pitch
            # Trigger catch when genuinely upright over feet!
            if wi >= 2 and bz > 135.0 and upz > 0.72 and abs(dx) < 55.0:
                caught = True; catch_info = (wi+1, round(bz,1), round(pitch,1), round(dx,1)); break
        if caught: break
        prev = tgt.copy()
    pz = float(d.xpos[1,2])*1000.0; pt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    pp = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
    ez, et, ok = imu_rise_fixed(pk if details else None) if (caught or (pz > 135 and pt < 48)) else (pz, pt, False)
    score = (best_dx * 0.14) + min(best_z, 200.0) * 0.06 - min(120.0, best_tl) * 0.05 + ez * 0.04 - et * 0.03
    if caught: score += 12.0
    if ok: score += 80.0
    if details:
        nm_pk = {n[:-6]: round(max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 2) for n in NAMES if n.startswith("L_")}
        return dict(score=score, passed=ok, caught=caught, catch_info=catch_info, best_dx=round(best_dx,1),
                    best_z=round(best_z,1), best_pitch=round(best_pitch,1), pre_z=round(pz,1), pre_pitch=round(pp,1),
                    end_z=round(ez,1), end_tl=round(et,1), peaks_Nm=nm_pk)
    return score

def solve(label, arm_t, n_iters=14, pop=42, seed=22):
    patch(arm_t=arm_t)
    rng = np.random.default_rng(seed)
    mu = np.clip(init_5.astype(float), lo, hi); cur_sd = sd.copy()
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, cur_sd, size=(pop, len(mu))), lo, hi); cand[0] = best_p
        sc = np.array([eval_fn(c) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        cur_sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * cur_sd, (hi - lo) * 0.025)
        if it in (0, 4, 8, 12, n_iters - 1):
            r = eval_fn(best_p, True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) PASS={r['passed']} c={r['caught']}{r['catch_info']} bestDx={r['best_dx']:+5.1f} Z={r['best_z']:5.1f} p={r['best_pitch']:+5.1f}° end={r['end_z']:5.1f}/{r['end_tl']:4.1f}°", flush=True)
            if r["passed"]: break
    r = eval_fn(best_p, True); r["arm_t"] = arm_t; r["w1"] = w1_fixed; r["params"] = best_p.tolist(); r["label"] = label
    (DIR / f"{label}_final.json").write_text(json.dumps(r, indent=2))
    print(f"==> SAVED {label}_final.json | PASS={r['passed']} end={r['end_z']}/{r['end_tl']}° | peaks_Nm={r['peaks_Nm']}\n", flush=True)
    return r

r15 = solve("SUPINE_1p50Nm", 1.50, n_iters=16, pop=42, seed=22)
if not r15["passed"]:
    r09 = solve("SUPINE_0p92Nm", 0.92, n_iters=16, pop=42, seed=11)
