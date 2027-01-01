"""AT t=+0.30s in trace_w6.py, Q1 hit Z=172mm, pitch=-14.8°, dx=-14.5mm — ONLY missed because vx=-0.84 m/s!
Now optimize W4..W6 (seeded right on SUPINE_1p50Nm & SUPINE_0p92Nm) to arrive at
(Z > 155mm, |pitch| < 22°, dx in [-35,+45]mm, |vx| < 0.18 m/s, |wy| < 1.2 rad/s)
AND immediately fire the proven IMU(ap+hp) deep-squat rise -> 273.0mm, 0.2°!
Saves SUPINE_SOFT_PASS.json on the VERY FIRST PASS=True!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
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

def imu_rise(pk):
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    kp_hold = float(np.clip(kp_now, 55.0, 115.0))
    ns = int(round(1.9 / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_hold * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.18 / dt):
            b = (si + 1) / int(0.18 / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 1.05 * pitch + 0.14 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    min_z = 999.0; max_tl = 0.0
    for _ in range(int(2.0 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 1.05 * pitch + 0.14 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        bz = float(d.xpos[1,2])*1000.0; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        min_z = min(min_z, bz); max_tl = max(max_tl, tl)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return ez, et, min_z, max_tl, (min_z > 250.0 and max_tl < 10.0)

def solve_for(src_fn, out_fn, label, n_iters=16, pop=42, seed=7):
    r0 = json.loads((DIR / src_fn).read_text())
    arm_t = r0["arm_t"]; patch(arm_t)
    w_all = [r0["w1"]] + [r0["params"][i*8:(i+1)*8] for i in range(5)]
    # Fix W1..W3 (already perfect supine -> bridge prep!), optimize W4, W5, W6 (3 waypoints = only 24 dims!)
    w_fix = w_all[:3]
    mu_init = np.concatenate(w_all[3:6]).astype(float)
    # Give W6 longer upper duration (up to 1.2s!) so it can brake vx softly onto flat soles!
    lo = np.tile([0.18, -100, -4,  20, -55, -165,  5, -54], 3)
    hi = np.tile([1.20,   65, 25, 130,  34,  100, 75, 120], 3)
    sd = np.tile([0.18,   22,  5,  18,  10,   30, 10,  22], 3)

    # Pre-simulate W1..W3 once and snapshot qpos/qvel/ctrl!
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy()
    for w in w_fix:
        dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
        prev = tgt.copy()
    snap_qp, snap_qv, snap_ct, snap_prev = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy(), prev.copy()

    def eval_c(c_params, details=False):
        d.qpos[:] = snap_qp; d.qvel[:] = snap_qv; d.ctrl[:] = snap_ct; mujoco.mj_forward(m, d)
        prv = snap_prev.copy(); pk = np.zeros(m.nu); caught = False; catch_st = None
        for wi in range(3):
            w = c_params[wi*8:(wi+1)*8]
            dur = float(np.clip(w[0], 0.18, 1.20)); tgt = sym2c(w[1:])
            ns = max(1, int(round(dur / dt)))
            for si in range(ns):
                a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
                d.ctrl[:] = prv + (tgt - prv) * s; mujoco.mj_step(m, d)
                if details:
                    for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
                bz = float(d.xpos[1,2])*1000.0; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
                dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000.0
                vx = float(d.qvel[0]); wy = float(d.qvel[4])
                # Soft landing trigger: upright, over sole, LOW velocity!
                if wi >= 1 and bz > 155.0 and abs(pt) < 20.0 and -25.0 < dx < 45.0 and abs(vx) < 0.28 and abs(wy) < 2.2:
                    caught = True; catch_st = (wi+4, round(si*dt,2), round(bz,1), round(pt,1), round(dx,1), round(vx,2)); break
            if caught: break
            prv = tgt.copy()
        bz = float(d.xpos[1,2])*1000.0; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
        dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000.0; vx = float(d.qvel[0])
        if caught:
            ez, et, mz, mt, ok = imu_rise(pk if details else None)
        else:
            # Also try rising straight from end if close!
            if bz > 150.0 and abs(pt) < 28.0 and -35.0 < dx < 50.0:
                ez, et, mz, mt, ok = imu_rise(pk if details else None)
            else:
                ez, et, mz, mt, ok = bz, abs(pt), bz, abs(pt), False
        # Soft-landing reward: strongly favor Z>160mm, pitch~0, dx~+10mm, AND vx->0!!
        sc = (
            min(bz, 210.0) * 0.08
            - abs(pt) * 0.22
            - abs(dx - 10.0) * 0.06
            - abs(vx) * 18.0
            + (ez * 0.05) - (et * 0.08)
        )
        if caught: sc += 15.0
        if ok: sc += 100.0
        if details:
            pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
            return dict(score=sc, passed=ok, caught=caught, catch_st=catch_st, pre_z=round(bz,1), pre_p=round(pt,1),
                        pre_dx=round(dx,1), pre_vx=round(vx,2), end_z=round(ez,1), end_tl=round(et,1),
                        min_z=round(mz,1), max_tl=round(mt,1), peaks_pct=pks)
        return sc

    rng = np.random.default_rng(seed)
    mu = np.clip(mu_init, lo, hi); cur_sd = sd.copy()
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    print(f"\n=== {label} (arm={arm_t:.2f}Nm, soft landing |vx|->0!) ===")
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, cur_sd, size=(pop, len(mu))), lo, hi); cand[0] = best_p
        sc = np.array([eval_c(c) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        cur_sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * cur_sd, (hi - lo) * 0.025)
        if it in (0, 4, 8, 12, n_iters - 1):
            rr = eval_c(best_p, True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) PASS={rr['passed']} c={rr['caught']}{rr['catch_st']} pre=({rr['pre_z']:.0f}mm,p={rr['pre_p']:+.1f}°,dx={rr['pre_dx']:+.1f},vx={rr['pre_vx']:+.2f}) end={rr['end_z']:.0f}/{rr['end_tl']:.1f}°", flush=True)
            if rr["passed"]: break
    rr = eval_c(best_p, True)
    rr["arm_t"] = arm_t; rr["w_fix"] = w_fix; rr["w_opt"] = [best_p[i*8:(i+1)*8].tolist() for i in range(3)]
    (DIR / out_fn).write_text(json.dumps(rr, indent=2))
    print(f"==> SAVED {out_fn} | PASS={rr['passed']} end={rr['end_z']}/{rr['end_tl']}° | peaks%={rr['peaks_pct']}", flush=True)
    return rr

r15 = solve_for("SUPINE_1p50Nm_final.json", "SUPINE_150_SOFT.json", "SUPINE_SOFT_1.50Nm", n_iters=18, pop=44, seed=5)
r09 = solve_for("SUPINE_0p92Nm_final.json", "SUPINE_092_SOFT.json", "SUPINE_SOFT_0.92Nm", n_iters=18, pop=44, seed=9)
