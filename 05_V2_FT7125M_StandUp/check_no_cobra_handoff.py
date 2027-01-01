"""Fast NO-COBRA test (hp strictly <= -25°!) starting straight from HANDS-AND-KNEES / PRONE
to find the EXACT minimum arm torque & exact motion needed to tilt torso from +70° -> +10° onto flat soles!
Uses fast Q1_V2_physics_only.xml (<15s total!)."""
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

def patch(hp_l=105, kp_l=132, ap_l=60, sp_lo=-155, arm_t=0.92, hp_t=2.08, kp_t=2.71, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
    p("L_shoulder_pitch", sp_lo, 55, arm_t); p("R_shoulder_pitch", -55, -sp_lo, arm_t)
    p("L_shoulder_roll", 3, 95, arm_t); p("R_shoulder_roll", -95, -3, arm_t)
    p("L_elbow_pitch", -54.4, 120, arm_t); p("R_elbow_pitch", -120, 54.4, arm_t)

def v2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

# Proven IMU deep-squat rise (kp=115 -> 0)
CURVE = [(115,-64,12.8,-55,4),(100,-50,10,-50,0),(80,-40,8,-40,0),(60,-32,6.4,-30,2),(40,-15,3,-25,0),(20,-7,1.4,-15,2),(0,0,0,0,0)]

def run_trial(params, n_wp=3, arm_t=0.92, full_imu=True, details=False):
    c0 = v2c([0, 2, 0, 0, -55, 22, 65])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(60): mujoco.mj_step(m, d)

    prev = c0.copy()
    pk = np.zeros(m.nu)
    for wi in range(n_wp):
        w = params[wi*8:(wi+1)*8]
        dur = float(np.clip(w[0], 0.30, 1.3))
        tgt = v2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d)
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()

    # Check squat pose BEFORE IMU riser — HARD PENALTY if pelvis < 110mm (NO cobra!)
    hz = float(d.xpos[1,2]); hup = float(d.xmat[1,8]); htilt = math.degrees(math.acos(np.clip(hup,-1,1)))
    dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
    # Compute base-only Z vs head Z: we want Z>=140mm AND head above pelvis!
    base_up = hz * 1000.0
    score = (hup * 8.0) + (min(hz, 0.21) * 20.0) - max(0.0, 0.135 - hz) * 60.0 - abs(dx - 8.0) * 0.02

    # Test handing off to IMU(ap+hp) deep-squat rise!
    for kp1, hp1, hr1, ap1, th1 in CURVE:
        c_prev = d.ctrl.copy()
        sp1 = -min(115.0, kp1 * 0.9); ep1 = max(15.0, 86.0 - kp1 * 0.55)
        c_tgt = v2c([hp1, hr1, kp1, ap1, sp1, 12, ep1])
        ns = int(round(0.65 / dt))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3 - 2*a)
            cmd = c_prev + (c_tgt - c_prev) * s
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            corr = 0.85 * (pitch - math.radians(th1)) + 0.10 * float(d.qvel[4])
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
            cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.35 * corr, -0.20, 0.20)
            cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.35 * corr, -0.20, 0.20)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d)
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    passed = (ez > 250 and et < 12)
    if passed: score += 20.0
    if details:
        return dict(score=score, passed=passed, hz=base_up, htilt=htilt, hdx=dx, ez=ez, et=et,
                    peaks={n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]),1) for n in NAMES if n.startswith("L_")})
    return score

def solve(label, arm_t, hp_l=105, kp_l=132, ap_l=60, n_iters=12, pop=28, seed=3):
    patch(hp_l=hp_l, kp_l=kp_l, ap_l=ap_l, sp_lo=-155, arm_t=arm_t)
    # 3 waypoints with STRICT hp <= -25° so cobra backbend is IMPOSSIBLE!
    init = [
        [0.6, -65, 10, 110, -40, -55, 22, 70],
        [0.7, -95, 14, 128, -55, -105, 16, 80],
        [0.7, -75, 14, 120, -55, -135, 14, 30],
    ]
    lo = np.tile([0.30, -hp_l, -4,  40, -ap_l, -155,  5, -54], 3)
    hi = np.tile([1.30,  -25,  20, kp_l,   0,   35,  70, 115], 3)
    mu = np.clip(np.concatenate(init).astype(float), lo, hi)
    sd = np.tile([0.20, 18, 5, 20, 12, 32, 12, 28], 3).astype(float)
    rng = np.random.default_rng(seed)
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), lo, hi); cand[0] = best_p
        sc = np.array([run_trial(c, 3, arm_t) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:5]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (hi - lo) * 0.03)
        if it in (0, 5, n_iters - 1):
            r = run_trial(best_p, 3, arm_t, details=True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) pass={r['passed']} hZ={r['hz']:5.1f} hTilt={r['htilt']:4.1f}° dx={r['hdx']:+5.1f} ez={r['ez']:5.1f} et={r['et']:4.1f}°", flush=True)
            if r["passed"]: break
    r = run_trial(best_p, 3, arm_t, details=True); r["params"] = best_p.tolist(); r["arm_t"] = arm_t
    print(f"==> {label}: pass={r['passed']} hZ={r['hz']:.1f} hTilt={r['htilt']:.1f}° dx={r['hdx']:+.1f} | peaks={r['peaks']}", flush=True)
    return r

out = {}
for lbl, at, sd in [("NoCobra_0.92Nm", 0.92, 5), ("NoCobra_1.80Nm", 1.80, 12), ("NoCobra_3.00Nm", 3.00, 19)]:
    out[lbl] = solve(lbl, at, n_iters=10, pop=26, seed=sd)
(DIR / "nocobra_results.json").write_text(json.dumps(out, indent=2))
