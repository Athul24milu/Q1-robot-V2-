"""Optimize ONLY the PRONE -> DEEP-SQUAT handoff (Z > 165mm, tilt < 30°, com_x near sole_x),
then trigger the PROVEN IMU(ap+hp) deep-squat-to-stand controller (kp=115 -> 0, 272.9mm, 0.2°)!
Runs on fast Q1_V2_physics_only.xml with exact 0.85x torque limits (4x FT7125M + 10x MG996R)."""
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

def patch(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, arm_t=0.92):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, 2.08); p("R_hip_pitch", -85, hp_l, 2.08)
    p("L_knee_pitch", -2, kp_l, 2.71); p("R_knee_pitch", -kp_l, 2, 2.71)
    p("L_ankle_pitch", -ap_l, 34.4, 1.51); p("R_ankle_pitch", -34.4, ap_l, 1.51)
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

# Proven IMU(ap+hp) deep-squat rise curve (kp=115 -> 0)
CURVE = [
    (115, -64.0, 12.8, -55.0,  4.0),
    (100, -50.0, 10.0, -50.0,  0.0),
    ( 80, -40.0,  8.0, -40.0,  0.0),
    ( 60, -32.0,  6.4, -30.0,  2.0),
    ( 40, -15.0,  3.0, -25.0,  0.0),
    ( 20,  -7.0,  1.4, -15.0,  2.0),
    (  0,   0.0,  0.0,   0.0,  0.0),
]

def run_handoff(params, n_wp=4, details=False):
    c_start = v2c([0, 2, 0, 0, -55, 22, 65])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c_start
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_start[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)

    prev = c_start.copy()
    kfs = [(0.3, c_start)] + [(float(np.clip(params[i*8], 0.35, 1.4)), v2c(params[i*8+1:(i+1)*8])) for i in range(n_wp)]
    pk = np.zeros(m.nu)
    for dur, tgt in kfs:
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d)
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()

    # Check squat handoff state!
    hz = float(d.xpos[1, 2])
    hup = float(d.xmat[1, 8])
    htilt = math.degrees(math.acos(np.clip(hup, -1, 1)))
    dx = (d.subtree_com[1, 0] - d.geom_xpos[sole_id, 0]) * 1000.0
    # Score strictly rewards upright deep squat centered over soles (NOT cobra Z=32mm, NOT downward dog upz<0!)
    handoff_score = (hz * 8.0) + (hup * 5.0) - abs(dx - 8.0) * 0.025 - htilt * 0.04

    # Always run the proven IMU(ap+hp) deep-squat rise afterward!
    for kp1, hp1, hr1, ap1, th1 in CURVE:
        c_prev = d.ctrl.copy()
        sp1 = -min(115.0, kp1 * 0.9); ep1 = max(15.0, 86.0 - kp1 * 0.55)
        c_tgt = v2c([hp1, hr1, kp1, ap1, sp1, 12, ep1])
        ns = int(round(0.75 / dt))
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
    # Hold 1.5s
    c_home = v2c([0, 0, 0, 0, 0, 11, 86])
    for _ in range(int(1.5 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.85 * pitch + 0.10 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if details:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])

    ez = float(d.xpos[1, 2]) * 1000.0
    eup = float(d.xmat[1, 8])
    et = math.degrees(math.acos(np.clip(eup, -1, 1)))
    passed = (ez > 250.0 and et < 12.0)
    score = handoff_score + (ez / 1000.0) * 6.0 + eup * 3.0 + (10.0 if passed else 0.0)
    if details:
        return dict(score=score, passed=passed, hz_mm=hz*1000, htilt=htilt, hdx_mm=dx, end_z_mm=ez, end_tilt=et,
                    peaks={n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")})
    return score

def solve(label, arm_t, hp_l=100, kp_l=130, ap_l=55, n_iters=18, pop=38, elites=6, seed=9):
    patch(hp_l=hp_l, kp_l=kp_l, ap_l=ap_l, sp_lo=-145, arm_t=arm_t)
    # 4 waypoints aimed straight at reaching kp=115 deep squat!
    init_wp = [
        [0.65, -45,  8,  90, -35, -55, 22,  55],
        [0.85, -hp_l, 14, kp_l-5, -ap_l, -85, 18, 80],
        [0.85, -hp_l, 16, kp_l-5, -ap_l, -125, 14, 45],
        [0.85, -64, 13, 115, -55, -105, 12,  25],
    ]
    lo = np.tile([0.35, -hp_l, -8, -2, -ap_l, -145, 5, -54], 4)
    hi = np.tile([1.40,   45, 20, kp_l,  34,   45, 80, 120], 4)
    mu = np.clip(np.concatenate(init_wp).astype(float), lo, hi)
    sd = np.tile([0.20, 22, 6, 22, 14, 30, 14, 30], 4).astype(float)
    rng = np.random.default_rng(seed)
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), lo, hi)
        cand[0] = best_p
        sc = np.array([run_handoff(c, 4) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:elites]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (hi - lo) * 0.025)
        if it in (0, 5, 10, 14, n_iters - 1):
            r = run_handoff(best_p, 4, details=True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) pass={r['passed']} hZ={r['hz_mm']:5.1f} hTilt={r['htilt']:4.1f}° dx={r['hdx_mm']:+5.1f} endZ={r['end_z_mm']:5.1f} eTilt={r['end_tilt']:4.1f}°", flush=True)
            if r["passed"] and it >= 3:
                break
    r = run_handoff(best_p, 4, details=True)
    r["params"] = best_p.tolist(); r["arm_t"] = arm_t; r["label"] = label
    print(f"==> {label}: pass={r['passed']} hZ={r['hz_mm']:.1f} hTilt={r['htilt']:.1f}° endZ={r['end_z_mm']:.1f} eTilt={r['end_tilt']:.1f}° | peaks={r['peaks']}", flush=True)
    return r

if __name__ == "__main__":
    out = {}
    out["arm_0p92_mg996r"] = solve("IMU_Handoff_0.92Nm", arm_t=0.92, n_iters=16, pop=36, seed=17)
    out["arm_1p50_lever"]  = solve("IMU_Handoff_1.50Nm", arm_t=1.50, n_iters=16, pop=36, seed=29)
    out["arm_2p08_ft"]     = solve("IMU_Handoff_2.08Nm", arm_t=2.08, n_iters=16, pop=36, seed=41)
    (DIR / "prone_imu_handoff_results.json").write_text(json.dumps(out, indent=2))
    print("Saved prone_imu_handoff_results.json")
