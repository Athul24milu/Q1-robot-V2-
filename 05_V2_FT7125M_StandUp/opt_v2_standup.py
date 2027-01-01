"""Phase 1: Diagnose 20° hip cant + arm workspace when prone/supine, then optimize
physics-verified stand-up trajectories for Q1 V2 Hybrid (4x FT7125M + 10x MG996R, 0.85x torque)."""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
XML = DIR / "Q1_V2_FT7125M.xml"
m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
dt = m.opt.timestep

# Quick arm + 20deg-hip-cant diagnostics
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
elb_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_elbow_pitch")
sh_bid  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_shoulder_pitch")

def apply_q(vals, euler=(0,0,0), z=0.2742):
    mujoco.mj_resetData(m, d)
    R = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
    q = Rotation.from_matrix(R).as_quat()
    d.qpos[0:3] = [0, 0, z]
    d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    for i in range(m.nu):
        jid = m.actuator_trnid[i, 0]
        jnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        d.qpos[m.jnt_qposadr[jid]] = math.radians(vals.get(jnm, 0.0))
    mujoco.mj_forward(m, d)

print("=== 20° HIP CANT EFFECT (theta=0 upright) ===")
for hp in (0, -30, -60, -85):
    for hr in (0, 10, 20):
        vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
                "L_knee_pitch": -hp*1.4 if hp < 0 else 0, "R_knee_pitch": hp*1.4 if hp < 0 else 0,
                "L_ankle_pitch": hp*0.5, "R_ankle_pitch": -hp*0.5}
        if hp == -85:
            vals.update(L_knee_pitch=122, R_knee_pitch=-122, L_ankle_pitch=-50, R_ankle_pitch=50)
        apply_q(vals, (0,0,0), 0.25)
        sup = d.geom_xmat[sole_id].reshape(3,3)[:, 2]
        # roll & pitch of sole
        s_roll = math.degrees(math.asin(np.clip(sup[1], -1, 1)))
        s_pitch = math.degrees(math.atan2(sup[0], sup[2]))
        sy = d.geom_xpos[sole_id, 1] * 1000
        if hr in (0, 20) or hp == -85:
            print(f"  hp={hp:+3d} hr={hr:+2d}: sole_Y={sy:+5.1f}mm  sole_roll={s_roll:+5.1f}°  sole_pitch={s_pitch:+5.1f}°")

print("\n=== PRONE (base pitch=+90, Z=0.12) ARM REACH (shoulder at X=+203, Z=+126) ===")
for sp in (-90, -60, -30, 0, 30, 50):
    for ep in (-40, 0, 40, 86):
        vals = {"L_shoulder_pitch": sp, "R_shoulder_pitch": -sp,
                "L_shoulder_roll": 15, "R_shoulder_roll": -15,
                "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
        apply_q(vals, (0,90,0), 0.12)
        epos = d.xpos[elb_bid] * 1000
        hpos = (d.xpos[elb_bid] + d.xmat[elb_bid].reshape(3,3) @ np.array([0.117, 0, -0.008])) * 1000
        if hpos[2] < 45 and -100 < hpos[0] < 380:
            print(f"  sp={sp:+4d} ep={ep:+3d}: elbow=({epos[0]:+4.0f},{epos[2]:+4.0f}) hand=({hpos[0]:+4.0f},{hpos[2]:+4.0f})mm")

# Symmetric ctrl builder with exact limits
ACT_NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
ACT_IDX = {n: i for i, n in enumerate(ACT_NAMES)}

def vec_to_ctrl(v):
    # v = [hp, hr, kp, ap, sp, sr, ep] in degrees
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {
        "L_hip_pitch": hp, "R_hip_pitch": -hp,
        "L_hip_roll": hr, "R_hip_roll": -hr,
        "L_knee_pitch": kp, "R_knee_pitch": -kp,
        "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
        "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp,
        "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
        "L_elbow_pitch": ep, "R_elbow_pitch": -ep,
    }
    ctrl = np.zeros(m.nu)
    for n, val in vals.items():
        i = ACT_IDX[n + "_servo"]
        lo, hi = m.actuator_ctrlrange[i]
        ctrl[i] = np.clip(math.radians(val), lo, hi)
    return ctrl

def reset_fall(euler_deg, z_drop=0.09, ctrl0=None):
    mujoco.mj_resetData(m, d)
    R = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    q = Rotation.from_matrix(R).as_quat()
    d.qpos[0:3] = [0.0, 0.0, z_drop]
    d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    if ctrl0 is not None:
        d.ctrl[:] = ctrl0
        for i in range(m.nu):
            jid = m.actuator_trnid[i, 0]
            d.qpos[m.jnt_qposadr[jid]] = ctrl0[i]
    mujoco.mj_forward(m, d)
    for _ in range(120):
        mujoco.mj_step(m, d)

# Rollout a symmetric keyframe list: [(dur, [hp,hr,kp,ap,sp,sr,ep]), ...]
def eval_prone(params, return_traj=False):
    # params encodes 4 intermediate keyframes (hp, hr, kp, ap, sp, sr, ep) + 4 durations
    # fixed start: flat prone; fixed end: upright home hold 2.0s
    c_start = vec_to_ctrl([0, 2, 0, 0, -25, 18, 0])  # elbows tucked, palms on floor under shoulders!
    c_home  = vec_to_ctrl([0, 0, 0, 0, 0, 11, 86])
    kfs = [(0.35, c_start)]
    idx = 0
    for k in range(5):
        dur = float(np.clip(params[idx], 0.45, 1.8)); idx += 1
        v = params[idx:idx+7]; idx += 7
        kfs.append((dur, vec_to_ctrl(v)))
    kfs.append((1.2, vec_to_ctrl([-10, 0, 18, -8, -10, 12, 80])))
    kfs.append((2.0, c_home))

    reset_fall((0, 90, 0), 0.10, c_start)
    prev = c_start.copy()
    best_z = 0.0; best_tilt = 90.0
    max_hold_err = 0.0
    traj_z = []; traj_t = []; t = 0.0
    peak_frac = np.zeros(m.nu)
    for ki, (dur, tgt) in enumerate(kfs):
        ns = max(1, int(round(dur / dt)))
        for s_i in range(ns):
            a = (s_i + 1) / ns
            s = a * a * (3 - 2 * a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d)
            t += dt
            bz = float(d.xpos[1, 2])
            tilt = math.degrees(math.acos(np.clip(float(d.xmat[1, 8]), -1, 1)))
            if bz > best_z: best_z = bz
            if tilt < best_tilt: best_tilt = tilt
            if ki == len(kfs) - 1:
                # Hold phase score: penalize falling/tilting during final 2.0s!
                max_hold_err += max(0.0, 0.255 - bz) * 10.0 + tilt * 0.03
            if return_traj:
                for i in range(m.nu):
                    peak_frac[i] = max(peak_frac[i], abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i, 1]))
                traj_z.append(bz); traj_t.append(tilt)
        prev = tgt.copy()
    end_z = float(d.xpos[1, 2])
    end_tilt = math.degrees(math.acos(np.clip(float(d.xmat[1, 8]), -1, 1)))
    hold_avg_err = max_hold_err / (2.0 / dt)
    # Score: reward high end_z, low end_tilt, low hold error, bonus for passing upright!
    score = (end_z * 6.0) + (best_z * 2.5) - (end_tilt * 0.035) - (best_tilt * 0.015) - hold_avg_err
    if end_z > 0.245 and end_tilt < 15.0:
        score += 3.0
    if return_traj:
        return score, end_z, end_tilt, best_z, best_tilt, peak_frac
    return score

# Bounds for 5 waypoints: [dur, hp, hr, kp, ap, sp, sr, ep]
def clip_p(p, lo, hi):
    return np.clip(p, lo, hi)

def run_cem(name, eval_fn, init_mean, init_std, lo, hi, n_iters=14, pop=36, elites=6, seed=42):
    rng = np.random.default_rng(seed)
    mu = np.array(init_mean, float)
    sd = np.array(init_std, float)
    best_s = -1e9; best_p = mu.copy()
    t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), lo, hi)
        cand[0] = best_p  # elitism
        scores = np.array([eval_fn(c) for c in cand])
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_s:
            best_s = float(scores[order[0]])
            best_p = cand[order[0]].copy()
        el = cand[order[:elites]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (hi - lo) * 0.025)
        if it in (0, 3, 6, 9, n_iters - 1):
            _, ez, et, bz, bt, _ = eval_fn(best_p, return_traj=True)
            print(f"  [{name}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) score={best_s:+.3f} endZ={ez*1000:5.1f}mm tilt={et:4.1f}° (bestZ={bz*1000:5.1f} tilt={bt:4.1f}°)", flush=True)
            if ez > 0.255 and et < 10.0 and it >= 5:
                break
    return best_p, best_s

if __name__ == "__main__":
    print("\n=== RUNNING PRONE CEM OPTIMIZER ===")
    # Hand-crafted smart seed for PRONE:
    # W1: plant hands under shoulders (sp=-10, ep=+15) and tuck knees high
    # W2: push chest UP high (sp=-55, ep=+10) while pulling knees/hips tight (-85, 122, -50)
    # W3: shove torso BACK onto soles (sp=-15, ep=+55) in deep crouch (-85, 122, -50)
    # W4: shift CoM forward over soles (hp=-75, kp=115, ap=-48, arms forward sp=-80, ep=+30)
    # W5: mid-rise squat (hp=-42, kp=70, ap=-30, sp=-45, ep=+60)
    init_prone = [
        0.7,  -25,  4,  65, -20, -15, 22,  10,
        1.0,  -75,  6, 118, -45, -55, 20,  15,
        1.1,  -85,  4, 122, -50, -90, 15,  45,
        1.0,  -80,  2, 118, -48, -95, 12,  35,
        1.1,  -42,  0,  72, -32, -45, 12,  65,
    ]
    lo_wp = np.array([0.45, -85, -8,  -2, -50, -125,  5, -54])
    hi_wp = np.array([1.80,  65, 20, 122,  34,   55, 75, 120])
    std_wp = np.array([0.25, 22,  5,  25,  15,   32, 14,  30])
    lo = np.tile(lo_wp, 5); hi = np.tile(hi_wp, 5); std = np.tile(std_wp, 5)
    best_p, best_s = run_cem("PRONE", eval_prone, init_prone, std, lo, hi, n_iters=14, pop=40, elites=6, seed=7)
    _, ez, et, bz, bt, pf = eval_prone(best_p, return_traj=True)
    print("\nBEST PRONE PEAK TORQUE %:")
    for i, n in enumerate(ACT_NAMES):
        if n.startswith("L_"):
            ri = ACT_IDX["R_" + n[2:]]
            print(f"  {n[:-6]:18s}: {100*max(pf[i], pf[ri]):5.1f}%")
    print("BEST PRONE WAYPOINTS [dur, hp, hr, kp, ap, sp, sr, ep]:")
    for k in range(5):
        w = best_p[k*8:(k+1)*8]
        print(f"  W{k+1}: dur={w[0]:.2f}s  " + " ".join(f"{x:+6.1f}" for x in w[1:]))
    (DIR / "prone_best.json").write_text(json.dumps({"params": best_p.tolist(), "score": best_s, "end_z_mm": ez*1000, "end_tilt_deg": et}, indent=2))
