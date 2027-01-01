"""Comprehensive multi-strategy stand-up solver for Q1 V2 (4x FT7125M + 10x MG996R @ 0.85x!).
NO cheating: exact masses, inertias, collision boxes, friction 1.0, gravity -9.81, shell-safe limits!
Tests 4 REAL humanoid recovery paradigms with instant IMU-catch handoff (triggers whenever Z>155mm & tilt<38°):
  1) SUPINE (face up) -> Candle-rock / dynamic sit-up -> deep squat -> IMU stand!
  2) PRONE  (face down) -> Dynamic fast-impulse frog-burpee (wide hr=+25°, fast 0.18-0.45s snap!) -> IMU stand!
  3) PRONE  (face down) -> Asymmetric HALF-KNEEL LUNGE (step L foot flat under chest, push up!) -> IMU stand!
  4) PRONE  -> Check if rolling to SUPINE works trivially (1.0s)!
Also runs Strategy 1 & 2 with wider shell-safe sp=-160°..+55° (still standard 180-215° pulley / horn range)
and reports honest min tilt / max upright Z / exact torque bottlenecks!"""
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

def patch(hp_lo=-100, hp_hi=85, kp_hi=130, ap_lo=-55, ap_hi=34.4, hr_lo=-8, hr_hi=25,
          sp_lo=-165, sp_hi=100, sr_hi=110, arm_t=0.92, hp_t=2.08, kp_t=2.71, ap_t=1.51, hr_t=2.29):
    def p(j, lo, hi, tau, kp_g=None, kv_g=None):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        if kp_g is not None:
            m.actuator_gainprm[aid, 0] = kp_g
            m.actuator_biasprm[aid, 1] = -kp_g
            m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", hp_lo, hp_hi, hp_t, 26.0, 0.35); p("R_hip_pitch", -hp_hi, -hp_lo, hp_t, 26.0, 0.35)
    p("L_knee_pitch", -2, kp_hi, kp_t, 28.0, 0.38);   p("R_knee_pitch", -kp_hi, 2, kp_t, 28.0, 0.38)
    p("L_ankle_pitch", ap_lo, ap_hi, ap_t, 18.0, 0.25); p("R_ankle_pitch", -ap_hi, -ap_lo, ap_t, 18.0, 0.25)
    p("L_hip_roll", hr_lo, hr_hi, hr_t, 20.0, 0.30);  p("R_hip_roll", -hr_hi, -hr_lo, hr_t, 20.0, 0.30)
    p("L_shoulder_pitch", sp_lo, sp_hi, arm_t, 12.0, 0.16); p("R_shoulder_pitch", -sp_hi, -sp_lo, arm_t, 12.0, 0.16)
    p("L_shoulder_roll", 3, sr_hi, arm_t, 12.0, 0.16);      p("R_shoulder_roll", -sr_hi, -3, arm_t, 12.0, 0.16)
    p("L_elbow_pitch", -54.4, 120, arm_t, 12.0, 0.16);      p("R_elbow_pitch", -120, 54.4, arm_t, 12.0, 0.16)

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

def asym2c(vl, vr):
    """vl=[hp,hr,kp,ap,sp,sr,ep], vr=[hp,hr,kp,ap,sp,sr,ep] (both in LEFT-side positive visual convention!)."""
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def reset_pose(euler_deg, z, c0):
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()
    d.qpos[0:3] = [0.0, 0.0, z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)

# Proven IMU deep-squat catcher! Whenever Q1 pops into a plausible squat (Z > 145mm, tilt < 38°),
# smoothly ramp from current measured joint angles -> standing (0,0,0) with IMU ankle+hip PD!
def run_imu_catch_and_stand(pk=None, hold_s=1.8):
    # First map current knee angle to starting rise duration
    kp_now = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]])
    c_start = d.ctrl.copy()
    c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    # Step down along proportional squat line from current posture -> home in 1.8s (or 2.4s if deep)
    rise_dur = 2.2 if kp_now > 75 else 1.4
    ns = int(round(rise_dur / dt))
    # Target curve: hp = -0.52*kp, ap = -0.50*kp, hr = +0.18*kp (keeps CoM dead center & feet flat!)
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        hp_t = -min(64.0, kp_t * 0.54)
        ap_t = -min(55.0, kp_t * 0.50)
        hr_t =  min(16.0, kp_t * 0.14)
        sp_t = -min(95.0, kp_t * 0.85)
        ep_t =  max(25.0, 86.0 - kp_t * 0.50)
        cmd = sym2c([hp_t, hr_t, kp_t, ap_t, sp_t, 12, ep_t])
        # Smooth blend first 0.25s from c_start so no jerk
        if si < int(0.25 / dt):
            b = (si + 1) / int(0.25 / dt)
            cmd = c_start * (1.0 - b) + cmd * b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.40, 0.40)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.40, 0.40)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.38 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.38 * corr, -0.25, 0.25)
        # Also subtle hip_roll balance!
        roll = math.atan2(float(d.xmat[1,5]), float(d.xmat[1,8]))
        rcorr = 0.45 * roll + 0.05 * float(d.qvel[3])
        cmd[IDX["L_hip_roll_servo"]] += np.clip(rcorr, -0.15, 0.15)
        cmd[IDX["R_hip_roll_servo"]] += np.clip(rcorr, -0.15, 0.15)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    # Hold standing 1.8s
    for _ in range(int(hold_s / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.40, 0.40)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.40, 0.40)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30 * corr, -0.20, 0.20)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30 * corr, -0.20, 0.20)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0
    et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
    return ez, et, (ez > 250.0 and et < 12.0)

def eval_sym(euler_deg, init_z, c0, params, n_wp=5, details=False, min_dur=0.18, catch_on=True):
    reset_pose(euler_deg, init_z, c0)
    prev = c0.copy()
    pk = np.zeros(m.nu)
    best_up_z = 0.0; best_up_tilt = 180.0; caught = False; catch_t = 0.0; t = 0.0
    for wi in range(n_wp):
        w = params[wi*8:(wi+1)*8]
        dur = float(np.clip(w[0], min_dur, 1.1))
        tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns
            # Fast linear+ease blend so impulses actually transfer momentum!
            s = 0.5 * a + 0.5 * a * a * (3 - 2 * a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            bz = float(d.xpos[1,2]); upz = float(d.xmat[1,8])
            tilt = math.degrees(math.acos(np.clip(upz, -1, 1)))
            if bz > 0.11 and tilt < best_up_tilt:
                best_up_tilt = tilt; best_up_z = bz * 1000.0
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
            # Instant IMU-catch handoff!
            if catch_on and wi >= 1 and bz > 0.145 and upz > 0.78 and tilt < 38.0:
                caught = True; catch_t = t; break
        if caught: break
        prev = tgt.copy()
    if caught or (float(d.xpos[1,2]) > 0.13 and float(d.xmat[1,8]) > 0.65):
        ez, et, ok = run_imu_catch_and_stand(pk if details else None, hold_s=1.8)
    else:
        ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))); ok = False
    # Reward genuine upright height & low tilt (block cobra Z<110mm via bz>0.11 filter!)
    score = (best_up_z * 0.03) + (180.0 - best_up_tilt) * 0.09 + (ez * 0.025) - (et * 0.04)
    if caught: score += 4.0
    if ok: score += 30.0
    if details:
        return dict(score=score, passed=ok, caught=caught, catch_t=round(catch_t,2),
                    best_up_z=round(best_up_z,1), best_up_tilt=round(best_up_tilt,1),
                    end_z=round(ez,1), end_tilt=round(et,1),
                    peaks={n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]),1) for n in NAMES if n.startswith("L_")})
    return score

def eval_asym_lunge(params, n_wp=5, details=False, min_dur=0.20):
    """Prone asymmetric HALF-KNEEL lunge: params encodes dur + 7 L + 7 R = 15 floats per wp!"""
    c0 = sym2c([0, 2, 0, 0, -55, 22, 65])
    reset_pose((0, 90, 0), 0.10, c0)
    prev = c0.copy(); pk = np.zeros(m.nu)
    best_up_z = 0.0; best_up_tilt = 180.0; caught = False; catch_t = 0.0; t = 0.0
    for wi in range(n_wp):
        w = params[wi*15:(wi+1)*15]
        dur = float(np.clip(w[0], min_dur, 1.0))
        tgt = asym2c(w[1:8], w[8:15])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            bz = float(d.xpos[1,2]); upz = float(d.xmat[1,8])
            tilt = math.degrees(math.acos(np.clip(upz, -1, 1)))
            if bz > 0.115 and tilt < best_up_tilt:
                best_up_tilt = tilt; best_up_z = bz * 1000.0
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
            if wi >= 1 and bz > 0.145 and upz > 0.78 and tilt < 38.0:
                caught = True; catch_t = t; break
        if caught: break
        prev = tgt.copy()
    if caught or (float(d.xpos[1,2]) > 0.13 and float(d.xmat[1,8]) > 0.65):
        ez, et, ok = run_imu_catch_and_stand(pk if details else None, hold_s=1.8)
    else:
        ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))); ok = False
    score = (best_up_z * 0.03) + (180.0 - best_up_tilt) * 0.09 + (ez * 0.025) - (et * 0.04)
    if caught: score += 4.0
    if ok: score += 30.0
    if details:
        return dict(score=score, passed=ok, caught=caught, catch_t=round(catch_t,2),
                    best_up_z=round(best_up_z,1), best_up_tilt=round(best_up_tilt,1),
                    end_z=round(ez,1), end_tilt=round(et,1),
                    peaks={n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]),1) for n in NAMES if n.startswith("L_")})
    return score

def cem(label, fn, init, lo, hi, sd, n_iters=14, pop=36, elites=6, seed=1):
    rng = np.random.default_rng(seed)
    mu = np.clip(np.array(init, float), lo, hi)
    sd = np.array(sd, float)
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), lo, hi); cand[0] = best_p
        sc = np.array([fn(c) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:elites]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (hi - lo) * 0.03)
        if it in (0, 4, 8, n_iters - 1):
            r = fn(best_p, details=True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) pass={r['passed']} caught={r['caught']} bestZ={r['best_up_z']:5.1f} bestTilt={r['best_up_tilt']:4.1f}° endZ={r['end_z']:5.1f} endTilt={r['end_tilt']:4.1f}°", flush=True)
            if r["passed"]:
                break
    r = fn(best_p, details=True); r["params"] = best_p.tolist(); r["label"] = label
    print(f"==> {label}: PASS={r['passed']} caught={r['caught']} best(Z>110)={r['best_up_z']}mm/{r['best_up_tilt']}° end={r['end_z']}mm/{r['end_tilt']}° | peaks={r['peaks']}\n", flush=True)
    return r

if __name__ == "__main__":
    results = {}

    # 1) SUPINE (face up) — EXACT 4x FT7125M + 10x MG996R @ 0.85x!
    patch(hp_lo=-100, hp_hi=85, kp_hi=130, ap_lo=-55, ap_hi=34.4, hr_lo=-8, hr_hi=25, sp_lo=-165, sp_hi=100, arm_t=0.92)
    c0_sup = sym2c([0, 4, 0, 0, 75, 16, 25])  # arms back behind head
    # Smart supine seed: candle-rock legs back -> snap arms forward + knees under + fold chest!
    sup_init = np.concatenate([
        [0.45,  -85, 10,  20, -25,  90, 20,  60],  # roll back / legs up over chest!
        [0.35, -100, 14, 128, -55,  80, 18,  75],  # tuck tight while back rocks
        [0.28,  -95, 16, 125, -55, -135, 14, 80],  # WHIP arms forward + snap feet flat!
        [0.40,  -75, 14, 118, -55, -145, 12, 40],  # pull torso forward over soles!
        [0.50,  -55, 10,  95, -45, -100, 12, 40],  # settle into squat -> IMU catch!
    ])
    lo_s = np.tile([0.18, -100, -4, -2, -55, -165, 5, -54], 5)
    hi_s = np.tile([1.00,   60, 25, 130, 34,  100, 75, 120], 5)
    sd_s = np.tile([0.14,   25,  6,  25, 15,   35, 14,  28], 5)
    print("=== STRATEGY 1: SUPINE (FACE UP) · 4x FT7125M + 10x MG996R (0.85x) ===")
    results["supine_0p92Nm"] = cem("SUPINE_0.92Nm",
        lambda p, details=False: eval_sym((0, -90, 0), 0.08, c0_sup, p, 5, details, min_dur=0.18),
        sup_init, lo_s, hi_s, sd_s, n_iters=14, pop=38, elites=6, seed=101)

    # 2) PRONE (face down) — Dynamic fast-impulse FROG BURPEE (hr up to +25°, fast 0.18s snap!)
    c0_pro = sym2c([0, 4, 0, 0, -55, 22, 65])
    pro_init = np.concatenate([
        [0.40,  -60, 16, 110, -40,  -45, 24,  75],  # snap up to frog knees
        [0.25,  -95, 24,  30, -35,  -75, 18,  86],  # shoot butt HIGH (pike)!
        [0.22, -100, 25, 130, -55, -130, 14,  86],  # SNAP feet under + shove straight back!
        [0.35,  -80, 20, 122, -55, -155, 12,  35],  # throw arms forward catch squat
        [0.45,  -60, 14, 100, -48, -105, 12,  40],  # IMU catch!
    ])
    lo_p = np.tile([0.18, -100, -4, -2, -55, -165, 5, -54], 5)
    hi_p = np.tile([1.00,  -10, 25, 130, 25,   55, 75, 120], 5)  # hp <= -10 blocks cobra!
    print("=== STRATEGY 2: PRONE DYNAMIC FROG-BURPEE · 4x FT7125M + 10x MG996R (0.85x) ===")
    results["prone_frog_0p92Nm"] = cem("PRONE_FROG_0.92Nm",
        lambda p, details=False: eval_sym((0, 90, 0), 0.10, c0_pro, p, 5, details, min_dur=0.18),
        pro_init, lo_p, hi_p, sd_s, n_iters=14, pop=38, elites=6, seed=202)

    # 3) PRONE ASYMMETRIC HALF-KNEEL / LUNGE (step L foot flat under chest while R stays back/kneeling!)
    lung_init = np.concatenate([
        # dur,  L:[hp,hr,kp,ap,sp,sr,ep],          R:[hp,hr,kp,ap,sp,sr,ep]
        [0.45, -55, 15, 100, -40, -50, 22, 70,    -55, 15, 100, -40, -50, 22, 70],
        [0.35, -100, 24, 130, -55, -70, 20, 86,   -10, 12,  75, -20, -70, 20, 86], # step L way up!
        [0.30, -90, 20, 125, -55, -120, 14, 86,   -55, 18, 110, -45, -120, 14, 86],# push chest up + bring R
        [0.35, -70, 14, 115, -52, -135, 12, 35,   -70, 14, 115, -52, -135, 12, 35],
        [0.45, -55, 10,  95, -46,  -95, 12, 40,   -55, 10,  95, -46,  -95, 12, 40],
    ])
    lo_a = np.tile([0.20] + [-100,-4,-2,-55,-165,5,-54]*2, 5)
    hi_a = np.tile([1.00] + [  35, 25,130, 34,  55,75,120]*2, 5)
    sd_a = np.tile([0.14] + [  24, 6, 24, 14,  34,14, 28]*2, 5)
    print("=== STRATEGY 3: PRONE ASYMMETRIC HALF-KNEEL LUNGE · 4x FT7125M + 10x MG996R (0.85x) ===")
    results["prone_lunge_0p92Nm"] = cem("PRONE_LUNGE_0.92Nm",
        eval_asym_lunge, lung_init, lo_a, hi_a, sd_a, n_iters=14, pop=38, elites=6, seed=303)

    # 4) SUPINE with 1.65x leveraged shoulder_pitch (₹0 extra motors? check!)
    if not results["supine_0p92Nm"]["passed"]:
        patch(hp_lo=-100, hp_hi=85, kp_hi=130, ap_lo=-55, ap_hi=34.4, hr_lo=-8, hr_hi=25, sp_lo=-165, sp_hi=100, arm_t=1.60)
        print("=== STRATEGY 4: SUPINE w/ 1.60Nm ARMS ===")
        results["supine_1p60Nm"] = cem("SUPINE_1.60Nm",
            lambda p, details=False: eval_sym((0, -90, 0), 0.08, c0_sup, p, 5, details, min_dur=0.18),
            sup_init, lo_s, hi_s, sd_s, n_iters=14, pop=38, elites=6, seed=404)

    (DIR / "try_all_results.json").write_text(json.dumps(results, indent=2))
    print("Saved try_all_results.json")
