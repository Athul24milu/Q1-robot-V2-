"""Clean elliptical-foot CPG + IMU-stabilized dynamic walk optimizer for Q1 V2
(EXACT 4x FT7125M + 10x MG996R @ 0.85x, fixed ankle roll, exact 594mm stock Q1 shell!).
Also prints exact fall direction (FWD/BACK/LEFT/RIGHT) of previous WALK_RESULTS.json first!
Goal: survive >= 10.0 s cleanly walking straight forward >= 1.0 m with ZERO foot collisions."""
import json, math, time
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def patch():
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
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

patch()

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))  # +fwd
    roll  = math.atan2( float(R[2, 1]), float(R[2, 2]))  # +right
    return pitch, roll, float(d.qvel[4]), float(d.qvel[3])

# 15 params:
#  0: freq (Hz)        [1.1 .. 3.4]
#  1: crouch_kp (deg)  [10  .. 50]
#  2: stride_hp (deg)  [4   .. 26]
#  3: lift_kp (deg)    [6   .. 36]
#  4: duty_lift        [0.35.. 0.55] (fraction of half-cycle lifting foot; rest = double support!)
#  5: hr_base (deg)    [0   .. 10]
#  6: hr_sway (deg)    [0   .. 14]
#  7: hr_phase (rad)   [-3.14..+3.14]
#  8: hp_bias (deg)    [-8  .. +8]
#  9: ap_bias (deg)    [-10 .. +8]
# 10: ankle_push (deg) [-12 .. +14]
# 11: arm_sw (deg)     [0   .. 32]
# 12: imu_p_kp         [0.0 .. 1.8]
# 13: imu_r_kp         [0.0 .. 1.8]
# 14: imu_kd           [0.0 .. 0.30]
LO = np.array([1.1, 10,  4,  6, 0.35, 0,  0, -3.14, -8, -10, -12,  0, 0.0, 0.0, 0.00])
HI = np.array([3.4, 50, 26, 36, 0.55, 10, 14, +3.14, +8, +8, +14, 32, 1.8, 1.8, 0.30])

def smooth_bell(phase_0_1, duty=0.45):
    """Returns clean smooth lifted bell [0..1] only during [0..duty], 0 during flat stance!"""
    if phase_0_1 < 0.0 or phase_0_1 > duty:
        return 0.0
    u = phase_0_1 / duty
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * u))

def rollout(params, dur_s=10.0, details=False, trace=False):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, ikd = params
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b
    ap0 = -0.48 * crouch + ap_b
    z0 = 0.2742 - 0.00058 * crouch
    d.qpos[0:3] = [0.0, 0.0, max(0.225, z0)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0, 14, 82], [hp0, hr_base, crouch, ap0, 0, 14, 82])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    pk = np.zeros(m.nu); min_z = 999.0; max_tilt = 0.0; fell_dir = "NONE"
    l_prev = r_prev = True; steps = 0; foot_hits = 0
    for si in range(ns):
        ramp = min(1.0, t / 0.7)
        cyc = (t * freq) % 1.0  # [0..1)
        ph = 2.0 * math.pi * cyc
        # Smooth bell lift during [0..duty] for L and [0.5..0.5+duty] for R!
        bL = smooth_bell(cyc, duty) * ramp
        bR = smooth_bell((cyc - 0.5) % 1.0, duty) * ramp
        # Smooth cos stride: L swings backward->forward during [0..duty], stance fwd->back during rest!
        swL = -math.cos(2.0 * math.pi * (cyc / max(duty, 0.2)) * 0.5) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))
        cycR = (cyc - 0.5) % 1.0
        swR = -math.cos(2.0 * math.pi * (cycR / max(duty, 0.2)) * 0.5) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))
        swL *= ramp; swR *= ramp

        # Hip/knee/ankle keeping sole flat on ground!
        l_hp = hp0 - stride * swL - 0.60 * lift * bL
        r_hp = hp0 - stride * swR - 0.60 * lift * bR
        l_kp = np.clip(crouch + lift * bL, 0, 125)
        r_kp = np.clip(crouch + lift * bR, 0, 125)
        l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
        r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
        l_sp = arm_sw * swL
        r_sp = arm_sw * swR

        # Body lateral sway (positive raw +X shifts legs left, leans torso RIGHT!)
        sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
        # Subtle arm roll counterbalance!
        sr_l = 14.0 + max(0.0, -sway_deg) * 1.4
        sr_r = 14.0 + max(0.0,  sway_deg) * 1.4

        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, 82], [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, 82])
        sway_rad = math.radians(sway_deg)
        cmd[IDX["L_hip_roll_servo"]] += sway_rad
        cmd[IDX["R_hip_roll_servo"]] += sway_rad

        pitch, roll, wy, wx = body_imu()
        p_corr = ip_kp * pitch + ikd * wy
        r_corr = ir_kp * roll  + ikd * 0.7 * wx
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.35, 0.35)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.35, 0.35)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * p_corr, -0.22, 0.22)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * p_corr, -0.22, 0.22)
        # Active roll balancing: positive roll (leaning right) -> rotate legs right (-raw X)!
        cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
        cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
        # Also flare upper arm slightly on high-side!
        cmd[IDX["L_shoulder_roll_servo"]] += np.clip(-0.35 * r_corr, 0.0, 0.45)
        cmd[IDX["R_shoulder_roll_servo"]] -= np.clip( 0.35 * r_corr, 0.0, 0.45)

        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, bz); max_tilt = max(max_tilt, tilt)
        if details:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
            l_on = r_on = False
            for ci in range(d.ncon):
                g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
                if g_id in (g1, g2):
                    if l_sid in (g1, g2): l_on = True
                    if r_sid in (g1, g2): r_on = True
                elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                    foot_hits += 1
            if (l_on and not l_prev): steps += 1
            if (r_on and not r_prev): steps += 1
            l_prev, r_prev = l_on, r_on
        if bz < 185.0 or tilt > 34.0:
            p_d, r_d, _, _ = body_imu()
            if abs(r_d) > abs(p_d): fell_dir = "RIGHT" if r_d > 0 else "LEFT"
            else: fell_dir = "FWD" if p_d > 0 else "BACK"
            break

    dx = float(d.xpos[1,0]); dy = abs(float(d.xpos[1,1]))
    survived = (fell_dir == "NONE")
    score = (t * 0.60) + (dx * 5.0) - (dy * 1.5) - (max_tilt * 0.04)
    if survived: score += 8.0
    if survived and dx >= 0.60: score += 6.0
    if details:
        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
        return dict(score=round(score,3), survived=survived, fell_dir=fell_dir, t_s=round(t,2),
                    dist_x_m=round(dx,3), dist_y_m=round(dy,3), speed_mps=round(dx/max(t,0.1),3),
                    steps=steps, foot_hits=foot_hits, min_z_mm=round(min_z,1), max_tilt_deg=round(max_tilt,1), peaks_pct=pks)
    return score

if __name__ == "__main__":
    # First test standing in place (stride=0, lift=14) with pure elliptical sway!
    init = np.array([2.2, 24.0, 12.0, 18.0, 0.44, 3.0, 6.0, 0.0, 1.5, -1.0, 4.0, 14.0, 0.95, 0.95, 0.12])
    sd   = np.array([0.5,  8.0,  6.0,  8.0, 0.06, 2.5, 4.0, 1.2, 3.5,  3.5, 6.0, 10.0, 0.40, 0.40, 0.07])
    print("Seed test:", rollout(init, dur_s=10.0, details=True))

    rng = np.random.default_rng(7)
    mu = init.copy(); best_s = -1e9; best_p = init.copy(); t0 = time.time()
    print("\n=== CEM TUNING ELLIPTICAL ZMP WALK (4x FT7125M + 10x MG996R @ 0.85x, LOCKED ANKLE ROLL) ===")
    for it in range(28):
        cand = np.clip(rng.normal(mu, sd, size=(40, len(mu))), LO, HI); cand[0] = best_p
        sc = np.array([rollout(c, dur_s=10.0) for c in cand])
        ord_i = np.argsort(sc)[::-1]
        if sc[ord_i[0]] > best_s: best_s = float(sc[ord_i[0]]); best_p = cand[ord_i[0]].copy()
        el = cand[ord_i[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.025)
        if it in (0, 5, 10, 15, 20, 27):
            rr = rollout(best_p, dur_s=10.0, details=True)
            print(f"  it={it+1:2d}/28 ({time.time()-t0:4.1f}s) surv={str(rr['survived']):5s} fell={rr['fell_dir']:5s} t={rr['t_s']:4.1f}s X={rr['dist_x_m']:+.3f}m Y={rr['dist_y_m']:.3f}m v={rr['speed_mps']:.2f}m/s steps={rr['steps']:2d} tilt={rr['max_tilt_deg']:.1f}° hits={rr['foot_hits']}", flush=True)
            if rr["survived"] and rr["dist_x_m"] >= 1.2 and it >= 8:
                break

    w10 = rollout(best_p, dur_s=10.0, details=True)
    w15 = rollout(best_p, dur_s=15.0, details=True)
    print(f"\n==> FINAL 10s: {w10}")
    print(f"==> FINAL 15s: {w15}")
    out = {"params": best_p.tolist(),
           "param_names": ["freq","crouch_kp","stride_hp","lift_kp","duty","hr_base","hr_sway","hr_phase","hp_bias","ap_bias","ankle_push","arm_swing","imu_p_kp","imu_r_kp","imu_kd"],
           "walk_10s": w10, "walk_15s": w15}
    (DIR / "WALK_V2_RESULTS.json").write_text(json.dumps(out, indent=2))
    print("Saved WALK_V2_RESULTS.json")
