"""Optimize a REAL dynamic walking gait for Q1 V2 (4x FT7125M + 10x MG996R @ 0.85x realistic torque,
fixed ankle roll, exact 594mm stock Q1 geometry, gravity -9.81, friction 1.0)!

Tests:
  1) Open-loop baseline (no IMU) -> saved to walk_results.json
  2) CEM-tuned IMU-stabilized CPG dynamic walk (10.0s, body-frame pitch+roll IMU, stance sway,
     knee lift, ankle push-off, arm counter-swing) -> target >= 1.2 m walking upright cleanly!
Saves winning params to WALK_PASS.json!"""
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

# Patch exact V2 proven hardware spec (4x FT7125M + 10x MG996R @ 0.85x!)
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
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30)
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
    pitch = math.atan2(-float(R[2, 0]), float(R[2, 2]))  # + = leaning forward
    roll  = math.atan2( float(R[2, 1]), float(R[2, 2]))  # + = leaning right
    return pitch, roll, float(d.qvel[4]), float(d.qvel[3])

# Params (14 floats):
#  0: freq (Hz)           [1.0 .. 2.8]
#  1: crouch_kp (deg)     [12  .. 58]
#  2: hip_swing (deg)     [6   .. 34]   (stride forward/back!)
#  3: knee_lift (deg)     [8   .. 42]   (extra knee bend during swing!)
#  4: ankle_swing (deg)   [0   .. 18]   (ankle push-off / toe clearance!)
#  5: hr_base (deg)       [0   .. 10]   (slight wide stance to prevent foot collisions!)
#  6: hr_sway (deg)       [2   .. 16]   (lateral sway over stance foot!)
#  7: hr_phase (rad)      [-1.0..+1.0]  (sway lead/lag vs swing!)
#  8: hp_bias (deg)       [-10 .. +10]  (slight forward torso lean!)
#  9: ap_bias (deg)       [-12 .. +10]  (ankle trim!)
# 10: arm_swing (deg)     [0   .. 32]   (opposite-phase counter-swing!)
# 11: imu_p_kp            [0.0 .. 1.6]
# 12: imu_r_kp            [0.0 .. 1.4]
# 13: imu_kd              [0.0 .. 0.25]
LO = np.array([1.0, 12,  6,  8,  0,  0,  2, -1.0, -10, -12,  0, 0.0, 0.0, 0.00])
HI = np.array([2.8, 58, 34, 42, 18, 10, 16, +1.0, +10, +10, 32, 1.6, 1.4, 0.25])

def rollout(params, dur_s=10.0, use_imu=True, details=False):
    freq, crouch, h_sw, k_lift, a_sw, hr_base, hr_sway, hr_ph, hp_bias, ap_bias, arm_sw, ip_kp, ir_kp, ikd = params
    # Initialize standing in slight crouch matching crouch_kp!
    mujoco.mj_resetData(m, d)
    # Approximate crouch base height
    z0 = 0.2742 - 0.00055 * crouch
    d.qpos[0:3] = [0.0, 0.0, max(0.225, z0)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    hp0 = -0.52 * crouch + hp_bias
    ap0 = -0.48 * crouch + ap_bias
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0, 11, 86], [hp0, hr_base, crouch, ap0, 0, 11, 86])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    pk = np.zeros(m.nu)
    min_z = 999.0; max_tilt = 0.0; max_lat = 0.0; fell_t = None
    l_prev = r_prev = False; steps = 0; foot_hits = 0
    for si in range(ns):
        ramp = min(1.0, t / 0.8)  # smooth 0.8s startup ramp!
        ph = 2.0 * math.pi * freq * t
        sL = math.sin(ph)
        sR = -sL
        # Lift leg when phase swings forward (positive cos/sin lift wave)
        liftL = max(0.0, math.sin(ph + 0.35 * math.pi)) * k_lift * ramp
        liftR = max(0.0, math.sin(ph + 1.35 * math.pi)) * k_lift * ramp
        # Hip roll sway: shift body toward RIGHT (+roll) when LEFT lifts, LEFT when RIGHT lifts!
        sway = math.sin(ph + hr_ph) * hr_sway * ramp
        # Wait: in our L/R mirrored convention, +hr = ABDUCT outward, -hr = ADDUCT inward!
        # To lean WHOLE body LEFT (shift CoM onto LEFT foot!), L_hr = -sway (adduct?), R_hr = +sway (abduct!)
        # Check axis: both L_hip_roll and R_hip_roll have axis=[+1, 0, 0]!
        # Positive rotation about +X moves -Z (legs) toward +Y (left) -> body leans RIGHT!
        # So in visual/raw terms: adding +roll_cmd to BOTH raw joints shifts hips LEFT / leans torso RIGHT!
        l_hp = hp0 - ramp * h_sw * sL - 0.55 * liftL
        r_hp = hp0 - ramp * h_sw * sR - 0.55 * liftR
        l_kp = np.clip(crouch + liftL, 0, 125)
        r_kp = np.clip(crouch + liftR, 0, 125)
        # Keep sole roughly parallel to floor during stance & lift toes slightly in swing!
        l_ap = -(l_hp - hp_bias) - l_kp + ap_bias + ramp * a_sw * (-sL)
        r_ap = -(r_hp - hp_bias) - r_kp + ap_bias + ramp * a_sw * (-sR)
        l_hr = hr_base - sway
        r_hr = hr_base + sway  # Wait: asym2c negates R_hr, so +sway gives raw R_hr = -(hr_base+sway) -> check!
        # Fix cleanly in RAW joint angles below!
        l_sp =  ramp * arm_sw * sL
        r_sp =  ramp * arm_sw * sR
        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, 11, 82], [r_hp, hr_base, r_kp, r_ap, r_sp, 11, 82])
        # Apply SAME signed lateral sway directly in raw +X radians (both legs tilt together!)
        sway_rad = math.radians(sway)
        cmd[IDX["L_hip_roll_servo"]] += sway_rad
        cmd[IDX["R_hip_roll_servo"]] += sway_rad

        if use_imu:
            pitch, roll, wy, wx = body_imu()
            p_corr = ip_kp * pitch + ikd * wy
            r_corr = ir_kp * roll  + ikd * 0.7 * wx
            # +pitch (leaning fwd) -> +plantarflexion pushes back!
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.35, 0.35)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.35, 0.35)
            cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30 * p_corr, -0.22, 0.22)
            cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30 * p_corr, -0.22, 0.22)
            # +roll (leaning right) -> rotate legs right (+raw X) brings feet under CoM!
            cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
            cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)

        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, bz); max_tilt = max(max_tilt, tilt)
        max_lat = max(max_lat, abs(float(d.xpos[1,1])))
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
            if (l_on and not l_prev) or (r_on and not r_prev):
                steps += 1
            l_prev, r_prev = l_on, r_on
        if bz < 185.0 or tilt > 38.0:
            fell_t = t; break

    dist_x = float(d.xpos[1, 0])
    dist_y = abs(float(d.xpos[1, 1]))
    survived = (fell_t is None)
    # Score: strongly reward forward distance X + surviving full 10s + straight heading + uprightness!
    score = (t * 0.45) + (dist_x * 4.5) - (dist_y * 1.8) - (max_tilt * 0.03)
    if survived: score += 4.0
    if survived and dist_x >= 0.8: score += 5.0
    if details:
        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
        return dict(score=round(score,3), survived=survived, t_s=round(t,2), dist_x_m=round(dist_x,3),
                    dist_y_m=round(dist_y,3), speed_mps=round(dist_x/max(t,0.1),3), steps=steps,
                    foot_hits=foot_hits, min_z_mm=round(min_z,1), max_tilt_deg=round(max_tilt,1), peaks_pct=pks)
    return score

if __name__ == "__main__":
    # Smart seed for 594mm small humanoid dynamic walk!
    init = np.array([1.85, 28.0, 18.0, 22.0, 6.0, 4.0, 7.0, 0.0, 2.0, -2.0, 18.0, 0.85, 0.65, 0.10])
    sd   = np.array([0.35, 10.0,  7.0, 10.0, 5.0, 2.5, 4.0, 0.5, 4.0,  4.0, 10.0, 0.35, 0.30, 0.06])
    print("=== 1) BASELINE OPEN-LOOP WALK (NO IMU) ===")
    base_ol = rollout(init, dur_s=10.0, use_imu=False, details=True)
    print(f"  OL baseline: survived={base_ol['survived']} t={base_ol['t_s']}s X={base_ol['dist_x_m']}m speed={base_ol['speed_mps']}m/s maxTilt={base_ol['max_tilt_deg']}°")

    print("\n=== 2) CEM TUNING IMU-STABILIZED DYNAMIC WALK (4x FT7125M + 10x MG996R @ 0.85x!) ===")
    rng = np.random.default_rng(42)
    mu = init.copy(); best_s = -1e9; best_p = init.copy(); t0 = time.time()
    for it in range(18):
        cand = np.clip(rng.normal(mu, sd, size=(36, len(mu))), LO, HI); cand[0] = best_p
        sc = np.array([rollout(c, dur_s=10.0, use_imu=True) for c in cand])
        ord_i = np.argsort(sc)[::-1]
        if sc[ord_i[0]] > best_s: best_s = float(sc[ord_i[0]]); best_p = cand[ord_i[0]].copy()
        el = cand[ord_i[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.025)
        if it in (0, 4, 8, 12, 17):
            rr = rollout(best_p, dur_s=10.0, use_imu=True, details=True)
            print(f"  it={it+1:2d}/18 ({time.time()-t0:4.1f}s) surv={rr['survived']} t={rr['t_s']:4.1f}s X={rr['dist_x_m']:+.3f}m Y={rr['dist_y_m']:.3f}m v={rr['speed_mps']:.2f}m/s steps={rr['steps']} tilt={rr['max_tilt_deg']:.1f}° hits={rr['foot_hits']}", flush=True)

    # Verify winner across 15.0s endurance!
    win_10 = rollout(best_p, dur_s=10.0, use_imu=True, details=True)
    win_15 = rollout(best_p, dur_s=15.0, use_imu=True, details=True)
    print(f"\n==> FINAL 10s: {win_10}")
    print(f"==> FINAL 15s: {win_15}")
    out = {"open_loop_baseline": base_ol, "params": best_p.tolist(),
           "param_names": ["freq","crouch_kp","hip_swing","knee_lift","ankle_swing","hr_base","hr_sway","hr_phase","hp_bias","ap_bias","arm_swing","imu_p_kp","imu_r_kp","imu_kd"],
           "walk_10s": win_10, "walk_15s": win_15}
    (DIR / "WALK_RESULTS.json").write_text(json.dumps(out, indent=2))
    print("Saved WALK_RESULTS.json")
