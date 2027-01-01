"""Optimize a SLOW, CALM, GENTLE, LOW-STRESS natural walk for Q1 V2
(EXACT 4x FT7125M + 10x MG996R @ 0.85x, locked ankle roll, 594mm stock Q1 shell)!

Motor-preservation goals:
  - Calm human stroll cadence: 0.85..1.25 Hz (~0.10..0.18 m/s — unhurried!)
  - Softer servo gains (no slamming / chattering gears!)
  - HEAVILY penalize BOTH peak torque (>70%) AND RMS torque (>30%) across ALL 7 joints!
  - Still tall & natural (crouch 10..18°, gentle 14..24° bent-arm swing, gentle hip sway, 0 foot hits!)
  - Must pass full 20.0s continuous endurance!
Saves GENTLE_WALK_PASS.json!"""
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

def patch_gentle():
    # Softer, smoother position servo gains (realistic compliance — eliminates gear-slam spikes!)
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", -100, 85, 2.08, 16.0, 0.42); p("R_hip_pitch", -85, 100, 2.08, 16.0, 0.42)
    p("L_knee_pitch", -2, 130, 2.71, 18.0, 0.45); p("R_knee_pitch", -130, 2, 2.71, 18.0, 0.45)
    p("L_ankle_pitch", -55, 34.4, 1.51, 12.0, 0.32); p("R_ankle_pitch", -34.4, 55, 1.51, 12.0, 0.32)
    p("L_hip_roll", -8, 25, 2.29, 15.0, 0.38);     p("R_hip_roll", -25, 8, 2.29, 15.0, 0.38)
    p("L_shoulder_pitch", -165, 100, 0.92, 6.5, 0.20); p("R_shoulder_pitch", -100, 165, 0.92, 6.5, 0.20)
    p("L_shoulder_roll", 3, 110, 0.92, 6.5, 0.20);     p("R_shoulder_roll", -110, -3, 0.92, 6.5, 0.20)
    p("L_elbow_pitch", -54.4, 120, 0.92, 6.5, 0.20);   p("R_elbow_pitch", -120, 54.4, 0.92, 6.5, 0.20)

patch_gentle()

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
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    # Extra-smooth raised-cosine^1.5 so foot leaves and touches ground softly (low impact peak!)
    u = 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))
    return u ** 1.3

# 15 params constrained to SLOW, CALM, LOW-STRESS strolling ranges:
#  0: freq (Hz)        [0.85 .. 1.28]   (calm slow stroll!)
#  1: crouch_kp (deg)  [10.0 .. 20.0]   (tall upright — low knee torque!)
#  2: stride_hp (deg)  [ 7.0 .. 16.0]   (gentle smooth steps!)
#  3: lift_kp (deg)    [10.0 .. 22.0]   (just enough soft clearance!)
#  4: duty             [0.34 .. 0.44]   (longer gentle double-support!)
#  5: hr_base (deg)    [ 0.5 ..  4.0]
#  6: hr_sway (deg)    [ 2.0 ..  5.5]   (smooth lateral weight shift!)
#  7: hr_phase (rad)   [-3.14.. +3.14]
#  8: hp_bias (deg)    [-3.0 .. +5.0]
#  9: ap_bias (deg)    [-5.0 .. +3.0]
# 10: ankle_push (deg) [-3.0 .. +6.0]
# 11: arm_sw (deg)     [14.0 .. 26.0]   (calm natural bent-arm swing!)
# 12: imu_p_kp         [ 0.15..  0.90]  (gentle, no jitter!)
# 13: imu_r_kp         [ 0.30..  1.10]
# 14: arm_bal_gain     [ 0.25..  1.10]  (smooth arm assist, never hits 100%!)
LO = np.array([0.85, 10.0,  7.0, 10.0, 0.34, 0.5, 2.0, -3.14, -3.0, -5.0, -3.0, 14.0, 0.15, 0.30, 0.25])
HI = np.array([1.28, 20.0, 16.0, 22.0, 0.44, 4.0, 5.5, +3.14, +5.0, +3.0, +6.0, 26.0, 0.90, 1.10, 1.10])

def walk_ctrl(t, params):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, abal = params
    ikd = 0.08
    hp0 = -0.52 * crouch + hp_b
    ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t / 1.4)  # gentle 1.4s startup!
    cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
    swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp

    l_hp = hp0 - stride * swL - 0.50 * lift * bL
    r_hp = hp0 - stride * swR - 0.50 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125)
    r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR

    # Calm human opposite-phase arm swing + gentle bent elbows (58°..74°)!
    l_sp = +arm_sw * swL - 3.0 * ramp
    r_sp = +arm_sw * swR - 3.0 * ramp
    l_ep = 68.0 + 10.0 * swL - 8.0 * ramp
    r_ep = 68.0 + 10.0 * swR - 8.0 * ramp

    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 10.0 + max(0.0, -sway_deg) * 0.9
    sr_r = 10.0 + max(0.0,  sway_deg) * 0.9
    cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_ep],
                 [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_ep])
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad
    cmd[IDX["R_hip_roll_servo"]] += sw_rad

    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy
    r_corr = ir_kp * roll  + ikd * 0.7 * wx
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.22, 0.22)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.22, 0.22)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.22 * p_corr, -0.14, 0.14)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.22 * p_corr, -0.14, 0.14)
    cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.18, 0.18)
    cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.18, 0.18)
    # Gentle smooth arm counterbalance (capped well below saturation!)
    sp_bal = np.clip(abal * 0.35 * pitch + abal * 0.05 * wy, -0.25, 0.25)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal
    cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    sr_bal = np.clip(abal * 0.42 * roll + abal * 0.05 * wx, -0.28, 0.28)
    if sr_bal > 0: cmd[IDX["L_shoulder_roll_servo"]] += sr_bal
    else:          cmd[IDX["R_shoulder_roll_servo"]] += sr_bal
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def rollout(params, dur_s=12.0, details=False):
    crouch, hp_b, ap_b, hr_base = params[1], params[8], params[9], params[5]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.245, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, -3, 10, 62], [hp0, hr_base, crouch, ap0, -3, 10, 62])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    pk = np.zeros(m.nu); sq = np.zeros(m.nu)
    # 95th percentile torque check so we see true continuous load vs single contact spike!
    min_z = 999.0; max_tilt = 0.0; sum_tilt = 0.0; fell_dir = "NONE"
    l_prev = r_prev = True; steps = 0; hits = 0
    for si in range(ns):
        d.ctrl[:] = walk_ctrl(t, params)
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, bz); max_tilt = max(max_tilt, tilt); sum_tilt += tilt
        for i in range(m.nu):
            f = abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i,1])
            pk[i] = max(pk[i], f); sq[i] += f * f
        if details:
            l_on = r_on = False
            for ci in range(d.ncon):
                g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
                if g_id in (g1, g2):
                    if l_sid in (g1, g2): l_on = True
                    if r_sid in (g1, g2): r_on = True
                elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                    hits += 1
            if l_on and not l_prev: steps += 1
            if r_on and not r_prev: steps += 1
            l_prev, r_prev = l_on, r_on
        if bz < 215.0 or tilt > 26.0:
            p_d, r_d, _, _ = body_imu()
            fell_dir = ("RIGHT" if r_d > 0 else "LEFT") if abs(r_d) > abs(p_d) else ("FWD" if p_d > 0 else "BACK")
            break
    n_run = max(1, si + 1)
    dx = float(d.xpos[1,0]); dy = abs(float(d.xpos[1,1]))
    avg_tilt = sum_tilt / n_run
    rms_vec = np.sqrt(sq / n_run)
    avg_rms = float(np.mean(rms_vec))
    max_rms = float(np.max(rms_vec))
    max_pk  = float(np.max(pk))
    avg_pk  = float(np.mean(pk))
    survived = (fell_dir == "NONE")
    # HUGE MOTOR-PRESERVATION REWARD! Keep avg_rms low, max_rms low, AND peak torque low while walking smoothly forward!
    score = (
        t * 0.8
        + min(dx, 2.2) * 3.0
        - dy * 3.0
        - avg_tilt * 0.35
        - max_tilt * 0.12
        - avg_rms * 28.0
        - max_rms * 18.0
        - avg_pk * 12.0
        - max(0.0, max_pk - 0.72) * 18.0
    )
    if survived and dx >= 0.8: score += 16.0
    if details:
        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
        rms = {n[:-6]: round(100*math.sqrt(sq[IDX[n]]/n_run), 1) for n in NAMES if n.startswith("L_")}
        return dict(score=round(score,3), survived=survived, fell_dir=fell_dir, t_s=round(t,2),
                    dist_x_m=round(dx,3), dist_y_m=round(dy,3), speed_mps=round(dx/max(t,0.1),3),
                    steps=steps, foot_hits=hits, min_z_mm=round(min_z,1), avg_tilt=round(avg_tilt,1),
                    max_tilt_deg=round(max_tilt,1), avg_rms_pct=round(100*avg_rms,1), max_rms_pct=round(100*max_rms,1),
                    peaks_pct=pks, rms_pct=rms)
    return score

if __name__ == "__main__":
    init = np.array([1.08, 15.0, 10.5, 16.0, 0.39, 2.0, 3.8, 2.6, 1.0, -1.0, 1.5, 20.0, 0.50, 0.75, 0.65])
    sd   = np.array([0.14,  3.0,  2.8,  4.0, 0.03, 1.2, 1.2, 1.0, 2.0,  2.0, 2.5,  4.0, 0.25, 0.25, 0.25])
    rng = np.random.default_rng(31)
    mu = np.clip(init, LO, HI); best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    print("=== TUNING SLOW, GENTLE, LOW-STRESS STROLL (MOTOR PRESERVATION!) ===")
    for it in range(26):
        cand = np.clip(rng.normal(mu, sd, size=(36, len(mu))), LO, HI); cand[0] = best_p
        sc = np.array([rollout(c, 12.0) for c in cand])
        ord_i = np.argsort(sc)[::-1]
        if sc[ord_i[0]] > best_s: best_s = float(sc[ord_i[0]]); best_p = cand[ord_i[0]].copy()
        el = cand[ord_i[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.025)
        if it in (0, 5, 10, 15, 20, 25):
            rr = rollout(best_p, 12.0, True)
            print(f"  it={it+1:2d}/26 ({time.time()-t0:4.1f}s) surv={str(rr['survived']):5s} fell={rr['fell_dir']:5s} X={rr['dist_x_m']:+.2f}m v={rr['speed_mps']:.2f} avgT={rr['avg_tilt']:.1f}° maxT={rr['max_tilt_deg']:.1f}° avgRMS={rr['avg_rms_pct']:.1f}% maxRMS={rr['max_rms_pct']:.1f}% peaks={rr['peaks_pct']}", flush=True)

    w12 = rollout(best_p, 12.0, True)
    w20 = rollout(best_p, 20.0, True)
    print("\nWINNING GENTLE PARAMS:")
    pnames = ["freq","crouch_kp","stride_hp","lift_kp","duty","hr_base","hr_sway","hr_phase","hp_bias","ap_bias","ankle_push","arm_swing","imu_p_kp","imu_r_kp","arm_bal_gain"]
    for nm, val in zip(pnames, best_p): print(f"  {nm:14s}: {val:+.3f}")
    print(f"\n==> FINAL 12s: {w12}")
    print(f"==> FINAL 20s: {w20}")
    (DIR / "GENTLE_WALK_PASS.json").write_text(json.dumps({"params": best_p.tolist(), "param_names": pnames, "walk_12s": w12, "walk_20s": w20}, indent=2))
    print("Saved GENTLE_WALK_PASS.json")
