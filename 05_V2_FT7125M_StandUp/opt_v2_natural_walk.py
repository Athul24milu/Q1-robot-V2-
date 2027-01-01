"""Optimize a NATURAL, HUMAN-LIKE, ATHLETIC walking gait for Q1 V2
(EXACT 4x FT7125M + 10x MG996R @ 0.85x, locked ankle roll, 594mm stock Q1 shell)!

Fixes EVERY reason the previous gait looked stiff/sick:
  1) Tall proud posture (crouch_kp = 10..20° instead of 32° duck-squat!)
  2) Long smooth human strides (stride_hp = 15..26° at 1.15..1.55 Hz instead of choppy 6.6° shuffle!)
  3) Real athletic ARM SWING (26..44° opposite leg) + DYNAMIC ELBOW BEND (25..55° fwd swing, 72..82° back!)
  4) ACTIVE IMU ARM BALANCE (shoulder_pitch + shoulder_roll stabilize pitch & roll like a human!)
  5) Smooth minimal hip waddle (hr_sway = 2..5.5°, NOT 7.6°!) + straight heading (low |Y|!)
Saves NATURAL_WALK_PASS.json!"""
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
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

# 15 params constrained to HUMAN-LIKE athletic ranges!
#  0: freq (Hz)        [1.10 .. 1.65]   (natural human cadence — NO choppy buzz!)
#  1: crouch_kp (deg)  [10.0 .. 22.0]   (tall upright posture — NO duck squat!)
#  2: stride_hp (deg)  [13.0 .. 26.0]   (real long strides — NO 6.6° shuffle!)
#  3: lift_kp (deg)    [16.0 .. 34.0]   (clean foot clearance!)
#  4: duty             [0.38 .. 0.48]
#  5: hr_base (deg)    [ 0.5 ..  5.0]
#  6: hr_sway (deg)    [ 2.0 ..  6.0]   (smooth gentle hip sway — NO sick waddle!)
#  7: hr_phase (rad)   [-3.14.. +3.14]
#  8: hp_bias (deg)    [-4.0 .. +6.0]
#  9: ap_bias (deg)    [-6.0 .. +4.0]
# 10: ankle_push (deg) [-4.0 ..+12.0]
# 11: arm_sw (deg)     [22.0 .. 42.0]   (REAL expressive opposite arm swing!)
# 12: imu_p_kp         [ 0.2 ..  1.6]
# 13: imu_r_kp         [ 0.4 ..  1.8]
# 14: arm_bal_gain     [ 0.5 ..  2.5]   (ACTIVE arm roll & pitch balance!)
LO = np.array([1.10, 10.0, 13.0, 16.0, 0.38, 0.5, 2.0, -3.14, -4.0, -6.0, -4.0, 22.0, 0.2, 0.4, 0.5])
HI = np.array([1.65, 22.0, 26.0, 34.0, 0.48, 5.0, 6.0, +3.14, +6.0, +4.0,+12.0, 42.0, 1.6, 1.8, 2.5])

def walk_ctrl(t, params):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, abal = params
    ikd = 0.09
    hp0 = -0.52 * crouch + hp_b
    ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t / 0.85)
    cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    # Smooth sinusoidal stride so feet glide forward like a human (NOT jerky triangle!)
    swL = -math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))
    swR = -math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))
    swL *= ramp; swR *= ramp

    l_hp = hp0 - stride * swL - 0.52 * lift * bL
    r_hp = hp0 - stride * swR - 0.52 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125)
    r_kp = np.clip(crouch + lift * bR, 0, 125)
    # Natural heel-strike -> flat-stance -> toe-off ankle roll!
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR

    # Natural HUMAN opposite-phase arm swing!
    # When L leg swings FORWARD (swL > 0 -> l_hp negative), R arm swings FORWARD (r_sp negative), L arm BACK (l_sp positive)!
    # Check sign: sp negative swings arm FORWARD (+X), sp positive swings arm BACK (-X)!
    l_sp = +arm_sw * swL - 4.0 * ramp  # slight athletic forward rest bias!
    r_sp = +arm_sw * swR - 4.0 * ramp
    # Natural HUMAN dynamic elbow bend! Forward-swinging arm bends to ~40° (l_ep~42°), backswing opens to ~72°!
    l_ep = 62.0 + 18.0 * swL - 12.0 * ramp
    r_ep = 62.0 + 18.0 * swR - 12.0 * ramp

    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 12.0 + max(0.0, -sway_deg) * 1.1
    sr_r = 12.0 + max(0.0,  sway_deg) * 1.1

    cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_ep],
                 [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_ep])
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad
    cmd[IDX["R_hip_roll_servo"]] += sw_rad

    # ACTIVE BODY-FRAME IMU BALANCE — BOTH LEGS *AND* ARMS!!
    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy
    r_corr = ir_kp * roll  + ikd * 0.7 * wx
    # Leg pitch + roll stabilization
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
    cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
    # ACTIVE ARM PITCH & ROLL BALANCE (just like a human catching balance on a walk!)
    # Leaning fwd (+pitch) -> swing BOTH arms BACK (+L_sp, -R_sp) to pitch torso upright!
    sp_bal = np.clip(abal * 0.45 * pitch + abal * 0.06 * wy, -0.45, 0.45)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal
    cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    # Leaning right (+roll) -> flare LEFT arm OUT (+L_sr), tuck RIGHT arm IN (+R_sr toward 0)!
    sr_bal = np.clip(abal * 0.55 * roll + abal * 0.06 * wx, -0.55, 0.55)
    cmd[IDX["L_shoulder_roll_servo"]]  += max(0.0,  sr_bal)
    cmd[IDX["R_shoulder_roll_servo"]]  += max(0.0,  sr_bal) # wait: negative raw R_sr is OUT -> subtracting lifts R!
    if sr_bal < 0:
        cmd[IDX["R_shoulder_roll_servo"]] += sr_bal  # leaning LEFT -> lift RIGHT arm OUT!
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def rollout(params, dur_s=10.0, details=False):
    crouch, hp_b, ap_b, hr_base = params[1], params[8], params[9], params[5]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, -4, 12, 58], [hp0, hr_base, crouch, ap0, -4, 12, 58])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    pk = np.zeros(m.nu); sq = np.zeros(m.nu)
    min_z = 999.0; max_tilt = 0.0; sum_tilt = 0.0; fell_dir = "NONE"
    l_prev = r_prev = True; steps = 0; hits = 0
    for si in range(ns):
        d.ctrl[:] = walk_ctrl(t, params)
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, bz); max_tilt = max(max_tilt, tilt); sum_tilt += tilt
        if details:
            for i in range(m.nu):
                f = abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i,1])
                pk[i] = max(pk[i], f); sq[i] += f*f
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
        if bz < 210.0 or tilt > 28.0:
            p_d, r_d, _, _ = body_imu()
            fell_dir = ("RIGHT" if r_d > 0 else "LEFT") if abs(r_d) > abs(p_d) else ("FWD" if p_d > 0 else "BACK")
            break
    dx = float(d.xpos[1,0]); dy = abs(float(d.xpos[1,1]))
    avg_tilt = sum_tilt / max(1, si + 1)
    survived = (fell_dir == "NONE")
    # Strongly reward: survive 10s + straight heading + smooth LOW avg tilt + tall height + long real stride!
    score = (t * 0.7) + (dx * 4.2) - (dy * 4.5) - (max_tilt * 0.14) - (avg_tilt * 0.35) + (min_z - 255.0) * 0.08
    if survived: score += 10.0
    if survived and max_tilt < 14.0 and dy < 0.35: score += 6.0
    if details:
        pks = {n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]), 1) for n in NAMES if n.startswith("L_")}
        rms = {n[:-6]: round(100*math.sqrt(sq[IDX[n]]/max(1, si+1)), 1) for n in NAMES if n.startswith("L_")}
        return dict(score=round(score,3), survived=survived, fell_dir=fell_dir, t_s=round(t,2),
                    dist_x_m=round(dx,3), dist_y_m=round(dy,3), speed_mps=round(dx/max(t,0.1),3),
                    steps=steps, foot_hits=hits, min_z_mm=round(min_z,1), avg_tilt=round(avg_tilt,1),
                    max_tilt_deg=round(max_tilt,1), peaks_pct=pks, rms_pct=rms)
    return score

if __name__ == "__main__":
    init = np.array([1.38, 16.0, 18.0, 24.0, 0.43, 2.5, 4.0, 2.85, 1.5, -1.5, 4.0, 32.0, 0.75, 1.25, 1.2])
    sd   = np.array([0.18,  3.5,  4.0,  6.0, 0.04, 1.5, 1.5, 1.0,  2.5,  2.5, 4.5,  6.0, 0.35, 0.35, 0.5])
    rng = np.random.default_rng(19)
    mu = np.clip(init, LO, HI); best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    print("=== TUNING NATURAL HUMAN-LIKE WALK (TALL + LONG STRIDE + BENT ARMS + ACTIVE IMU ARM BALANCE!) ===")
    for it in range(24):
        cand = np.clip(rng.normal(mu, sd, size=(38, len(mu))), LO, HI); cand[0] = best_p
        sc = np.array([rollout(c, 10.0) for c in cand])
        ord_i = np.argsort(sc)[::-1]
        if sc[ord_i[0]] > best_s: best_s = float(sc[ord_i[0]]); best_p = cand[ord_i[0]].copy()
        el = cand[ord_i[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.025)
        if it in (0, 5, 10, 15, 20, 23):
            rr = rollout(best_p, 10.0, True)
            print(f"  it={it+1:2d}/24 ({time.time()-t0:4.1f}s) surv={str(rr['survived']):5s} fell={rr['fell_dir']:5s} X={rr['dist_x_m']:+.2f}m Y={rr['dist_y_m']:.2f}m v={rr['speed_mps']:.2f} steps={rr['steps']:2d} minZ={rr['min_z_mm']:.0f} avgT={rr['avg_tilt']:.1f}° maxT={rr['max_tilt_deg']:.1f}° hits={rr['foot_hits']}", flush=True)
            if rr["survived"] and rr["dist_x_m"] >= 1.8 and rr["max_tilt_deg"] < 14.5 and rr["dist_y_m"] < 0.30 and it >= 8:
                break

    w10 = rollout(best_p, 10.0, True)
    w20 = rollout(best_p, 20.0, True)
    print("\nWINNING PARAMS:")
    pnames = ["freq","crouch_kp","stride_hp","lift_kp","duty","hr_base","hr_sway","hr_phase","hp_bias","ap_bias","ankle_push","arm_swing","imu_p_kp","imu_r_kp","arm_bal_gain"]
    for nm, val in zip(pnames, best_p): print(f"  {nm:14s}: {val:+.3f}")
    print(f"\n==> FINAL 10s: {w10}")
    print(f"==> FINAL 20s: {w20}")
    (DIR / "NATURAL_WALK_PASS.json").write_text(json.dumps({"params": best_p.tolist(), "param_names": pnames, "walk_10s": w10, "walk_20s": w20}, indent=2))
    print("Saved NATURAL_WALK_PASS.json")
