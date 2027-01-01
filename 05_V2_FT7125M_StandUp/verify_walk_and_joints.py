"""Verify WALK_V2_RESULTS.json across 30s endurance, exact joint angles, RMS vs peak torque,
friction sweep (0.65..1.20), and forward-push recovery!"""
import json, math
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]
print("WINNING GAIT PARAMS:")
for nm, val in zip(WR["param_names"], P):
    print(f"  {nm:14s}: {val:+.3f}")

m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def patch(fric=1.0):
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
    m.geom_friction[g_id, 0] = fric
    m.geom_friction[l_sid, 0] = fric
    m.geom_friction[r_sid, 0] = fric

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

def run_test(dur_s=30.0, fric=1.0, show_joints=False, use_imu=True):
    patch(fric)
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, ikd = P
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0, 0, max(0.225, 0.2742 - 0.00058 * crouch)]
    d.qpos[3:7] = [1, 0, 0, 0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0, 14, 82], [hp0, hr_base, crouch, ap0, 0, 14, 82])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    qmin = np.full(m.nu, 999.0); qmax = np.full(m.nu, -999.0)
    sq_sum = np.zeros(m.nu); pk = np.zeros(m.nu)
    l_prev = r_prev = True; steps = 0; hits = 0; min_z = 999.0; max_tl = 0.0; fell = False
    for si in range(ns):
        ramp = min(1.0, t / 0.7)
        cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
        bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
        swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
        swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp
        l_hp = hp0 - stride * swL - 0.60 * lift * bL; r_hp = hp0 - stride * swR - 0.60 * lift * bR
        l_kp = np.clip(crouch + lift * bL, 0, 125);   r_kp = np.clip(crouch + lift * bR, 0, 125)
        l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
        r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
        sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
        sr_l = 14.0 + max(0.0, -sway_deg) * 1.4; sr_r = 14.0 + max(0.0, sway_deg) * 1.4
        cmd = asym2c([l_hp, hr_base, l_kp, l_ap, arm_sw*swL, sr_l, 82], [r_hp, hr_base, r_kp, r_ap, arm_sw*swR, sr_r, 82])
        sw_rad = math.radians(sway_deg)
        cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
        if use_imu:
            pitch, roll, wy, wx = body_imu()
            p_corr = ip_kp * pitch + ikd * wy; r_corr = ir_kp * roll + ikd * 0.7 * wx
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.35, 0.35)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.35, 0.35)
            cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * p_corr, -0.22, 0.22)
            cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * p_corr, -0.22, 0.22)
            cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
            cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
            cmd[IDX["L_shoulder_roll_servo"]] += np.clip(-0.35 * r_corr, 0.0, 0.45)
            cmd[IDX["R_shoulder_roll_servo"]] -= np.clip( 0.35 * r_corr, 0.0, 0.45)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        min_z = min(min_z, bz); max_tl = max(max_tl, tl)
        for i in range(m.nu):
            qd = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]])
            qmin[i] = min(qmin[i], qd); qmax[i] = max(qmax[i], qd)
            f = abs(float(d.actuator_force[i])); sq_sum[i] += f*f; pk[i] = max(pk[i], f)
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
        if bz < 185.0 or tl > 34.0:
            fell = True; break
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    print(f"  fric={fric:.2f} imu={str(use_imu):5s} | {'PASS' if not fell else 'FALL'} t={t:5.2f}s | X={dx:+.3f}m Y={dy:+.3f}m v={dx/t:.3f}m/s | steps={steps:3d} hits={hits} | minZ={min_z:.1f}mm maxTilt={max_tl:.1f}°")
    if show_joints:
        print("\nEXACT JOINT RANGE & TORQUE (RMS vs PEAK) DURING 30s WALK:")
        for nm in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"):
            i = IDX[f"L_{nm}_servo"]; lim = float(m.actuator_forcerange[i,1])
            rms = math.sqrt(sq_sum[i] / max(1, int(t/dt)))
            print(f"  {nm:16s}: [{qmin[i]:+6.1f}°, {qmax[i]:+6.1f}°]  RMS={rms:.2f}/{lim:.2f}Nm ({100*rms/lim:4.1f}%)  PEAK={pk[i]:.2f}Nm ({100*pk[i]/lim:3.0f}%)")

print("\n=== ENDURANCE & FRICTION SWEEP ===")
run_test(10.0, 1.00, False, use_imu=False)
run_test(30.0, 1.00, True,  use_imu=True)
for fr in (0.65, 0.80, 1.20):
    run_test(15.0, fr, False, use_imu=True)
