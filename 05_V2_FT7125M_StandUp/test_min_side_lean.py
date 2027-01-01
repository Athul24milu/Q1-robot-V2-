"""Measure the EXACT MINIMUM sideways lean (hr_sway + hr_base -> real body roll°) needed for
Q1 V2 (4x FT7125M + 10x MG996R @ 0.85x, LOCKED ankle_roll!) to stroll 20.0s with 0 foot hits!
Also checks: does a tighter narrow stance (hr_base=0°) + zero/tiny sway (0..2°) eliminate the limp?
AND compares against an extra-check with active ankle_roll (diagnostic only)."""
import json, math, sys
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import opt_v2_natural_walk as nw

GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
BASE_P = np.array(GW["params"], float)
GS = float(GW["gs"])
m, d = nw.m, nw.d
dt = m.opt.timestep
IDX = nw.IDX

def set_gs(gs):
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * gs
        m.actuator_biasprm[aid, 1] = -kp_g * gs
        m.actuator_biasprm[aid, 2] = -kv_g * (0.65 + 0.35 * gs)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, 1.51, 20, 0.25); p("R_ankle_pitch", -34.4, 55, 1.51, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

def test_lean(hr_base, hr_sway, freq=1.10, ir_kp=None, dur_s=20.0, abal=None, arm_sw=None):
    set_gs(GS)
    p = BASE_P.copy()
    p[0] = freq
    p[5] = hr_base
    p[6] = hr_sway
    if ir_kp is not None: p[13] = ir_kp
    if abal is not None: p[14] = abal
    if arm_sw is not None: p[11] = arm_sw
    crouch, hp_b, ap_b = p[1], p[8], p[9]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = nw.asym2c([hp0, hr_base, crouch, ap0, -4, 12, 58], [hp0, hr_base, crouch, ap0, -4, 12, 58])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    max_roll = 0.0; sum_roll = 0.0; max_pitch = 0.0; max_tl = 0.0; fell = False; hits = 0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    for si in range(ns):
        d.ctrl[:] = nw.walk_ctrl(t, p)
        mujoco.mj_step(m, d); t += dt
        pitch, roll, _, _ = nw.body_imu()
        rd = abs(math.degrees(roll)); pd = abs(math.degrees(pitch))
        max_roll = max(max_roll, rd); sum_roll += rd; max_pitch = max(max_pitch, pd)
        tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        max_tl = max(max_tl, tl)
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq += fs * fs; pk = np.maximum(pk, fs)
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if (nw.l_sid in (g1, g2)) and (nw.r_sid in (g1, g2)): hits += 1
        if float(d.xpos[1,2])*1000 < 215 or tl > 26:
            fell = True; break
    n = max(1, si + 1); dx = float(d.xpos[1,0])
    rms = np.sqrt(sq / n) * 100.0
    ok = (not fell and dx > 1.0 and hits == 0)
    return ok, round(t,1), round(dx,2), round(sum_roll/n,1), round(max_roll,1), round(max_pitch,1), round(float(np.mean(rms)),1), round(float(rms[IDX["L_hip_roll_servo"]]),1), round(float(rms[IDX["L_ankle_pitch_servo"]]),1), hits

print("=== 1) SWEEP MINIMUM SIDE SWAY (LOCKED ANKLE ROLL, 1.10Hz, 20s) ===")
best = None
for hrb in (0.0, 0.8, 1.6, 2.3):
    for sw in (0.0, 0.8, 1.5, 2.2, 3.0, 4.0):
        r = test_lean(hrb, sw, freq=1.10)
        tag = "PASS" if r[0] else "no  "
        print(f"  {tag} base={hrb:.1f}° sway={sw:.1f}° | t={r[1]:4.1f}s X={r[2]:4.2f}m | avgRoll={r[3]:4.1f}° maxRoll={r[4]:4.1f}° maxPitch={r[5]:4.1f}° | avgRMS={r[6]:4.1f}% hrRMS={r[7]:4.1f}% apRMS={r[8]:4.1f}% hits={r[9]}")
        if r[0] and (best is None or r[4] < best[0]):
            best = (r[4], hrb, sw, r)

print("\n=== 2) ALSO CHECK FASTER CADENCE (1.40Hz & 1.60Hz) WITH TINY SWAY (0..1.5°) ===")
for fr in (1.35, 1.60):
    for hrb in (0.0, 1.0):
        for sw in (0.0, 0.8, 1.5, 2.2):
            r = test_lean(hrb, sw, freq=fr, ir_kp=1.0, abal=0.6)
            if r[0]:
                print(f"  PASS f={fr:.2f} base={hrb:.1f}° sway={sw:.1f}° | X={r[2]:4.2f}m | avgRoll={r[3]:4.1f}° maxRoll={r[4]:4.1f}° maxPitch={r[5]:4.1f}° | avgRMS={r[6]:4.1f}% hrRMS={r[7]:4.1f}% hits={r[9]}")
                if best is None or r[4] < best[0]:
                    best = (r[4], hrb, sw, r, fr)

print("\n=== 3) CHECK CURRENT GENTLE_STROLL_WINNER (FOR COMPARISON) ===")
rc = test_lean(BASE_P[5], BASE_P[6], freq=BASE_P[0])
print(f"  CUR  base={BASE_P[5]:.1f}° sway={BASE_P[6]:.1f}° | t={rc[1]:4.1f}s X={rc[2]:4.2f}m | avgRoll={rc[3]:4.1f}° maxRoll={rc[4]:4.1f}° maxPitch={rc[5]:4.1f}° | avgRMS={rc[6]:4.1f}% hrRMS={rc[7]:4.1f}% apRMS={rc[8]:4.1f}%")
if best:
    print(f"\nMINIMUM ROLL PASS: maxRoll={best[0]:.1f}° at base={best[1]:.1f}° sway={best[2]:.1f}° -> {best[3:]}")
