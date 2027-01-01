"""Quick 3-second test of REAL humanoid prone stand-up (Burpee / Bear-Squat):
  1) Prone -> push chest up onto hands & knees (toes tucked under)
  2) Rock pelvis HIGH into bear squat on toes/soles (hp=-95..-100, kp=125, ap=-55)
  3) Push torso BACK over flat soles with arms (sp=-110 -> -60 -> -35, ep=+20 -> +75)
  4) Once upright over soles, keep arms FORWARD counter-balance & extend hips/knees with FT7125Ms!
Tests BOTH strict V2 (hp-85, 0.92Nm arms) AND shell-safe wider (hp-100, kp130, ap-55) + 1.5Nm/2.0Nm arms!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
PHYS_XML = DIR / "Q1_V2_physics_only.xml"
m = mujoco.MjModel.from_xml_path(str(PHYS_XML))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch(hp_l, kp_l, ap_l, hp_t=2.08, kp_t=2.71, ap_t=1.51, sp_t=0.92, sr_t=0.92, el_t=0.92, sp_lo=-145, kp_r=2.0, sr_hi=95):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
    p("L_shoulder_pitch", sp_lo, 55, sp_t); p("R_shoulder_pitch", -55, -sp_lo, sp_t)
    p("L_shoulder_roll", 3, sr_hi, sr_t); p("R_shoulder_roll", -sr_hi, -3, sr_t)
    p("L_elbow_pitch", -54.4, 120, el_t); p("R_elbow_pitch", -120, 54.4, el_t)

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

def run_seq(label, seq, init_v=(0, 2, 0, 0, -45, 22, 55), verbose=False):
    c0 = v2c(init_v)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(100): mujoco.mj_step(m, d)
    prev = c0.copy()
    best_up = (-1.0, 0.0, 90.0, 0.0) # (upz, z_mm, tilt, t)
    pk = np.zeros(m.nu); t = 0.0
    for dur, v, note in seq:
        tgt = v2c(v); ns = max(1, int(round(dur / dt)))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            upz = float(d.xmat[1, 8]); bz = float(d.xpos[1, 2])*1000
            tilt = math.degrees(math.acos(np.clip(upz, -1, 1)))
            if bz > 160 and tilt < best_up[2]:
                best_up = (upz, bz, tilt, t)
            for i in range(m.nu):
                pk[i] = max(pk[i], abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i,1]))
        prev = tgt.copy()
        if verbose:
            bz = float(d.xpos[1,2])*1000; tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
            print(f"    t={t:4.1f}s {note:24s} -> Z={bz:5.1f}mm tilt={tilt:5.1f}°")
    ez = float(d.xpos[1,2])*1000; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    ok = (ez > 240 and et < 18)
    print(f"{label:42s} | {'PASS!!' if ok else 'no    '} | endZ={ez:5.1f} tilt={et:5.1f}° | best(>160mm) Z={best_up[1]:5.1f} tilt={best_up[2]:4.1f}°@{best_up[3]:.1f}s | hp={pk[0]*100:3.0f}% kp={pk[2]*100:3.0f}% ap={pk[3]*100:3.0f}% sp={pk[4]*100:3.0f}% sr={pk[5]*100:3.0f}% el={pk[6]*100:3.0f}%")
    return ok, ez, et

# Real human-like bear-squat -> push back onto heels -> counterbalanced squat -> stand!
def seq_burpee(hp_l, kp_l, ap_l, push_sp=-40, push_ep=75, tuck_t=0.8, shove_t=0.8):
    return [
        (0.5, [  0,  4,   0,   0, -50, 22,  55], "hands under chest"),
        (tuck_t, [-hp_l, 12, kp_l, -ap_l, -70, 22,  25], "tuck knees+toes under"),
        (shove_t,[-hp_l, 14, kp_l, -ap_l, -110, 18,  70], "straight-arm push back"),
        (0.8, [-hp_l, 14, kp_l, -ap_l, push_sp, 18, push_ep], "shove torso upright!"),
        (0.8, [-hp_l, 12, kp_l, -ap_l, -95, 14,  10], "arms fwd counter-bal"),
        (1.0, [-55,   6,  92, -38, -60, 12,  45], "rise mid-squat"),
        (1.0, [-20,   2,  35, -15, -20, 12,  75], "almost upright"),
        (1.2, [  0,   0,   0,   0,   0, 11,  86], "home stance"),
        (1.5, [  0,   0,   0,   0,   0, 11,  86], "hold"),
    ]

# Strategy 2: KNEES-FIRST -> STRAIGHT-LEG PIKE (downward dog!) -> tuck knees while torso already pitched up!
def seq_pike(hp_l, kp_l, ap_l):
    return [
        (0.6, [  0,  4,   0,   0, -50, 20,  60], "hands under shoulders"),
        (0.8, [-60,  8, 100, -40, -55, 20,  40], "knees & hands"),
        (0.9, [-95, 12, 125, -55, -80, 16,  55], "bear hover on toes"),
        (0.8, [-95, 12, 125, -55, -35, 16,  80], "press straight down close"),
        (0.7, [-95, 12, 125, -55,  +5, 16,  50], "press back toward feet"),
        (0.7, [-95, 10, 120, -55, -90, 12,  10], "snap arms fwd!"),
        (1.0, [-50,  5,  85, -35, -50, 12,  45], "rise squat"),
        (1.0, [  0,  0,   0,   0,   0, 11,  86], "stand"),
        (1.5, [  0,  0,   0,   0,   0, 11,  86], "hold"),
    ]

# Strategy 3: KNEELING ROCK — lift torso UP by swinging arms UP/BACK from bent elbows while knees stay glued!
def seq_kneel_jump(hp_l, kp_l, ap_l, sp_push=-120, sp_end=-140):
    return [
        (0.5, [  0,  4,   0,   0, -80, 18,  20], "arms fwd"),
        (0.8, [-hp_l, 12, kp_l, -ap_l, -60, 18,  30], "deep tuck knees"),
        (0.5, [-hp_l, 12, kp_l, -ap_l, -95, 16,  85], "snap elbows straight!"),
        (0.6, [-hp_l, 12, kp_l, -ap_l, sp_push, 14, 15], "pop chest up + fwd"),
        (0.7, [-hp_l, 12, kp_l-5, -ap_l, sp_end, 12, -20], "throw arms fwd/up"),
        (0.9, [-55,   6,  90, -38, -65, 12,  35], "rise squat"),
        (0.9, [-18,   2,  32, -14, -15, 11,  80], "upright"),
        (1.5, [  0,   0,   0,   0,   0, 11,  86], "hold"),
    ]

# Strategy 4: HIGH-TORQUE ANATOMY PROBE — push straight off hands into squat with 40° pushback
def seq_shove_back(hp_l, kp_l, ap_l):
    return [
        (0.5, [-25,  6,  55, -20, -40, 20,  60], "crawl start"),
        (0.8, [-hp_l, 12, kp_l, -ap_l, -45, 20,  35], "tight tuck under"),
        (0.7, [-hp_l, 14, kp_l, -ap_l, -25, 18,   5], "walk hands in"),
        (0.6, [-hp_l, 14, kp_l, -ap_l, -65, 16,  45], "shove straight down"),
        (0.6, [-hp_l, 14, kp_l, -ap_l, -110, 14, 55], "push backward!"),
        (0.6, [-hp_l, 12, kp_l, -ap_l, -125, 12, 10], "arms fwd"),
        (1.0, [-50,   5,  85, -35, -55, 12,  45], "rise squat"),
        (1.0, [  0,   0,   0,   0,   0, 11,  86], "stand"),
        (1.5, [  0,   0,   0,   0,   0, 11,  86], "hold"),
    ]

print("=== TEST 1: REALISTIC V2 (4x FT7125M + 10x MG996R @ 0.85x) ===")
patch(85, 122, 50, sp_t=0.92, sr_t=0.92, el_t=0.92)
run_seq("V2 hp85 burpee", seq_burpee(85, 122, 50))
run_seq("V2 hp85 pike", seq_pike(85, 122, 50))
run_seq("V2 hp85 kneel_jump", seq_kneel_jump(85, 122, 50))
run_seq("V2 hp85 shove_back", seq_shove_back(85, 122, 50))

print("\n=== TEST 2: SHELL-SAFE WIDER (hp100, kp130, ap55) + 0.92Nm MG996R arms ===")
patch(100, 130, 55, sp_t=0.92, sr_t=0.92, el_t=0.92)
run_seq("Wider hp100 0.92Nm burpee", seq_burpee(100, 130, 55))
run_seq("Wider hp100 0.92Nm pike", seq_pike(100, 130, 55))
run_seq("Wider hp100 0.92Nm kneel_jump", seq_kneel_jump(100, 130, 55))
run_seq("Wider hp100 0.92Nm shove_back", seq_shove_back(100, 130, 55))

print("\n=== TEST 3: FIND EXACT MINIMUM ARM TORQUE / SPEED ===")
for arm_t in (1.2, 1.8, 2.5, 4.0):
    patch(100, 130, 55, hp_t=2.5, kp_t=2.71, ap_t=1.8, sp_t=arm_t, sr_t=arm_t, el_t=arm_t)
    run_seq(f"hp100 arm={arm_t:.1f}Nm pike", seq_pike(100, 130, 55))
    run_seq(f"hp100 arm={arm_t:.1f}Nm shove_back", seq_shove_back(100, 130, 55))
    run_seq(f"hp100 arm={arm_t:.1f}Nm kneel_jump", seq_kneel_jump(100, 130, 55))

print("\n=== TEST 4: VERBOSE CHECK BEST ARM=2.5Nm ===")
patch(100, 130, 55, hp_t=2.5, kp_t=2.71, ap_t=1.8, sp_t=2.5, sr_t=2.5, el_t=2.5)
run_seq("hp100 arm=2.5Nm kneel_jump", seq_kneel_jump(100, 130, 55), verbose=True)
