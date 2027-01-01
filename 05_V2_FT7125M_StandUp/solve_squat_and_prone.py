"""1) Prove Q1 V2 stands smoothly from deep squat (hp=-100, kp=130, ap=-55) -> home 274mm, held 2.0s!
2) Prove how to transition from PRONE -> HANDS-AND-KNEES -> DEEP SQUAT -> STAND!"""
import math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch(hp_l=100, kp_l=130, ap_l=55, sp_lo=-165, arm_t=0.92, hp_t=2.08, kp_t=2.71, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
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

# PART 1: Find exact squat -> stand (hp:kp:ap ratio keeping CoM centered on soles!)
print("=== PART 1: DEEP SQUAT -> STAND (EXACT 4x FT7125M + 10x MG996R @ 0.85x) ===")
patch(100, 130, 55, -145, arm_t=0.92)
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def run_from(euler_deg, z0, seq, label, verbose=True):
    c0 = v2c(seq[0][1])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler_deg, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z0]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(120): mujoco.mj_step(m, d)
    prev = c0.copy(); t = 0.0; pk = np.zeros(m.nu)
    for dur, v, note in seq:
        tgt = v2c(v); ns = max(1, int(round(dur / dt)))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
        prev = tgt.copy()
        if verbose:
            pitch = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
            print(f"  t={t:4.1f}s {note:22s}: Z={d.xpos[1,2]*1000:5.1f}mm pitch={pitch:+5.1f}° com-sole={dx:+5.1f}mm")
    ez = d.xpos[1,2]*1000; et = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
    ok = (ez > 250 and et < 10)
    print(f"==> {label}: {'PASS!!' if ok else 'no'} | endZ={ez:.1f}mm tilt={et:.1f}° | peaks: hp={pk[0]*100:.0f}% hr={pk[1]*100:.0f}% kp={pk[2]*100:.0f}% ap={pk[3]*100:.0f}% sp={pk[4]*100:.0f}%\n")
    return ok

# Keep ap=-55/-45/-30/-15 -> Notice earlier kp=100, ap=-40 with hp=-60 threw CoM BACK because of 20deg cant!
squat_seq = [
    (0.5, [-85, 16, 122, -46, -90, 12, 30], "deep crouch"),
    (1.2, [-62, 12, 102, -40, -70, 12, 45], "rise 1"),
    (1.2, [-35,  6,  64, -28, -45, 11, 65], "rise 2"),
    (1.2, [-12,  2,  24, -12, -18, 11, 80], "rise 3"),
    (1.0, [  0,  0,   0,   0,   0, 11, 86], "home"),
    (2.0, [  0,  0,   0,   0,   0, 11, 86], "HOLD 2s"),
]
run_from((0, 15, 0), 0.19, squat_seq, "Deep squat (hp-85, V2 strict 0.85x)")

squat_seq2 = [
    (0.5, [-75, 16, 118, -42, -95, 12, 30], "crouch hp-75"),
    (1.5, [-50, 10,  86, -34, -65, 12, 45], "rise 1"),
    (1.5, [-25,  4,  46, -20, -35, 11, 68], "rise 2"),
    (1.2, [  0,  0,   0,   0,   0, 11, 86], "home"),
    (2.0, [  0,  0,   0,   0,   0, 11, 86], "HOLD 2s"),
]
run_from((0, 10, 0), 0.21, squat_seq2, "Squat (hp-75, kp118, ap-42)")

# Check hp-100 deeper squat -> notice in deep squat, lean forward via ap=-52..-46!
squat_seq3 = [
    (0.5, [-100, 16, 130, -45, -100, 12, 20], "deep hp-100"),
    (1.0, [ -78, 14, 112, -40,  -85, 12, 35], "rise 1"),
    (1.0, [ -52,  9,  82, -32,  -60, 12, 50], "rise 2"),
    (1.0, [ -26,  4,  44, -18,  -30, 11, 70], "rise 3"),
    (1.0, [   0,  0,   0,   0,    0, 11, 86], "home"),
    (2.0, [   0,  0,   0,   0,    0, 11, 86], "HOLD 2s"),
]
run_from((0, 15, 0), 0.19, squat_seq3, "Deep squat (hp-100, kp130, ap-45)")

# PART 2: Real PRONE -> KNEEL -> TUCK FEET FLAT -> ROCK UP -> SQUAT -> STAND!
# Wait: what angle does `sp` need to be to LIFT a kneeling torso UP from `tilt=+70°` to `tilt=+15°`?!
# Check: WHEN base is at +70°, arms planted in front -> push arms straight UP/DOWN (straight arms sp=-100.. -60, ep=+86)
# NO! To push chest UP when base is tilted +70°, shoulders are at (x=+190, z=+160) -> hands are at (x=+190, z=0).
# If we **bend knee/hip forward** while **shoving hands backward toward feet**... wait: we need the feet to STAY put and the shoulders to rise UP and BACK!
# In MuJoCo prone, let's test the **TRUE** robot motion used by Darwin-OP / NAO / OP3:
#   1) Flat prone -> put hands flat beside head (`sp=-100, ep=0` -> elbows back, palms under shoulders!)
#   2) Tuck legs tight under belly (`hp=-100, kp=130, ap=-55`), push chest UP with arms (`sp=-40, ep=86` -> push straight down!)
#   3) **CRITICAL STEP (the one Darwin-OP does!):** Straighten **arms** to `sp=-110, ep=+86` (NO, lift hands UP while **thrusting hips DOWN & feet FLAT**, i.e. extend `hp: -100 -> -60`, NO — **flex `hp` even MORE**? No, **`ap` from `-55` -> `-20`?!** Let's sweep `ap` AND `sp` directly!)
print("=== PART 2: SWEEP EXACT REAL PRONE -> STAND (WITH ARM TORQUE CHECK) ===")
for arm_t in (0.92, 1.50, 2.50):
    patch(100, 130, 55, -165, arm_t=arm_t)
    # Key idea: at kneeling pose (Z=155, tilt=70°), put hands UNDER shoulders (sp=-50, ep=50)
    # then straighten elbow from ep=50->86 while holding hp=-100, kp=130, ap=-55, AND pull sp=-50->-85->-120
    # Wait: compare pushing sp from -115 -> -75 -> -35 vs -45 -> -85 -> -125!
    # When torso is +70°, shoulder=(+190, +160). At sp=-70, ep=+86, hand is behind shoulder (+115, 0) -> pushing sp=-70->-110 moves hand FORWARD (+115 -> +250), pushing torso BACK!
    # Wait: why didn't trace_pushup push torso back? Because feet were at `ap=-55` and **knees were touching ground**!
    seq_a = [
        (0.5, [  0,  4,   0,   0, -85, 22,  10], "arms by head"),
        (0.9, [-95, 14, 128, -55, -60, 22,  65], "hands & toes (tuck!)"),
        (0.8, [-95, 14, 128, -55, -100, 16, 86], "lift knees off floor!"),
        (0.9, [-100,14, 130, -55, -145, 14, 86], "shove straight back"),
        (0.7, [-100,14, 130, -55, -90, 12,  35], "pull up arms"),
        (1.0, [-60, 10,  96, -40, -70, 12,  45], "rise squat"),
        (1.0, [-25,  4,  46, -20, -35, 11,  68], "rise 2"),
        (1.0, [  0,  0,   0,   0,   0, 11,  86], "home"),
        (2.0, [  0,  0,   0,   0,   0, 11,  86], "HOLD"),
    ]
    run_from((0, 90, 0), 0.10, seq_a, f"PRONE shove arm={arm_t:.2f}Nm", verbose=False)

    # Compare **straight-leg downward dog -> HOP/WALK FEET FORWARD -> SQUAT -> STAND**:
    # 1) Hands-and-knees -> straight legs (hp=-75, kp=15, ap=-30) -> pelvis goes SUPER HIGH (227mm)!
    # 2) Then suddenly snap knees to 130 & hips to -100 & ankles to -55 + push hands backward!
    seq_b = [
        (0.5, [  0,  4,   0,   0, -45, 18,  70], "hands under chest"),
        (0.8, [-80, 10,  95, -40, -55, 18,  86], "push up to knees"),
        (0.9, [-95, 10,  25, -35, -75, 14,  86], "PIKE (hips HIGH!)"),
        (0.8, [-100,14, 128, -55, -80, 14,  86], "snap feet under hips!"),
        (0.9, [-100,14, 130, -55, -135, 12, 86], "push back to heels!"),
        (0.8, [-75, 14, 118, -42, -95, 12,  30], "deep squat"),
        (1.2, [-45,  8,  80, -32, -60, 12,  45], "rise 1"),
        (1.2, [-18,  3,  34, -15, -25, 11,  72], "rise 2"),
        (1.0, [  0,  0,   0,   0,   0, 11,  86], "home"),
        (2.0, [  0,  0,   0,   0,   0, 11,  86], "HOLD"),
    ]
    run_from((0, 90, 0), 0.10, seq_b, f"PRONE pike->squat arm={arm_t:.2f}Nm", verbose=False)
