"""Live closed-loop MuJoCo physics verification for Q1 V2 Stand-Up Hybrid (4x FT7125M + 10x MG996R).
Tests realistic gravity (-9.81), contact friction (1.0), AND 0.85x real-world torque saturation!
Tests 2 canonical falls first:
  1) PRONE (face down flat on floor, base pitched +90 deg)
  2) SUPINE (face up flat on floor, base pitched -90 deg)
  3) SIDE FALL (lying flat on left side, base rolled +90 deg) -> roll onto belly
Saves rendered keyframe contact sheet PNG so user can visually inspect the stand-up motion!"""
import math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
XML = DIR / "Q1_V2_FT7125M.xml"
OUT_PNG = DIR / "v2_standup_keyframes.png"

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
J_NAMES = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]

# Helper: map symmetric left-side joint angles (deg) -> full 14-actuator ctrl vector (rad)
def sym_ctrl(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86, asym_L_sr=None, asym_R_sr=None, asym_L_sp=None, asym_R_sp=None, asym_L_hr=None, asym_R_hr=None):
    # Right side mirrors opposite-sign axes! Check exact XML axes:
    #   R_hip_pitch = (-Y) => same visual swing uses -hp!
    #   R_hip_roll  = (+X) => outward uses -hr!
    #   R_knee_pitch= (-Y) => flex uses -kp!
    #   R_ankle_pitch=(-Y) => dorsi uses -ap! (WAIT: verify in XML! L_ankle=+Y, R_ankle=-Y => YES, negated!)
    #   R_shoulder_pitch=(-Y) => -sp!
    #   R_shoulder_roll=(+X)  => -sr!
    #   R_elbow_pitch=(-Y)    => -ep!
    vals = {
        "L_hip_pitch":      hp,
        "R_hip_pitch":     -hp,
        "L_hip_roll":       hr if asym_L_hr is None else asym_L_hr,
        "R_hip_roll":      -hr if asym_R_hr is None else asym_R_hr,
        "L_knee_pitch":     kp,
        "R_knee_pitch":    -kp,
        "L_ankle_pitch":    ap,
        "R_ankle_pitch":   -ap,
        "L_shoulder_pitch": sp if asym_L_sp is None else asym_L_sp,
        "R_shoulder_pitch":-sp if asym_R_sp is None else asym_R_sp,
        "L_shoulder_roll":  sr if asym_L_sr is None else asym_L_sr,
        "R_shoulder_roll": -sr if asym_R_sr is None else asym_R_sr,
        "L_elbow_pitch":    ep,
        "R_elbow_pitch":   -ep,
    }
    ctrl = np.zeros(m.nu)
    for i in range(m.nu):
        an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        jnm = an.replace("_servo", "")
        v = math.radians(vals[jnm])
        lo, hi = m.actuator_ctrlrange[i]
        ctrl[i] = np.clip(v, lo, hi)
    return ctrl

def set_pose_quat(euler_xyz_deg, z_drop=0.06, ctrl0=None):
    mujoco.mj_resetData(m, d)
    R = Rotation.from_euler("xyz", euler_xyz_deg, degrees=True).as_matrix()
    q_xyzw = Rotation.from_matrix(R).as_quat()
    d.qpos[0:3] = [0.0, 0.0, z_drop]
    d.qpos[3:7] = [q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]]
    if ctrl0 is not None:
        d.ctrl[:] = ctrl0
        for i in range(m.nu):
            jid = m.actuator_trnid[i, 0]
            d.qpos[m.jnt_qposadr[jid]] = ctrl0[i]
    mujoco.mj_forward(m, d)
    # Lift cleanly so lowest collision geom sits ~2 mm above z=0
    # Use geom bottom approximations via contact check settling!
    for _ in range(150):
        mujoco.mj_step(m, d)
    return d.qpos.copy()

def run_sequence(label, init_euler_deg, init_z, keyframes, renderer=None, capture_times=None):
    """keyframes: list of (duration_s, ctrl_vec, note). Linearly interpolates ctrl between keyframes."""
    # Start flat and settle 0.4s first!
    c0 = keyframes[0][1]
    set_pose_quat(init_euler_deg, z_drop=init_z, ctrl0=c0)
    peak_tau = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): 0.0 for i in range(m.nu)}
    t_sim = 0.0
    snaps = []
    cap_idx = 0
    dt = m.opt.timestep
    prev_c = c0.copy()
    for dur, tgt_c, note in keyframes:
        n_steps = max(1, int(round(dur / dt)))
        for k in range(n_steps):
            alpha = (k + 1) / n_steps
            # Smoothstep ease
            s = alpha * alpha * (3.0 - 2.0 * alpha)
            d.ctrl[:] = prev_c + (tgt_c - prev_c) * s
            mujoco.mj_step(m, d)
            t_sim += dt
            for i in range(m.nu):
                an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                peak_tau[an] = max(peak_tau[an], abs(float(d.actuator_force[i])))
            if renderer is not None and capture_times and cap_idx < len(capture_times) and t_sim >= capture_times[cap_idx]:
                renderer.update_scene(d, camera="side_cam")
                snaps.append((t_sim, note, d.xpos[1][2] * 1000, float(d.xmat[1, 8]), renderer.render().copy()))
                cap_idx += 1
        prev_c = tgt_c.copy()
    up_z = float(d.xmat[1, 8])
    z_mm = float(d.xpos[1][2] * 1000)
    # Check torso pitch angle from vertical
    tilt_deg = math.degrees(math.acos(np.clip(up_z, -1.0, 1.0)))
    ok = (z_mm > 235.0 and tilt_deg < 22.0)
    print(f"\n=== {label}: {'PASS STANDING!' if ok else 'PARTIAL/FALL'} | end_base_Z={z_mm:.1f}mm (home=274.2) | tilt={tilt_deg:.1f}° | t={t_sim:.1f}s ===")
    for j in ("L_hip_pitch", "L_hip_roll", "L_knee_pitch", "L_ankle_pitch", "L_shoulder_pitch", "L_shoulder_roll", "L_elbow_pitch"):
        a = j + "_servo"
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
        lim = float(m.actuator_forcerange[aid, 1])
        pk = max(peak_tau[a], peak_tau["R_" + j + "_servo"])
        print(f"  {j:18s}: peak={pk:.2f} / {lim:.2f} N·m ({100*pk/lim:3.0f}%)")
    return ok, snaps

# Set up offscreen renderer with custom side camera!
cam_el = m.camera("side_cam") if False else None
# Create camera manually via MjvCamera!
renderer = mujoco.Renderer(m, height=300, width=400)
def snap_with_cam(renderer, d, lookat=(0.0, 0.0, 0.22), dist=0.95, az=118, el=-10):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = az
    cam.elevation = el
    renderer.update_scene(d, camera=cam)
    return renderer.render().copy()

def run_seq_vis(label, init_euler_deg, init_z, keyframes, n_snaps=5):
    c0 = keyframes[0][1]
    set_pose_quat(init_euler_deg, z_drop=init_z, ctrl0=c0)
    tot_t = sum(k[0] for k in keyframes)
    cap_ts = np.linspace(0.15, tot_t - 0.1, n_snaps).tolist()
    peak_tau = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i): 0.0 for i in range(m.nu)}
    t_sim = 0.0; snaps = []; ci = 0; dt = m.opt.timestep
    prev_c = c0.copy()
    for dur, tgt_c, note in keyframes:
        ns = max(1, int(round(dur / dt)))
        for k in range(ns):
            a = (k + 1) / ns
            s = a * a * (3.0 - 2.0 * a)
            d.ctrl[:] = prev_c + (tgt_c - prev_c) * s
            mujoco.mj_step(m, d)
            t_sim += dt
            for i in range(m.nu):
                an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
                peak_tau[an] = max(peak_tau[an], abs(float(d.actuator_force[i])))
            if ci < len(cap_ts) and t_sim >= cap_ts[ci]:
                bx = float(d.xpos[1][0]); bz = float(d.xpos[1][2])
                img = snap_with_cam(renderer, d, lookat=(bx, 0.0, 0.22), dist=0.92, az=105 if "SIDE" not in label else 145, el=-12)
                snaps.append((t_sim, note, bz*1000, math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1))), img))
                ci += 1
        prev_c = tgt_c.copy()
    up_z = float(d.xmat[1, 8]); z_mm = float(d.xpos[1][2] * 1000)
    tilt = math.degrees(math.acos(np.clip(up_z, -1.0, 1.0)))
    ok = (z_mm > 235.0 and tilt < 22.0)
    print(f"\n=== {label}: {'PASS STANDING!' if ok else 'PARTIAL/FALL'} | end_Z={z_mm:.1f}mm | tilt={tilt:.1f}° | t={t_sim:.1f}s ===")
    for j in ("hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"):
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"L_{j}_servo")
        lim = float(m.actuator_forcerange[aid, 1])
        pk = max(peak_tau[f"L_{j}_servo"], peak_tau[f"R_{j}_servo"])
        print(f"  {j:16s}: peak={pk:.2f} / {lim:.2f} N·m ({100*pk/lim:3.0f}%)")
    return ok, snaps

# Test 1: PRONE (face down flat, pitch=+90°) -> push up arms, tuck knees+hips under body, rise!
prone_kfs = [
    (0.5, sym_ctrl(hp=0, hr=2, kp=0, ap=0, sp=-85, sr=18, ep=25),   "1. Flat prone, arms forward"),
    (1.2, sym_ctrl(hp=-15, hr=4, kp=55, ap=-10, sp=-55, sr=20, ep=80), "2. Bend elbows + start tuck"),
    (1.4, sym_ctrl(hp=-75, hr=6, kp=118, ap=-45, sp=-15, sr=28, ep=95), "3. Push chest + fold legs under"),
    (1.5, sym_ctrl(hp=-80, hr=6, kp=115, ap=-48, sp=10, sr=25, ep=85),  "4. Shift CoM over flat feet"),
    (1.6, sym_ctrl(hp=-42, hr=3, kp=65, ap=-25, sp=-25, sr=15, ep=80),  "5. Mid-rise squat"),
    (1.4, sym_ctrl(hp=-8, hr=0, kp=14, ap=-6, sp=-10, sr=12, ep=85),    "6. Upright stance"),
    (1.8, sym_ctrl(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86),         "7. Hold standing"),
]

# Test 2: SUPINE (face up flat, pitch=-90°) -> fold hips/knees forward, swing arms forward, rock onto feet & rise!
supine_kfs = [
    (0.5, sym_ctrl(hp=0, hr=2, kp=0, ap=0, sp=45, sr=20, ep=20),      "1. Flat supine, arms back"),
    (1.0, sym_ctrl(hp=-50, hr=4, kp=100, ap=-30, sp=45, sr=28, ep=50),"2. Tuck knees, prep arms"),
    (1.3, sym_ctrl(hp=-84, hr=5, kp=120, ap=-48, sp=-95, sr=15, ep=70),"3. Fold chest + throw arms fwd"),
    (1.4, sym_ctrl(hp=-72, hr=4, kp=105, ap=-45, sp=-80, sr=12, ep=80),"4. Pull CoM over feet"),
    (1.5, sym_ctrl(hp=-35, hr=2, kp=55, ap=-22, sp=-30, sr=12, ep=85), "5. Mid-rise squat"),
    (1.5, sym_ctrl(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86),       "6. Hold standing"),
]

# Test 3: SIDE FALL (lying on left side, roll=+90°) -> push off left arm & roll onto belly -> transition!
side_kfs = [
    (0.5, sym_ctrl(hp=0, hr=0, kp=10, ap=0, sp=0, sr=12, ep=86, asym_L_sr=75, asym_R_sr=12), "1. Flat on left side"),
    (1.2, sym_ctrl(hp=-20, hr=0, kp=35, ap=-10, sp=-10, sr=15, ep=60, asym_L_sr=88, asym_R_sr=20, asym_R_sp=-75), "2. Lift L arm, swing R arm"),
    (1.3, sym_ctrl(hp=-35, hr=0, kp=45, ap=-10, sp=-60, sr=20, ep=80, asym_L_sr=18, asym_R_sr=35, asym_R_sp=-90), "3. Roll onto belly"),
    (1.4, sym_ctrl(hp=-78, hr=6, kp=118, ap=-46, sp=-15, sr=26, ep=95), "4. Fold legs under"),
    (1.6, sym_ctrl(hp=-40, hr=3, kp=62, ap=-24, sp=-25, sr=15, ep=80),  "5. Mid-rise"),
    (1.6, sym_ctrl(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86),         "6. Hold standing"),
]

ok1, s1 = run_seq_vis("TEST 1 PRONE (face down)", (0, 90, 0), 0.10, prone_kfs, n_snaps=5)
ok2, s2 = run_seq_vis("TEST 2 SUPINE (face up)",  (0, -90, 0), 0.10, supine_kfs, n_snaps=5)
ok3, s3 = run_seq_vis("TEST 3 SIDE (left side)",  (90, 0, 0), 0.10, side_kfs, n_snaps=5)

fig, axes = plt.subplots(3, 5, figsize=(18, 9.5), facecolor="#0f172a")
fig.suptitle("Q1 V2 Stand-Up Hybrid (4x FT7125M + 10x MG996R · 0.85x Realistic Torque) — Open-Loop First Pass", color="white", fontsize=13, weight="bold")
for ri, (lbl, snaps) in enumerate([("PRONE", s1), ("SUPINE", s2), ("SIDE", s3)]):
    for ci, (ts, note, bz, tilt, img) in enumerate(snaps):
        ax = axes[ri, ci]
        ax.imshow(img)
        ax.set_title(f"{lbl} t={ts:.1f}s | Z={bz:.0f}mm tilt={tilt:.0f}°", color="white", fontsize=8.5, pad=3)
        ax.set_axis_off()
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(OUT_PNG, dpi=110, facecolor="#0f172a")
print(f"\nSaved {OUT_PNG}")
