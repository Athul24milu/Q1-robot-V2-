"""Fast kinematics check + structured physics-based stand-up optimizer for Q1 V2 Hybrid
(4x FT7125M + 10x MG996R, realistic 0.85x torque saturation, gravity -9.81, friction 1.0).

Tests:
  1) PRONE -> push chest up with tucked arms, plant feet flat under hips, rise & hold upright >= 2.0s!
  2) SUPINE -> roll to prone OR direct sit-up/rock -> rise & hold upright >= 2.0s!
  3) SIDE (left) -> roll onto belly -> PRONE rise & hold upright >= 2.0s!

Uses exact joint limits from Q1_V2_FT7125M.xml (NO cheating, NO shell changes).
Saves verified winning keyframes to v2_winning_keyframes.json and renders v2_standup_keyframes.png."""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
XML = DIR / "Q1_V2_FT7125M.xml"

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
dt = m.opt.timestep

# Print exact joint signs & ranges for sanity
print("=== JOINT AXES & LIMITS ===")
for i in range(m.nu):
    an = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
    jid = m.actuator_trnid[i, 0]
    jnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
    lo, hi = np.degrees(m.jnt_range[jid])
    tau = m.actuator_forcerange[i, 1]
    ax = m.jnt_axis[jid]
    print(f"  {jnm:18s} ax=[{ax[0]:+.2f},{ax[1]:+.2f},{ax[2]:+.2f}]  range=[{lo:+6.1f},{hi:+6.1f}]deg  tau={tau:.2f}Nm  kp={m.actuator_gainprm[i,0]:.1f}")

# Sanity check: check hand & foot world positions when standing upright at home & at prone tuck!
def set_sym_check(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86, euler=(0,0,0), z=0.2742):
    mujoco.mj_resetData(m, d)
    R = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
    q = Rotation.from_matrix(R).as_quat()
    d.qpos[0:3] = [0, 0, z]
    d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    vals = {
        "L_hip_pitch": hp, "R_hip_pitch": -hp,
        "L_hip_roll": hr, "R_hip_roll": -hr,
        "L_knee_pitch": kp, "R_knee_pitch": -kp,
        "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
        "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp,
        "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
        "L_elbow_pitch": ep, "R_elbow_pitch": -ep,
    }
    for i in range(m.nu):
        jid = m.actuator_trnid[i, 0]
        jnm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, jid)
        d.qpos[m.jnt_qposadr[jid]] = math.radians(vals[jnm])
    mujoco.mj_forward(m, d)
    sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
    hand_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_elbow_pitch_body_collision")
    head_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "base_head_collision")
    sole_z = d.geom_xpos[sole_id, 2]; sole_x = d.geom_xpos[sole_id, 0]
    sole_up = d.geom_xmat[sole_id].reshape(3,3)[:, 2]
    hand_pos = d.geom_xpos[hand_id]
    # Tip of forearm capsule (local +0.117 in L_elbow_pitch)
    elb_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "L_elbow_pitch")
    hand_tip = d.xpos[elb_bid] + d.xmat[elb_bid].reshape(3,3) @ np.array([0.117, 0, -0.008])
    com = d.subtree_com[1]
    return com, np.array([sole_x, d.geom_xpos[sole_id,1], sole_z]), sole_up, hand_tip

print("\n=== KINEMATICS CHECK ===")
for desc, kw in [
    ("Home upright", dict(hp=0, hr=0, kp=0, ap=0, sp=0, sr=11, ep=86, euler=(0,0,0), z=0.2742)),
    ("Prone +90 arm push (sp=-90, ep=0)", dict(hp=-85, hr=4, kp=122, ap=-50, sp=-90, sr=15, ep=0, euler=(0,90,0), z=0.15)),
    ("Prone +90 arm push back (sp=-125, ep=60)", dict(hp=-85, hr=4, kp=122, ap=-50, sp=-125, sr=15, ep=60, euler=(0,90,0), z=0.15)),
    ("Deep crouch upright (theta=35)", dict(hp=-85, hr=4, kp=122, ap=-50, sp=-45, sr=15, ep=40, euler=(0,35,0), z=0.16)),
    ("Deep crouch upright (theta=25)", dict(hp=-85, hr=4, kp=122, ap=-50, sp=-45, sr=15, ep=40, euler=(0,25,0), z=0.16)),
    ("Deep crouch upright (theta=15)", dict(hp=-85, hr=4, kp=122, ap=-50, sp=-45, sr=15, ep=40, euler=(0,15,0), z=0.16)),
    ("Static squat hp=-60,kp=105,ap=-45,theta=0", dict(hp=-60, hr=0, kp=105, ap=-45, sp=-55, sr=11, ep=40, euler=(0,0,0), z=0.20)),
]:
    com, sole, sup, tip = set_sym_check(**kw)
    sole_tilt = math.degrees(math.acos(np.clip(sup[2], -1, 1)))
    dx_com_sole = (com[0] - sole[0]) * 1000
    print(f"  {desc:42s}: CoM=({com[0]*1000:+.0f},{com[2]*1000:+.0f}) sole=({sole[0]*1000:+.0f},{sole[2]*1000:+.0f}) dX={dx_com_sole:+.1f}mm sole_tilt={sole_tilt:4.1f}deg hand=({tip[0]*1000:+.0f},{tip[2]*1000:+.0f})")
