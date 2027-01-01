"""Print exact millisecond-by-millisecond trace of SUPINE_1p50Nm W5->W6->W7 so we catch 0.0° dead on!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t):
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
    p("L_shoulder_pitch", -165, 100, arm_t, 16, 0.20); p("R_shoulder_pitch", -100, 165, arm_t, 16, 0.20)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20);     p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20);   p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20)

def sym2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

r = json.loads((DIR / "SUPINE_1p50Nm_final.json").read_text())
patch(1.50)
ws = [r["w1"]] + [r["params"][i*8:(i+1)*8] for i in range(5)]
print("EXACT W5:", [round(x,1) for x in ws[4]])
print("EXACT W6:", [round(x,1) for x in ws[5]])

c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(70): mujoco.mj_step(m, d)
prev = c0.copy()
for w in ws[:5]:
    dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
    for si in range(ns):
        a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
        d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
    prev = tgt.copy()

# Trace W6 every 0.04s AND KEEP HOLDING W6 for another 0.8s to see where momentum carries Q1!
w6 = ws[5]; tgt = sym2c(w6[1:]); dur = float(np.clip(w6[0], 0.16, 0.90))
print("\n=== TRACE W6 + FREE COAST ===")
t = 0.0
for si in range(int((dur + 0.60) / dt)):
    if si < int(dur / dt):
        a = (si + 1) / int(dur / dt); s = 0.5*a + 0.5*a*a*(3 - 2*a)
        d.ctrl[:] = prev + (tgt - prev) * s
    else:
        d.ctrl[:] = tgt
    mujoco.mj_step(m, d); t += dt
    if si % 20 == 0:
        bz = float(d.xpos[1,2])*1000; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
        dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
        wy = math.degrees(float(d.qvel[4]))
        q_hp = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_hip_pitch_servo"],0]]])
        q_kp = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"],0]]])
        q_ap = math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_ankle_pitch_servo"],0]]])
        print(f"  +{t:.2f}s: Z={bz:5.1f}mm pitch={pt:+6.1f}° dx={dx:+6.1f}mm wy={wy:+6.0f}°/s | hp={q_hp:+5.1f} kp={q_kp:+5.1f} ap={q_ap:+5.1f}")
print("\n(NOTE: notice exact sign of wy and whether dx crosses from -56mm to +20mm -> THAT tells us the exact W7!)")
