"""Render 2x5 contact sheet of SUPINE_0.92Nm & PRONE_FROG_0.92Nm from try_all_results.json."""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
RES = json.loads((DIR / "try_all_results.json").read_text())
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_FT7125M.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
OPT = mujoco.MjvOption(); OPT.geomgroup[2] = 0; OPT.geomgroup[3] = 0
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

def patch():
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -100, 85, 2.08); p("R_hip_pitch", -85, 100, 2.08)
    p("L_knee_pitch", -2, 130, 2.71); p("R_knee_pitch", -130, 2, 2.71)
    p("L_ankle_pitch", -55, 34.4, 1.51); p("R_ankle_pitch", -34.4, 55, 1.51)
    p("L_hip_roll", -8, 25, 2.29); p("R_hip_roll", -25, 8, 2.29)
    p("L_shoulder_pitch", -165, 100, 0.92); p("R_shoulder_pitch", -100, 165, 0.92)
    p("L_shoulder_roll", 3, 110, 0.92); p("R_shoulder_roll", -110, -3, 0.92)
    p("L_elbow_pitch", -54.4, 120, 0.92); p("R_elbow_pitch", -120, 54.4, 0.92)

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

patch()
ren = mujoco.Renderer(m, height=260, width=350)
fig, axes = plt.subplots(2, 5, figsize=(17.5, 6.8), facecolor="#0f172a")
fig.suptitle("Q1 V2 — SUPINE_0.92Nm (endZ=215mm) & PRONE_FROG_0.92Nm (endZ=234mm)", color="white", fontsize=12, weight="bold")
for ri, (key, euler, z0, v0) in enumerate([
    ("supine_0p92Nm",     (0, -90, 0), 0.08, [0, 4, 0, 0, 75, 16, 25]),
    ("prone_frog_0p92Nm", (0,  90, 0), 0.10, [0, 4, 0, 0, -55, 22, 65]),
]):
    params = RES[key]["params"]
    c0 = sym2c(v0)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, z0]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy()
    for wi in range(5):
        w = params[wi*8:(wi+1)*8]; dur = float(np.clip(w[0], 0.18, 1.1)); tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
        prev = tgt.copy()
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(d.xpos[1,0]), 0.0, 0.16]; cam.distance = 0.92; cam.azimuth = 95; cam.elevation = -12
        ren.update_scene(d, camera=cam, scene_option=OPT)
        bz = float(d.xpos[1,2])*1000; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
        ax = axes[ri, wi]; ax.imshow(ren.render().copy())
        ax.set_title(f"{key.split('_')[0].upper()} W{wi+1} | Z={bz:.0f}mm tilt={tl:.0f}°", color="white", fontsize=8.5)
        ax.set_axis_off()
plt.tight_layout(rect=[0,0,1,0.94])
plt.savefig(DIR / "try_all_strip.png", dpi=110, facecolor="#0f172a")
print("Saved try_all_strip.png")
