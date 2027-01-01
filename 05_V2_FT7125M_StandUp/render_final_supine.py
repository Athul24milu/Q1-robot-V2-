"""Render 2x6 contact sheet of SUPINE_1p50Nm_final.json & SUPINE_0p92Nm_final.json + print exact state at catch!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_FT7125M.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
OPT = mujoco.MjvOption(); OPT.geomgroup[2] = 0; OPT.geomgroup[3] = 0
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

ren = mujoco.Renderer(m, height=240, width=300)
fig, axes = plt.subplots(2, 6, figsize=(18, 6.2), facecolor="#0f172a")
fig.suptitle("SUPINE Final Breakthrough — 1.50Nm (caught Z=182mm, p=-35°, dx=-42mm!) & 0.92Nm (Z=205mm, dx=+6mm!)", color="white", fontsize=11.5, weight="bold")
for ri, fn in enumerate(["SUPINE_1p50Nm_final.json", "SUPINE_0p92Nm_final.json"]):
    r = json.loads((DIR / fn).read_text()); patch(r["arm_t"])
    ws = [r["w1"]] + [r["params"][i*8:(i+1)*8] for i in range(5)]
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)
    prev = c0.copy()
    print(f"\n=== {fn} ===")
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:])
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
        prev = tgt.copy()
        bz = float(d.xpos[1,2])*1000; pt = math.degrees(math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])))
        dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
        qdeg = {k: round(math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX[f'L_{k}_servo'],0]]]),1) for k in ("hip_pitch","knee_pitch","ankle_pitch","shoulder_pitch","elbow_pitch")}
        print(f"  W{wi+1}: dur={dur:.2f}s Z={bz:5.1f} pitch={pt:+5.1f}° dx={dx:+5.1f}mm | q={qdeg}")
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(d.xpos[1,0]), 0.0, 0.16]; cam.distance = 0.95; cam.azimuth = 95; cam.elevation = -12
        ren.update_scene(d, camera=cam, scene_option=OPT)
        ax = axes[ri, wi]; ax.imshow(ren.render().copy())
        ax.set_title(f"{r['arm_t']:.2f}Nm W{wi+1} | Z={bz:.0f} p={pt:+.0f}° dx={dx:+.0f}", color="#4ade80" if (bz>150 and abs(dx)<55) else "white", fontsize=8)
        ax.set_axis_off()
plt.tight_layout(rect=[0,0,1,0.93])
plt.savefig(DIR / "supine_final_strip.png", dpi=110, facecolor="#0f172a")
print("\nSaved supine_final_strip.png")
