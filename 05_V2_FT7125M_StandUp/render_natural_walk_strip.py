"""Render 6-frame stride contact sheet of NATURAL_WALK_PASS.json (one full left-right gait cycle at t=4.0..4.6s)
so we visually confirm tall posture, long strides, swinging bent arms, and zero awkwardness!"""
import json, math, sys
from pathlib import Path
import numpy as np, mujoco
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import opt_v2_natural_walk as nw

NW = json.loads((DIR / "NATURAL_WALK_PASS.json").read_text())
P = NW["params"]

m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_FT7125M.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
OPT = mujoco.MjvOption(); OPT.geomgroup[2] = 0; OPT.geomgroup[3] = 0

# Point nw's module globals to full visual model for exact parity!
nw.m, nw.d = m, d
nw.patch()

crouch, hp_b, ap_b, hr_base = P[1], P[8], P[9], P[5]
hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
c_init = nw.asym2c([hp0, hr_base, crouch, ap0, -4, 12, 58], [hp0, hr_base, crouch, ap0, -4, 12, 58])
d.ctrl[:] = c_init
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
mujoco.mj_forward(m, d)
for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

ren = mujoco.Renderer(m, height=340, width=420)
fig, axes = plt.subplots(2, 6, figsize=(19, 7.6), facecolor="#0f172a")
fig.suptitle("Q1 V2 NATURAL WALK STRIDE CYCLE — Active Bent-Arm Swing + IMU Balance (0.31 m/s, 8.7° avg tilt, 0 hits!)", color="white", fontsize=12, weight="bold")

cap_ts = [4.00 + k * (1.0 / P[0]) / 6.0 for k in range(6)]
t = 0.0; ci = 0
while ci < 6:
    d.ctrl[:] = nw.walk_ctrl(t, P)
    mujoco.mj_step(m, d); t += dt
    if t >= cap_ts[ci]:
        bx, by = float(d.xpos[1,0]), float(d.xpos[1,1])
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        for row, az, el, dist in [(0, 92, -10, 1.15), (1, 138, -16, 1.28)]:
            cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [bx + 0.03, by, 0.28]; cam.distance = dist; cam.azimuth = az; cam.elevation = el
            ren.update_scene(d, camera=cam, scene_option=OPT)
            ax = axes[row, ci]; ax.imshow(ren.render().copy())
            ax.set_title(f"{'SIDE' if row==0 else '3/4'} t={t:.2f}s | X={bx:.2f}m tl={tilt:.1f}°", color="white", fontsize=8)
            ax.set_axis_off()
        ci += 1
plt.tight_layout(rect=[0,0,1,0.94])
plt.savefig(DIR / "natural_walk_strip.png", dpi=110, facecolor="#0f172a")
print("Saved natural_walk_strip.png")
