"""Print Case A/B/C waypoints + save high-res keyframe strips for Case A, Case B, Case C + check encoder."""
import json, math, shutil
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
SRC_XML = DIR / "Q1_V2_FT7125M.xml"
RES = json.loads((DIR / "prone_test_results.json").read_text())

print("ffmpeg:", shutil.which("ffmpeg"))
try:
    import imageio_ffmpeg
    print("imageio_ffmpeg:", imageio_ffmpeg.get_ffmpeg_exe())
except Exception as e:
    print("imageio_ffmpeg: NO", e)

for k, v in RES.items():
    print(f"\n{k}: pass={v['passed']} minTilt={v['min_tilt']:.1f} endZ={v['end_z_mm']:.1f} endTilt={v['end_tilt']:.1f} | peaks={v['peak_pct']}")
    for i in range(v["n_wp"]):
        w = v["params"][i*8:(i+1)*8]
        print(f"  W{i+1}: dur={w[0]:.2f}s  " + " ".join(f"{x:+6.1f}" for x in w[1:]))

# Render quick 6-frame strip of Case A, B, C using visual XML
def patch_model(m, hp_lim, kp_lim, ap_lim, sp_tau, sr_tau, el_tau, sp_lo):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_lim, 85, 2.08); p("R_hip_pitch", -85, hp_lim, 2.08)
    p("L_knee_pitch", -2, kp_lim, 2.71); p("R_knee_pitch", -kp_lim, 2, 2.71)
    p("L_ankle_pitch", -ap_lim, 34.4, 1.51); p("R_ankle_pitch", -34.4, ap_lim, 1.51)
    p("L_shoulder_pitch", sp_lo, 55, sp_tau); p("R_shoulder_pitch", -55, -sp_lo, sp_tau)
    p("L_shoulder_roll", 3, 95, sr_tau); p("R_shoulder_roll", -95, -3, sr_tau)
    p("L_elbow_pitch", -54.4, 120, el_tau); p("R_elbow_pitch", -120, 54.4, el_tau)

def get_v2c(m):
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    idx = {n: i for i, n in enumerate(names)}
    lo, hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
    def fn(v):
        hp, hr, kp, ap, sp, sr, ep = v
        vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
                "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
                "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
                "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
        c = np.zeros(m.nu)
        for n, val in vals.items():
            i = idx[n + "_servo"]; c[i] = np.clip(math.radians(val), lo[i], hi[i])
        return c
    return fn

m = mujoco.MjModel.from_xml_path(str(SRC_XML))
d = mujoco.MjData(m)
renderer = mujoco.Renderer(m, height=270, width=360)

configs = [
    ("caseA_strict_v2",        85, 122, 50, 0.92, 0.92, 0.92, -125, "Case A: Strict V2 (hp-85, 0.92Nm arms)"),
    ("caseB_wider_mg996r_arms",100, 130, 55, 0.92, 0.92, 0.92, -145, "Case B: Wider (hp-100, 0.92Nm arms)"),
    ("caseC_wider_1p5Nm_arms", 100, 130, 55, 1.50, 1.50, 1.50, -145, "Case C: Wider (hp-100, 1.50Nm arms)"),
]

fig, axes = plt.subplots(3, 5, figsize=(18, 9.2), facecolor="#0f172a")
fig.suptitle("Q1 V2 Prone Stand-Up CEM Cases A/B/C — Peak Upright Moments & End Pose", color="white", fontsize=13, weight="bold")
for ri, (key, hp_l, kp_l, ap_l, sp_t, sr_t, el_t, sp_lo, title) in enumerate(configs):
    patch_model(m, hp_l, kp_l, ap_l, sp_t, sr_t, el_t, sp_lo)
    v2c = get_v2c(m)
    params = RES[key]["params"]; n_wp = RES[key]["n_wp"]
    c_start = v2c([0, 2, 0, 0, -55, 22, 65]); c_home = v2c([0, 0, 0, 0, 0, 11, 86])
    kfs = [(0.3, c_start)] + [(float(np.clip(params[i*8], 0.35, 1.5)), v2c(params[i*8+1:(i+1)*8])) for i in range(n_wp)] + [(1.0, c_home), (2.0, c_home)]
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, 0.10]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c_start
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_start[i]
    mujoco.mj_forward(m, d)
    for _ in range(100): mujoco.mj_step(m, d)
    tot = sum(k[0] for k in kfs)
    caps = [0.6, 2.0, 3.8, None, tot - 0.1]
    snaps = [None]*5; min_tilt = 180.0; best_qpos = None; best_info = None
    t = 0.0; prev = c_start.copy(); dt = m.opt.timestep
    def render_it():
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [float(d.xpos[1,0]), 0.0, 0.19]; cam.distance = 0.88; cam.azimuth = 102; cam.elevation = -10
        renderer.update_scene(d, camera=cam); return renderer.render().copy()
    for dur, tgt in kfs:
        ns = max(1, int(round(dur / dt)))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            bz = float(d.xpos[1,2])*1000; tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
            if tilt < min_tilt:
                min_tilt = tilt; best_qpos = d.qpos.copy(); best_info = (t, bz, tilt)
            for ci, ct in enumerate(caps):
                if ct is not None and snaps[ci] is None and t >= ct:
                    snaps[ci] = (t, bz, tilt, render_it())
        prev = tgt.copy()
    d.qpos[:] = best_qpos; mujoco.mj_forward(m, d)
    snaps[3] = (best_info[0], best_info[1], best_info[2], render_it())
    for ci in range(5):
        ax = axes[ri, ci]
        ts, bz, tl, im = snaps[ci]
        lbl = f"PEAK t={ts:.1f}s" if ci == 3 else f"t={ts:.1f}s"
        ax.imshow(im); ax.set_title(f"{title.split(':')[0]} {lbl} | Z={bz:.0f}mm tilt={tl:.1f}°", color="#4ade80" if ci==3 else "white", fontsize=8.2)
        ax.set_axis_off()
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig(DIR / "prone_cases_ABC_strip.png", dpi=110, facecolor="#0f172a")
print(f"\nSaved {DIR / 'prone_cases_ABC_strip.png'}")
