"""Render prone_best.json + run fast ablation on hip range (-85 vs -100), knee (-2..122 vs 130),
ankle (-50 vs -55), and arm torque (0.92 vs 1.5 vs 2.1 Nm) to pinpoint the exact physical bottleneck!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
XML = DIR / "Q1_V2_FT7125M.xml"
best = json.loads((DIR / "prone_best.json").read_text())["params"]

m = mujoco.MjModel.from_xml_path(str(XML))
d = mujoco.MjData(m)
dt = m.opt.timestep
ACT_NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
ACT_IDX = {n: i for i, n in enumerate(ACT_NAMES)}

def vec_to_ctrl(v, mm=m):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {
        "L_hip_pitch": hp, "R_hip_pitch": -hp,
        "L_hip_roll": hr, "R_hip_roll": -hr,
        "L_knee_pitch": kp, "R_knee_pitch": -kp,
        "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
        "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp,
        "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
        "L_elbow_pitch": ep, "R_elbow_pitch": -ep,
    }
    ctrl = np.zeros(mm.nu)
    for n, val in vals.items():
        i = ACT_IDX[n + "_servo"]
        lo, hi = mm.actuator_ctrlrange[i]
        ctrl[i] = np.clip(math.radians(val), lo, hi)
    return ctrl

def reset_fall(euler_deg, z_drop, ctrl0, mm=m, dd=d):
    mujoco.mj_resetData(mm, dd)
    R = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
    q = Rotation.from_matrix(R).as_quat()
    dd.qpos[0:3] = [0.0, 0.0, z_drop]
    dd.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    dd.ctrl[:] = ctrl0
    for i in range(mm.nu):
        jid = mm.actuator_trnid[i, 0]
        dd.qpos[mm.jnt_qposadr[jid]] = ctrl0[i]
    mujoco.mj_forward(mm, dd)
    for _ in range(120):
        mujoco.mj_step(mm, dd)

# Render 6 snapshots of prone_best.json
renderer = mujoco.Renderer(m, height=300, width=400)
def snap(dd, dist=0.90, az=102, el=-12):
    cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(dd.xpos[1,0]), 0.0, 0.20]
    cam.distance = dist; cam.azimuth = az; cam.elevation = el
    renderer.update_scene(dd, camera=cam)
    return renderer.render().copy()

c_start = vec_to_ctrl([0, 2, 0, 0, -25, 18, 0])
c_home  = vec_to_ctrl([0, 0, 0, 0, 0, 11, 86])
kfs = [(0.35, c_start)]
for k in range(5):
    w = best[k*8:(k+1)*8]
    kfs.append((float(w[0]), vec_to_ctrl(w[1:])))
kfs.append((1.2, vec_to_ctrl([-10, 0, 18, -8, -10, 12, 80])))
kfs.append((2.0, c_home))

reset_fall((0, 90, 0), 0.10, c_start)
tot_t = sum(k[0] for k in kfs)
cap_ts = np.linspace(0.3, tot_t - 0.5, 6).tolist()
snaps = []; ci = 0; t = 0.0; prev = c_start.copy()
best_snap = None; best_z = 0.0; best_t = 0.0; best_tilt = 90.0
for dur, tgt in kfs:
    ns = max(1, int(round(dur / dt)))
    for s_i in range(ns):
        a = (s_i + 1) / ns; s = a*a*(3-2*a)
        d.ctrl[:] = prev + (tgt - prev) * s
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2]); tilt = math.degrees(math.acos(np.clip(d.xmat[1,8],-1,1)))
        if bz > best_z:
            best_z = bz; best_t = t; best_tilt = tilt; best_snap = snap(d)
        if ci < len(cap_ts) and t >= cap_ts[ci]:
            snaps.append((t, bz*1000, tilt, snap(d))); ci += 1
    prev = tgt.copy()

fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), facecolor="#0f172a")
fig.suptitle("PRONE CEM Best Diagnostics (Current V2: hp±85°, kp122°, ap-50°, 0.85x torque)", color="white", fontsize=12, weight="bold")
for i in range(6):
    ax = axes[i//4, i%4]
    ts, bz, tl, im = snaps[i]
    ax.imshow(im); ax.set_title(f"t={ts:.2f}s | Z={bz:.0f}mm tilt={tl:.1f}°", color="white", fontsize=9)
    ax.set_axis_off()
ax = axes[1, 2]; ax.imshow(best_snap); ax.set_title(f"PEAK t={best_t:.2f}s | Z={best_z*1000:.0f}mm tilt={best_tilt:.1f}°", color="#4ade80", fontsize=9); ax.set_axis_off()
axes[1, 3].set_axis_off()
axes[1, 3].text(0.05, 0.5, f"Peak base Z: {best_z*1000:.1f} mm\nAt peak tilt: {best_tilt:.1f}°\nEnd base Z: {float(d.xpos[1,2])*1000:.1f} mm", color="white", fontsize=11, va="center")
plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig(DIR / "diag_prone_best.png", dpi=110, facecolor="#0f172a")
print("Saved diag_prone_best.png")

# Quick scripted physics ablation: clean human-like PRONE push-up -> deep squat -> stand!
def test_scripted(label, hp_lim=85, kp_lim=122, ap_lim=50, hp_tau=2.08, sh_tau=0.92, el_tau=0.92, kp_tau=2.71, ap_tau=1.51):
    mm = mujoco.MjModel.from_xml_path(str(XML))
    dd = mujoco.MjData(mm)
    # Patch limits & torques in memory
    def set_j(jname, lo_d, hi_d, tau):
        jid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_ACTUATOR, jname + "_servo")
        mm.jnt_range[jid] = [math.radians(lo_d), math.radians(hi_d)]
        mm.actuator_ctrlrange[aid] = [math.radians(lo_d), math.radians(hi_d)]
        mm.actuator_forcerange[aid] = [-tau, tau]
    set_j("L_hip_pitch", -hp_lim, 85, hp_tau); set_j("R_hip_pitch", -85, hp_lim, hp_tau)
    set_j("L_knee_pitch", -2, kp_lim, kp_tau); set_j("R_knee_pitch", -kp_lim, 2, kp_tau)
    set_j("L_ankle_pitch", -ap_lim, 34.4, ap_tau); set_j("R_ankle_pitch", -34.4, ap_lim, ap_tau)
    for s in ("L_shoulder_pitch", "R_shoulder_pitch", "L_shoulder_roll", "R_shoulder_roll"):
        aid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_ACTUATOR, s + "_servo")
        mm.actuator_forcerange[aid] = [-sh_tau, sh_tau]
    for s in ("L_elbow_pitch", "R_elbow_pitch"):
        aid = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_ACTUATOR, s + "_servo")
        mm.actuator_forcerange[aid] = [-el_tau, el_tau]

    # Hand-crafted clean PRONE -> tuck feet under -> shove back onto flat soles -> stand!
    # Key: sp=-65, ep=+70 puts hands straight DOWN under shoulders; rolling sp=-110->-55, ep=+10 pushes chest BACK!
    c0 = vec_to_ctrl([0, 2, 0, 0, -55, 22, 65], mm)
    seq = [
        (0.4, [0, 2, 0, 0, -55, 22, 65]),                   # hands under chest
        (1.0, [-hp_lim, 8, kp_lim, -ap_lim, -60, 24, 25]),   # push chest up & tuck feet right underneath!
        (1.1, [-hp_lim, 12, kp_lim, -ap_lim, -95, 20, -25]), # extend arms to tilt chest back over soles!
        (1.0, [-hp_lim, 10, kp_lim, -ap_lim, -120, 14, -40]),# reach forward counter-balance!
        (1.1, [-hp_lim+15, 6, kp_lim-20, -ap_lim+8, -85, 12, 20]),
        (1.1, [-38, 2, 62, -26, -35, 12, 65]),
        (1.1, [0, 0, 0, 0, 0, 11, 86]),
        (2.0, [0, 0, 0, 0, 0, 11, 86]),
    ]
    reset_fall((0, 90, 0), 0.10, c0, mm, dd)
    prev = c0.copy(); best_z = 0.0; best_tilt = 90.0; pk = np.zeros(mm.nu)
    for dur, v in seq:
        tgt = vec_to_ctrl(v, mm)
        ns = max(1, int(round(dur / mm.opt.timestep)))
        for s_i in range(ns):
            a = (s_i + 1) / ns; s = a*a*(3-2*a)
            dd.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(mm, dd)
            best_z = max(best_z, float(dd.xpos[1,2]))
            best_tilt = min(best_tilt, math.degrees(math.acos(np.clip(dd.xmat[1,8],-1,1))))
            for i in range(mm.nu):
                pk[i] = max(pk[i], abs(float(dd.actuator_force[i])) / float(mm.actuator_forcerange[i,1]))
        prev = tgt.copy()
    ez = float(dd.xpos[1,2])*1000; et = math.degrees(math.acos(np.clip(dd.xmat[1,8],-1,1)))
    tag = "PASS!!" if (ez > 245 and et < 15) else "no"
    print(f"  {label:40s} | {tag:6s} | endZ={ez:5.1f} tilt={et:4.1f}° | bestZ={best_z*1000:5.1f} bt={best_tilt:4.1f}° | hp={pk[0]*100:3.0f}% sh={pk[4]*100:3.0f}% el={pk[6]*100:3.0f}%")

print("\n=== ABLATION (HAND-CRAFTED PUSH-BACK SEQUENCE) ===")
test_scripted("Base V2 (hp85 kp122 ap50, sh=0.92)")
test_scripted("hp=100 kp=125 ap=55, sh=0.92", hp_lim=100, kp_lim=125, ap_lim=55)
test_scripted("hp=100 kp=125 ap=55, sh=1.50 el=1.50", hp_lim=100, kp_lim=125, ap_lim=55, sh_tau=1.50, el_tau=1.50)
test_scripted("hp=100 kp=125 ap=55, sh=2.08 el=1.50", hp_lim=100, kp_lim=125, ap_lim=55, sh_tau=2.08, el_tau=1.50)
test_scripted("hp=100 kp=125 ap=55, ALL 2.5 Nm", hp_lim=100, kp_lim=125, ap_lim=55, hp_tau=2.5, kp_tau=2.71, ap_tau=2.0, sh_tau=2.5, el_tau=2.5)
test_scripted("hp=105 kp=130 ap=60, ALL 3.0 Nm", hp_lim=105, kp_lim=130, ap_lim=60, hp_tau=3.0, kp_tau=3.0, ap_tau=2.5, sh_tau=3.0, el_tau=3.0)
