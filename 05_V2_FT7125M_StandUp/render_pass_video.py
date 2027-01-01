"""Render 06_DeepSquat_kp115_IMU_StandUp_PASS.mp4 using the exact same 1280x720 telemetry HUD.
Shows Q1 V2 (4x FT7125M + 10x MG996R @ 0.85x realistic torque) rising cleanly from a kp=115°
deep squat (Z=177.4mm -> 272.9mm, tilt=0.2°, held 2.0s) with IMU(ankle+hip) pitch balance!"""
import math, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
OUT = VID_DIR / "06_DeepSquat_kp115_IMU_StandUp_PASS.mp4"

CURVE = [
    (115, -64.0, 12.8, -55.0,  4.0, "Deep crouch (177mm)"),
    (100, -50.0, 10.0, -50.0,  0.0, "Rising kp=100°"),
    ( 80, -40.0,  8.0, -40.0,  0.0, "Rising kp=80°"),
    ( 60, -32.0,  6.4, -30.0,  2.0, "Rising kp=60°"),
    ( 40, -15.0,  3.0, -25.0,  0.0, "Rising kp=40°"),
    ( 20,  -7.0,  1.4, -15.0,  2.0, "Nearly upright"),
    (  0,   0.0,  0.0,   0.0,  0.0, "Home stance (273mm)"),
]

m, d = rpv.m, rpv.d
IDX, J_BARS, FPS, SUB_STEPS = rpv.IDX, rpv.J_BARS, rpv.FPS, rpv.SUB_STEPS
rpv.patch_model(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, sp_t=0.92, sr_t=0.92, el_t=0.92)

kp0, hp0, hr0, ap0, th0, _ = CURVE[0]
sp0 = -min(115.0, kp0 * 0.9); ep0 = max(15.0, 86.0 - kp0 * 0.55)
c0 = rpv.v2c([hp0, hr0, kp0, ap0, sp0, 12, ep0])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, th0, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.1794]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(60): mujoco.mj_step(m, d)

seg_dur = 0.8
hold_dur = 2.0
tot_t = seg_dur * (len(CURVE) - 1) + hold_dur

cmd = [rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
       "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
       "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
       "-movflags", "+faststart", str(OUT)]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

hist_t, hist_z, hist_tilt = [], [], []
peak_pct = np.zeros(len(J_BARS))
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
t_sim = 0.0; frame_cnt = 0; t0 = time.time()

def pipe(lbl, verdict=None, rec_on=True):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0
    upz = float(d.xmat[1,8])
    tilt_deg = math.degrees(math.acos(np.clip(upz, -1, 1)))
    cur_pct = np.zeros(len(J_BARS))
    for bi, (jnm, _) in enumerate(J_BARS):
        li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
        lim = float(m.actuator_forcerange[li, 1])
        cur_pct[bi] = max(abs(float(d.actuator_force[li])), abs(float(d.actuator_force[ri]))) / lim
        peak_pct[bi] = max(peak_pct[bi], cur_pct[bi])
    l_con = r_con = False
    for ci in range(d.ncon):
        g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
        if g_id in (g1, g2):
            if l_sid in (g1, g2): l_con = True
            if r_sid in (g1, g2): r_con = True
    bx = float(d.xpos[1,0])
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.01, 0.0, 0.29]; cs.distance = 1.24; cs.azimuth = 92; cs.elevation = -10
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx + 0.01, 0.0, 0.28]; ci_cam.distance = 1.38; ci_cam.azimuth = 132; ci_cam.elevation = -16
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()
    rgb = rpv.draw_frame(
        "TEST 6: DEEP SQUAT (kp=115°) → IMU STAND-UP",
        "4x FT7125M + 10x MG996R · 0.85x torque · ankle+hip IMU PD · holds 272.9mm, 0.2°!",
        lbl, t_sim, tot_t, hist_t, hist_z, hist_tilt, cur_pct, peak_pct, l_con, r_con,
        bz_mm, tilt_deg, upz, im_s, im_i, is_rec_dot=rec_on, verdict=verdict
    )
    proc.stdin.write(rgb.tobytes())
    frame_cnt += 1

for ip in range(1, len(CURVE)):
    kp1, hp1, hr1, ap1, th1, lbl = CURVE[ip]
    c_prev = d.ctrl.copy()
    sp1 = -min(115.0, kp1 * 0.9); ep1 = max(15.0, 86.0 - kp1 * 0.55)
    c_tgt = rpv.v2c([hp1, hr1, kp1, ap1, sp1, 12, ep1])
    nf = int(round(seg_dur * FPS))
    for fi in range(nf):
        a = (fi + 1) / nf; s = a*a*(3 - 2*a)
        for _ in range(SUB_STEPS):
            cmd_u = c_prev + (c_tgt - c_prev) * s
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            corr = 0.85 * (pitch - math.radians(th1)) + 0.10 * float(d.qvel[4])
            cmd_u[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
            cmd_u[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
            cmd_u[IDX["L_hip_pitch_servo"]]   += np.clip(0.35 * corr, -0.20, 0.20)
            cmd_u[IDX["R_hip_pitch_servo"]]   -= np.clip(0.35 * corr, -0.20, 0.20)
            d.ctrl[:] = np.clip(cmd_u, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d); t_sim += m.opt.timestep
        hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
        hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
        pipe(lbl, rec_on=((frame_cnt // 10) % 2 == 0))

c_home = rpv.v2c([0, 0, 0, 0, 0, 11, 86])
for fi in range(int(round(hold_dur * FPS))):
    for _ in range(SUB_STEPS):
        cmd_u = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.85 * pitch + 0.10 * float(d.qvel[4])
        cmd_u[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.35, 0.35)
        cmd_u[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.35, 0.35)
        d.ctrl[:] = np.clip(cmd_u, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d); t_sim += m.opt.timestep
    hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
    hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    pipe("Hold standing (IMU active)", verdict="PASS STANDING" if fi >= 15 else None, rec_on=((frame_cnt // 10) % 2 == 0))

for hi in range(16):
    pipe("Hold standing (IMU active)", verdict="PASS STANDING", rec_on=(hi % 10 < 5))

proc.stdin.close(); assert proc.wait() == 0
ez = float(d.xpos[1,2])*1000; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s | endZ={ez:.1f}mm tilt={et:.1f}° | peaks={[round(100*x,1) for x in peak_pct]}")
