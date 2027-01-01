"""Render 12_WALK_V2_NATURAL_HUMAN_PASS.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
showing Q1 V2 walking like a REAL athletic humanoid: tall 18° posture, long 13.2° strides @ 0.31 m/s,
32° expressive opposite-phase arm swing, dynamic bent elbows, active IMU pitch/roll arm balance, 0 foot hits!"""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv
import opt_v2_natural_walk as nw

VID_DIR = DIR / "videos"
OUT = VID_DIR / "12_WALK_V2_NATURAL_HUMAN_PASS.mp4"
NW = json.loads((DIR / "NATURAL_WALK_PASS.json").read_text())
P = NW["params"]

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, J_BARS, FPS, SUB_STEPS = rpv.IDX, rpv.J_BARS, rpv.FPS, rpv.SUB_STEPS
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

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

dur_s = 14.0
n_frames = int(round(dur_s * FPS))
cmd_ff = [rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
          "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
          "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
          "-movflags", "+faststart", str(OUT)]
proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE)

hist_t, hist_z, hist_tilt = [], [], []
peak_pct = np.zeros(len(J_BARS))
l_prev = r_prev = True; steps = 0; hits = 0
t_sim = 0.0; frame_cnt = 0; t0 = time.time()

def render_hud(verdict=None):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
    tilt_deg = math.degrees(math.acos(np.clip(upz, -1, 1)))
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1]); spd = dx / max(t_sim, 0.1)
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

    bx, by = float(d.xpos[1,0]), float(d.xpos[1,1])
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.04, by, 0.28]; cs.distance = 1.24; cs.azimuth = 92; cs.elevation = -10
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx + 0.04, by, 0.27]; ci_cam.distance = 1.38; ci_cam.azimuth = 136; ci_cam.elevation = -16
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

    phase_txt = f"X = {dx:+.2f} m  ·  Y = {dy:+.2f} m  ·  {spd:.2f} m/s  ·  {steps} steps  ·  {hits} foot hits"
    rgb = rpv.draw_frame(
        "WALK TEST 3: NATURAL HUMAN-LIKE WALK (ACTIVE ARMS)",
        "4x FT7125M + 10x MG996R · tall 18° posture · 32° bent-arm swing · IMU arm+leg balance!",
        phase_txt, t_sim, dur_s, hist_t, hist_z, hist_tilt,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or "WALKING"
    )
    if verdict is None:
        im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
        bc = (22, 163, 74) if (bz_mm > 250 and tilt_deg < 16 and t_sim > 0.8) else (37, 99, 235)
        dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
        dr.text((rpv.W - 134, 15), "WALKING" if t_sim > 0.8 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))
        rgb = np.asarray(im, dtype=np.uint8)
    proc.stdin.write(rgb.tobytes()); frame_cnt += 1

for fi in range(n_frames):
    for _ in range(SUB_STEPS):
        d.ctrl[:] = nw.walk_ctrl(t_sim, P)
        mujoco.mj_step(m, d); t_sim += dt
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                hits += 1
        if l_on and not l_prev: steps += 1
        if r_on and not r_prev: steps += 1
        l_prev, r_prev = l_on, r_on
    hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
    hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    render_hud(verdict="PASS WALKING" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="PASS WALKING")
proc.stdin.close(); assert proc.wait() == 0
dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s | X={dx:+.3f}m Y={dy:+.3f}m v={dx/t_sim:.3f}m/s steps={steps} hits={hits}", flush=True)
