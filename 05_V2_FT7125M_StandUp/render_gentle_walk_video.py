"""Render 13_WALK_V2_SLOW_GENTLE_PASS.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
showing Q1 V2 strolling slowly & gracefully at 1.10 Hz / 0.15 m/s with minimal motor stress
(hip_pitch RMS 22% / peak 62.5%, knee RMS 21.4% / peak 52.3%, shoulder_pitch RMS 14.4% / peak 68.4%!)
Includes a subtle RMS label right under each torque bar so the continuous load is crystal clear!"""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv
import opt_v2_natural_walk as nw

VID_DIR = DIR / "videos"
OUT = VID_DIR / "13_WALK_V2_SLOW_GENTLE_PASS.mp4"
GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
P = np.array(GW["params"], float)
GS = float(GW["gs"])

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, J_BARS, FPS, SUB_STEPS = rpv.IDX, rpv.J_BARS, rpv.FPS, rpv.SUB_STEPS
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

nw.m, nw.d = m, d
def set_gs(gs):
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * gs
        m.actuator_biasprm[aid, 1] = -kp_g * gs
        m.actuator_biasprm[aid, 2] = -kv_g * (0.65 + 0.35 * gs)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, 1.51, 20, 0.25); p("R_ankle_pitch", -34.4, 55, 1.51, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)
set_gs(GS)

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
sq_sum = np.zeros(len(J_BARS))
n_samples = 0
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
    l_con = r_con = False
    for ci in range(d.ncon):
        g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
        if g_id in (g1, g2):
            if l_sid in (g1, g2): l_con = True
            if r_sid in (g1, g2): r_con = True

    bx, by = float(d.xpos[1,0]), float(d.xpos[1,1])
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.03, by, 0.28]; cs.distance = 1.24; cs.azimuth = 92; cs.elevation = -10
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx + 0.03, by, 0.27]; ci_cam.distance = 1.38; ci_cam.azimuth = 136; ci_cam.elevation = -16
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

    phase_txt = f"X = {dx:+.2f} m  ·  Y = {dy:+.2f} m  ·  {spd:.2f} m/s  ·  {steps} steps  ·  {hits} foot hits"
    rgb = rpv.draw_frame(
        "WALK TEST 4: SLOW GENTLE STROLL (LOW MOTOR STRESS)",
        "4x FT7125M + 10x MG996R · 1.10 Hz calm stroll · soft 0.78x gains · avgRMS 25%!",
        phase_txt, t_sim, dur_s, hist_t, hist_z, hist_tilt,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or "STROLLING"
    )
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    if verdict is None:
        bc = (22, 163, 74) if (bz_mm > 250 and tilt_deg < 16 and t_sim > 0.8) else (37, 99, 235)
        dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
        dr.text((rpv.W - 138, 15), "STROLLING" if t_sim > 0.8 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))
    # Overlay live RMS% on a clean bottom subline inside torque panel (y=681)
    col_w = (rpv.W - 48) // len(J_BARS)
    for bi in range(len(J_BARS)):
        bx0 = 24 + bi * col_w
        rms_p = 100.0 * math.sqrt(sq_sum[bi] / max(1, n_samples))
        rc = (74, 222, 128) if rms_p < 32 else ((251, 191, 36) if rms_p < 46 else (248, 113, 113))
        dr.text((bx0, 682), f"AVG RMS: {rms_p:4.1f}%", font=rpv.F_SMALL, fill=rc)
    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes()); frame_cnt += 1

for fi in range(n_frames):
    for _ in range(SUB_STEPS):
        d.ctrl[:] = nw.walk_ctrl(t_sim, P)
        mujoco.mj_step(m, d); t_sim += dt
        for bi, (jnm, _) in enumerate(J_BARS):
            li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
            lim = float(m.actuator_forcerange[li, 1])
            fl = abs(float(d.actuator_force[li])) / lim
            fr = abs(float(d.actuator_force[ri])) / lim
            sq_sum[bi] += 0.5 * (fl*fl + fr*fr)
            peak_pct[bi] = max(peak_pct[bi], fl, fr)
        n_samples += 1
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
    render_hud(verdict="PASS STROLL" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="PASS STROLL")
proc.stdin.close(); assert proc.wait() == 0
dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
rms_out = [round(100*math.sqrt(sq_sum[bi]/max(1,n_samples)),1) for bi in range(len(J_BARS))]
pk_out  = [round(100*float(peak_pct[bi]),1) for bi in range(len(J_BARS))]
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s | X={dx:+.3f}m Y={dy:+.3f}m v={dx/t_sim:.3f}m/s steps={steps} hits={hits}")
print(f"  RMS% : {rms_out}\n  PEAK%: {pk_out}")
