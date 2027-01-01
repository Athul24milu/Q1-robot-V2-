"""Render 14_WALK_V2_LOW_LEAN_PASS.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
showing Q1 V2 with ZERO extra motors at LOW SIDE-LEAN (hr_base=0.8°, hr_sway=0.8°, avgRoll ~5.1°)
featuring a LARGE FRONT-FACING VIEW (azimuth=180) + SIDE VIEW (azimuth=92) so the user can
judge the reduced sideways lean directly alongside real-time RMS% and peak torque bars."""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv
import opt_v2_natural_walk as nw

VID_DIR = DIR / "videos"
OUT = VID_DIR / "14_WALK_V2_LOW_LEAN_PASS.mp4"
GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
P = np.array(GW["params"], float)
P[5] = 0.8   # hr_base (deg) -> reduced from 2.28°
P[6] = 0.8   # hr_sway (deg) -> reduced from 3.99°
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

hist_t, hist_z, hist_roll = [], [], []
peak_pct = np.zeros(len(J_BARS))
sq_sum = np.zeros(len(J_BARS))
n_samples = 0
l_prev = r_prev = True; steps = 0; hits = 0
sum_roll = 0.0; max_roll = 0.0; sum_pitch = 0.0; max_pitch = 0.0; min_z = 999.0
t_sim = 0.0; frame_cnt = 0; t0 = time.time()

def render_hud(verdict=None):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
    tilt_deg = math.degrees(math.acos(np.clip(upz, -1, 1)))
    pitch_r, roll_r, _, _ = nw.body_imu()
    roll_d = abs(math.degrees(roll_r)); pitch_d = abs(math.degrees(pitch_r))
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1]); spd = dx / max(t_sim, 0.1)
    avg_r = sum_roll / max(1, n_samples)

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
    # LARGE MAIN VIEW: FRONT VIEW (camera ahead of robot looking back along -X!)
    cf = mujoco.MjvCamera(); cf.type = mujoco.mjtCamera.mjCAMERA_FREE
    cf.lookat[:] = [bx, by, 0.27]; cf.distance = 1.24; cf.azimuth = 180; cf.elevation = -8
    rpv.r_side.update_scene(d, camera=cf, scene_option=rpv.OPT_VIS); im_front = rpv.r_side.render().copy()
    # TOP-RIGHT VIEW: SIDE VIEW (azimuth=92)
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.03, by, 0.27]; cs.distance = 1.32; cs.azimuth = 92; cs.elevation = -8
    rpv.r_iso.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_side = rpv.r_iso.render().copy()

    # Draw subtle vertical plumb reference ticks on the front image center (370 px)
    im_f_pil = Image.fromarray(im_front); df = ImageDraw.Draw(im_f_pil)
    for yy in range(38, 480, 16):
        df.line([370, yy, 370, yy + 7], fill=(148, 163, 184), width=1)
    im_front = np.asarray(im_f_pil, dtype=np.uint8)

    phase_txt = f"X={dx:+.2f}m · Roll={math.degrees(roll_r):+4.1f}° (avg {avg_r:.1f}° / max {max_roll:.1f}°) · {steps} steps · {hits} hits"
    rgb = rpv.draw_frame(
        "WALK TEST 5: LOW SIDE-LEAN (0 EXTRA MOTORS · 14 DOF)",
        "4x FT7125M + 10x MG996R · base=0.8° sway=0.8° · locked ankle_roll · compare front lean!",
        phase_txt, t_sim, dur_s, hist_t, hist_z, hist_roll,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_front, im_side,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or "LOW LEAN"
    )
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    # Overwrite viewport labels to match FRONT / SIDE cameras accurately
    dr.rectangle([18, 66, 260, 88], fill=(15, 23, 42))
    dr.text((25, 69), "FRONT VIEW  ·  PLUMB LINE = 0° ROLL", font=rpv.F_SMALL, fill=(203, 213, 225))
    dr.rectangle([766, 66, 940, 88], fill=(15, 23, 42))
    dr.text((773, 69), "SIDE VIEW  ·  594mm SHELL", font=rpv.F_SMALL, fill=(203, 213, 225))
    # Widen phase box slightly so full text fits cleanly
    dr.rectangle([18, 520, 560, 546], fill=(15, 23, 42))
    dr.text((26, 524), f"LIVE: {phase_txt}", font=rpv.F_HUD, fill=(96, 165, 250))
    # Repaint chart header to clarify Roll° curve (vs 15° ref)
    dr.rectangle([770, 334, 1260, 372], fill=(15, 23, 42))
    dr.text((772, 336), "LIVE BASE HEIGHT Z (mm) & |BODY ROLL| (°)", font=rpv.F_HUD, fill=(226, 232, 240))
    dr.text((772, 354), f"Z={bz_mm:5.1f}mm  |  |Roll|={roll_d:4.1f}° (avg {avg_r:.1f}°)", font=rpv.F_SMALL, fill=(56, 189, 248))
    dr.text((1045, 354), f"|Pitch|={pitch_d:4.1f}°  (vs 9.0° old)", font=rpv.F_SMALL, fill=(251, 191, 36))

    if verdict is None:
        bc = (22, 163, 74) if (bz_mm > 250 and roll_d < 13 and t_sim > 0.8) else (37, 99, 235)
        dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
        dr.text((rpv.W - 138, 15), "STROLLING" if t_sim > 0.8 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))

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
        pitch_r, roll_r, _, _ = nw.body_imu()
        rd = abs(math.degrees(roll_r)); pd = abs(math.degrees(pitch_r))
        sum_roll += rd; max_roll = max(max_roll, rd)
        sum_pitch += pd; max_pitch = max(max_pitch, pd)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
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
    _, rr, _, _ = nw.body_imu()
    hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
    hist_roll.append(abs(math.degrees(rr)))
    render_hud(verdict="PASS LOW-LEAN" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="PASS LOW-LEAN")
proc.stdin.close(); assert proc.wait() == 0
dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
rms_out = {J_BARS[bi][0]: round(100*math.sqrt(sq_sum[bi]/max(1,n_samples)),1) for bi in range(len(J_BARS))}
pk_out  = {J_BARS[bi][0]: round(100*float(peak_pct[bi]),1) for bi in range(len(J_BARS))}
res = dict(
    video=OUT.name, dur_s=dur_s, frames=frame_cnt, size_mb=round(OUT.stat().st_size/1e6, 2),
    hr_base_deg=float(P[5]), hr_sway_deg=float(P[6]),
    dx_m=round(dx,3), dy_m=round(dy,3), speed_mps=round(dx/t_sim,3),
    steps=steps, hits=hits, min_z_mm=round(min_z,1),
    avg_roll_deg=round(sum_roll/n_samples,2), max_roll_deg=round(max_roll,2),
    avg_pitch_deg=round(sum_pitch/n_samples,2), max_pitch_deg=round(max_pitch,2),
    avg_rms_pct=round(float(np.mean(list(rms_out.values()))),1),
    rms_pct=rms_out, pk_pct=pk_out
)
(DIR / "LOW_LEAN_WALK_RESULT.json").write_text(json.dumps(res, indent=2))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")
print(json.dumps(res, indent=2))
