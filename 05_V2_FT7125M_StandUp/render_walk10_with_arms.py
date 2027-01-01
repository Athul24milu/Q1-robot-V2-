"""Render 16_WALK_V2_OpenLoop_WithArms_PASS.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
EXACT unchanged legs & open-loop CPG (no IMU) from 10_WALK_V2_OpenLoop_NoIMU_PASS.mp4,
PLUS small, smooth, zero-snap opposite-phase arm swing (±18°) & gentle elbow bend (56°..84°)!
Also runs a 20.0s verification printout first and saves WALK10_WITH_ARMS_RESULT.json."""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
OUT = VID_DIR / "16_WALK_V2_OpenLoop_WithArms_PASS.mp4"
WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]

# Small natural arm + elbow swing (ZERO leg parameter changes, NO IMU, sp_bias=0 for zero t=0 snap!)
ARM_SW  = 18.0   # deg (was 8.6° in walk 10)
EL_BASE = 70.0   # deg (was frozen 82.0° in walk 10)
EL_AMP  = 14.0   # deg -> swings smoothly 56° (bent forward) to 84° (relaxed backswing)

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, J_BARS, FPS, SUB_STEPS = rpv.IDX, rpv.J_BARS, rpv.FPS, rpv.SUB_STEPS
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def patch_walk():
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
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def walk10_arms_ctrl(t_sim):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, _, _, _, _ = P
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t_sim / 0.7)
    cyc = (t_sim * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
    swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp
    # EXACT unchanged leg equations from 10_WALK_V2_OpenLoop_NoIMU_PASS.mp4
    l_hp = hp0 - stride * swL - 0.60 * lift * bL; r_hp = hp0 - stride * swR - 0.60 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125);   r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 14.0 + max(0.0, -sway_deg) * 1.4; sr_r = 14.0 + max(0.0, sway_deg) * 1.4
    # Small smooth opposite-phase arm swing + gentle elbow bend (no IMU, no snap at t=0!)
    l_sp = ARM_SW * swL
    r_sp = ARM_SW * swR
    l_el = EL_BASE + EL_AMP * swL
    r_el = EL_BASE + EL_AMP * swR
    cmd = asym2c([l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_el],
                 [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_el])
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def reset_init():
    patch_walk()
    freq, crouch, _, _, _, hr_base, _, _, hp_b, ap_b, _, _, _, _, _ = P
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.225, 0.2742 - 0.00058 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0.0, 14.0, EL_BASE],
                    [hp0, hr_base, crouch, ap0, 0.0, 14.0, EL_BASE])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

# Quick 20s headless stability verification first (no rendering!)
def verify_dur(dur_s):
    reset_init()
    t = 0.0; ns = int(round(dur_s / dt)); hits = 0; steps = 0; l_prev = r_prev = True; l_off = r_off = 0.0
    max_t = 0.0; sum_r = 0.0; max_r = 0.0; min_z = 999.0; fell = False
    sq = np.zeros(len(J_BARS)); pk = np.zeros(len(J_BARS))
    for si in range(ns):
        d.ctrl[:] = walk10_arms_ctrl(t); mujoco.mj_step(m, d); t += dt
        R = d.xmat[1].reshape(3,3)
        rd = abs(math.degrees(math.atan2(float(R[2,1]), float(R[2,2]))))
        tl = math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1)))
        sum_r += rd; max_r = max(max_r, rd); max_t = max(max_t, tl)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        for bi, (jnm, _) in enumerate(J_BARS):
            li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]; lim = float(m.actuator_forcerange[li,1])
            fl = abs(float(d.actuator_force[li]))/lim; fr = abs(float(d.actuator_force[ri]))/lim
            sq[bi] += 0.5*(fl*fl + fr*fr); pk[bi] = max(pk[bi], fl, fr)
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)): hits += 1
        if l_on and not l_prev and (t - l_off) >= 0.12: steps += 1
        if not l_on and l_prev: l_off = t
        if r_on and not r_prev and (t - r_off) >= 0.12: steps += 1
        if not r_on and r_prev: r_off = t
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 200 or tl > 32: fell = True; break
    n = max(1, si+1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = {J_BARS[bi][0]: round(100*math.sqrt(sq[bi]/n), 1) for bi in range(len(J_BARS))}
    pkd = {J_BARS[bi][0]: round(100*float(pk[bi]), 1) for bi in range(len(J_BARS))}
    return dict(ok=(not fell and hits == 0), t=round(t,1), dx=round(dx,3), dy=round(dy,3), v=round(dx/t,3),
                steps=steps, hits=hits, min_z_mm=round(min_z,1), avg_roll_deg=round(sum_r/n,2),
                max_roll_deg=round(max_r,2), max_tilt_deg=round(max_t,2),
                avg_rms_pct=round(float(np.mean(list(rms.values()))),1), rms_pct=rms, pk_pct=pkd)

v10 = verify_dur(10.0)
v20 = verify_dur(20.0)
print("CHECK 10s:", json.dumps(v10), flush=True)
print("CHECK 20s:", json.dumps(v20), flush=True)
assert v10["ok"] and v20["ok"], "Stability check failed!"

# Render 14.0s crisp Side + 3/4 view (so legs AND small arm+elbow movement are super visible!)
reset_init()
dur_s = 14.0
n_frames = int(round(dur_s * FPS))
cmd_ff = [rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
          "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
          "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
          "-movflags", "+faststart", str(OUT)]
proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE)

hist_t, hist_z, hist_tilt = [], [], []
peak_pct = np.zeros(len(J_BARS)); sq_sum = np.zeros(len(J_BARS)); n_samples = 0
l_prev = r_prev = True; l_off = r_off = 0.0; steps = 0; hits = 0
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
    # Side view clearly showcases legs + subtle arm & elbow swing!
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.04, by, 0.28]; cs.distance = 1.18; cs.azimuth = 92; cs.elevation = -9
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx + 0.04, by, 0.27]; ci_cam.distance = 1.32; ci_cam.azimuth = 136; ci_cam.elevation = -14
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

    phase_txt = f"X = {dx:+.2f} m  ·  Y = {dy:+.2f} m  ·  {spd:.2f} m/s  ·  {steps} steps  ·  {hits} foot hits"
    rgb = rpv.draw_frame(
        "WALK 10 + SMALL ARM & ELBOW SWING (OPEN-LOOP CPG · NO IMU)",
        f"Exact Walk 10 legs · +small arm ±{ARM_SW:.0f}° & elbow {EL_BASE-EL_AMP:.0f}°–{EL_BASE+EL_AMP:.0f}° · 4x FT7125M + 10x MG996R · 14 DOF",
        phase_txt, t_sim, dur_s, hist_t, hist_z, hist_tilt,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or "WALKING"
    )
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    if verdict is None:
        bc = (22, 163, 74) if (bz_mm > 240 and tilt_deg < 20 and t_sim > 0.7) else (37, 99, 235)
        dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
        dr.text((rpv.W - 134, 15), "WALKING" if t_sim > 0.7 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))
    col_w = (rpv.W - 48) // len(J_BARS)
    for bi in range(len(J_BARS)):
        bx0 = 24 + bi * col_w
        rms_p = 100.0 * math.sqrt(sq_sum[bi] / max(1, n_samples))
        rc = (74, 222, 128) if rms_p < 32 else ((251, 191, 36) if rms_p < 46 else (248, 113, 113))
        dr.text((bx0, 682), f"AVG RMS: {rms_p:4.1f}%", font=rpv.F_SMALL, fill=rc)
    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes()); frame_cnt += 1

for fi in range(n_frames):
    for _ in range(SUB_STEPS):
        d.ctrl[:] = walk10_arms_ctrl(t_sim)
        mujoco.mj_step(m, d); t_sim += dt
        for bi, (jnm, _) in enumerate(J_BARS):
            li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
            lim = float(m.actuator_forcerange[li, 1])
            fl = abs(float(d.actuator_force[li]))/lim; fr = abs(float(d.actuator_force[ri]))/lim
            sq_sum[bi] += 0.5*(fl*fl + fr*fr); peak_pct[bi] = max(peak_pct[bi], fl, fr)
        n_samples += 1
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)): hits += 1
        if l_on and not l_prev and (t_sim - l_off) >= 0.12: steps += 1
        if not l_on and l_prev: l_off = t_sim
        if r_on and not r_prev and (t_sim - r_off) >= 0.12: steps += 1
        if not r_on and r_prev: r_off = t_sim
        l_prev, r_prev = l_on, r_on
    hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
    hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    render_hud(verdict="PASS WALKING" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="PASS WALKING")
proc.stdin.close(); assert proc.wait() == 0
res = dict(video=OUT.name, dur_s=dur_s, frames=frame_cnt, size_mb=round(OUT.stat().st_size/1e6,2),
           arm_sw_deg=ARM_SW, el_base_deg=EL_BASE, el_amp_deg=EL_AMP, sp_bias_deg=0.0,
           check_10s=v10, check_20s=v20)
(DIR / "WALK10_WITH_ARMS_RESULT.json").write_text(json.dumps(res, indent=2))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
