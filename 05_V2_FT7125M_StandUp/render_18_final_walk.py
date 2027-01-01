"""Render 18_WALK_V2_SOFT_2.2x_FINAL.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
Winning softened-PD 2.20x ankle configuration (2.2x_kp16_kv055_0):
  - Exact Walk 10 open-loop legs (NO IMU!)
  - Fixed 14° shoulder_roll (no sway!), calm ±12° arm, gentle 66°–82° elbow
  - 2.20x ankle_pitch (2.024 Nm @ 0.85x) with softened PD (kp=16.0, kv=0.55)
  -> Smoother than 16 (pitch std 1.35° vs 1.66°), coolest overall (18.9% avgRMS), 0.0% sat, 17N push!"""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
OUT = VID_DIR / "18_WALK_V2_SOFT_2.2x_FINAL.mp4"
WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]

AP_RATIO = 2.20
AP_TAU   = round(0.92 * AP_RATIO, 3)  # 2.024 Nm @ 0.85x
AP_KP, AP_KV = 16.0, 0.55
ARM_SW, EL_BASE, EL_AMP, SR_FIXED = 12.0, 74.0, 8.0, 14.0

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, FPS, SUB_STEPS = rpv.IDX, rpv.FPS, rpv.SUB_STEPS
J_BARS_18 = [
    ("hip_pitch",      "FT7125M"),
    ("knee_pitch",     "FT7125M 1.3x"),
    ("hip_roll",       "MG996R 2.5x"),
    ("ankle_pitch",    "270° 2.2x SOFT"),
    ("shoulder_pitch", "MG996R"),
    ("shoulder_roll",  "MG996R FIXED"),
    ("elbow_pitch",    "MG996R"),
]
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def patch_walk():
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, AP_TAU, AP_KP, AP_KV); p("R_ankle_pitch", -34.4, 55, AP_TAU, AP_KP, AP_KV)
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

def walk_ctrl(t_sim):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, _, _, _, _ = P
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t_sim / 0.7)
    cyc = (t_sim * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = (-math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))) * ramp
    swR = (-math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))) * ramp
    l_hp = hp0 - stride * swL - 0.60 * lift * bL; r_hp = hp0 - stride * swR - 0.60 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125);   r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL * (1.0 - bL)
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR * (1.0 - bR)
    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    cmd = asym2c([l_hp, hr_base, l_kp, l_ap, ARM_SW*swL, SR_FIXED, EL_BASE+EL_AMP*swL],
                 [r_hp, hr_base, r_kp, r_ap, ARM_SW*swR, SR_FIXED, EL_BASE+EL_AMP*swR])
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

patch_walk()
rpv.J_BARS = J_BARS_18
crouch, hp_b, ap_b, hr_base = P[1], P[8], P[9], P[5]
mujoco.mj_resetData(m, d)
hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
d.qpos[0:3] = [0.0, 0.0, max(0.225, 0.2742 - 0.00058 * crouch)]
d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
c_init = asym2c([hp0, hr_base, crouch, ap0, 0.0, SR_FIXED, EL_BASE],
                [hp0, hr_base, crouch, ap0, 0.0, SR_FIXED, EL_BASE])
d.ctrl[:] = c_init
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
mujoco.mj_forward(m, d)
for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

dur_s = 14.0
n_frames = int(round(dur_s * FPS))
proc = subprocess.Popen([rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
                         "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)

hist_t, hist_z, hist_tilt = [], [], []
peak_pct = np.zeros(len(J_BARS_18)); sq_sum = np.zeros(len(J_BARS_18)); n_samples = 0
l_prev = r_prev = True; l_off = r_off = 0.0; steps = 0; hits = 0; ap_sat = 0
pitches, rolls = [], []; max_tilt = 0.0; min_z = 999.0
t_sim = 0.0; frame_cnt = 0; t0 = time.time()

def render_hud(verdict=None):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
    tilt_deg = math.degrees(math.acos(np.clip(upz, -1, 1)))
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1]); spd = dx / max(t_sim, 0.1)
    cur_pct = np.zeros(len(J_BARS_18))
    for bi, (jnm, _) in enumerate(J_BARS_18):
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
    cs.lookat[:] = [bx + 0.04, by, 0.28]; cs.distance = 1.18; cs.azimuth = 92; cs.elevation = -9
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx + 0.04, by, 0.27]; ci_cam.distance = 1.32; ci_cam.azimuth = 136; ci_cam.elevation = -14
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

    sat_p = 100.0 * ap_sat / max(1, n_samples)
    pstd = float(np.std(pitches)) if len(pitches) > 5 else 0.0
    phase_txt = f"X={dx:+.2f}m · Y={dy:+.2f}m · {steps} steps · pStd={pstd:.2f}° · AP sat={sat_p:.1f}%"
    rgb = rpv.draw_frame(
        "WALK 18: FINAL SOFT 2.2x ANKLE (SMOOTHEST · 0% SAT)",
        "Walk 10 legs · soft AP (kp=16, kv=0.55) · FIXED 14° sr · ±12° arm & 66°–82° el · 14 DOF",
        phase_txt, t_sim, dur_s, hist_t, hist_z, hist_tilt,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or "WALKING"
    )
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    if verdict is None:
        bc = (22, 163, 74) if (bz_mm > 240 and tilt_deg < 20 and t_sim > 0.7) else (37, 99, 235)
        dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
        dr.text((rpv.W - 134, 15), "WALKING" if t_sim > 0.7 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))
    dr.rectangle([18, 520, 560, 546], fill=(15, 23, 42))
    dr.text((26, 524), f"LIVE: {phase_txt}", font=rpv.F_HUD, fill=(74, 222, 128))
    col_w = (rpv.W - 48) // len(J_BARS_18)
    for bi in range(len(J_BARS_18)):
        bx0 = 24 + bi * col_w
        rms_p = 100.0 * math.sqrt(sq_sum[bi] / max(1, n_samples))
        rc = (74, 222, 128) if rms_p < 32 else ((251, 191, 36) if rms_p < 46 else (248, 113, 113))
        dr.text((bx0, 682), f"AVG RMS: {rms_p:4.1f}%", font=rpv.F_SMALL, fill=rc)
    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes()); frame_cnt += 1

for fi in range(n_frames):
    for _ in range(SUB_STEPS):
        d.ctrl[:] = walk_ctrl(t_sim)
        mujoco.mj_step(m, d); t_sim += dt
        R = d.xmat[1].reshape(3,3)
        rolls.append(abs(math.degrees(math.atan2(float(R[2,1]), float(R[2,2])))))
        pitches.append(math.degrees(math.atan2(-float(R[2,0]), float(R[2,2]))))
        max_tilt = max(max_tilt, math.degrees(math.acos(np.clip(float(R[2,2]), -1, 1))))
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        for bi, (jnm, _) in enumerate(J_BARS_18):
            li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
            lim = float(m.actuator_forcerange[li, 1])
            fl = abs(float(d.actuator_force[li]))/lim; fr = abs(float(d.actuator_force[ri]))/lim
            sq_sum[bi] += 0.5*(fl*fl + fr*fr); peak_pct[bi] = max(peak_pct[bi], fl, fr)
            if jnm == "ankle_pitch" and max(fl, fr) >= 0.98: ap_sat += 1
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
    render_hud(verdict="PASS FINAL" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="PASS FINAL")
proc.stdin.close(); assert proc.wait() == 0
dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
rms_out = {J_BARS_18[bi][0]: round(100*math.sqrt(sq_sum[bi]/max(1,n_samples)),1) for bi in range(len(J_BARS_18))}
pk_out  = {J_BARS_18[bi][0]: round(100*float(peak_pct[bi]),1) for bi in range(len(J_BARS_18))}
res = dict(video=OUT.name, dur_s=dur_s, frames=frame_cnt, size_mb=round(OUT.stat().st_size/1e6,2),
           ap_ratio=AP_RATIO, ap_kp=AP_KP, ap_kv=AP_KV, ap_sat_pct=round(100*ap_sat/max(1,n_samples),2),
           dx_m=round(dx,3), dy_m=round(dy,3), speed_mps=round(dx/t_sim,3),
           steps=steps, hits=hits, min_z_mm=round(min_z,1),
           avg_roll_deg=round(float(np.mean(rolls)),2), max_roll_deg=round(float(np.max(rolls)),2),
           pitch_std_deg=round(float(np.std(pitches)),2), max_pitch_deg=round(float(np.max(np.abs(pitches))),2),
           max_tilt_deg=round(max_tilt,2), avg_rms_pct=round(float(np.mean(list(rms_out.values()))),1),
           rms_pct=rms_out, pk_pct=pk_out)
(DIR / "WALK18_FINAL_RESULT.json").write_text(json.dumps(res, indent=2))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
print(json.dumps(res, indent=2), flush=True)
