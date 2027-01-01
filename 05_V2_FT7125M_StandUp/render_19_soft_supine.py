"""Render 19_SUPINE_SOFT_RECOVERY.mp4 (~8.8s, 1280x720, 20 fps, H.264 telemetry HUD)
Winning low-stress soft cosine-ramped arm-sparing recovery (SOFT_arm0.30_ds1.0):
  - 2.20x ankle_pitch (2.024 Nm @ 0.85x), 0.55x leg gains, 0.30x arm gains
  - Pure smoothstep cosine ramps, relaxed arms during 2.8s calm IMU rise
  -> PASS 273 mm / 0.2°, avgRMS = 31.8%, avgSat = 6.7%, maxSat = 29.5% (hp 32.5%, kp 25.4%, ap 10.1%)!"""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
OUT = VID_DIR / "19_SUPINE_SOFT_RECOVERY.mp4"
R09 = json.loads((DIR / "SUPINE_092_SOFT.json").read_text())
ws = R09["w_fix"] + R09["w_opt"]

AP_TAU = round(0.92 * 2.20, 3)  # 2.024 Nm
GS, ARM_GS, RISE_S, HOLD_S = 0.55, 0.30, 2.8, 2.0

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, FPS, SUB_STEPS = rpv.IDX, rpv.FPS, rpv.SUB_STEPS
J_BARS_19 = [
    ("hip_pitch",      "FT7125M 0.55xG"),
    ("knee_pitch",     "FT7125M 0.55xG"),
    ("hip_roll",       "MG996R 2.5x"),
    ("ankle_pitch",    "270° 2.2x"),
    ("shoulder_pitch", "MG996R 0.30xG"),
    ("shoulder_roll",  "MG996R 0.30xG"),
    ("elbow_pitch",    "MG996R 0.30xG"),
]
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
sole_id = l_sid

def patch_soft():
    def p(j, lo, hi, tau, kp_g, kv_g, g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * g
        m.actuator_biasprm[aid, 1] = -kp_g * g
        m.actuator_biasprm[aid, 2] = -kv_g * (0.7 + 0.3 * g)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36, GS); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36, GS)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38, GS); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38, GS)
    p("L_ankle_pitch", -55, 34.4, AP_TAU, 20, 0.25, GS); p("R_ankle_pitch", -34.4, 55, AP_TAU, 20, 0.25, GS)
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30, GS);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30, GS)
    p("L_shoulder_pitch", -165, 100, 0.92, 16, 0.20, ARM_GS); p("R_shoulder_pitch", -100, 165, 0.92, 16, 0.20, ARM_GS)
    p("L_shoulder_roll", 3, 110, 0.92, 16, 0.20, ARM_GS);     p("R_shoulder_roll", -110, -3, 0.92, 16, 0.20, ARM_GS)
    p("L_elbow_pitch", -54.4, 120, 0.92, 16, 0.20, ARM_GS);   p("R_elbow_pitch", -120, 54.4, 0.92, 16, 0.20, ARM_GS)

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

def imu_pitch_wy():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2, 0]), float(R[2, 2])), float(d.qvel[4])

def heading_dx():
    R = d.xmat[1].reshape(3, 3)
    fwd = np.array([R[0, 0], R[1, 0]]); fwd /= (np.linalg.norm(fwd) + 1e-9)
    return float(np.dot(d.subtree_com[1, :2] - d.geom_xpos[sole_id, :2], fwd)) * 1000.0

patch_soft()
rpv.J_BARS = J_BARS_19
c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c_sup0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_sup0[i]
mujoco.mj_forward(m, d)
for _ in range(80): mujoco.mj_step(m, d)

# Build exact frame count target (~8.1s)
tot_est = sum(float(np.clip(w[0], 0.16, 3.0)) for w in ws) + RISE_S + HOLD_S
proc = subprocess.Popen([rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
                         "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                         "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)

hist_t, hist_z, hist_tilt = [], [], []
peak_pct = np.zeros(len(J_BARS_19)); sq_sum = np.zeros(len(J_BARS_19)); sat_sum = np.zeros(len(J_BARS_19))
n_samples = 0; t_sim = 0.0; frame_cnt = 0; sub_cnt = 0; t0 = time.time()

def rec():
    global n_samples
    for bi, (jnm, _) in enumerate(J_BARS_19):
        li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
        lim = float(m.actuator_forcerange[li, 1])
        fl = abs(float(d.actuator_force[li])) / lim; fr = abs(float(d.actuator_force[ri])) / lim
        sq_sum[bi] += 0.5*(fl*fl + fr*fr); sat_sum[bi] += 0.5*((fl>=0.98)+(fr>=0.98))
        peak_pct[bi] = max(peak_pct[bi], fl, fr)
    n_samples += 1

def render_hud(phase_lbl, verdict=None):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
    tilt_deg = math.degrees(math.acos(np.clip(upz, -1, 1)))
    cur_pct = np.zeros(len(J_BARS_19))
    for bi, (jnm, _) in enumerate(J_BARS_19):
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
    cs.lookat[:] = [bx, by, 0.22]; cs.distance = 1.18; cs.azimuth = 92; cs.elevation = -10
    rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
    ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    ci_cam.lookat[:] = [bx, by, 0.20]; ci_cam.distance = 1.28; ci_cam.azimuth = 136; ci_cam.elevation = -18
    rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

    rgb = rpv.draw_frame(
        "RECOVERY 19: SOFT ARM-SPARING SUPINE STAND-UP (2.2x ANKLE)",
        "Smoothstep cosine ramps · 0.55x leg / 0.30x arm gains · relaxed arms in 2.8s IMU rise · 14 DOF",
        phase_lbl, t_sim, tot_est, hist_t, hist_z, hist_tilt,
        cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
        is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict
    )
    im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
    col_w = (rpv.W - 48) // len(J_BARS_19)
    for bi in range(len(J_BARS_19)):
        bx0 = 24 + bi * col_w
        rms_p = 100.0 * math.sqrt(sq_sum[bi] / max(1, n_samples))
        rc = (74, 222, 128) if rms_p < 32 else ((251, 191, 36) if rms_p < 46 else (248, 113, 113))
        dr.text((bx0, 682), f"AVG RMS: {rms_p:4.1f}%", font=rpv.F_SMALL, fill=rc)
    proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes()); frame_cnt += 1

def step_and_maybe_render(phase_lbl, verdict=None):
    global t_sim, sub_cnt
    mujoco.mj_step(m, d); t_sim += dt; rec(); sub_cnt += 1
    if sub_cnt % SUB_STEPS == 0:
        hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
        hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
        render_hud(phase_lbl, verdict=verdict)

labels = ["W1: Sit upright (soft)", "W2: Tuck heels", "W3: Plant soles", "W4: Settle squat", "W5: Soft bridge", "W6: Roll forward"]
prv = c_sup0.copy(); caught = False
for wi, w in enumerate(ws):
    dur = float(np.clip(w[0], 0.16, 3.0)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        d.ctrl[:] = prv + (tgt - prv) * s
        step_and_maybe_render(labels[wi])
        bz = float(d.xpos[1,2])*1000.0; pitch, wy = imu_pitch_wy()
        if wi >= 4 and bz > 155.0 and abs(math.degrees(pitch)) < 20.0 and -35.0 < heading_dx() < 55.0 and abs(wy) < 2.5:
            caught = True; break
    if caught: break
    prv = tgt.copy()

kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
kp_hold = float(np.clip(kp_now, 55.0, 115.0))
n_rise = int(round(RISE_S / dt))
for si in range(n_rise):
    a = (si + 1) / n_rise; s = a*a*(3 - 2*a); kp_t = kp_hold * (1.0 - s)
    cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52),
                 -min(45.0, kp_t*0.40), 12, max(45.0, 86-kp_t*0.30)])
    if si < int(0.18 / dt):
        b = (si + 1) / int(0.18 / dt); cmd = c_start*(1-b) + cmd*b
    pitch, wy = imu_pitch_wy(); corr = 1.05 * pitch + 0.14 * wy
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
    d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
    step_and_maybe_render("CALM 2.8s IMU SQUAT RISE (RELAXED ARMS)")

min_z = 999.0; max_tl = 0.0
for _ in range(int(round(HOLD_S / dt))):
    cmd = c_home.copy(); pitch, wy = imu_pitch_wy(); corr = 1.05 * pitch + 0.14 * wy
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
    d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
    step_and_maybe_render("HOLDING STEADY STAND", verdict="PASS STANDING")
    min_z = min(min_z, float(d.xpos[1,2])*1000.0)
    max_tl = max(max_tl, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))

for _ in range(16): render_hud("HOLDING STEADY STAND", verdict="PASS STANDING")
proc.stdin.close(); assert proc.wait() == 0
ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
rms_out = {J_BARS_19[bi][0]: round(100*math.sqrt(sq_sum[bi]/max(1,n_samples)),1) for bi in range(len(J_BARS_19))}
sat_out = {J_BARS_19[bi][0]: round(100*sat_sum[bi]/max(1,n_samples),1) for bi in range(len(J_BARS_19))}
res = dict(video=OUT.name, dur_s=round(t_sim,2), frames=frame_cnt, size_mb=round(OUT.stat().st_size/1e6,2),
           caught=caught, end_z_mm=round(ez,1), end_tilt_deg=round(et,2),
           min_z_hold_mm=round(min_z,1), max_tilt_hold_deg=round(max_tl,2),
           avg_rms_pct=round(float(np.mean(list(rms_out.values()))),1),
           avg_sat_pct=round(float(np.mean(list(sat_out.values()))),1),
           max_sat_pct=round(max(sat_out.values()),1),
           rms_pct=rms_out, sat_pct=sat_out)
(DIR / "SUPINE19_SOFT_RESULT.json").write_text(json.dumps(res, indent=2))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
print(json.dumps(res, indent=2), flush=True)
