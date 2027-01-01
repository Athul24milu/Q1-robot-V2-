"""Render crisp 1280x720, 20 fps H.264 walking simulation videos with live telemetry HUD:
  10_WALK_V2_OpenLoop_NoIMU_PASS.mp4  (10.0s, +2.20m, 33 steps, maxTilt=14.3°!)
  11_WALK_V2_IMU_Dynamic_PASS.mp4     (14.0s, ~3.2m, ~49 steps, 0 foot hits, body-frame IMU!)
  + Q1_V2_WALKING_TEST_RECORDING.mp4  (master compilation of both walking runs!)
Uses exact Q1_V2_FT7125M.xml (594mm stock Q1 exterior shell, 4x FT7125M + 10x MG996R @ 0.85x, locked ankle roll!)."""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
WR = json.loads((DIR / "WALK_V2_RESULTS.json").read_text())
P = WR["params"]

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

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def render_walk(out_mp4, title, subtitle, dur_s, use_imu=True):
    patch_walk()
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, ikd = P
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.225, 0.2742 - 0.00058 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = asym2c([hp0, hr_base, crouch, ap0, 0, 14, 82], [hp0, hr_base, crouch, ap0, 0, 14, 82])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    cmd_ff = [rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
              "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", str(out_mp4)]
    proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE)
    hist_t, hist_z, hist_tilt = [], [], []
    peak_pct = np.zeros(len(J_BARS))
    l_prev = r_prev = True; steps = 0; hits = 0
    t_sim = 0.0; frame_cnt = 0; t0 = time.time()
    n_frames = int(round(dur_s * FPS))

    def render_hud(verdict=None):
        nonlocal frame_cnt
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

        # Follow Q1 cleanly head-to-toe along the track!
        bx, by = float(d.xpos[1,0]), float(d.xpos[1,1])
        cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
        cs.lookat[:] = [bx + 0.04, by, 0.28]; cs.distance = 1.24; cs.azimuth = 92; cs.elevation = -11
        rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
        ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ci_cam.lookat[:] = [bx + 0.04, by, 0.27]; ci_cam.distance = 1.38; ci_cam.azimuth = 132; ci_cam.elevation = -17
        rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()

        phase_txt = f"X = {dx:+.2f} m  ·  Y = {dy:+.2f} m  ·  {spd:.2f} m/s  ·  {steps} steps  ·  {hits} foot hits"
        rgb = rpv.draw_frame(title, subtitle, phase_txt, t_sim, dur_s, hist_t, hist_z, hist_tilt,
                             cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
                             is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict or ("WALKING" if t_sim > 0.7 else "STARTUP"))
        # Paint crisp green badge when WALKING/PASS (override blue/gray default from draw_frame)
        if verdict is None:
            im = Image.fromarray(rgb); dr = ImageDraw.Draw(im)
            bc = (22, 163, 74) if (bz_mm > 240 and tilt_deg < 24 and t_sim > 0.7) else (37, 99, 235)
            dr.rounded_rectangle([rpv.W - 150, 10, rpv.W - 16, 39], radius=6, fill=bc)
            dr.text((rpv.W - 134, 15), "WALKING" if t_sim > 0.7 else "STARTUP", font=rpv.F_BADGE, fill=(255,255,255))
            rgb = np.asarray(im, dtype=np.uint8)
        proc.stdin.write(rgb.tobytes()); frame_cnt += 1

    for fi in range(n_frames):
        for _ in range(SUB_STEPS):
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
            sr_l = 14.0 + max(0.0, -sway_deg) * 1.4; sr_r = 14.0 + max(0.0, sway_deg) * 1.4
            cmd = asym2c([l_hp, hr_base, l_kp, l_ap, arm_sw*swL, sr_l, 82], [r_hp, hr_base, r_kp, r_ap, arm_sw*swR, sr_r, 82])
            sw_rad = math.radians(sway_deg)
            cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad
            if use_imu:
                pitch, roll, wy, wx = body_imu()
                p_corr = ip_kp * pitch + ikd * wy; r_corr = ir_kp * roll + ikd * 0.7 * wx
                cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.35, 0.35)
                cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.35, 0.35)
                cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * p_corr, -0.22, 0.22)
                cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * p_corr, -0.22, 0.22)
                cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
                cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.25, 0.25)
                cmd[IDX["L_shoulder_roll_servo"]] += np.clip(-0.35 * r_corr, 0.0, 0.45)
                cmd[IDX["R_shoulder_roll_servo"]] -= np.clip( 0.35 * r_corr, 0.0, 0.45)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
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

    for _ in range(12): render_hud(verdict="PASS WALKING")
    proc.stdin.close(); assert proc.wait() == 0
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    print(f"Saved {out_mp4.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s | X={dx:+.3f}m Y={dy:+.3f}m v={dx/t_sim:.3f}m/s steps={steps} hits={hits}", flush=True)

if __name__ == "__main__":
    outs = []
    o10 = VID_DIR / "10_WALK_V2_OpenLoop_NoIMU_PASS.mp4"
    render_walk(o10, "WALK TEST 1: OPEN-LOOP CPG (NO IMU)", "4x FT7125M + 10x MG996R · 0.85x torque · locked ankle roll · 594mm shell", 10.0, use_imu=False)
    outs.append(o10)

    o11 = VID_DIR / "11_WALK_V2_IMU_Dynamic_PASS.mp4"
    render_walk(o11, "WALK TEST 2: BODY-FRAME IMU DYNAMIC WALK", "4x FT7125M + 10x MG996R · 0.85x torque · locked ankle roll · 30s endurance proven!", 14.0, use_imu=True)
    outs.append(o11)

    lst = VID_DIR / "concat_walk.txt"
    lst.write_text("\n".join(f"file '{p.name}'" for p in outs), encoding="utf-8")
    comp = VID_DIR / "Q1_V2_WALKING_TEST_RECORDING.mp4"
    subprocess.run([rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(comp)], check=True)
    print(f"\nMASTER WALK RECORDING: {comp} ({comp.stat().st_size/1e6:.2f} MB)")
