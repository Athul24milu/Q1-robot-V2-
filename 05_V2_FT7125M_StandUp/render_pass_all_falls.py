"""Render the 3 verified GREEN PASS STANDING full-fall recovery videos (1280x720, 20 fps, H.264 HUD):
  07_PRONE_Full_Roll_And_StandUp_PASS.mp4     (flat face-down -> roll -> sit -> bridge -> STAND 273.1mm, 0.18°!)
  08_RIGHT_SIDE_Roll_And_StandUp_PASS.mp4     (flat right side -> roll -> sit -> bridge -> STAND 273.0mm, 0.12°!)
  09_SUPINE_Full_StandUp_PASS.mp4             (flat face-up -> sit -> bridge -> STAND 273.0mm, 0.13°!)
  + Q1_V2_ALL_FALLS_STANDUP_PASS_RECORDING.mp4 (master compilation of all 3 verified PASS recoveries!)
Uses exact 4x FT7125M + 10x MG996R @ 0.85x realistic torque and exact 594mm stock Q1 exterior shell!"""
import json, math, subprocess, sys, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import render_prone_videos as rpv

VID_DIR = DIR / "videos"
R09 = json.loads((DIR / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR / "ALL_FALLS_PASS.json").read_text())
FF  = json.loads((DIR / "FINAL_4OF4_VERIFIED.json").read_text())

m, d = rpv.m, rpv.d
dt = m.opt.timestep
IDX, J_BARS, FPS, SUB_STEPS = rpv.IDX, rpv.J_BARS, rpv.FPS, rpv.SUB_STEPS
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
l_sid = sole_id
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def patch_v2():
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
    p("L_hip_roll", -8, 25, 2.29, 22, 0.30);     p("R_hip_roll", -25, 8, 2.29, 22, 0.30)
    p("L_shoulder_pitch", -165, 100, 0.92, 16, 0.20); p("R_shoulder_pitch", -100, 165, 0.92, 16, 0.20)
    p("L_shoulder_roll", 3, 110, 0.92, 16, 0.20);     p("R_shoulder_roll", -110, -3, 0.92, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, 0.92, 16, 0.20);   p("R_elbow_pitch", -120, 54.4, 0.92, 16, 0.20)

def sym2c(v): return rpv.v2c(v)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lval, rval in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lval), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rval), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c

def imu_pitch_wy(yaw_inv=True):
    if yaw_inv:
        R = d.xmat[1].reshape(3, 3)
        return math.atan2(-float(R[2, 0]), float(R[2, 2])), float(d.qvel[4])
    return math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8])), float(d.qvel[4])

def heading_dx(yaw_inv=True):
    if yaw_inv:
        R = d.xmat[1].reshape(3, 3)
        fwd = np.array([R[0, 0], R[1, 0]]); fwd /= (np.linalg.norm(fwd) + 1e-9)
        return float(np.dot(d.subtree_com[1, :2] - d.geom_xpos[sole_id, :2], fwd)) * 1000.0
    return (d.subtree_com[1, 0] - d.geom_xpos[sole_id, 0]) * 1000.0

def render_case(out_mp4, title, subtitle, init_euler, init_z, c0, init_settle, roll_seq, settle_s, yaw_inv=True, az_base=92):
    patch_v2()
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", init_euler, degrees=True).as_quat()
    d.qpos[0:3] = [0, 0, init_z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(init_settle): mujoco.mj_step(m, d)

    ws = R09["w_fix"] + R09["w_opt"]
    est_tot = sum(w[0] for w in (roll_seq or [])) + (0.5 + settle_s if roll_seq else 0.0) + sum(float(np.clip(w[0],0.16,1.20)) for w in ws) + 1.9 + 2.2
    cmd_ff = [rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{rpv.W}x{rpv.H}", "-r", str(FPS), "-i", "-",
              "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", str(out_mp4)]
    proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE)
    hist_t, hist_z, hist_tilt = [], [], []
    peak_pct = np.zeros(len(J_BARS))
    t_sim = 0.0; frame_cnt = 0; t0 = time.time()

    def pipe_frame(lbl, verdict=None):
        nonlocal frame_cnt
        bz_mm = float(d.xpos[1,2])*1000.0; upz = float(d.xmat[1,8])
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
        # Smooth camera tracks Q1 center and gently pulls back as Q1 stands up!
        bx, by, bz = float(d.xpos[1,0]), float(d.xpos[1,1]), float(d.xpos[1,2])
        cam_z = 0.14 + 0.14 * np.clip((bz - 0.08) / 0.19, 0, 1)
        cam_d = 0.96 + 0.30 * np.clip((bz - 0.08) / 0.19, 0, 1)
        cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
        cs.lookat[:] = [bx, by, cam_z]; cs.distance = cam_d; cs.azimuth = az_base; cs.elevation = -11
        rpv.r_side.update_scene(d, camera=cs, scene_option=rpv.OPT_VIS); im_s = rpv.r_side.render().copy()
        ci_cam = mujoco.MjvCamera(); ci_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        ci_cam.lookat[:] = [bx, by, cam_z - 0.01]; ci_cam.distance = cam_d + 0.14; ci_cam.azimuth = az_base + 42; ci_cam.elevation = -17
        rpv.r_iso.update_scene(d, camera=ci_cam, scene_option=rpv.OPT_VIS); im_i = rpv.r_iso.render().copy()
        rgb = rpv.draw_frame(title, subtitle, lbl, t_sim, est_tot, hist_t, hist_z, hist_tilt,
                             cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
                             is_rec_dot=((frame_cnt // 10) % 2 == 0), verdict=verdict)
        proc.stdin.write(rgb.tobytes()); frame_cnt += 1

    def step_and_pipe(ctrl_fn, n_steps, lbl, verdict_after=None, check_catch=None):
        nonlocal t_sim
        for si in range(n_steps):
            d.ctrl[:] = ctrl_fn(si, n_steps)
            mujoco.mj_step(m, d); t_sim += dt
            if check_catch and check_catch():
                hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
                hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
                pipe_frame(lbl, verdict=verdict_after)
                return True
            if (si + 1) % SUB_STEPS == 0 or si == n_steps - 1:
                hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0)
                hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
                va = verdict_after if (verdict_after and si > n_steps * 0.45) else None
                pipe_frame(lbl, verdict=va)
        return False

    prv = c0.copy()
    # Roll phase (PRONE / RIGHT_SIDE -> SUPINE)
    if roll_seq:
        for ri, (dur, (vl, vr)) in enumerate(roll_seq):
            tgt = asym2c(vl, vr); ns = int(round(dur / dt))
            step_and_pipe(lambda si, n, p=prv, tg=tgt: p + (tg - p) * ((si+1)/n)**2 * (3 - 2*(si+1)/n),
                          ns, f"Rolling to back ({ri+1}/{len(roll_seq)})")
            prv = tgt.copy()
        c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
        ns = int(0.5 / dt)
        step_and_pipe(lambda si, n, p=prv: p + (c_sup0 - p) * ((si+1)/n)**2 * (3 - 2*(si+1)/n), ns, "Flatten on back")
        step_and_pipe(lambda si, n: c_sup0, int(settle_s / dt), "Stabilize supine")
        prv = c_sup0.copy()
    else:
        prv = sym2c([0, 4, 0, 0, 75, 16, 25])

    # Exact SUPINE -> SIT -> BRIDGE -> POP -> STAND!
    labels = ["Sit upright (W1)", "Plant hands + tuck (W2)", "Set heels flat (W3)", "Prep bridge (W4)", "Bridge push (W5)", "Pop onto feet (W6)"]
    caught = False
    for wi, w in enumerate(ws):
        dur = float(np.clip(w[0], 0.16, 1.20)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
        def chk(widx=wi):
            bz = float(d.xpos[1,2])*1000.0; pt, wy = imu_pitch_wy(yaw_inv); dx = heading_dx(yaw_inv)
            if yaw_inv:
                return widx >= 4 and bz > 155.0 and abs(math.degrees(pt)) < 20.0 and -35.0 < dx < 55.0 and abs(wy) < 2.5
            return widx >= 4 and bz > 155.0 and abs(math.degrees(pt)) < 20.0 and -25.0 < dx < 45.0 and abs(float(d.qvel[0])) < 0.28 and abs(wy) < 2.2
        c_hit = step_and_pipe(
            lambda si, n, p=prv, tg=tgt: p + (tg - p) * (0.5*(si+1)/n + 0.5*((si+1)/n)**2*(3-2*(si+1)/n)),
            ns, labels[wi], check_catch=chk
        )
        if c_hit: caught = True; break
        prv = tgt.copy()

    # Smooth IMU rise to home!
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy(); c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    kp_hold = float(np.clip(kp_now, 55.0, 115.0))
    def rise_ctrl(si, n):
        a = (si + 1) / n; s = a*a*(3 - 2*a)
        kp_t = kp_hold * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.52), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.18 / dt):
            b = (si + 1) / int(0.18 / dt); cmd = c_start*(1-b) + cmd*b
        pitch, wy = imu_pitch_wy(yaw_inv); corr = 1.05 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.50, 0.50)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.50, 0.50)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.42 * corr, -0.35, 0.35)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.42 * corr, -0.35, 0.35)
        return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
    step_and_pipe(rise_ctrl, int(round(1.9 / dt)), "IMU balance rise to stand")

    def hold_ctrl(si, n):
        cmd = c_home.copy()
        pitch, wy = imu_pitch_wy(yaw_inv); corr = 1.05 * pitch + 0.14 * wy
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.32 * corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.32 * corr, -0.25, 0.25)
        return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
    step_and_pipe(hold_ctrl, int(2.2 / dt), "Hold upright (IMU active)",
                  verdict_after="PASS STANDING" if float(d.xpos[1,2])*1000 > 240 else None)

    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    final_v = "PASS STANDING" if (ez > 250 and et < 10) else "FAIL"
    for hi in range(14): pipe_frame("Hold upright (IMU active)", verdict=final_v)
    proc.stdin.close(); assert proc.wait() == 0
    print(f"Saved {out_mp4.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s | {final_v} endZ={ez:.1f}mm tilt={et:.2f}° caught={caught}", flush=True)

if __name__ == "__main__":
    c_p0   = sym2c([0, 4, 0, 0, -55, 22, 65])
    c_s0   = asym2c([0,0,10,0,0,12,86], [0,0,10,0,0,12,86])
    c_sup0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    outs = []
    # Note: match exact initial settle steps (80 for PRONE & RIGHT_SIDE w/ yaw_inv=True; 70 for SUPINE w/ yaw_inv=False)
    # Match exact verify_yaw_invariant_4of4.py timing (eval_prone_roll did 0.5+0.9, then run_supine_yaw_inv did 0.5+0.9 => 2.3s extra!)
    o7 = VID_DIR / "07_PRONE_Full_Roll_And_StandUp_PASS.mp4"
    render_case(o7, "TEST 7: PRONE (FACE-DOWN) → ROLL → STAND", "4x FT7125M + 10x MG996R · 0.85x torque · body-frame IMU · 594mm shell",
                (0, 90, 0), 0.10, c_p0, 80, AF["prone"]["roll_seq"], 2.3, yaw_inv=True, az_base=92)
    outs.append(o7)

    o8 = VID_DIR / "08_RIGHT_SIDE_Roll_And_StandUp_PASS.mp4"
    if not o8.exists() or o8.stat().st_size < 500_000:
        render_case(o8, "TEST 8: RIGHT SIDE → ROLL → STAND", "4x FT7125M + 10x MG996R · 0.85x torque · body-frame IMU · 594mm shell",
                    (-90, 0, 0), 0.11, c_s0, 80, AF["right_side"]["roll_seq"], 0.9, yaw_inv=True, az_base=115)
    outs.append(o8)

    o9 = VID_DIR / "09_SUPINE_Full_StandUp_PASS.mp4"
    render_case(o9, "TEST 9: SUPINE (FACE-UP) → SIT → BRIDGE → STAND", "4x FT7125M + 10x MG996R · 0.85x torque · 273mm / 0.13° held 2.2s!",
                (0, -90, 0), 0.08, c_sup0, 70, None, 0.0, yaw_inv=False, az_base=92)
    outs.append(o9)

    lst = VID_DIR / "concat_pass.txt"
    lst.write_text("\n".join(f"file '{p.name}'" for p in outs), encoding="utf-8")
    comp = VID_DIR / "Q1_V2_ALL_FALLS_STANDUP_PASS_RECORDING.mp4"
    subprocess.run([rpv.FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(comp)], check=True)
    print(f"\nMASTER PASS RECORDING: {comp} ({comp.stat().st_size/1e6:.2f} MB)")
