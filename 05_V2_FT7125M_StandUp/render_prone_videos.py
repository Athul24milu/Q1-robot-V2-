"""Render real MuJoCo prone stand-up simulation test videos + live telemetry HUD screen recording.
Uses full visual Q1_V2_FT7125M.xml (exact 594mm stock Q1 exterior shell) and encodes H.264 MP4 via ffmpeg."""
import json, math, shutil, subprocess, time
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
VID_DIR = DIR / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)
SRC_XML = DIR / "Q1_V2_FT7125M.xml"
FFMPEG = shutil.which("ffmpeg")
assert FFMPEG, "ffmpeg not found on PATH!"

RES_ABC = json.loads((DIR / "prone_test_results.json").read_text())
BEST_DD = json.loads((DIR / "prone_best.json").read_text())["params"]

W, H, FPS = 1280, 720, 20
SUB_STEPS = max(1, int(round((1.0 / FPS) / 0.002)))  # exact 1x realtime!

def load_font(sz, bold=False):
    cands = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\consolab.ttf" if bold else r"C:\Windows\Fonts\consola.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for c in cands:
        if Path(c).exists():
            return ImageFont.truetype(c, sz)
    return ImageFont.load_default()

F_TITLE = load_font(19, True)
F_SUB   = load_font(14, False)
F_BADGE = load_font(15, True)
F_HUD   = load_font(13, True)
F_SMALL = load_font(11, False)
F_MONO  = load_font(13, True)

m = mujoco.MjModel.from_xml_path(str(SRC_XML))
m.vis.global_.offwidth = 768
m.vis.global_.offheight = 512
d = mujoco.MjData(m)
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}

r_side = mujoco.Renderer(m, height=492, width=740)
r_iso  = mujoco.Renderer(m, height=260, width=508)
# Hide invisible internal hardware meshes (group 2) behind the opaque 594mm shell -> ~4x faster software OpenGL!
OPT_VIS = mujoco.MjvOption()
OPT_VIS.geomgroup[0] = 1
OPT_VIS.geomgroup[1] = 1
OPT_VIS.geomgroup[2] = 0
OPT_VIS.geomgroup[3] = 0

def patch_model(hp_l=85, kp_l=122, ap_l=50, sp_lo=-125, sp_t=0.92, sr_t=0.92, el_t=0.92, hp_t=2.08, kp_t=2.71, ap_t=1.51):
    def p(j, lo, hi, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
    p("L_hip_pitch", -hp_l, 85, hp_t); p("R_hip_pitch", -85, hp_l, hp_t)
    p("L_knee_pitch", -2, kp_l, kp_t); p("R_knee_pitch", -kp_l, 2, kp_t)
    p("L_ankle_pitch", -ap_l, 34.4, ap_t); p("R_ankle_pitch", -34.4, ap_l, ap_t)
    p("L_shoulder_pitch", sp_lo, 55, sp_t); p("R_shoulder_pitch", -55, -sp_lo, sp_t)
    p("L_shoulder_roll", 3, 95, sr_t); p("R_shoulder_roll", -95, -3, sr_t)
    p("L_elbow_pitch", -54.4, 120, el_t); p("R_elbow_pitch", -120, 54.4, el_t)

def v2c(v):
    hp, hr, kp, ap, sp, sr, ep = v
    vals = {"L_hip_pitch": hp, "R_hip_pitch": -hp, "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp, "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp, "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep}
    c = np.zeros(m.nu)
    for n, val in vals.items():
        i = IDX[n + "_servo"]; c[i] = np.clip(math.radians(val), m.actuator_ctrlrange[i,0], m.actuator_ctrlrange[i,1])
    return c

J_BARS = [
    ("hip_pitch",      "FT7125M"),
    ("knee_pitch",     "FT7125M 1.3x"),
    ("hip_roll",       "MG996R 2.5x"),
    ("ankle_pitch",    "MG996R 1.65x"),
    ("shoulder_pitch", "MG996R"),
    ("shoulder_roll",  "MG996R"),
    ("elbow_pitch",    "MG996R"),
]

def draw_frame(title, subtitle, phase_note, t_sim, tot_t, hist_t, hist_z, hist_tilt,
               cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, img_side, img_iso,
               is_rec_dot=True, verdict=None):
    canvas = Image.new("RGB", (W, H), (11, 18, 32))
    dr = ImageDraw.Draw(canvas)

    # Header bar
    dr.rectangle([0, 0, W, 50], fill=(15, 23, 42))
    dr.line([0, 50, W, 50], fill=(51, 65, 85), width=1)
    if is_rec_dot:
        dr.ellipse([16, 17, 30, 31], fill=(239, 68, 68))
    dr.text((38, 12), "SIM REC", font=F_BADGE, fill=(248, 113, 113))
    dr.text((118, 9), title, font=F_TITLE, fill=(241, 245, 249))
    dr.text((118, 30), subtitle, font=F_SMALL, fill=(148, 163, 184))

    # Timer & live state badge
    dr.text((W - 310, 14), f"t = {t_sim:4.2f} / {tot_t:4.2f} s", font=F_MONO, fill=(226, 232, 240))
    if verdict:
        bc = (22, 163, 74) if "PASS" in verdict else (220, 38, 38)
        bt = verdict
    elif bz_mm > 245 and tilt_deg < 15:
        bc, bt = (22, 163, 74), "STANDING"
    elif upz < -0.05:
        bc, bt = (217, 119, 6), "HEAD DOWN"
    elif tilt_deg < 35 and bz_mm < 90:
        bc, bt = (217, 119, 6), "COBRA POSE"
    elif tilt_deg < 45 and bz_mm > 150:
        bc, bt = (37, 99, 235), "RISING"
    else:
        bc, bt = (71, 85, 105), "PRONE / PUSH"
    dr.rounded_rectangle([W - 150, 10, W - 16, 39], radius=6, fill=bc)
    dr.text((W - 140, 15), bt, font=F_BADGE, fill=(255, 255, 255))

    # 3D Viewports
    canvas.paste(Image.fromarray(img_side), (12, 60))
    dr.rectangle([12, 60, 752, 552], outline=(51, 65, 85), width=1)
    dr.rectangle([18, 66, 210, 88], fill=(15, 23, 42))
    dr.text((25, 69), "SIDE VIEW  ·  594mm SHELL", font=F_SMALL, fill=(203, 213, 225))
    # Overlay phase note at bottom-left of side viewport
    dr.rectangle([18, 520, 420, 546], fill=(15, 23, 42))
    dr.text((26, 524), f"PHASE: {phase_note}", font=F_HUD, fill=(96, 165, 250))

    canvas.paste(Image.fromarray(img_iso), (760, 60))
    dr.rectangle([760, 60, 1268, 320], outline=(51, 65, 85), width=1)
    dr.rectangle([766, 66, 916, 88], fill=(15, 23, 42))
    dr.text((773, 69), "3/4 PERSPECTIVE VIEW", font=F_SMALL, fill=(203, 213, 225))

    # Telemetry chart panel (760, 328, 1268, 552)
    px0, py0, px1, py1 = 760, 328, 1268, 552
    dr.rectangle([px0, py0, px1, py1], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    dr.text((px0 + 12, py0 + 8), "LIVE BASE HEIGHT Z (mm) & TORSO TILT (°)", font=F_HUD, fill=(226, 232, 240))
    dr.text((px0 + 12, py0 + 26), f"Z = {bz_mm:5.1f} mm (target >245)", font=F_SMALL, fill=(56, 189, 248))
    dr.text((px0 + 215, py0 + 26), f"Tilt = {tilt_deg:4.1f}° (target <15°)", font=F_SMALL, fill=(251, 191, 36))
    # Plot box
    gx0, gy0, gx1, gy1 = px0 + 38, py0 + 48, px1 - 38, py1 - 24
    dr.rectangle([gx0, gy0, gx1, gy1], fill=(9, 14, 24), outline=(30, 41, 59))
    # Threshold lines
    def z_to_y(z): return gy1 - (np.clip(z, 0, 310) / 310.0) * (gy1 - gy0)
    def tl_to_y(tl): return gy1 - (np.clip(tl, 0, 130) / 130.0) * (gy1 - gy0)
    zy_ref = z_to_y(245.0)
    dr.line([gx0, zy_ref, gx1, zy_ref], fill=(34, 197, 94), width=1)
    dr.text((gx0 + 3, zy_ref - 13), "245mm", font=F_SMALL, fill=(74, 222, 128))
    ty_ref = tl_to_y(15.0)
    dr.line([gx0, ty_ref, gx1, ty_ref], fill=(245, 158, 11), width=1)
    dr.text((gx1 - 30, ty_ref - 13), "15°", font=F_SMALL, fill=(251, 191, 36))
    if len(hist_t) >= 2:
        pts_z = [(gx0 + (ht / max(tot_t, 1.0)) * (gx1 - gx0), z_to_y(hz)) for ht, hz in zip(hist_t, hist_z)]
        pts_tl = [(gx0 + (ht / max(tot_t, 1.0)) * (gx1 - gx0), tl_to_y(htl)) for ht, htl in zip(hist_t, hist_tilt)]
        dr.line(pts_z, fill=(56, 189, 248), width=2)
        dr.line(pts_tl, fill=(251, 191, 36), width=2)
    dr.text((px0 + 6, gy0 - 2), "310", font=F_SMALL, fill=(100, 116, 139))
    dr.text((px0 + 18, gy1 - 8), "0", font=F_SMALL, fill=(100, 116, 139))
    dr.text((gx1 + 4, gy0 - 2), "130°", font=F_SMALL, fill=(100, 116, 139))
    dr.text((gx1 + 4, gy1 - 8), "0°", font=F_SMALL, fill=(100, 116, 139))
    dr.text((gx0, gy1 + 4), "0s", font=F_SMALL, fill=(100, 116, 139))
    dr.text((gx1 - 24, gy1 + 4), f"{tot_t:.0f}s", font=F_SMALL, fill=(100, 116, 139))

    # Bottom torque utilization panel (12, 560, 1268, 708)
    dr.rectangle([12, 560, W - 12, H - 12], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    dr.text((24, 568), "LIVE 0.85x TORQUE UTILIZATION (SOLID = NOW · WHITE TICK = PEAK)", font=F_HUD, fill=(226, 232, 240))
    # Foot contact lamps
    dr.rounded_rectangle([W - 235, 566, W - 135, 588], radius=4, fill=(22, 163, 74) if l_con else (51, 65, 85))
    dr.text((W - 224, 570), "L SOLE: ON" if l_con else "L SOLE: OFF", font=F_SMALL, fill=(255, 255, 255))
    dr.rounded_rectangle([W - 125, 566, W - 25, 588], radius=4, fill=(22, 163, 74) if r_con else (51, 65, 85))
    dr.text((W - 114, 570), "R SOLE: ON" if r_con else "R SOLE: OFF", font=F_SMALL, fill=(255, 255, 255))

    col_w = (W - 48) // len(J_BARS)
    for bi, (jnm, mlabel) in enumerate(J_BARS):
        bx0 = 24 + bi * col_w
        bx1 = bx0 + col_w - 14
        aid = IDX[f"L_{jnm}_servo"]
        lim = float(m.actuator_forcerange[aid, 1])
        val = float(np.clip(cur_pct[bi], 0, 1.0))
        pk  = float(np.clip(peak_pct[bi], 0, 1.0))
        dr.text((bx0, 598), jnm.replace("_", " ").upper(), font=F_HUD, fill=(241, 245, 249))
        dr.text((bx0, 615), f"{mlabel} · {lim:.2f}Nm", font=F_SMALL, fill=(148, 163, 184))
        by0, by1 = 636, 658
        dr.rectangle([bx0, by0, bx1, by1], fill=(30, 41, 59), outline=(71, 85, 105))
        bc = (239, 68, 68) if pk >= 0.98 else ((245, 158, 11) if pk >= 0.80 else (34, 197, 94))
        if val > 0.01:
            dr.rectangle([bx0 + 1, by0 + 1, bx0 + int((bx1 - bx0 - 2) * val), by1 - 1], fill=bc)
        px_tick = bx0 + int((bx1 - bx0 - 2) * pk)
        dr.line([px_tick, by0 - 2, px_tick, by1 + 2], fill=(255, 255, 255), width=2)
        dr.text((bx0, 664), f"NOW {val*100:3.0f}%  |  PEAK {pk*100:3.0f}%", font=F_SMALL, fill=bc if pk >= 0.98 else (203, 213, 225))
    return np.asarray(canvas, dtype=np.uint8)

def render_video(out_mp4, title, subtitle, patch_kw, init_euler, init_z, kfs_spec, note_fn=None, end_verdict=None):
    """kfs_spec: list of (dur, ctrl_vec, phase_label)."""
    patch_model(**patch_kw)
    c0 = kfs_spec[0][1]
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", init_euler, degrees=True).as_quat()
    d.qpos[0:3] = [0.0, 0.0, init_z]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(100): mujoco.mj_step(m, d)

    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out_mp4)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    tot_t = sum(k[0] for k in kfs_spec)
    hist_t, hist_z, hist_tilt = [], [], []
    peak_pct = np.zeros(len(J_BARS))
    t_sim = 0.0; prev = c0.copy()
    l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
    r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
    g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    frame_cnt = 0; t0 = time.time()
    # Fix phase badge text width so it never clips
    n_hold_frames = int(0.8 * FPS)

    def render_and_pipe(phase_lbl, verdict=None, rec_on=True):
        nonlocal frame_cnt
        bz_mm = float(d.xpos[1, 2]) * 1000.0
        upz = float(d.xmat[1, 8])
        tilt_deg = math.degrees(math.acos(np.clip(upz, -1.0, 1.0)))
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
        bx = float(d.xpos[1, 0])
        c_side = mujoco.MjvCamera(); c_side.type = mujoco.mjtCamera.mjCAMERA_FREE
        c_side.lookat[:] = [bx + 0.02, 0.0, 0.14]; c_side.distance = 0.88; c_side.azimuth = 92; c_side.elevation = -14
        r_side.update_scene(d, camera=c_side, scene_option=OPT_VIS); im_s = r_side.render().copy()
        c_iso = mujoco.MjvCamera(); c_iso.type = mujoco.mjtCamera.mjCAMERA_FREE
        c_iso.lookat[:] = [bx + 0.02, 0.0, 0.13]; c_iso.distance = 1.06; c_iso.azimuth = 132; c_iso.elevation = -20
        r_iso.update_scene(d, camera=c_iso, scene_option=OPT_VIS); im_i = r_iso.render().copy()

        rgb = draw_frame(title, subtitle, phase_lbl, t_sim, tot_t, hist_t, hist_z, hist_tilt,
                         cur_pct, peak_pct, l_con, r_con, bz_mm, tilt_deg, upz, im_s, im_i,
                         is_rec_dot=rec_on, verdict=verdict)
        proc.stdin.write(rgb.tobytes())
        frame_cnt += 1

    # Add 0.6s title settle frames at start
    for dur, tgt, lbl in kfs_spec:
        n_frames = max(1, int(round(dur * FPS)))
        for fi in range(n_frames):
            a = (fi + 1) / n_frames; s = a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            for _ in range(SUB_STEPS):
                mujoco.mj_step(m, d)
                t_sim += m.opt.timestep
            hist_t.append(t_sim)
            hist_z.append(float(d.xpos[1, 2]) * 1000.0)
            hist_tilt.append(math.degrees(math.acos(np.clip(float(d.xmat[1, 8]), -1.0, 1.0))))
            render_and_pipe(lbl, verdict=None, rec_on=((frame_cnt // 15) % 2 == 0))
        prev = tgt.copy()

    # Hold verdict banner 0.8s
    last_lbl = kfs_spec[-1][2]
    for hi in range(n_hold_frames):
        render_and_pipe(last_lbl, verdict=end_verdict, rec_on=(hi % 20 < 10))
    proc.stdin.close()
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed rc={rc}"
    print(f"Saved {out_mp4.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {out_mp4.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)

def build_kfs_from_params(params, n_wp, c_start, c_home, labels=None):
    kfs = [(0.3, c_start, "Flat prone start")]
    for i in range(n_wp):
        w = params[i*8:(i+1)*8]
        lbl = labels[i] if labels else f"Waypoint {i+1}/{n_wp}"
        kfs.append((float(np.clip(w[0], 0.35, 1.5)), v2c(w[1:]), lbl))
    kfs.append((1.0, c_home, "Return home stance"))
    kfs.append((1.5, c_home, "Hold check"))
    return kfs

if __name__ == "__main__":
    outs = []

    # Video 1: First-pass hand-crafted open-loop prone (plank)
    p1 = dict(hp_l=85, kp_l=122, ap_l=50, sp_lo=-125, sp_t=0.92, sr_t=0.92, el_t=0.92)
    patch_model(**p1)
    kfs1 = [
        (0.5, v2c([0, 2, 0, 0, -85, 18, 25]),     "Flat prone, arms forward"),
        (1.2, v2c([-15, 4, 55, -10, -55, 20, 80]),"Bend elbows + start tuck"),
        (1.4, v2c([-75, 6, 118, -45, -15, 28, 95]),"Push chest + tuck legs"),
        (1.5, v2c([-80, 6, 115, -48, 10, 25, 85]), "Shift CoM"),
        (1.6, v2c([-42, 3, 65, -25, -25, 15, 80]), "Mid-rise squat (too early)"),
        (1.4, v2c([0, 0, 0, 0, 0, 11, 86]),        "Stuck in push-up plank"),
    ]
    o1 = VID_DIR / "01_Prone_FirstPass_Plank.mp4"
    render_video(o1, "TEST 1: PRONE FIRST PASS (OPEN-LOOP)", "4x FT7125M + 10x MG996R · 0.85x torque · hp±85° kp122° ap-50°",
                 p1, (0, 90, 0), 0.10, kfs1, end_verdict="PLANK · FAIL")
    outs.append(o1)

    # Video 2: Earlier CEM Run (Downward Dog cheat, Z=227mm tilt=103°)
    patch_model(**p1)
    kfs2 = [(0.35, v2c([0, 2, 0, 0, -25, 18, 0]), "Flat prone start")]
    for i in range(5):
        w = BEST_DD[i*8:(i+1)*8]
        kfs2.append((float(w[0]), v2c(w[1:]), f"CEM W{i+1}/5 (pike/dog)"))
    kfs2 += [(1.2, v2c([-10, 0, 18, -8, -10, 12, 80]), "Return attempt"), (1.5, v2c([0, 0, 0, 0, 0, 11, 86]), "Hold check")]
    o2 = VID_DIR / "02_Prone_CEM_DownwardDog_Trap.mp4"
    render_video(o2, "TEST 2: CEM RUN 1 (DOWNWARD-DOG TRAP)", "Rewarded raw height Z -> lifted butt to 227mm with head down 103°!",
                 p1, (0, 90, 0), 0.10, kfs2, end_verdict="PIKE · FAIL")
    outs.append(o2)

    # Video 3: CEM Case A (Strict V2 hp±85°, uprightness-fixed reward)
    pA = dict(hp_l=85, kp_l=122, ap_l=50, sp_lo=-125, sp_t=0.92, sr_t=0.92, el_t=0.92)
    patch_model(**pA)
    kfsA = build_kfs_from_params(RES_ABC["caseA_strict_v2"]["params"], 6, v2c([0,2,0,0,-55,22,65]), v2c([0,0,0,0,0,11,86]))
    o3 = VID_DIR / "03_Prone_CEM_CaseA_StrictV2_hp85.mp4"
    render_video(o3, "TEST 3: CEM CASE A — STRICT V2 (hp±85°)", "4x FT7125M + 10x MG996R 0.92Nm arms · minTilt 27.1° (kneeling)",
                 pA, (0, 90, 0), 0.10, kfsA, end_verdict="PARTIAL · FAIL")
    outs.append(o3)

    # Video 4: CEM Case B (Shell-safe wider hp-100, kp130, ap-55, 0.92Nm MG996R arms)
    pB = dict(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, sp_t=0.92, sr_t=0.92, el_t=0.92)
    patch_model(**pB)
    kfsB = build_kfs_from_params(RES_ABC["caseB_wider_mg996r_arms"]["params"], 6, v2c([0,2,0,0,-55,22,65]), v2c([0,0,0,0,0,11,86]))
    o4 = VID_DIR / "04_Prone_CEM_CaseB_Wider_hp100.mp4"
    render_video(o4, "TEST 4: CEM CASE B — WIDER SHELL-SAFE (hp-100°)", "hp-100° kp130° ap-55° sp-145° · 0.92Nm arms · minTilt 25.6° (cobra)",
                 pB, (0, 90, 0), 0.10, kfsB, end_verdict="PARTIAL · FAIL")
    outs.append(o4)

    # Video 5: CEM Case C (Shell-safe wider + 1.50Nm leveraged arms)
    pC = dict(hp_l=100, kp_l=130, ap_l=55, sp_lo=-145, sp_t=1.50, sr_t=1.50, el_t=1.50)
    patch_model(**pC)
    kfsC = build_kfs_from_params(RES_ABC["caseC_wider_1p5Nm_arms"]["params"], 6, v2c([0,2,0,0,-55,22,65]), v2c([0,0,0,0,0,11,86]))
    o5 = VID_DIR / "05_Prone_CEM_CaseC_1p5NmArms.mp4"
    render_video(o5, "TEST 5: CEM CASE C — 1.50Nm LEVERAGED ARMS", "hp-100° kp130° ap-55° · 1.50Nm arms · legs <65%, arms still saturate",
                 pC, (0, 90, 0), 0.10, kfsC, end_verdict="PARTIAL · FAIL")
    outs.append(o5)

    # Stitch compilation recording!
    lst = VID_DIR / "concat_list.txt"
    lst.write_text("\n".join(f"file '{p.name}'" for p in outs), encoding="utf-8")
    comp = VID_DIR / "Q1_V2_Prone_StandUp_Test_Recording.mp4"
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                    "-c", "copy", "-movflags", "+faststart", str(comp)], check=True)
    print(f"\nCOMBINED RECORDING: {comp} ({comp.stat().st_size/1e6:.2f} MB)")
