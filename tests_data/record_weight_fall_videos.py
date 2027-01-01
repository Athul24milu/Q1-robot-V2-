"""Record crisp H.264 MP4 fall-recovery videos with extra weight headroom using MuJoCo offscreen Renderer + ffmpeg!
Outputs (inside 06_Q1_V2_NoBowden_CAD/reference_videos/):
  1) 20_ALL4_FALL_RECOVERY_PLUS10PCT_3.44kg.mp4  (1280x720 2x2 grid: SUPINE, LEFT_SIDE, RIGHT_SIDE, PRONE_V2 @ +10% / 3.440 kg!)
  2) 21_SUPINE_WEIGHT_COMPARE_0_vs_10_vs_20.mp4  (1280x480 3-panel: +0% PASS vs +10% PASS vs +20% FAIL!)
Does NOT modify Q1_V2_NoBowden.xml or V1 folders; ZERO RL training."""
import json, math, subprocess, time
from pathlib import Path
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageFont

t0 = time.time()
ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
DIR5 = ROOT / "05_V2_FT7125M_StandUp"
DIR6 = ROOT / "06_Q1_V2_NoBowden_CAD"
VID_DIR = DIR6 / "reference_videos"
VID_DIR.mkdir(parents=True, exist_ok=True)

R09 = json.loads((DIR5 / "SUPINE_092_SOFT.json").read_text())
AF  = json.loads((DIR5 / "ALL_FALLS_PASS.json").read_text())
PW  = json.loads((DIR6 / "V2_NOBOWDEN_PRONE_WINNER.json").read_text())
ws  = R09["w_fix"] + R09["w_opt"]

def get_font(sz, bold=False):
    for p in ([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"] if bold else
              [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]):
        if Path(p).exists(): return ImageFont.truetype(p, sz)
    return ImageFont.load_default()

F_HDR = get_font(17, True)
F_SUB = get_font(13, True)
F_SM  = get_font(12, False)

# Ensure offscreen framebuffer fits 640x360 tiles (or 426x480)!
XML_TXT = (DIR6 / "Q1_V2_NoBowden.xml").read_text(encoding="utf-8")
m = mujoco.MjModel.from_xml_path(str(DIR6 / "Q1_V2_NoBowden.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
BASE_MASS = m.body_mass.copy()
BASE_INERTIA = m.body_inertia.copy()

def set_uniform(mult):
    for i in range(1, m.nbody):
        m.body_mass[i] = BASE_MASS[i] * mult
        m.body_inertia[i] = BASE_INERTIA[i] * mult

def patch_gains(gs=1.0, arm_gs=None, ap_kp=20.0, ap_kv=0.25):
    if arm_gs is None: arm_gs = gs
    def p(j, lo, hi, tau, kp_g, kv_g, g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * g
        m.actuator_biasprm[aid, 1] = -kp_g * g
        m.actuator_biasprm[aid, 2] = -kv_g * (0.7 + 0.3 * g)
    p("L_hip_pitch", -100, 85, 2.30, 28, 0.36, gs); p("R_hip_pitch", -85, 100, 2.30, 28, 0.36, gs)
    p("L_knee_pitch", -2, 130, 1.84, 30, 0.38, gs); p("R_knee_pitch", -130, 2, 1.84, 30, 0.38, gs)
    p("L_ankle_pitch", -55, 34.4, 1.84, ap_kp, ap_kv, gs); p("R_ankle_pitch", -34.4, 55, 1.84, ap_kp, ap_kv, gs)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32, gs); p("R_hip_roll", -25, 8, 2.29, 24, 0.32, gs)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18, arm_gs); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18, arm_gs)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18, arm_gs); p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18, arm_gs)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18, arm_gs); p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18, arm_gs)

def asym2c(vl, vr):
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    c = np.zeros(m.nu)
    for k, lv, rv in zip(keys, vl, vr):
        li = IDX[f"L_{k}_servo"]; ri = IDX[f"R_{k}_servo"]
        c[li] = np.clip(math.radians(lv), m.actuator_ctrlrange[li,0], m.actuator_ctrlrange[li,1])
        c[ri] = np.clip(math.radians(-rv), m.actuator_ctrlrange[ri,0], m.actuator_ctrlrange[ri,1])
    return c
def sym2c(v): return asym2c(v, v)
def imu_pitch_wy():
    R = d.xmat[1].reshape(3,3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), float(d.qvel[4])
def heading_dx():
    R = d.xmat[1].reshape(3,3); fwd = np.array([R[0,0], R[1,0]]); fwd /= (np.linalg.norm(fwd)+1e-9)
    return float(np.dot(d.subtree_com[1,:2] - d.geom_xpos[sole_id,:2], fwd))*1000.0

def make_cam(dist=0.92, az=135.0, el=-18.0):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = dist; cam.azimuth = az; cam.elevation = el
    cam.lookat[:] = [0.0, 0.0, 0.22]
    return cam

def capture_fall_frames(ren, title, subtitle, mass_mult, init_euler, z0, c0, roll_seq, settle_s,
                        gs, arm_gs, rgs, rags, fps=15, tile_w=480, tile_h=270, rise_s=2.8, rsc=1.0, az=132.0):
    set_uniform(mass_mult)
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
    ren.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
    cam = make_cam(dist=0.96, az=az, el=-17.0)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 0  # hide 687k internal tris behind solid Q1 shell -> 20x faster!
    c_sup0 = sym2c([0,4,0,0,75,16,25])
    patch_gains(gs=rgs, arm_gs=rags, ap_kp=20.0, ap_kv=0.25)
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", init_euler, degrees=True).as_quat()
    d.qpos[0:3]=[0,0,z0]; d.qpos[3:7]=[q[3],q[0],q[1],q[2]]; d.ctrl[:]=c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(80): mujoco.mj_step(m, d)

    step_per_frame = max(1, int(round(1.0 / (fps * dt))))
    frames = []
    t = 0.0; scnt = 0; sq = np.zeros(m.nu); sat = np.zeros(m.nu); n = 0; pk_max = 0.0
    phase = "SETTLE"

    def maybe_grab(force=False):
        nonlocal pk_max
        if not force and (scnt % step_per_frame != 0): return
        # Keep camera smoothly tracking robot X/Y while centered on vertical standing range!
        cam.lookat[0] = 0.65 * cam.lookat[0] + 0.35 * float(d.xpos[1,0])
        cam.lookat[1] = 0.65 * cam.lookat[1] + 0.35 * float(d.xpos[1,1])
        cam.lookat[2] = 0.22
        ren.update_scene(d, camera=cam, scene_option=opt)
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        ren.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 0
        rgb = ren.render()
        bz = float(d.xpos[1,2]) * 1000.0
        tilt = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        cur_pk = float(fs.max() * 100.0)
        frames.append((rgb, t, bz, tilt, cur_pk, phase))

    def step_rec():
        nonlocal t, scnt, n, pk_max
        mujoco.mj_step(m, d); t += dt; scnt += 1
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:,1]
        sq[:] += fs*fs; sat[:] += (fs >= 0.98); n += 1
        pk_max = max(pk_max, float(fs.max()*100.0))
        maybe_grab(False)

    maybe_grab(True)
    prv = c0.copy()
    if roll_seq:
        phase = "ROLL TO SUPINE"
        for dur, (vl, vr) in roll_seq:
            tgt = asym2c(vl, vr); ns = max(1, int(round(dur*rsc/dt)))
            for si in range(ns):
                a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; step_rec()
            prv = tgt.copy()
        for si in range(int(0.5/dt)):
            a=(si+1)/int(0.5/dt); s=a*a*(3-2*a); d.ctrl[:]=prv+(c_sup0-prv)*s; step_rec()
        phase = "SETTLE"
        for _ in range(int(round(settle_s/dt))):
            d.ctrl[:]=c_sup0; step_rec()
        prv = c_sup0.copy()

    patch_gains(gs=gs, arm_gs=arm_gs, ap_kp=20.0, ap_kv=0.25)
    phase = "SUPINE -> TUCK"
    caught = False
    for wi, w in enumerate(ws):
        tgt = sym2c(w[1:]); ns = max(1, int(round(w[0]/dt)))
        for si in range(ns):
            a=(si+1)/ns; s=a*a*(3-2*a); d.ctrl[:]=prv+(tgt-prv)*s; step_rec()
            if wi>=4 and d.xpos[1,2]*1000>155 and abs(math.degrees(imu_pitch_wy()[0]))<20 and -35<heading_dx()<55 and abs(imu_pitch_wy()[1])<2.5:
                caught=True; break
        if caught: break
        prv = tgt.copy()

    phase = "STAND UP"
    kp0 = float(np.clip(max(0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"],0]]])), 55, 115))
    cs = d.ctrl.copy(); ch = sym2c([0,0,0,0,0,11,86]); nr = int(round(rise_s/dt))
    for si in range(nr):
        a=(si+1)/nr; s=a*a*(3-2*a); kp=kp0*(1-s)
        cmd = sym2c([-min(64,kp*0.54), min(16,kp*0.14), kp, -min(55,kp*0.52), -min(45,kp*0.40), 12, max(45,86-kp*0.30)])
        if si < int(0.18/dt): b=(si+1)/int(0.18/dt); cmd=cs*(1-b)+cmd*b
        pr, wy = imu_pitch_wy(); corr = 1.05*pr + 0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.5,0.5); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.5,0.5)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.42*corr,-0.35,0.35); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.42*corr,-0.35,0.35)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); step_rec()

    phase = "HOLD BALANCE"
    mz = 999.0; mt = 0.0
    for _ in range(int(2.2/dt)):
        cmd = ch.copy(); pr, wy = imu_pitch_wy(); corr = 1.05*pr + 0.14*wy
        cmd[IDX["L_ankle_pitch_servo"]]+=np.clip(corr,-0.45,0.45); cmd[IDX["R_ankle_pitch_servo"]]-=np.clip(corr,-0.45,0.45)
        cmd[IDX["L_hip_pitch_servo"]]+=np.clip(0.32*corr,-0.25,0.25); cmd[IDX["R_hip_pitch_servo"]]-=np.clip(0.32*corr,-0.25,0.25)
        d.ctrl[:]=np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1]); step_rec()
        mz = min(mz, float(d.xpos[1,2])*1000.0); mt = max(mt, math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1))))
    maybe_grab(True)
    ok = bool(mz > 250 and mt < 10)
    rms = float(np.sqrt(sq/max(1,n)).mean()*100.0)
    sat_m = float((100*sat/max(1,n)).max())
    print(f"  Captured {title:18s} ({mass_mult*100-100:+4.0f}%) -> {len(frames):3d} frames | ok={ok} minZ={mz:.1f}mm tilt={mt:.2f}° rms={rms:.1f}% sat={sat_m:.1f}%", flush=True)
    return dict(title=title, subtitle=subtitle, frames=frames, ok=ok, minZ=mz, maxTilt=mt, rms=rms, sat=sat_m, tot_kg=float(m.body_mass.sum()))

def decorate_tile(fr, rec, tw, th, is_done=False):
    rgb, tt, bz, tilt, cur_pk, ph = fr
    im = Image.fromarray(rgb)
    dr = ImageDraw.Draw(im)
    # Top translucent bar
    dr.rectangle([0, 0, tw, 44], fill=(14, 22, 34))
    dr.text((10, 4), rec["title"], fill=(245, 249, 255), font=F_HDR)
    dr.text((10, 25), rec["subtitle"], fill=(168, 192, 220), font=F_SM)
    # Status pill top-right
    if is_done:
        badge_txt = "PASS ✓" if rec["ok"] else "FAIL ✕"
        bcol = (24, 150, 88) if rec["ok"] else (196, 44, 44)
    else:
        badge_txt = ph
        bcol = (34, 96, 168)
    bw = len(badge_txt) * 8 + 18
    dr.rounded_rectangle([tw - bw - 8, 9, tw - 8, 35], radius=6, fill=bcol)
    dr.text((tw - bw + 1, 14), badge_txt, fill=(255, 255, 255), font=F_SUB)
    # Bottom HUD bar
    dr.rectangle([0, th - 26, tw, th], fill=(14, 22, 34))
    info = f"t={tt:4.1f}s  Z={bz:4.0f}mm  Tilt={tilt:3.0f}°  Pk={cur_pk:3.0f}%"
    dr.text((8, th - 20), info, fill=(224, 236, 250), font=F_SM)
    return im

def encode_grid(recs, grid_cols, grid_rows, tw, th, out_mp4, fps=30):
    W, H = grid_cols * tw, grid_rows * th
    max_len = max(len(r["frames"]) for r in recs) + fps * 2  # hold final 2 seconds!
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(fps), "-i", "-",
        "-an", "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "22",
        "-preset", "fast", "-movflags", "+faststart", str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for fi in range(max_len):
        canvas = Image.new("RGB", (W, H), (14, 22, 34))
        for idx, rec in enumerate(recs):
            src_i = min(fi, len(rec["frames"]) - 1)
            done = (fi >= len(rec["frames"]) - 1)
            tile = decorate_tile(rec["frames"][src_i], rec, tw, th, is_done=done)
            gx = (idx % grid_cols) * tw; gy = (idx // grid_cols) * th
            canvas.paste(tile, (gx, gy))
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore")
    rc = proc.wait()
    assert rc == 0, f"ffmpeg failed rc={rc}: {err[-400:]}"
    print(f"Encoded {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB, {W}x{H}, {max_len/fps:.1f}s)", flush=True)

c_sup0 = sym2c([0,4,0,0,75,16,25])
c_s0   = asym2c([0,0,10,0,0,12,86],[0,0,10,0,0,12,86])
c_p0   = sym2c([0,4,0,0,-55,22,65])

print("=== VIDEO 1: ALL 4/4 FALL RECOVERIES AT +10% EXTRA WEIGHT (3.440 kg / +313 g, rgs=1.05/ags=0.65) ===", flush=True)
ren1 = mujoco.Renderer(m, height=270, width=480)
r1 = [
    capture_fall_frames(ren1, "1. SUPINE (+10%)",     "3.440 kg (+313 g) · rgs=1.05/0.65", 1.10, (0,-90,0), 0.08, c_sup0, None,                       0.0, 1.05, 0.65, 1.05, 0.65, fps=15, tile_w=480, tile_h=270, az=125),
    capture_fall_frames(ren1, "2. LEFT SIDE (+10%)",  "3.440 kg (+313 g) · rgs=1.05/0.65", 1.10, (90, 0,0), 0.11, c_s0,   AF["left_side"]["roll_seq"],  0.9, 1.05, 0.65, 1.05, 0.65, fps=15, tile_w=480, tile_h=270, rsc=1.1, az=140),
    capture_fall_frames(ren1, "3. RIGHT SIDE (+10%)", "3.440 kg (+313 g) · rgs=1.05/0.65", 1.10, (-90,0,0), 0.11, c_s0,   AF["right_side"]["roll_seq"], 0.9, 1.05, 0.65, 1.05, 0.65, fps=15, tile_w=480, tile_h=270, rsc=1.1, az=40),
    capture_fall_frames(ren1, "4. PRONE V2 (+10%)",   "3.440 kg (+313 g) · roll=1.05",     1.10, (0, 90,0), 0.10, c_p0,   PW["roll_seq"],               2.3, 1.05, 0.65, 1.05, 1.05, fps=15, tile_w=480, tile_h=270, az=135),
]
ren1.close()
encode_grid(r1, 2, 2, 480, 270, VID_DIR / "20_ALL4_FALL_RECOVERY_PLUS10PCT_3.44kg.mp4", fps=15)

print("\n=== VIDEO 2: SUPINE WEIGHT COMPARISON (+0% PASS vs +10% PASS vs +20% FAIL) ===", flush=True)
ren2 = mujoco.Renderer(m, height=360, width=320)
r2 = [
    capture_fall_frames(ren2, "BASE +0% (3.13 kg)",   "rgs=0.55 · Baseline",          1.00, (0,-90,0), 0.08, c_sup0, None, 0.0, 0.55, 0.30, 0.55, 0.30, fps=15, tile_w=320, tile_h=360, az=122),
    capture_fall_frames(ren2, "HEAVY +10% (3.44 kg)", "rgs=1.05 · +313 g ALL PARTS",  1.10, (0,-90,0), 0.08, c_sup0, None, 0.0, 1.05, 0.65, 1.05, 0.65, fps=15, tile_w=320, tile_h=360, az=122),
    capture_fall_frames(ren2, "OVER +20% (3.75 kg)",  "rgs=1.80 · Frozen 3.1kg ws",   1.20, (0,-90,0), 0.08, c_sup0, None, 0.0, 1.80, 1.20, 1.80, 1.20, fps=15, tile_w=320, tile_h=360, az=122),
]
ren2.close()
encode_grid(r2, 3, 1, 320, 360, VID_DIR / "21_SUPINE_WEIGHT_COMPARE_0_vs_10_vs_20.mp4", fps=15)

print(f"\nALL DONE in {time.time()-t0:.1f}s!")
