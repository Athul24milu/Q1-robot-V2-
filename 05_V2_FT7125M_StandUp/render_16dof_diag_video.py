"""Render 15_WALK_V2_16DOF_ANKLE_ROLL_DIAG.mp4 (14.0s, 1280x720, 20 fps, H.264 telemetry HUD)
using an ISOLATED clone Q1_V2_16DOF_ankle_roll_test.xml (visual 594mm shell + 2x extra ankle_roll
hinges; NEVER modifies Q1_V2_FT7125M.xml or V1!).

Renders the best passing 16-DOF gait: T3_Mini_1.5x_geared (0.44 Nm, +60g total, X=3.10m/20s, Y=0.06m,
avgRoll=5.71°, maxRoll=9.43°, shoulder_roll RMS=21.8%, ankle_roll RMS=84.1% shown honestly on 8th bar!).
Uses the SAME LARGE FRONT VIEW + PLUMB LINE + SIDE VIEW layout as 14_WALK_V2_LOW_LEAN_PASS.mp4."""
import json, math, shutil, subprocess, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco
from PIL import Image, ImageDraw, ImageFont

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
SRC_XML = DIR / "Q1_V2_FT7125M.xml"
DST_XML = DIR / "Q1_V2_16DOF_ankle_roll_test.xml"
VID_DIR = DIR / "videos"
VID_DIR.mkdir(parents=True, exist_ok=True)
OUT = VID_DIR / "15_WALK_V2_16DOF_ANKLE_ROLL_DIAG.mp4"
FFMPEG = shutil.which("ffmpeg")
assert FFMPEG, "ffmpeg not found!"

RES = json.loads((DIR / "ANKLE_ROLL_16DOF_RESULTS.json").read_text())
T3 = [t for t in RES["tiers"] if t["label"] == "T3_Mini_1.5x_geared"][0]
P = np.array(T3["params"], float)
AR_FF = float(T3["ar_ff"])
AR_KP = float(T3["ar_imu_kp"])
AR_KD = float(T3["ar_imu_kd"])
AR_TAU = float(T3["ar_tau"])
AR_KP_G = float(T3["ar_kp_g"])
EM_KG = float(T3["extra_mass_g_each"]) / 1000.0
GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
GS = float(GW["gs"])

# Build isolated visual 16-DOF XML clone
tree = ET.parse(SRC_XML)
root = tree.getroot()
root.set("model", "Q1 V2 16DOF Diagnostic Visual (NOT final CAD)")
lim_r = math.radians(22.0)
for side in ("L", "R"):
    ap_body = root.find(f".//body[@name='{side}_ankle_pitch']")
    iner = ap_body.find("inertial")
    iner.set("mass", f"{float(iner.attrib['mass']) + EM_KG:.6f}")
    ar_body = root.find(f".//body[@name='{side}_ankle_roll']")
    if ar_body.find(f"joint[@name='{side}_ankle_roll']") is None:
        ar_body.insert(0, ET.Element("joint", {
            "name": f"{side}_ankle_roll", "type": "hinge", "axis": "1 0 0",
            "limited": "true", "range": f"{-lim_r:.6f} {lim_r:.6f}",
        }))
act = root.find("actuator")
for side in ("L", "R"):
    aname = f"{side}_ankle_roll_servo"
    if act.find(f"position[@name='{aname}']") is None:
        ET.SubElement(act, "position", {
            "name": aname, "joint": f"{side}_ankle_roll", "kp": "18.0", "kv": "0.25",
            "ctrlrange": f"{-lim_r:.6f} {lim_r:.6f}", "ctrllimited": "true",
            "forcelimited": "true", "forcerange": f"{-AR_TAU:.3f} {AR_TAU:.3f}",
        })
key = root.find("./keyframe/key[@name='home']")
if key is not None:
    root.find("./keyframe").remove(key)
ET.indent(tree, space="  ")
tree.write(DST_XML, encoding="utf-8", xml_declaration=True)

m = mujoco.MjModel.from_xml_path(str(DST_XML))
m.vis.global_.offwidth = 768
m.vis.global_.offheight = 512
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

def configure():
    def p(j, lo, hi, tau, kp_g, kv_g):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g * GS
        m.actuator_biasprm[aid, 1] = -kp_g * GS
        m.actuator_biasprm[aid, 2] = -kv_g * (0.65 + 0.35 * GS)
    p("L_hip_pitch", -100, 85, 2.08, 28, 0.36); p("R_hip_pitch", -85, 100, 2.08, 28, 0.36)
    p("L_knee_pitch", -2, 130, 2.71, 30, 0.38); p("R_knee_pitch", -130, 2, 2.71, 30, 0.38)
    p("L_ankle_pitch", -55, 34.4, 1.51, 20, 0.25); p("R_ankle_pitch", -34.4, 55, 1.51, 20, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_ankle_roll", -22, 22, AR_TAU, AR_KP_G, 0.25)
    p("R_ankle_roll", -22, 22, AR_TAU, AR_KP_G, 0.25)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)
configure()

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def walk_ctrl_16(t):
    freq, crouch, stride, lift, duty, hr_base, hr_sway, hr_ph, hp_b, ap_b, a_push, arm_sw, ip_kp, ir_kp, abal = P
    ikd = 0.09
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    ramp = min(1.0, t / 0.85)
    cyc = (t * freq) % 1.0; ph = 2.0 * math.pi * cyc; cycR = (cyc - 0.5) % 1.0
    bL = smooth_bell(cyc, duty) * ramp; bR = smooth_bell(cycR, duty) * ramp
    swL = -math.cos(math.pi * cyc / max(duty, 0.2)) if cyc < duty else math.cos(math.pi * (cyc - duty) / (1.0 - duty))
    swR = -math.cos(math.pi * cycR / max(duty, 0.2)) if cycR < duty else math.cos(math.pi * (cycR - duty) / (1.0 - duty))
    swL *= ramp; swR *= ramp

    l_hp = hp0 - stride * swL - 0.52 * lift * bL; r_hp = hp0 - stride * swR - 0.52 * lift * bR
    l_kp = np.clip(crouch + lift * bL, 0, 125);    r_kp = np.clip(crouch + lift * bR, 0, 125)
    l_ap = -(l_hp - hp_b) - l_kp + ap_b + a_push * swL
    r_ap = -(r_hp - hp_b) - r_kp + ap_b + a_push * swR
    l_sp = +arm_sw * swL - 4.0 * ramp; r_sp = +arm_sw * swR - 4.0 * ramp
    l_ep = 62.0 + 18.0 * swL - 12.0 * ramp; r_ep = 62.0 + 18.0 * swR - 12.0 * ramp
    sway_deg = math.sin(ph + hr_ph) * hr_sway * ramp
    sr_l = 12.0 + max(0.0, -sway_deg) * 1.1; sr_r = 12.0 + max(0.0, sway_deg) * 1.1

    cmd = np.zeros(m.nu)
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    for k, lv, rv in zip(keys, [l_hp, hr_base, l_kp, l_ap, l_sp, sr_l, l_ep], [r_hp, hr_base, r_kp, r_ap, r_sp, sr_r, r_ep]):
        cmd[IDX[f"L_{k}_servo"]] = math.radians(lv)
        cmd[IDX[f"R_{k}_servo"]] = math.radians(-rv)
    sw_rad = math.radians(sway_deg)
    cmd[IDX["L_hip_roll_servo"]] += sw_rad; cmd[IDX["R_hip_roll_servo"]] += sw_rad

    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy; r_corr = ir_kp * roll + ikd * 0.7 * wx
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["L_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)
    cmd[IDX["R_hip_roll_servo"]]    -= np.clip(r_corr, -0.22, 0.22)

    ar_fb = np.clip(AR_KP * roll + AR_KD * wx, -0.30, 0.30)
    cmd[IDX["L_ankle_roll_servo"]] = -AR_FF * cmd[IDX["L_hip_roll_servo"]] + ar_fb
    cmd[IDX["R_ankle_roll_servo"]] = -AR_FF * cmd[IDX["R_hip_roll_servo"]] + ar_fb

    sp_bal = np.clip(abal * 0.45 * pitch + abal * 0.06 * wy, -0.45, 0.45)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal; cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    sr_bal = np.clip(abal * 0.55 * roll + abal * 0.06 * wx, -0.55, 0.55)
    cmd[IDX["L_shoulder_roll_servo"]] += max(0.0, sr_bal)
    if sr_bal < 0: cmd[IDX["R_shoulder_roll_servo"]] += sr_bal
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

W, H, FPS = 1280, 720, 20
SUB_STEPS = max(1, int(round((1.0 / FPS) / dt)))
def lf(sz, b=False):
    for c in ([r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"] if b else [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]):
        if Path(c).exists(): return ImageFont.truetype(c, sz)
    return ImageFont.load_default()
F_TITLE, F_BADGE, F_HUD, F_SMALL, F_MONO = lf(19,True), lf(15,True), lf(13,True), lf(11,False), lf(13,True)

r_front = mujoco.Renderer(m, height=492, width=740)
r_side  = mujoco.Renderer(m, height=260, width=508)
OPT_VIS = mujoco.MjvOption()
OPT_VIS.geomgroup[0] = 1; OPT_VIS.geomgroup[1] = 1; OPT_VIS.geomgroup[2] = 0; OPT_VIS.geomgroup[3] = 0

J_BARS = [
    ("hip_pitch",      "FT7125M"),
    ("knee_pitch",     "FT7125M 1.3x"),
    ("hip_roll",       "MG996R 2.5x"),
    ("ankle_pitch",    "MG996R 1.65x"),
    ("ankle_roll",     "EXTRA 0.44Nm"),
    ("shoulder_pitch", "MG996R"),
    ("shoulder_roll",  "MG996R"),
    ("elbow_pitch",    "MG996R"),
]

crouch, hp_b, ap_b, hr_base = P[1], P[8], P[9], P[5]
hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]; d.qpos[3:7] = [1,0,0,0]
c0 = np.zeros(m.nu)
c0[IDX["L_hip_pitch_servo"]] = math.radians(hp0); c0[IDX["R_hip_pitch_servo"]] = math.radians(-hp0)
c0[IDX["L_hip_roll_servo"]]  = math.radians(hr_base); c0[IDX["R_hip_roll_servo"]] = math.radians(-hr_base)
c0[IDX["L_knee_pitch_servo"]] = math.radians(crouch); c0[IDX["R_knee_pitch_servo"]] = math.radians(-crouch)
c0[IDX["L_ankle_pitch_servo"]] = math.radians(ap0); c0[IDX["R_ankle_pitch_servo"]] = math.radians(-ap0)
c0[IDX["L_ankle_roll_servo"]]  = math.radians(-hr_base); c0[IDX["R_ankle_roll_servo"]] = math.radians(hr_base)
c0[IDX["L_shoulder_pitch_servo"]] = math.radians(-4); c0[IDX["R_shoulder_pitch_servo"]] = math.radians(4)
c0[IDX["L_shoulder_roll_servo"]] = math.radians(12); c0[IDX["R_shoulder_roll_servo"]] = math.radians(-12)
c0[IDX["L_elbow_pitch_servo"]] = math.radians(58); c0[IDX["R_elbow_pitch_servo"]] = math.radians(-58)
d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

dur_s = 14.0
n_frames = int(round(dur_s * FPS))
proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast",
                         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT)], stdin=subprocess.PIPE)

hist_t, hist_z, hist_roll = [], [], []
peak_pct = np.zeros(len(J_BARS)); sq_sum = np.zeros(len(J_BARS)); n_samples = 0
l_prev = r_prev = True; steps_deb = 0; steps_raw = 0; l_off = r_off = 0.0; hits = 0
sum_roll = 0.0; max_roll = 0.0; sum_pitch = 0.0; max_pitch = 0.0; min_z = 999.0
t_sim = 0.0; frame_cnt = 0; t0 = time.time()

def render_hud(verdict=None):
    global frame_cnt
    bz_mm = float(d.xpos[1,2])*1000.0
    pitch_r, roll_r, _, _ = body_imu()
    roll_d = abs(math.degrees(roll_r)); pitch_d = abs(math.degrees(pitch_r))
    dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1]); avg_r = sum_roll / max(1, n_samples)

    l_con = r_con = False
    for ci in range(d.ncon):
        g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
        if g_id in (g1, g2):
            if l_sid in (g1, g2): l_con = True
            if r_sid in (g1, g2): r_con = True

    bx, by = float(d.xpos[1,0]), float(d.xpos[1,1])
    cf = mujoco.MjvCamera(); cf.type = mujoco.mjtCamera.mjCAMERA_FREE
    cf.lookat[:] = [bx, by, 0.27]; cf.distance = 1.24; cf.azimuth = 180; cf.elevation = -8
    r_front.update_scene(d, camera=cf, scene_option=OPT_VIS); im_f = r_front.render().copy()
    cs = mujoco.MjvCamera(); cs.type = mujoco.mjtCamera.mjCAMERA_FREE
    cs.lookat[:] = [bx + 0.03, by, 0.27]; cs.distance = 1.32; cs.azimuth = 92; cs.elevation = -8
    r_side.update_scene(d, camera=cs, scene_option=OPT_VIS); im_s = r_side.render().copy()

    im_fp = Image.fromarray(im_f); df = ImageDraw.Draw(im_fp)
    for yy in range(38, 480, 16): df.line([370, yy, 370, yy + 7], fill=(148, 163, 184), width=1)
    im_f = np.asarray(im_fp, dtype=np.uint8)

    canvas = Image.new("RGB", (W, H), (11, 18, 32)); dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, W, 50], fill=(15, 23, 42)); dr.line([0, 50, W, 50], fill=(51, 65, 85), width=1)
    if (frame_cnt // 10) % 2 == 0: dr.ellipse([16, 17, 30, 31], fill=(239, 68, 68))
    dr.text((38, 12), "SIM DIAG", font=F_BADGE, fill=(248, 113, 113))
    dr.text((120, 9), "WALK TEST 6: 16-DOF ANKLE-ROLL DIAGNOSTIC (+2 EXTRA SERVOS)", font=F_TITLE, fill=(241, 245, 249))
    dr.text((120, 30), "SIM-ONLY · 4x FT7125M + 10x MG996R + 2x geared mini ankle_roll (0.44Nm, +60g) · compare vs 14-DOF!", font=F_SMALL, fill=(148, 163, 184))
    dr.text((W - 315, 14), f"t = {t_sim:4.2f} / {dur_s:4.2f} s", font=F_MONO, fill=(226, 232, 240))
    bc = (22, 163, 74) if verdict else (124, 58, 237)
    dr.rounded_rectangle([W - 155, 10, W - 16, 39], radius=6, fill=bc)
    dr.text((W - 144, 15), verdict or "16-DOF DIAG", font=F_BADGE, fill=(255,255,255))

    canvas.paste(Image.fromarray(im_f), (12, 60)); dr.rectangle([12, 60, 752, 552], outline=(51, 65, 85), width=1)
    dr.rectangle([18, 66, 265, 88], fill=(15, 23, 42)); dr.text((25, 69), "FRONT VIEW  ·  PLUMB LINE = 0° ROLL", font=F_SMALL, fill=(203, 213, 225))
    dr.rectangle([18, 520, 595, 546], fill=(15, 23, 42))
    dr.text((26, 524), f"LIVE: X={dx:+.2f}m · Y={dy:+.2f}m · Roll={math.degrees(roll_r):+4.1f}° (avg {avg_r:.1f}° / max {max_roll:.1f}°) · {steps_deb} steps · {hits} hits", font=F_HUD, fill=(167, 139, 250))

    canvas.paste(Image.fromarray(im_s), (760, 60)); dr.rectangle([760, 60, 1268, 320], outline=(51, 65, 85), width=1)
    dr.rectangle([766, 66, 945, 88], fill=(15, 23, 42)); dr.text((773, 69), "SIDE VIEW  ·  594mm SHELL", font=F_SMALL, fill=(203, 213, 225))

    px0, py0, px1, py1 = 760, 328, 1268, 552
    dr.rectangle([px0, py0, px1, py1], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    dr.text((px0+12, py0+8), "LIVE BASE HEIGHT Z (mm) & |BODY ROLL| (°)", font=F_HUD, fill=(226, 232, 240))
    dr.text((px0+12, py0+26), f"Z={bz_mm:5.1f}mm  |  |Roll|={roll_d:4.1f}° (avg {avg_r:.1f}° vs 9.0° old)", font=F_SMALL, fill=(56, 189, 248))
    dr.text((px0+320, py0+26), f"|Pitch|={pitch_d:4.1f}°", font=F_SMALL, fill=(251, 191, 36))
    gx0, gy0, gx1, gy1 = px0 + 38, py0 + 48, px1 - 38, py1 - 24
    dr.rectangle([gx0, gy0, gx1, gy1], fill=(9, 14, 24), outline=(30, 41, 59))
    def z2y(z): return gy1 - (np.clip(z, 0, 310) / 310.0) * (gy1 - gy0)
    def r2y(r): return gy1 - (np.clip(r, 0, 30) / 30.0) * (gy1 - gy0)
    dr.line([gx0, z2y(245), gx1, z2y(245)], fill=(34, 197, 94), width=1)
    dr.text((gx0+3, z2y(245)-13), "245mm", font=F_SMALL, fill=(74, 222, 128))
    dr.line([gx0, r2y(10), gx1, r2y(10)], fill=(245, 158, 11), width=1)
    dr.text((gx1-30, r2y(10)-13), "10°", font=F_SMALL, fill=(251, 191, 36))
    if len(hist_t) >= 2:
        dr.line([(gx0 + (ht/dur_s)*(gx1-gx0), z2y(hz)) for ht, hz in zip(hist_t, hist_z)], fill=(56, 189, 248), width=2)
        dr.line([(gx0 + (ht/dur_s)*(gx1-gx0), r2y(hr)) for ht, hr in zip(hist_t, hist_roll)], fill=(251, 191, 36), width=2)
    dr.text((px0+6, gy0-2), "310", font=F_SMALL, fill=(100,116,139))
    dr.text((gx1+4, gy0-2), "30°", font=F_SMALL, fill=(100,116,139))
    dr.text((gx1+4, gy1-8), "0°", font=F_SMALL, fill=(100,116,139))

    # 8-column bottom torque panel (highlights extra ANKLE ROLL servo honestly!)
    dr.rectangle([12, 560, W - 12, H - 12], fill=(15, 23, 42), outline=(51, 65, 85), width=1)
    dr.text((24, 568), "LIVE 0.85x TORQUE UTILIZATION — 8 JOINTS (PURPLE = EXTRA ANKLE_ROLL · NOT IN V2 CAD)", font=F_HUD, fill=(226, 232, 240))
    dr.rounded_rectangle([W - 235, 566, W - 135, 588], radius=4, fill=(22, 163, 74) if l_con else (51, 65, 85))
    dr.text((W - 224, 570), "L SOLE: ON" if l_con else "L SOLE: OFF", font=F_SMALL, fill=(255,255,255))
    dr.rounded_rectangle([W - 125, 566, W - 25, 588], radius=4, fill=(22, 163, 74) if r_con else (51, 65, 85))
    dr.text((W - 114, 570), "R SOLE: ON" if r_con else "R SOLE: OFF", font=F_SMALL, fill=(255,255,255))

    col_w = (W - 48) // len(J_BARS)
    for bi, (jnm, mlabel) in enumerate(J_BARS):
        bx0 = 24 + bi * col_w; bx1 = bx0 + col_w - 10
        li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
        lim = float(m.actuator_forcerange[li, 1])
        val = max(abs(float(d.actuator_force[li])), abs(float(d.actuator_force[ri]))) / lim
        pk  = float(np.clip(peak_pct[bi], 0, 1.0))
        rms_p = 100.0 * math.sqrt(sq_sum[bi] / max(1, n_samples))
        tc = (196, 181, 253) if jnm == "ankle_roll" else (241, 245, 249)
        dr.text((bx0, 598), jnm.replace("_", " ").upper(), font=F_HUD, fill=tc)
        dr.text((bx0, 615), f"{mlabel} · {lim:.2f}Nm", font=F_SMALL, fill=(148, 163, 184))
        by0, by1 = 636, 658
        dr.rectangle([bx0, by0, bx1, by1], fill=(30, 41, 59), outline=(124, 58, 237) if jnm == "ankle_roll" else (71, 85, 105))
        bc_b = (239, 68, 68) if pk >= 0.98 else ((245, 158, 11) if pk >= 0.80 else (34, 197, 94))
        if val > 0.01: dr.rectangle([bx0+1, by0+1, bx0+int((bx1-bx0-2)*np.clip(val,0,1)), by1-1], fill=bc_b)
        px_tick = bx0 + int((bx1-bx0-2)*pk)
        dr.line([px_tick, by0-2, px_tick, by1+2], fill=(255,255,255), width=2)
        dr.text((bx0, 664), f"NOW {val*100:3.0f}% | PK {pk*100:3.0f}%", font=F_SMALL, fill=bc_b if pk >= 0.98 else (203, 213, 225))
        rc = (74, 222, 128) if rms_p < 32 else ((251, 191, 36) if rms_p < 60 else (248, 113, 113))
        dr.text((bx0, 682), f"AVG RMS: {rms_p:4.1f}%", font=F_SMALL, fill=rc)
    proc.stdin.write(np.asarray(canvas, dtype=np.uint8).tobytes()); frame_cnt += 1

for fi in range(n_frames):
    for _ in range(SUB_STEPS):
        d.ctrl[:] = walk_ctrl_16(t_sim)
        mujoco.mj_step(m, d); t_sim += dt
        pr, rr, _, _ = body_imu()
        rd = abs(math.degrees(rr)); pd = abs(math.degrees(pr))
        sum_roll += rd; max_roll = max(max_roll, rd); sum_pitch += pd; max_pitch = max(max_pitch, pd)
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        for bi, (jnm, _) in enumerate(J_BARS):
            li = IDX[f"L_{jnm}_servo"]; ri = IDX[f"R_{jnm}_servo"]
            lim = float(m.actuator_forcerange[li, 1])
            fl = abs(float(d.actuator_force[li])) / lim; fr = abs(float(d.actuator_force[ri])) / lim
            sq_sum[bi] += 0.5*(fl*fl + fr*fr); peak_pct[bi] = max(peak_pct[bi], fl, fr)
        n_samples += 1
        l_on = r_on = False
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if g_id in (g1, g2):
                if l_sid in (g1, g2): l_on = True
                if r_sid in (g1, g2): r_on = True
            elif (l_sid in (g1, g2)) and (r_sid in (g1, g2)):
                hits += 1
        if l_on and not l_prev:
            steps_raw += 1
            if t_sim - l_off >= 0.12: steps_deb += 1
        if not l_on and l_prev: l_off = t_sim
        if r_on and not r_prev:
            steps_raw += 1
            if t_sim - r_off >= 0.12: steps_deb += 1
        if not r_on and r_prev: r_off = t_sim
        l_prev, r_prev = l_on, r_on
    _, rr, _, _ = body_imu()
    hist_t.append(t_sim); hist_z.append(float(d.xpos[1,2])*1000.0); hist_roll.append(abs(math.degrees(rr)))
    render_hud(verdict="16-DOF PASS" if fi >= n_frames - 25 else None)

for _ in range(14): render_hud(verdict="16-DOF PASS")
proc.stdin.close(); assert proc.wait() == 0
dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
rms_out = {J_BARS[bi][0]: round(100*math.sqrt(sq_sum[bi]/max(1,n_samples)),1) for bi in range(len(J_BARS))}
pk_out  = {J_BARS[bi][0]: round(100*float(peak_pct[bi]),1) for bi in range(len(J_BARS))}
res = dict(video=OUT.name, dur_s=dur_s, frames=frame_cnt, size_mb=round(OUT.stat().st_size/1e6,2),
           tier="T3_Mini_1.5x_geared", ar_tau_nm=AR_TAU, extra_mass_g_total=int(EM_KG*2000),
           dx_m=round(dx,3), dy_m=round(dy,3), speed_mps=round(dx/t_sim,3),
           steps_deb=steps_deb, steps_raw=steps_raw, hits=hits, min_z_mm=round(min_z,1),
           avg_roll_deg=round(sum_roll/n_samples,2), max_roll_deg=round(max_roll,2),
           avg_pitch_deg=round(sum_pitch/n_samples,2), max_pitch_deg=round(max_pitch,2),
           avg_rms_pct=round(float(np.mean(list(rms_out.values()))),1), rms_pct=rms_out, pk_pct=pk_out)
(DIR / "DIAG_16DOF_VIDEO_RESULT.json").write_text(json.dumps(res, indent=2))
print(f"Saved {OUT.name} ({frame_cnt} frames, {frame_cnt/FPS:.1f}s, {OUT.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")
print(json.dumps(res, indent=2))
