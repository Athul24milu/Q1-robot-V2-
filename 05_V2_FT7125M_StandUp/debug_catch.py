"""1-second trace of boom_supine_stand.py at trig=0.30s -> see exact direction & why ALL 270 trials ended at 27.95mm/77°!"""
import json, math
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t):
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
    p("L_shoulder_pitch", -165, 100, arm_t, 16, 0.20); p("R_shoulder_pitch", -100, 165, arm_t, 16, 0.20)
    p("L_shoulder_roll", 3, 110, arm_t, 16, 0.20);     p("R_shoulder_roll", -110, -3, arm_t, 16, 0.20)
    p("L_elbow_pitch", -54.4, 120, arm_t, 16, 0.20);   p("R_elbow_pitch", -120, 54.4, arm_t, 16, 0.20)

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

r = json.loads((DIR / "SUPINE_1p50Nm_final.json").read_text())
patch(1.50)
ws = [r["w1"]] + [r["params"][i*8:(i+1)*8] for i in range(5)]
c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
mujoco.mj_resetData(m, d)
q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
d.qpos[0:3] = [0, 0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
mujoco.mj_forward(m, d)
for _ in range(70): mujoco.mj_step(m, d)
prev = c0.copy()
for w in ws[:5]:
    dur = float(np.clip(w[0], 0.16, 0.90)); tgt = sym2c(w[1:]); ns = max(1, int(round(dur / dt)))
    for si in range(ns):
        a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
        d.ctrl[:] = prev + (tgt - prev) * s; mujoco.mj_step(m, d)
    prev = tgt.copy()
w6 = ws[5]; tgt6 = sym2c(w6[1:]); dur6 = float(np.clip(w6[0], 0.16, 0.90))
for si in range(int(round(0.30 / dt))):
    if si < int(round(dur6 / dt)):
        a = (si + 1) / int(round(dur6 / dt)); s = 0.5*a + 0.5*a*a*(3 - 2*a)
        d.ctrl[:] = prev + (tgt6 - prev) * s
    else:
        d.ctrl[:] = tgt6
    mujoco.mj_step(m, d)

print("=== AT CATCH t=+0.30s ===")
print("  Z=", round(d.xpos[1,2]*1000,1), "pitch=", round(math.degrees(math.atan2(d.xmat[1,2],d.xmat[1,8])),1),
      "dx=", round((d.subtree_com[1,0]-d.geom_xpos[sole_id,0])*1000,1),
      "d.qvel[0..5]=", [round(x,2) for x in d.qvel[:6]])

# Test 1: HOLD DEEP CROUCH (kp=106, hp=-64, ap=-55, sp=-105, ep=+35) with STRONG ankle+hip PD AND compare BOTH hip_gain signs AND sp=-135!
def test_hold(lbl, hp_tgt, ap_tgt, kp_tgt, sp_tgt, kpg, kdg, hg, rise_after=True, kp_hold_s=0.0):
    snap_qp = d.qpos.copy(); snap_qv = d.qvel.copy(); snap_ct = d.ctrl.copy()
    d.qpos[:] = snap_qp; d.qvel[:] = snap_qv; d.ctrl[:] = snap_ct; mujoco.mj_forward(m, d)
    c_start = d.ctrl.copy(); max_z = 0.0; end_t = 0.0
    for phase, dur in [("H", kp_hold_s), ("R", 1.8 if rise_after else 0.0), ("S", 1.5)]:
        if dur <= 0: continue
        ns = int(round(dur / dt))
        for si in range(ns):
            a = (si + 1) / ns; s = a*a*(3-2*a)
            if phase == "H":
                cmd = sym2c([hp_tgt, 14, kp_tgt, ap_tgt, sp_tgt, 12, 35])
            elif phase == "R":
                kt = kp_tgt * (1.0 - s)
                cmd = sym2c([hp_tgt*(1-s), 14*(1-s), kt, ap_tgt*(1-s), sp_tgt*(1-s), 12, 35 + 51*s])
            else:
                cmd = sym2c([0, 0, 0, 0, 0, 11, 86])
            pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
            corr = kpg * pitch + kdg * float(d.qvel[4])
            cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.55, 0.55)
            cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.55, 0.55)
            cmd[IDX["L_hip_pitch_servo"]]   += np.clip(hg * corr, -0.60, 0.60)
            cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(hg * corr, -0.60, 0.60)
            d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
            mujoco.mj_step(m, d)
            max_z = max(max_z, float(d.xpos[1,2])*1000)
            if phase == "H" and si in (int(0.1/dt), int(0.3/dt), ns-1):
                print(f"    [{lbl}] +{si*dt:.2f}s: Z={d.xpos[1,2]*1000:5.1f} pitch={math.degrees(math.atan2(d.xmat[1,2],d.xmat[1,8])):+5.1f}° dx={(d.subtree_com[1,0]-d.geom_xpos[sole_id,0])*1000:+5.1f}")
    ez = d.xpos[1,2]*1000; ep = math.degrees(math.atan2(d.xmat[1,2], d.xmat[1,8]))
    print(f"  {lbl:34s}: maxZ={max_z:5.1f} endZ={ez:5.1f} endPitch={ep:+5.1f}°  {'*** PASS!! ***' if (ez>250 and abs(ep)<10) else ''}")
    d.qpos[:] = snap_qp; d.qvel[:] = snap_qv; d.ctrl[:] = snap_ct; mujoco.mj_forward(m, d)

test_hold("direct rise hp-64 hg=+0.4", -64, -55, 108, -110, 1.0, 0.14, +0.4, True, 0.0)
test_hold("direct rise hp-64 hg=-0.4", -64, -55, 108, -110, 1.0, 0.14, -0.4, True, 0.0)
test_hold("hold 0.5s hp-90 hg=+0.5",   -90, -55, 108, -125, 1.2, 0.16, +0.5, True, 0.5)
test_hold("hold 0.5s hp-90 hg=-0.5",   -90, -55, 108, -125, 1.2, 0.16, -0.5, True, 0.5)
test_hold("hold 0.5s hp-75 ap-55",     -75, -55, 105, -135, 1.2, 0.18, +0.6, True, 0.5)
test_hold("HOLD_ONLY hp-85 ap-55",     -85, -55, 106, -120, 1.4, 0.18, +0.6, False, 0.6)
test_hold("HOLD_ONLY hp-85 hg=0",      -85, -55, 106, -120, 1.4, 0.18,  0.0, False, 0.6)
test_hold("hold 0.4s kp=95 hp-58",     -58, -52,  95, -120, 1.2, 0.16, +0.4, True, 0.4)
test_hold("FAST RISE 0.8s kp=106",     -64, -55, 106, -120, 1.5, 0.18, +0.5, True, 0.0)
# CRITICAL: test WITH kp=100->0 AND hp=+0.0 -> -64 -> 0 (lean FORWARD first!)
test_hold("LEAN FWD hp-100 ap-55",    -100, -55, 100, -145, 1.6, 0.20, +0.8, True, 0.5)
# CRITICAL: test WHAT IF we bend arms FORWARD fast (d.qvel[0] is HUGE forward or backward?! Look at d.qvel above!)
