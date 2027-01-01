"""Quick, focused test (~45-60s) of TRUE 16-DOF ZMP 4-bar parallelogram upright walking!
With L/R_hip_roll = +sway AND L/R_ankle_roll = -sway (100% flat soles on ground!),
the pelvis glides smoothly over the stance foot while the TORSO STAYS ~0° VERTICAL!

Tests T3 (0.44Nm geared mini), T4 (0.92Nm MG996R), T5 (1.50Nm FT7125M) AND compares
pure uprightness (avgRoll, maxRoll), torque load (arRMS, hrRMS, avgRMS), distance, and debounced steps!
Saves PARALLELOGRAM_16DOF_WINNER.json."""
import json, math, time
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
DST_XML = DIR / "Q1_V2_16DOF_physics_only.xml"
m = mujoco.MjModel.from_xml_path(str(DST_XML))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
l_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")
r_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_ankle_roll_sole_collision")
g_id  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ground")

GW = json.loads((DIR / "GENTLE_STROLL_WINNER.json").read_text())
BASE_P = np.array(GW["params"], float)
GS = float(GW["gs"])

def configure(ar_tau=0.92, ar_kp_g=22.0, ar_kv_g=0.30, extra_mass_kg=0.055, gs=0.82):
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
    p("L_hip_roll", -18, 25, 2.29, 26, 0.34);     p("R_hip_roll", -25, 18, 2.29, 26, 0.34)
    p("L_ankle_roll", -24, 24, ar_tau, ar_kp_g, ar_kv_g)
    p("R_ankle_roll", -24, 24, ar_tau, ar_kp_g, ar_kv_g)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)
    for side in ("L", "R"):
        m.body_mass[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_pitch")] = 0.0327788231 + extra_mass_kg

def body_imu():
    R = d.xmat[1].reshape(3, 3)
    return math.atan2(-float(R[2,0]), float(R[2,2])), math.atan2(float(R[2,1]), float(R[2,2])), float(d.qvel[4]), float(d.qvel[3])

def smooth_bell(ph01, duty):
    if ph01 < 0.0 or ph01 > duty: return 0.0
    return 0.5 * (1.0 - math.cos(2.0 * math.pi * ph01 / duty))

def walk_ctrl_para(t, x):
    # x = [hr_sway_deg, hr_phase, ir_kp, ar_kp, hp_b, ap_b, stride_deg, lift_deg, freq, abal]
    hr_sway, hr_ph, ir_kp, ar_kp, hp_b, ap_b, stride, lift, freq, abal = x
    crouch = 18.0; duty = 0.42; a_push = 1.7; arm_sw = 20.0; ip_kp = 0.72; ikd = 0.09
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

    # TRUE 4-BAR PARALLELOGRAM: legs lean sideways by +sway_rad while ankles counter -sway_rad!
    # Feet stay 100% FLAT on the floor & torso glides sideways STAYING 0.0° VERTICAL!
    sw_rad = math.radians(math.sin(ph + hr_ph) * hr_sway * ramp)

    cmd = np.zeros(m.nu)
    keys = ["hip_pitch", "hip_roll", "knee_pitch", "ankle_pitch", "shoulder_pitch", "shoulder_roll", "elbow_pitch"]
    for k, lv, rv in zip(keys, [l_hp, 0.0, l_kp, l_ap, l_sp, 12.0, l_ep], [r_hp, 0.0, r_kp, r_ap, r_sp, 12.0, r_ep]):
        cmd[IDX[f"L_{k}_servo"]] = math.radians(lv)
        cmd[IDX[f"R_{k}_servo"]] = math.radians(-rv)
    cmd[IDX["L_hip_roll_servo"]]   += sw_rad; cmd[IDX["R_hip_roll_servo"]]   += sw_rad
    cmd[IDX["L_ankle_roll_servo"]] -= sw_rad; cmd[IDX["R_ankle_roll_servo"]] -= sw_rad

    pitch, roll, wy, wx = body_imu()
    p_corr = ip_kp * pitch + ikd * wy
    cmd[IDX["L_ankle_pitch_servo"]] += np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(p_corr, -0.32, 0.32)
    cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.28 * p_corr, -0.18, 0.18)
    cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.28 * p_corr, -0.18, 0.18)

    # IMU upright hold using ankle_roll + hip_roll smoothly (keeps torso DEAD VERTICAL!)
    ar_fb = np.clip(ar_kp * roll + 0.08 * wx, -0.32, 0.32)
    hr_fb = np.clip(ir_kp * roll + 0.06 * wx, -0.20, 0.20)
    cmd[IDX["L_ankle_roll_servo"]] += ar_fb; cmd[IDX["R_ankle_roll_servo"]] += ar_fb
    cmd[IDX["L_hip_roll_servo"]]   -= hr_fb; cmd[IDX["R_hip_roll_servo"]]   -= hr_fb

    sp_bal = np.clip(abal * 0.45 * pitch + abal * 0.06 * wy, -0.35, 0.35)
    cmd[IDX["L_shoulder_pitch_servo"]] += sp_bal; cmd[IDX["R_shoulder_pitch_servo"]] -= sp_bal
    return np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])

def eval_para(x, ar_tau=0.92, ar_kp_g=22.0, extra_mass_kg=0.055, dur_s=20.0):
    configure(ar_tau=ar_tau, ar_kp_g=ar_kp_g, extra_mass_kg=extra_mass_kg)
    crouch = 18.0; hp_b, ap_b = x[4], x[5]
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    mujoco.mj_resetData(m, d)
    d.qpos[0:3] = [0.0, 0.0, 0.2643]; d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = np.zeros(m.nu)
    c_init[IDX["L_hip_pitch_servo"]] = math.radians(hp0); c_init[IDX["R_hip_pitch_servo"]] = math.radians(-hp0)
    c_init[IDX["L_knee_pitch_servo"]] = math.radians(crouch); c_init[IDX["R_knee_pitch_servo"]] = math.radians(-crouch)
    c_init[IDX["L_ankle_pitch_servo"]] = math.radians(ap0); c_init[IDX["R_ankle_pitch_servo"]] = math.radians(-ap0)
    c_init[IDX["L_shoulder_pitch_servo"]] = math.radians(-4); c_init[IDX["R_shoulder_pitch_servo"]] = math.radians(4)
    c_init[IDX["L_shoulder_roll_servo"]] = math.radians(12); c_init[IDX["R_shoulder_roll_servo"]] = math.radians(-12)
    c_init[IDX["L_elbow_pitch_servo"]] = math.radians(58); c_init[IDX["R_elbow_pitch_servo"]] = math.radians(-58)
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    sum_roll = 0.0; max_roll = 0.0; sum_pitch = 0.0; max_pitch = 0.0; fell = False; hits = 0
    l_prev = r_prev = True; steps_deb = 0; steps_raw = 0; l_off = r_off = 0.0; min_z = 999.0
    sq = np.zeros(m.nu); pk = np.zeros(m.nu)
    for si in range(ns):
        d.ctrl[:] = walk_ctrl_para(t, x)
        mujoco.mj_step(m, d); t += dt
        pitch, roll, _, _ = body_imu()
        rd = abs(math.degrees(roll)); pd = abs(math.degrees(pitch))
        sum_roll += rd; max_roll = max(max_roll, rd); sum_pitch += pd; max_pitch = max(max_pitch, pd)
        tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, float(d.xpos[1,2])*1000.0)
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq += fs * fs; pk = np.maximum(pk, fs)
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
            if t - l_off >= 0.12: steps_deb += 1
        if not l_on and l_prev: l_off = t
        if r_on and not r_prev:
            steps_raw += 1
            if t - r_off >= 0.12: steps_deb += 1
        if not r_on and r_prev: r_off = t
        l_prev, r_prev = l_on, r_on
        if float(d.xpos[1,2])*1000 < 215 or tl > 25:
            fell = True; break
    n = max(1, si + 1); dx = float(d.xpos[1,0]); dy = float(d.xpos[1,1])
    rms = np.sqrt(sq / n) * 100.0
    ok = (not fell and dx > 1.2 and hits == 0)
    jkeys = ["hip_pitch","hip_roll","knee_pitch","ankle_pitch","ankle_roll","shoulder_pitch","shoulder_roll","elbow_pitch"]
    rms_d = {k: round(float(0.5*(rms[IDX[f"L_{k}_servo"]]+rms[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    pk_d  = {k: round(float(100*max(pk[IDX[f"L_{k}_servo"]],pk[IDX[f"R_{k}_servo"]])), 1) for k in jkeys}
    return dict(ok=ok, t=round(t,1), dx=round(dx,2), dy=round(dy,2), steps_deb=steps_deb, steps_raw=steps_raw, hits=hits,
                min_z=round(min_z,1), avg_roll=round(sum_roll/n,2), max_roll=round(max_roll,2),
                avg_pitch=round(sum_pitch/n,2), max_pitch=round(max_pitch,2),
                avg_rms=round(float(np.mean(list(rms_d.values()))),1), rms=rms_d, pk=pk_d)

rng = np.random.default_rng(11)
# x = [hr_sway_deg, hr_phase, ir_kp, ar_kp, hp_b, ap_b, stride_deg, lift_deg, freq, abal]
LO = np.array([ 2.0, -3.14, 0.2, 0.8, -1.5, -5.0,  6.0, 14.0, 1.05, 0.2])
HI = np.array([12.0, +3.14, 1.8, 3.0, +5.0, +2.0, 14.0, 28.0, 1.35, 1.2])

if __name__ == "__main__":
  pass
def _trace_once():
    x = [7.5, 0.0, 0.8, 1.8, 2.31, -2.23, 7.3, 22.5, 1.10, 0.6]
    configure(0.92, 22.0, 0.30, 0.055, 0.78)
    crouch = 18.0; hp_b, ap_b = x[4], x[5]
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    mujoco.mj_resetData(m, d); d.qpos[0:3] = [0.0, 0.0, 0.2643]; d.qpos[3:7] = [1,0,0,0]
    c0 = np.zeros(m.nu)
    c0[IDX["L_hip_pitch_servo"]] = math.radians(hp0); c0[IDX["R_hip_pitch_servo"]] = math.radians(-hp0)
    c0[IDX["L_knee_pitch_servo"]] = math.radians(crouch); c0[IDX["R_knee_pitch_servo"]] = math.radians(-crouch)
    c0[IDX["L_ankle_pitch_servo"]] = math.radians(ap0); c0[IDX["R_ankle_pitch_servo"]] = math.radians(-ap0)
    c0[IDX["L_shoulder_pitch_servo"]] = math.radians(-4); c0[IDX["R_shoulder_pitch_servo"]] = math.radians(4)
    c0[IDX["L_shoulder_roll_servo"]] = math.radians(12); c0[IDX["R_shoulder_roll_servo"]] = math.radians(-12)
    c0[IDX["L_elbow_pitch_servo"]] = math.radians(58); c0[IDX["R_elbow_pitch_servo"]] = math.radians(-58)
    d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(200): mujoco.mj_step(m, d)
    print("AFTER SETTLE:", d.xpos[1,2]*1000, d.xpos[1,0], math.degrees(body_imu()[0]), math.degrees(body_imu()[1]))
    for k in range(200):
        u = walk_ctrl_para(k*dt, x)
        d.ctrl[:] = u; mujoco.mj_step(m, d)
        if k in (0, 25, 50, 100, 150, 199):
            p_, r_, _, _ = body_imu()
            print(f"k={k:3d} t={k*dt:.3f}: z={d.xpos[1,2]*1000:.1f} x={d.xpos[1,0]:+.3f} p={math.degrees(p_):+.1f} r={math.degrees(r_):+.1f} ap={math.degrees(u[IDX['L_ankle_pitch_servo']]):+.1f} kp={math.degrees(u[IDX['L_knee_pitch_servo']]):+.1f}")

if __name__ == "__main__":
  best_all = {}
  LO = np.array([ 0.0, -3.14, 0.2, 0.8, 0.5, -4.0,  5.0, 14.0, 1.05, 0.2])
  HI = np.array([ 9.0, +3.14, 2.0, 3.2, 4.0, -0.5, 12.0, 28.0, 1.35, 1.2])
  # Sanity test seed directly first!
  seed_x = np.array([4.0, 2.53, 1.2, 2.0, 2.31, -2.23, 7.3, 22.5, 1.10, 0.8])
  print("SEED 20s T4:", eval_para(seed_x, ar_tau=0.92, ar_kp_g=22.0, extra_mass_kg=0.055, dur_s=20.0), flush=True)
  for lbl, tau, em, kpg in [
      ("T3_Mini_1.5x_geared", 0.44, 0.030, 18.0),
      ("T4_MG996R_0.92Nm",    0.92, 0.055, 22.0),
      ("T5_FT7125M_1.50Nm",   1.50, 0.060, 26.0),
  ]:
      t0 = time.time()
      mu = seed_x.copy()
      sd = np.array([2.5, 1.4, 0.45, 0.6, 0.8, 0.8, 2.0, 4.0, 0.08, 0.3])
      best_s = -1e9; best_x = mu.copy()
      for it in range(8):
          cand = np.clip(rng.normal(mu, sd, size=(16, len(mu))), LO, HI); cand[0] = best_x
          sc = []
          for c in cand:
              r = eval_para(c, ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em, dur_s=10.0)
              # Never reward dying upright! Survival & forward progress FIRST, then ultra-low roll!
              s = r["t"]*2.5 + r["dx"]*4.0 - abs(r["dy"])*2.0 - r["avg_roll"]*3.5 - r["max_roll"]*0.9 - r["avg_rms"]*0.10
              if r["t"] >= 9.95: s += 25.0
              if r["ok"]: s += 25.0
              if r["hits"] > 0: s -= 30.0
              sc.append(s)
              if s > best_s: best_s = s; best_x = c.copy()
          el = cand[np.argsort(sc)[::-1][:4]]
          mu = 0.65 * el.mean(axis=0) + 0.35 * mu
          sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.04)
          if it in (0, 3, 7):
              rr = eval_para(best_x, ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em, dur_s=10.0)
              print(f"  [{lbl}] it={it+1}/8 ({time.time()-t0:.1f}s) t={rr['t']}s X={rr['dx']:.2f}m avgR={rr['avg_roll']:.2f}° maxR={rr['max_roll']:.2f}° arRMS={rr['rms']['ankle_roll']:.1f}%", flush=True)
      r20 = eval_para(best_x, ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em, dur_s=20.0)
      print(f"[{lbl} | {tau:.2f}Nm | +{int(em*2000)}g | {time.time()-t0:.1f}s]", flush=True)
      print(f"  20s: ok={r20['ok']} t={r20['t']}s X={r20['dx']:.2f}m Y={r20['dy']:.2f}m steps={r20['steps_deb']}(raw {r20['steps_raw']}) hits={r20['hits']} | avgR={r20['avg_roll']:.2f}° maxR={r20['max_roll']:.2f}° avgP={r20['avg_pitch']:.1f}° | avgRMS={r20['avg_rms']:.1f}% hr={r20['rms']['hip_roll']:.1f}% ar={r20['rms']['ankle_roll']:.1f}%(pk {r20['pk']['ankle_roll']:.0f}%) sr={r20['rms']['shoulder_roll']:.1f}%", flush=True)
      print(f"  x={np.round(best_x, 3).tolist()}", flush=True)
      best_all[lbl] = dict(ar_tau=tau, extra_mass_g_each=int(em*1000), ar_kp_g=kpg, x=best_x.tolist(), eval_20s=r20)
  (DIR / "PARALLELOGRAM_16DOF_WINNER.json").write_text(json.dumps(best_all, indent=2))
  print("Saved PARALLELOGRAM_16DOF_WINNER.json", flush=True)
  raise SystemExit(0)
if False:
  pass
for lbl, tau, em, kpg in [
    ("T3_Mini_1.5x_geared", 0.44, 0.030, 18.0),
    ("T4_MG996R_0.92Nm",    0.92, 0.055, 22.0),
    ("T5_FT7125M_1.50Nm",   1.50, 0.060, 26.0),
]:
    t0 = time.time()
    mu = np.array([7.5, 0.0, 0.8, 1.8, 2.0, -2.0, 9.0, 22.0, 1.15, 0.6])
    sd = np.array([2.5, 1.5, 0.4, 0.6, 1.5,  1.5, 2.5,  4.0, 0.10, 0.3])
    best_s = -1e9; best_x = mu.copy()
    for it in range(7):
        cand = np.clip(rng.normal(mu, sd, size=(16, len(mu))), LO, HI); cand[0] = best_x
        sc = []
        for c in cand:
            r = eval_para(c, ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em, dur_s=8.0)
            s = r["t"]*0.9 + r["dx"]*3.5 - abs(r["dy"])*2.0 - r["avg_roll"]*4.0 - r["max_roll"]*1.2 - r["avg_rms"]*0.10
            if r["ok"]: s += 16.0
            if r["hits"] > 0: s -= 25.0
            sc.append(s)
            if s > best_s: best_s = s; best_x = c.copy()
        el = cand[np.argsort(sc)[::-1][:4]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (HI - LO) * 0.04)
    r20 = eval_para(best_x, ar_tau=tau, ar_kp_g=kpg, extra_mass_kg=em, dur_s=20.0)
    print(f"[{lbl} | {tau:.2f}Nm | +{int(em*2000)}g | {time.time()-t0:.1f}s]", flush=True)
    print(f"  20s: ok={r20['ok']} t={r20['t']}s X={r20['dx']:.2f}m Y={r20['dy']:.2f}m steps={r20['steps_deb']}(raw {r20['steps_raw']}) hits={r20['hits']} | avgR={r20['avg_roll']:.2f}° maxR={r20['max_roll']:.2f}° avgP={r20['avg_pitch']:.1f}° | avgRMS={r20['avg_rms']:.1f}% hr={r20['rms']['hip_roll']:.1f}% ar={r20['rms']['ankle_roll']:.1f}%(pk {r20['pk']['ankle_roll']:.0f}%) sr={r20['rms']['shoulder_roll']:.1f}%", flush=True)
    print(f"  x={np.round(best_x, 3).tolist()}", flush=True)
    best_all[lbl] = dict(ar_tau=tau, extra_mass_g_each=int(em*1000), ar_kp_g=kpg, x=best_x.tolist(), eval_20s=r20)

(DIR / "PARALLELOGRAM_16DOF_WINNER.json").write_text(json.dumps(best_all, indent=2))
print("Saved PARALLELOGRAM_16DOF_WINNER.json", flush=True)
