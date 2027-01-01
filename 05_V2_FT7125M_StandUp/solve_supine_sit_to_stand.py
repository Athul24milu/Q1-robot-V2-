"""BREAKTHROUGH: SUPINE W1 already puts Q1 sitting straight up on its butt (tilt=16°!) with 0.92Nm MG996R arms!
Now chain:
  W1 (exact seated pose from try_all_results.json)
  -> W2 (keep torso upright, drag heels straight back to butt: hp=-100, kp=130, ap=-55!)
  -> W3 (push forward off hands behind butt: sp=+70 -> +25 -> -25 -> -95 -> shift CoM straight onto flat soles!)
  -> Trigger PROVEN IMU(ap+hp) deep-squat rise (kp=115 -> 0 => 273.0mm, 0.2°!)
Uses exact 4x FT7125M + 10x MG996R (0.85x realistic torque)!"""
import json, math, time
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
RES = json.loads((DIR / "try_all_results.json").read_text())
w1 = RES["supine_0p92Nm"]["params"][:8]
print("FOUND SUPINE W1 [dur, hp, hr, kp, ap, sp, sr, ep]:", [round(x, 1) for x in w1])

m = mujoco.MjModel.from_xml_path(str(DIR / "Q1_V2_physics_only.xml"))
d = mujoco.MjData(m)
dt = m.opt.timestep
NAMES = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
IDX = {n: i for i, n in enumerate(NAMES)}
sole_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_ankle_roll_sole_collision")

def patch(arm_t=0.92, hp_lo=-100, kp_hi=130, ap_lo=-55, sp_lo=-165, sp_hi=100):
    def p(j, lo, hi, tau, kp_g=26.0, kv_g=0.35):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, j + "_servo")
        m.jnt_range[jid] = [math.radians(lo), math.radians(hi)]
        m.actuator_ctrlrange[aid] = [math.radians(lo), math.radians(hi)]
        m.actuator_forcerange[aid] = [-tau, tau]
        m.actuator_gainprm[aid, 0] = kp_g; m.actuator_biasprm[aid, 1] = -kp_g; m.actuator_biasprm[aid, 2] = -kv_g
    p("L_hip_pitch", hp_lo, 85, 2.08, 26, 0.35); p("R_hip_pitch", -85, -hp_lo, 2.08, 26, 0.35)
    p("L_knee_pitch", -2, kp_hi, 2.71, 28, 0.38); p("R_knee_pitch", -kp_hi, 2, 2.71, 28, 0.38)
    p("L_ankle_pitch", ap_lo, 34.4, 1.51, 18, 0.25); p("R_ankle_pitch", -34.4, -ap_lo, 1.51, 18, 0.25)
    p("L_hip_roll", -8, 25, 2.29, 20, 0.30);     p("R_hip_roll", -25, 8, 2.29, 20, 0.30)
    p("L_shoulder_pitch", sp_lo, sp_hi, arm_t, 12, 0.16); p("R_shoulder_pitch", -sp_hi, -sp_lo, arm_t, 12, 0.16)
    p("L_shoulder_roll", 3, 110, arm_t, 12, 0.16);        p("R_shoulder_roll", -110, -3, arm_t, 12, 0.16)
    p("L_elbow_pitch", -54.4, 120, arm_t, 12, 0.16);      p("R_elbow_pitch", -120, 54.4, arm_t, 12, 0.16)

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

def imu_rise(pk):
    kp_now = max(0.0, math.degrees(d.qpos[m.jnt_qposadr[m.actuator_trnid[IDX["L_knee_pitch_servo"], 0]]]))
    c_start = d.ctrl.copy()
    c_home = sym2c([0, 0, 0, 0, 0, 11, 86])
    ns = int(round((2.2 if kp_now > 75 else 1.4) / dt))
    for si in range(ns):
        a = (si + 1) / ns; s = a*a*(3 - 2*a)
        kp_t = kp_now * (1.0 - s)
        cmd = sym2c([-min(64.0, kp_t*0.54), min(16.0, kp_t*0.14), kp_t, -min(55.0, kp_t*0.50), -min(95.0, kp_t*0.85), 12, max(25.0, 86-kp_t*0.50)])
        if si < int(0.25 / dt):
            b = (si + 1) / int(0.25 / dt); cmd = c_start*(1-b) + cmd*b
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.38*corr, -0.25, 0.25)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.38*corr, -0.25, 0.25)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    for _ in range(int(1.8 / dt)):
        cmd = c_home.copy()
        pitch = math.atan2(float(d.xmat[1,2]), float(d.xmat[1,8]))
        corr = 0.90 * pitch + 0.11 * float(d.qvel[4])
        cmd[IDX["L_ankle_pitch_servo"]] += np.clip(corr, -0.45, 0.45)
        cmd[IDX["R_ankle_pitch_servo"]] -= np.clip(corr, -0.45, 0.45)
        cmd[IDX["L_hip_pitch_servo"]]   += np.clip(0.30*corr, -0.20, 0.20)
        cmd[IDX["R_hip_pitch_servo"]]   -= np.clip(0.30*corr, -0.20, 0.20)
        d.ctrl[:] = np.clip(cmd, m.actuator_ctrlrange[:,0], m.actuator_ctrlrange[:,1])
        mujoco.mj_step(m, d)
        if pk is not None:
            for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
    ez = float(d.xpos[1,2])*1000.0; et = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    return ez, et, (ez > 250.0 and et < 12.0)

def eval_sit_to_stand(params, n_wp=4, details=False, arm_t=0.92):
    patch(arm_t=arm_t)
    c0 = sym2c([0, 4, 0, 0, 75, 16, 25])
    mujoco.mj_resetData(m, d)
    q = Rotation.from_euler("xyz", (0, -90, 0), degrees=True).as_quat()
    d.qpos[0:3] = [0.0, 0.0, 0.08]; d.qpos[3:7] = [q[3], q[0], q[1], q[2]]; d.ctrl[:] = c0
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(70): mujoco.mj_step(m, d)

    prev = c0.copy(); pk = np.zeros(m.nu); t = 0.0; caught = False
    # Fixed awesome W1 that ALREADY achieves seated upright (Z=16mm, tilt=16°)!
    wlist = [(float(w1[0]), sym2c(w1[1:]))]
    for i in range(n_wp):
        w = params[i*8:(i+1)*8]
        wlist.append((float(np.clip(w[0], 0.20, 1.0)), sym2c(w[1:])))

    best_z_up = 0.0; best_tl = 180.0; best_dx = 999.0
    for wi, (dur, tgt) in enumerate(wlist):
        ns = max(1, int(round(dur / dt)))
        for si in range(ns):
            a = (si + 1) / ns; s = 0.5*a + 0.5*a*a*(3 - 2*a)
            d.ctrl[:] = prev + (tgt - prev) * s
            mujoco.mj_step(m, d); t += dt
            bz = float(d.xpos[1,2]); upz = float(d.xmat[1,8])
            tl = math.degrees(math.acos(np.clip(upz, -1, 1)))
            dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
            if details:
                for i in range(m.nu): pk[i] = max(pk[i], abs(d.actuator_force[i])/m.actuator_forcerange[i,1])
            if upz > 0.65 and bz > 0.07:
                if bz*1000 > best_z_up: best_z_up = bz*1000; best_tl = tl; best_dx = dx
            # Catch handoff into proven IMU deep-squat riser!
            if wi >= 1 and bz > 0.125 and upz > 0.72 and abs(dx) < 55.0:
                caught = True; break
        if caught: break
        prev = tgt.copy()

    pre_z = float(d.xpos[1,2])*1000; pre_tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]),-1,1)))
    pre_dx = (d.subtree_com[1,0] - d.geom_xpos[sole_id,0])*1000
    if caught or (pre_z > 110 and pre_tl < 45):
        ez, et, ok = imu_rise(pk if details else None)
    else:
        ez, et, ok = pre_z, pre_tl, False
    # Strongly reward upright torso (upz>0.7) rising in Z while closing com-sole gap toward 0!
    score = best_z_up * 0.08 + (180 - best_tl) * 0.05 - min(200, abs(pre_dx)) * 0.04 + ez * 0.04 - et * 0.05
    if caught: score += 8.0
    if ok: score += 40.0
    if details:
        return dict(score=score, passed=ok, caught=caught, best_z_up=round(best_z_up,1), best_tl=round(best_tl,1),
                    pre_z=round(pre_z,1), pre_tl=round(pre_tl,1), pre_dx=round(pre_dx,1),
                    end_z=round(ez,1), end_tl=round(et,1),
                    peaks={n[:-6]: round(100*max(pk[IDX[n]], pk[IDX["R_"+n[2:]]]),1) for n in NAMES if n.startswith("L_")})
    return score

# Seed W2..W5 right after seated W1 (keep torso upright, drag heels tight to butt, push off hands behind butt -> squat -> stand!)
init = np.concatenate([
    [0.55, -100, 14, 128, -55,  85, 22, 86],  # W2: drag heels in to butt while sitting upright!
    [0.45, -100, 16, 130, -55,  45, 18, 86],  # W3: shove weight FORWARD off hands behind butt!
    [0.45,  -85, 16, 122, -55, -55, 14, 55],  # W4: throw arms FORWARD over knees onto flat soles!
    [0.55,  -64, 13, 115, -55, -95, 12, 35],  # W5: deep squat (kp=115) -> IMU catch!
])
lo = np.tile([0.20, -100, -4, -2, -55, -165, 5, -54], 4)
hi = np.tile([1.00,   10, 25, 130, 34,  100, 75, 120], 4)
sd = np.tile([0.14,   20,  6,  24, 14,   34, 14,  28], 4)

def solve(label, arm_t, n_iters=18, pop=42, seed=7):
    rng = np.random.default_rng(seed)
    mu = np.clip(init.astype(float), lo, hi); cur_sd = sd.copy()
    best_s = -1e9; best_p = mu.copy(); t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, cur_sd, size=(pop, len(mu))), lo, hi); cand[0] = best_p
        sc = np.array([eval_sit_to_stand(c, 4, False, arm_t) for c in cand])
        order = np.argsort(sc)[::-1]
        if sc[order[0]] > best_s: best_s = float(sc[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:6]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        cur_sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * cur_sd, (hi - lo) * 0.025)
        if it in (0, 4, 9, 14, n_iters - 1):
            r = eval_sit_to_stand(best_p, 4, True, arm_t)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) PASS={r['passed']} caught={r['caught']} bestUp={r['best_z_up']:5.1f}mm/{r['best_tl']:4.1f}° preDx={r['pre_dx']:+5.1f} end={r['end_z']:5.1f}/{r['end_tl']:4.1f}°", flush=True)
            if r["passed"]: break
    r = eval_sit_to_stand(best_p, 4, True, arm_t); r["w1"] = w1; r["params"] = best_p.tolist(); r["arm_t"] = arm_t
    print(f"==> {label}: PASS={r['passed']} end={r['end_z']}mm/{r['end_tl']}° | peaks={r['peaks']}\n", flush=True)
    return r

out = {}
for lbl, at, sd_v in [("SIT_0.92Nm_MG996R", 0.92, 7), ("SIT_1.50Nm_lever", 1.50, 17), ("SIT_2.08Nm_FT", 2.08, 27)]:
    out[lbl] = solve(lbl, at, n_iters=18, pop=42, seed=sd_v)
    if out[lbl]["passed"]:
        break
(DIR / "supine_sit_stand_results.json").write_text(json.dumps(out, indent=2))
print("Saved supine_sit_stand_results.json")
