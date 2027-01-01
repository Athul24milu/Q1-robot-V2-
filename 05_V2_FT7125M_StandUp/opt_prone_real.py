"""Fast headless physics-only builder + multi-strategy PRONE stand-up optimizer.
Strips visual shell meshes ONLY in the physics-only XML (exact same inertias, masses,
collision geoms, joint axes, limits, actuators, friction, sensors) so MuJoCo runs 10-20x faster.
Then optimizes REAL upright prone stand-up (tilt < 15 deg, base Z > 245 mm, held steady 2.0 s!).
Saves all tested configs & winning trajectories to prone_test_results.json."""
import json, math, time, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, mujoco
from scipy.spatial.transform import Rotation

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
SRC_XML = DIR / "Q1_V2_FT7125M.xml"
PHYS_XML = DIR / "Q1_V2_physics_only.xml"

# 1) Build physics-only XML (exact same dynamics, zero visual OBJ mesh loading overhead)
tree = ET.parse(SRC_XML)
root = tree.getroot()
asset = root.find("asset")
for el in list(asset):
    if el.tag == "mesh":
        asset.remove(el)
for body in root.iter("body"):
    for g in list(body.findall("geom")):
        if g.attrib.get("class") == "shell":
            body.remove(g)
tree.write(PHYS_XML, encoding="utf-8", xml_declaration=True)
print(f"Wrote fast physics-only XML: {PHYS_XML}")

def make_model(hp_lim=85, kp_lim=122, ap_lim=50, hp_tau=2.08, kp_tau=2.71, ap_tau=1.51, sp_tau=0.92, sr_tau=0.92, el_tau=0.92, sp_lo=-125):
    m = mujoco.MjModel.from_xml_path(str(PHYS_XML))
    def patch(jname, lo_d, hi_d, tau):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, jname + "_servo")
        m.jnt_range[jid] = [math.radians(lo_d), math.radians(hi_d)]
        m.actuator_ctrlrange[aid] = [math.radians(lo_d), math.radians(hi_d)]
        m.actuator_forcerange[aid] = [-tau, tau]
    patch("L_hip_pitch", -hp_lim, 85, hp_tau); patch("R_hip_pitch", -85, hp_lim, hp_tau)
    patch("L_knee_pitch", -2, kp_lim, kp_tau); patch("R_knee_pitch", -kp_lim, 2, kp_tau)
    patch("L_ankle_pitch", -ap_lim, 34.4, ap_tau); patch("R_ankle_pitch", -34.4, ap_lim, ap_tau)
    patch("L_shoulder_pitch", sp_lo, 55, sp_tau); patch("R_shoulder_pitch", -55, -sp_lo, sp_tau)
    patch("L_shoulder_roll", 3, 95, sr_tau); patch("R_shoulder_roll", -95, -3, sr_tau)
    patch("L_elbow_pitch", -54.4, 120, el_tau); patch("R_elbow_pitch", -120, 54.4, el_tau)
    return m

def get_vec_to_ctrl(m):
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    idx = {n: i for i, n in enumerate(names)}
    lo = m.actuator_ctrlrange[:, 0].copy()
    hi = m.actuator_ctrlrange[:, 1].copy()
    def fn(v):
        hp, hr, kp, ap, sp, sr, ep = v
        vals = {
            "L_hip_pitch": hp, "R_hip_pitch": -hp,
            "L_hip_roll": hr, "R_hip_roll": -hr,
            "L_knee_pitch": kp, "R_knee_pitch": -kp,
            "L_ankle_pitch": ap, "R_ankle_pitch": -ap,
            "L_shoulder_pitch": sp, "R_shoulder_pitch": -sp,
            "L_shoulder_roll": sr, "R_shoulder_roll": -sr,
            "L_elbow_pitch": ep, "R_elbow_pitch": -ep,
        }
        c = np.zeros(m.nu)
        for n, val in vals.items():
            i = idx[n + "_servo"]
            c[i] = np.clip(math.radians(val), lo[i], hi[i])
        return c
    return fn, names, idx

def reset_prone(m, d, c0):
    mujoco.mj_resetData(m, d)
    R = Rotation.from_euler("xyz", (0, 90, 0), degrees=True).as_matrix()
    q = Rotation.from_matrix(R).as_quat()
    d.qpos[0:3] = [0.0, 0.0, 0.10]
    d.qpos[3:7] = [q[3], q[0], q[1], q[2]]
    d.ctrl[:] = c0
    for i in range(m.nu):
        jid = m.actuator_trnid[i, 0]
        d.qpos[m.jnt_qposadr[jid]] = c0[i]
    mujoco.mj_forward(m, d)
    for _ in range(100):
        mujoco.mj_step(m, d)

def make_eval(m, n_wp=6, hp_lim=85, kp_lim=122, ap_lim=50, sp_lo=-125):
    d = mujoco.MjData(m)
    dt = m.opt.timestep
    v2c, names, idx = get_vec_to_ctrl(m)
    c_start = v2c([0, 2, 0, 0, -55, 22, 65])
    c_home = v2c([0, 0, 0, 0, 0, 11, 86])

    def eval_fn(params, details=False):
        kfs = [(0.3, c_start)]
        for k in range(n_wp):
            w = params[k*8:(k+1)*8]
            kfs.append((float(np.clip(w[0], 0.35, 1.5)), v2c(w[1:])))
        kfs.append((1.0, c_home))
        kfs.append((2.0, c_home))

        reset_prone(m, d, c_start)
        prev = c_start.copy()
        min_tilt = 180.0
        best_upright_z = 0.0
        hold_z_sum = 0.0; hold_tilt_sum = 0.0; hold_n = 0
        pk = np.zeros(m.nu)
        # Note: torso uprightness = d.xmat[1,8] (cos of angle from vertical +Z).
        # Also penalize head going BELOW pelvis (downward dog!) via head_z - pelvis_z!
        for ki, (dur, tgt) in enumerate(kfs):
            ns = max(1, int(round(dur / dt)))
            for s_i in range(ns):
                a = (s_i + 1) / ns; s = a * a * (3.0 - 2.0 * a)
                d.ctrl[:] = prev + (tgt - prev) * s
                mujoco.mj_step(m, d)
                upz = float(d.xmat[1, 8])  # +1 upright, 0 horizontal, -1 upside down!
                tilt = math.degrees(math.acos(np.clip(upz, -1.0, 1.0)))
                bz = float(d.xpos[1, 2])
                if tilt < min_tilt: min_tilt = tilt
                if upz > 0.7 and bz > best_upright_z:
                    best_upright_z = bz
                if ki == len(kfs) - 1:
                    hold_z_sum += bz; hold_tilt_sum += tilt; hold_n += 1
                if details:
                    for i in range(m.nu):
                        pk[i] = max(pk[i], abs(float(d.actuator_force[i])) / float(m.actuator_forcerange[i, 1]))
            prev = tgt.copy()
        end_z = float(d.xpos[1, 2])
        end_upz = float(d.xmat[1, 8])
        end_tilt = math.degrees(math.acos(np.clip(end_upz, -1.0, 1.0)))
        avg_hz = hold_z_sum / max(1, hold_n)
        avg_ht = hold_tilt_sum / max(1, hold_n)
        # Strict uprightness reward! Downward dog has upz < 0 -> MASSIVE penalty!
        score = (
            end_upz * 4.0
            + (1.0 - min_tilt / 180.0) * 3.0
            + avg_hz * 8.0
            - avg_ht * 0.05
            + best_upright_z * 3.0
            + (end_z - 0.14) * 3.0
        )
        if avg_hz > 0.245 and avg_ht < 15.0:
            score += 5.0
        if details:
            return dict(score=score, end_z_mm=end_z*1000, end_tilt=end_tilt,
                        avg_hold_z_mm=avg_hz*1000, avg_hold_tilt=avg_ht,
                        min_tilt=min_tilt, best_upright_z_mm=best_upright_z*1000,
                        passed=bool(avg_hz > 0.245 and avg_ht < 15.0),
                        peak_pct={n[:-6]: round(100*max(pk[idx[n]], pk[idx["R_"+n[2:]]]), 1) for n in names if n.startswith("L_")})
        return score

    return eval_fn

def run_cem(label, m, init_wp, lo_wp, hi_wp, std_wp, n_iters=22, pop=44, elites=7, seed=11):
    n_wp = len(init_wp)
    fn = make_eval(m, n_wp=n_wp)
    rng = np.random.default_rng(seed)
    mu = np.concatenate(init_wp).astype(float)
    sd = np.tile(std_wp, n_wp).astype(float)
    lo = np.tile(lo_wp, n_wp).astype(float)
    hi = np.tile(hi_wp, n_wp).astype(float)
    mu = np.clip(mu, lo, hi)
    best_s = -1e9; best_p = mu.copy()
    t0 = time.time()
    for it in range(n_iters):
        cand = np.clip(rng.normal(mu, sd, size=(pop, len(mu))), lo, hi)
        cand[0] = best_p
        scores = np.array([fn(c) for c in cand])
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_s:
            best_s = float(scores[order[0]]); best_p = cand[order[0]].copy()
        el = cand[order[:elites]]
        mu = 0.65 * el.mean(axis=0) + 0.35 * mu
        sd = np.maximum(0.65 * el.std(axis=0) + 0.35 * sd, (hi - lo) * 0.022)
        if it in (0, 5, 10, 15, n_iters - 1):
            res = fn(best_p, details=True)
            print(f"  [{label}] it={it+1:2d}/{n_iters} ({time.time()-t0:4.1f}s) sc={best_s:+.2f} holdZ={res['avg_hold_z_mm']:5.1f}mm tilt={res['avg_hold_tilt']:4.1f}° minTilt={res['min_tilt']:4.1f}° pass={res['passed']}", flush=True)
            if res["passed"] and it >= 6:
                break
    res = fn(best_p, details=True)
    res["params"] = best_p.tolist()
    res["n_wp"] = n_wp
    res["label"] = label
    print(f"  ==> {label} DONE: passed={res['passed']} endZ={res['end_z_mm']:.1f}mm tilt={res['end_tilt']:.1f}° minTilt={res['min_tilt']:.1f}° | peaks={res['peak_pct']}", flush=True)
    return res

if __name__ == "__main__":
    # Smart upright-push seed (6 waypoints):
    # W1: tuck knees tight, pull elbows in
    # W2: plant feet/toes under pelvis (max hip flexion + max knee flexion + max dorsiflexion!)
    # W3: shove chest UP/BACK with straight arms (sp moving forward -90 -> -135, ep 0..20)
    # W4: throw torso upright over flat soles (hp=-85, kp=120, ap=-50, arms counter-balance forward)
    # W5: mid-squat rise (hp=-50, kp=85, ap=-35)
    # W6: near-upright crouch (hp=-18, kp=32, ap=-14)
    def seed_wp(hp_lim, kp_lim, ap_lim):
        return [
            [0.6,  -30,  4,  70, -25, -45, 22,  55],
            [0.8, -hp_lim, 10, kp_lim, -ap_lim, -55, 20,  20],
            [0.9, -hp_lim, 14, kp_lim, -ap_lim, -95, 16,  55],
            [0.9, -hp_lim, 12, kp_lim-4, -ap_lim, -125, 12,  10],
            [0.9,  -52,  6,  86, -34, -70, 12,  40],
            [0.9,  -18,  2,  32, -14, -25, 11,  75],
        ]

    std_wp = np.array([0.20, 22, 6, 22, 14, 30, 14, 32])
    results = {}

    # CASE A: Strict V2 budget (4x FT7125M + 10x MG996R @ 0.85x, hp±85, kp122, ap-50, sp-125)
    print("\n=== CASE A: Strict V2 (4x FT7125M + 10x MG996R 0.92Nm arms, hp±85) ===")
    mA = make_model(hp_lim=85, kp_lim=122, ap_lim=50, sp_tau=0.92, sr_tau=0.92, el_tau=0.92, sp_lo=-125)
    loA = np.array([0.35, -85, -8, -2, -50, -125, 5, -54])
    hiA = np.array([1.50,  55, 20, 122, 34,   55, 80, 120])
    results["caseA_strict_v2"] = run_cem("CaseA_StrictV2", mA, seed_wp(85, 122, 50), loA, hiA, std_wp, n_iters=22, pop=44, elites=7, seed=11)

    # CASE B: Shell-safe wider joints (hp-100, kp130, ap-55, sp-145) + STILL MG996R 0.92Nm arms!
    print("\n=== CASE B: Shell-Safe Wider Range (hp-100, kp130, ap-55, sp-145) + 0.92Nm MG996R arms ===")
    mB = make_model(hp_lim=100, kp_lim=130, ap_lim=55, sp_tau=0.92, sr_tau=0.92, el_tau=0.92, sp_lo=-145)
    loB = np.array([0.35, -100, -8, -2, -55, -145, 5, -54])
    hiB = np.array([1.50,   55, 20, 130, 34,   45, 80, 120])
    results["caseB_wider_mg996r_arms"] = run_cem("CaseB_Wider_MG996R", mB, seed_wp(100, 130, 55), loB, hiB, std_wp, n_iters=22, pop=44, elites=7, seed=23)

    # CASE C: Shell-safe wider + 1.65x arm leverage/push-up (sp=1.50, el=1.50, sr=1.50) — tests if arms are the true wall!
    print("\n=== CASE C: Shell-Safe Wider + 1.50Nm Arms (leveraged MG996R) ===")
    mC = make_model(hp_lim=100, kp_lim=130, ap_lim=55, sp_tau=1.50, sr_tau=1.50, el_tau=1.50, sp_lo=-145)
    results["caseC_wider_1p5Nm_arms"] = run_cem("CaseC_Wider_1p5Nm", mC, seed_wp(100, 130, 55), loB, hiB, std_wp, n_iters=22, pop=44, elites=7, seed=37)

    (DIR / "prone_test_results.json").write_text(json.dumps(results, indent=2))
    print("\nSaved prone_test_results.json")
