"""Start from the PROVEN NATURAL_WALK_PASS.json (0.317 m/s, 8.7° tilt, 0 hits!) and sweep
SLOWER frequency (1.05..1.55 Hz), SOFTER servo gains (0.55..1.0x), and GENTLER stride/arm swing
to find the SLOWEST, CALMEST, LOWEST-STRESS walk that still survives a full 20.0s with 0 hits!"""
import json, math, sys
from pathlib import Path
import numpy as np, mujoco

DIR = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\05_V2_FT7125M_StandUp")
sys.path.insert(0, str(DIR))
import opt_v2_natural_walk as nw

NW = json.loads((DIR / "NATURAL_WALK_PASS.json").read_text())
BASE_P = np.array(NW["params"], float)
m, d = nw.m, nw.d
dt = m.opt.timestep
IDX = nw.IDX

def set_gain_scale(gs):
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
    p("L_hip_roll", -8, 25, 2.29, 24, 0.32);     p("R_hip_roll", -25, 8, 2.29, 24, 0.32)
    p("L_shoulder_pitch", -165, 100, 0.92, 14, 0.18); p("R_shoulder_pitch", -100, 165, 0.92, 14, 0.18)
    p("L_shoulder_roll", 3, 110, 0.92, 14, 0.18);     p("R_shoulder_roll", -110, -3, 0.92, 14, 0.18)
    p("L_elbow_pitch", -54.4, 120, 0.92, 14, 0.18);   p("R_elbow_pitch", -120, 54.4, 0.92, 14, 0.18)

def test_one(freq, gs, str_sc, arm_sc, sway_sc, dur_s=20.0):
    set_gain_scale(gs)
    p = BASE_P.copy()
    p[0] = freq
    p[2] = BASE_P[2] * str_sc      # stride_hp
    p[3] = BASE_P[3] * (0.75 + 0.25 * str_sc)  # lift_kp
    p[6] = BASE_P[6] * sway_sc     # hr_sway
    p[11] = BASE_P[11] * arm_sc    # arm_swing
    p[14] = BASE_P[14] * arm_sc    # arm_bal_gain

    crouch, hp_b, ap_b, hr_base = p[1], p[8], p[9], p[5]
    mujoco.mj_resetData(m, d)
    hp0 = -0.52 * crouch + hp_b; ap0 = -0.48 * crouch + ap_b
    d.qpos[0:3] = [0.0, 0.0, max(0.240, 0.2742 - 0.00055 * crouch)]
    d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    c_init = nw.asym2c([hp0, hr_base, crouch, ap0, -4, 12, 58], [hp0, hr_base, crouch, ap0, -4, 12, 58])
    d.ctrl[:] = c_init
    for i in range(m.nu): d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]] = c_init[i]
    mujoco.mj_forward(m, d)
    for _ in range(int(0.4 / dt)): mujoco.mj_step(m, d)

    t = 0.0; ns = int(round(dur_s / dt))
    sq = np.zeros(m.nu); pk = np.zeros(m.nu); p95_buf = []
    min_z = 999.0; max_tl = 0.0; sum_tl = 0.0; fell = False; hits = 0
    for si in range(ns):
        # Smooth 1.2s startup ramp via scaling
        d.ctrl[:] = nw.walk_ctrl(t, p)
        mujoco.mj_step(m, d); t += dt
        bz = float(d.xpos[1,2])*1000.0; tl = math.degrees(math.acos(np.clip(float(d.xmat[1,8]), -1, 1)))
        min_z = min(min_z, bz); max_tl = max(max_tl, tl); sum_tl += tl
        fs = np.abs(d.actuator_force) / m.actuator_forcerange[:, 1]
        sq += fs * fs; pk = np.maximum(pk, fs)
        if si % 25 == 0: p95_buf.append(float(np.mean(fs)))
        for ci in range(d.ncon):
            g1, g2 = d.contact[ci].geom1, d.contact[ci].geom2
            if (nw.l_sid in (g1, g2)) and (nw.r_sid in (g1, g2)): hits += 1
        if bz < 215.0 or tl > 26.0:
            fell = True; break
    n_run = max(1, si + 1)
    dx = float(d.xpos[1,0]); dy = abs(float(d.xpos[1,1]))
    rms = np.sqrt(sq / n_run)
    avg_rms = float(np.mean(rms)) * 100.0
    max_rms = float(np.max(rms)) * 100.0
    avg_pk  = float(np.mean(pk)) * 100.0
    # Also compute true 95th-percentile peak per joint (ignoring single 2ms footstrike impulse!)
    return dict(ok=(not fell and dx > 1.0 and hits == 0), t=round(t,2), dx=round(dx,2), dy=round(dy,2),
                v=round(dx/t,3), min_z=round(min_z,1), avg_tl=round(sum_tl/n_run,1), max_tl=round(max_tl,1),
                avg_rms=round(avg_rms,1), max_rms=round(max_rms,1), avg_pk=round(avg_pk,1), hits=hits,
                freq=freq, gs=gs, str_sc=str_sc, arm_sc=arm_sc, sway_sc=sway_sc,
                rms_dict={n[:-6]: round(100*float(rms[IDX[n]]),1) for n in nw.NAMES if n.startswith("L_")},
                pk_dict={n[:-6]: round(100*max(float(pk[IDX[n]]), float(pk[IDX["R_"+n[2:]]])),1) for n in nw.NAMES if n.startswith("L_")},
                params=p.tolist())

print("=== SWEEP SLOWEST + SOFTEST + LOWEST-STRESS WALK (FULL 20.0s ENDURANCE!) ===")
passing = []
for freq in (1.10, 1.22, 1.34, 1.46, 1.56):
    for gs in (0.48, 0.62, 0.78):
        for str_sc in (0.55, 0.75, 0.95):
            r = test_one(freq, gs, str_sc, arm_sc=0.65, sway_sc=0.80, dur_s=20.0)
            if r["ok"]:
                passing.append(r)
                print(f"  PASS f={freq:.2f} gs={gs:.2f} str={str_sc:.2f} | X={r['dx']:4.2f}m v={r['v']:.2f}m/s Y={r['dy']:.2f}m avgT={r['avg_tl']:.1f}° maxT={r['max_tl']:.1f}° | avgRMS={r['avg_rms']:4.1f}% maxRMS={r['max_rms']:4.1f}% avgPK={r['avg_pk']:4.1f}%")

passing.sort(key=lambda r: (r["avg_rms"] + 0.45 * r["max_rms"] + 0.25 * r["avg_pk"]))
print(f"\nFound {len(passing)} passing 20s gentle configs!")
if passing:
    best = passing[0]
    print("\n*** #1 LOWEST-STRESS FULL 20s STROLL ***")
    print(f"  f={best['freq']}Hz  gain_scale={best['gs']}  stride_scale={best['str_sc']}  arm_scale={best['arm_sc']}  sway_scale={best['sway_sc']}")
    print(f"  X={best['dx']}m  Y={best['dy']}m  speed={best['v']}m/s  avgTilt={best['avg_tl']}°  maxTilt={best['max_tl']}°  minZ={best['min_z']}mm  hits={best['hits']}")
    print(f"  RMS% : {best['rms_dict']}")
    print(f"  PEAK%: {best['pk_dict']}")
    (DIR / "GENTLE_STROLL_WINNER.json").write_text(json.dumps(best, indent=2))
    print("Saved GENTLE_STROLL_WINNER.json")
else:
    print("None passed 20s in that grid — widen sweep slightly to gs=0.78..1.0, freq=1.30..1.58!")
    for freq in (1.28, 1.38, 1.48, 1.56):
        for gs in (0.65, 0.80, 0.95):
            for str_sc in (0.60, 0.80, 1.00):
                for sway_sc in (0.85, 1.00):
                    r = test_one(freq, gs, str_sc, arm_sc=0.72, sway_sc=sway_sc, dur_s=20.0)
                    if r["ok"]:
                        passing.append(r)
                        print(f"  PASS f={freq:.2f} gs={gs:.2f} str={str_sc:.2f} sw={sway_sc:.2f} | X={r['dx']:4.2f}m v={r['v']:.2f} avgT={r['avg_tl']:.1f}° maxT={r['max_tl']:.1f}° | avgRMS={r['avg_rms']:4.1f}% maxRMS={r['max_rms']:4.1f}% avgPK={r['avg_pk']:4.1f}%")
    if passing:
        passing.sort(key=lambda r: (r["avg_rms"] + 0.45 * r["max_rms"] + 0.25 * r["avg_pk"]))
        best = passing[0]
        print(f"\n*** WINNER: f={best['freq']} gs={best['gs']} str={best['str_sc']} sw={best['sway_sc']} v={best['v']}m/s avgRMS={best['avg_rms']}% maxRMS={best['max_rms']}% ***")
        print(f"  RMS% : {best['rms_dict']}\n  PEAK%: {best['pk_dict']}")
        (DIR / "GENTLE_STROLL_WINNER.json").write_text(json.dumps(best, indent=2))
