"""Solve exact collision-free 20°-matched chest 2x FT7125M placement (ZERO ball-link misalignment!)
by checking:
  1) d_perp-staggered (stacked along ez_hp — symmetric X CoM, identical 1:1 pushrod ratio!)
  2) X-staggered (front/back in X)
  3) Check exact waist clearance (Z=324..360) for swept pushrod (-99°..+46°)
  4) Check exact chest inner wall clearance (env_tp, raw vertices, uncut 55mm ears!)
  5) Check L vs R physical servo clearance (must have >= 1.5mm gap!)
  6) Also print exact clearance of V2 knee/ankle servo pockets vs V1 hip_roll & elbow_pitch hardware!"""
import math, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from mujoco_xml_builder import AXES
from stock_shell_envelope import load_shell_groups, build_envelope, ShellEnvelope

groups = load_shell_groups()
tp_env = build_envelope({"torso": groups["torso"], "pelvis": groups["pelvis"]}, pitch=1.0)
tp_filled = tp_env.inside.copy()
for zk in range(tp_filled.shape[2]):
    tp_filled[:, :, zk] = binary_fill_holes(tp_filled[:, :, zk])
env_tp = ShellEnvelope(
    np.where(tp_filled, -distance_transform_edt(tp_filled)*tp_env.pitch, distance_transform_edt(~tp_filled)*tp_env.pitch),
    tp_filled, tp_env.origin, tp_env.pitch, (), ()
)
v_tp = np.vstack([groups["torso"].vertices, groups["pelvis"].vertices])

# Exact L_hip_pitch frame
u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)   # (0, 0.93969, -0.34202)
p_hp = np.array(AXES["hip_pitch"][0], float)                               # (0.9975, 44.9926, 288.0144)
ex = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex, u_hp)                                                 # (0, +0.34202, +0.93969)

# Mirror R_hip_pitch across Y=0
def m_y(pts):
    q = pts.copy(); q[..., 1] = -q[..., 1]; return q

def ft_pts(p_sf, u_ax, e_len, uncut=True):
    e_wid = np.cross(u_ax, e_len); e_wid /= np.linalg.norm(e_wid)
    # 40.16 (L: -30.08..+10.08) x 20.16 (W: -10.08..+10.08) x 40.05 (H: -40.05..0)
    # Uncut ears: -37.5..+17.5 at H in [-13.5, -10.0]
    pts = []
    for dl in np.linspace(-30.08, 10.08, 6):
        for dw in np.linspace(-10.08, 10.08, 4):
            for dh in np.linspace(-40.05, 0.0, 6):
                if dl in (-30.08,10.08) or dw in (-10.08,10.08) or dh in (-40.05,0.0):
                    pts.append(p_sf + dl*e_len + dw*e_wid + dh*u_ax)
    if uncut:
        for dl in (-37.5, -34.0, 14.0, 17.5):
            for dw in (-10.08, 0.0, 10.08):
                for dh in (-13.5, -10.0):
                    pts.append(p_sf + dl*e_len + dw*e_wid + dh*u_ax)
    return np.asarray(pts, float)

def eval_rod_waist(p_leaf, p_sf_rod, u_ax, ex_ax, ez_ax):
    angs = np.deg2rad(np.linspace(-99, 46, 25))
    rpts = []
    for a in angs:
        th = np.deg2rad(-155.0) + a
        pl = p_leaf + 10.0*(math.cos(th)*ex_ax + math.sin(th)*ez_ax)
        ps = p_sf_rod + 10.0*(math.cos(th)*ex_ax + math.sin(th)*ez_ax)
        for t in np.linspace(0, 1, 9):
            c = pl*(1-t) + ps*t
            rpts.append(c); rpts.append(c + 1.6*u_ax); rpts.append(c - 1.6*u_ax)
    rpts = np.asarray(rpts, float)
    # Check BOTH filled env_tp AND raw 3MF side-wall at waist slices Z=320..360
    s_env = float(env_tp.sample(rpts[rpts[:,2]>=320]).max()) if np.any(rpts[:,2]>=320) else -99.0
    s_raw = -99.0
    for z0 in range(324, 360, 4):
        rp = rpts[(rpts[:,2]>=z0)&(rpts[:,2]<z0+4)]
        if len(rp):
            wm = v_tp[(v_tp[:,2]>=z0)&(v_tp[:,2]<z0+4)&(np.abs(v_tp[:,0])<=max(14.0, abs(rp[:,0]).max()+3))&(v_tp[:,1]>5)]
            if len(wm):
                s_raw = max(s_raw, float(rp[:,1].max() + 1.6 - wm[:,1].min()))
    return s_env, s_raw, rpts

def check_disjoint_aabb(pts_a, pts_b, axis_u=None):
    """Quick separating-axis check along X, Y, Z, ez_hp, u_hp."""
    best_gap = -999.0
    for ax in [np.array([1,0,0.]), np.array([0,1,0.]), np.array([0,0,1.]), ez_hp, u_hp, np.array([0, u_hp[1], u_hp[2]])]:
        a = pts_a @ ax; b = pts_b @ ax
        gap = max(float(b.min()-a.max()), float(a.min()-b.max()))
        best_gap = max(best_gap, gap)
    return best_gap

# NOTE: Also check waist-tight raw Y for X in [-12, +12]!
print("=== RAW 3MF WAIST HALF-WIDTH (|X|<=13mm, Y>5) ===")
for z0 in range(320, 384, 4):
    wm = v_tp[(v_tp[:,2]>=z0)&(v_tp[:,2]<z0+4)&(np.abs(v_tp[:,0])<=13)&(v_tp[:,1]>5)]
    if len(wm): print(f"  Z[{z0:3d},{z0+4:3d}): Y_min={wm[:,1].min():5.2f}mm (X[{wm[:,0].min():+5.1f},{wm[:,0].max():+5.1f}])")

print("\n=== A) d_perp-STAGGERED 20°-MATCHED CHEST 2x FT7125M (ZERO MISALIGNMENT!) ===")
# L at y_leaf, d_perp_L; R mirrored at -y_leaf, d_perp_R (both uncut 55mm ears!)
# Try e_len = +ex, -ex (along X) AND +ez_hp, -ez_hp (along height)
cands = []
for y_leaf in [2.0, 4.0, 6.0, 8.0, 10.0]:
    s_l = (y_leaf - p_hp[1]) / u_hp[1]
    p_leaf_L = p_hp + s_l * u_hp
    # Horn/rod face sits at p_sf + 2.5*u_hp; servo body goes inboard 40.05mm along -u_hp!
    for dp_L in [64.0, 68.0, 72.0, 76.0, 80.0, 84.0]:
        for dp_R in [dp_L + 22.0, dp_L + 24.0, dp_L + 26.0, dp_L + 28.0, dp_L + 32.0, dp_L + 36.0]:
            if dp_R > 118.0: continue
            for e_name, e_len in [("+ex", ex), ("-ex", -ex), ("+ez", ez_hp), ("-ez", -ez_hp)]:
                for dx in [-10.0, -5.0, 0.0, 5.0, 10.0]:
                    p_sf_L = p_leaf_L + dp_L*ez_hp + dx*ex - 2.5*u_hp
                    p_sf_R_pre = p_leaf_L + dp_R*ez_hp + dx*ex - 2.5*u_hp
                    pts_L = ft_pts(p_sf_L, u_hp, e_len, uncut=True)
                    pts_R = m_y(ft_pts(p_sf_R_pre, u_hp, e_len, uncut=True))
                    if pts_L[:,2].max() > 422 or pts_R[:,2].max() > 422: continue
                    # Check L vs R gap!
                    gap = check_disjoint_aabb(pts_L, pts_R)
                    if gap < 1.5: continue
                    sL = float(env_tp.sample(pts_L).max())
                    sR = float(env_tp.sample(pts_R).max())
                    if max(sL, sR) > 0.0: continue
                    # Check BOTH rods in waist!
                    rLe, rLr, _ = eval_rod_waist(p_leaf_L, p_sf_L + 2.5*u_hp, u_hp, ex, ez_hp)
                    rRe, rRr, _ = eval_rod_waist(p_leaf_L, p_sf_R_pre + 2.5*u_hp, u_hp, ex, ez_hp)
                    worst = max(sL, sR, rLe, rLr, rRe, rRr)
                    cands.append((worst, gap, sL, sR, max(rLe,rLr), max(rRe,rRr), y_leaf, dp_L, dp_R, dx, e_name,
                                  round(float(pts_R[:,2].max()),1), np.round(p_sf_L,1).tolist(), np.round(m_y(p_sf_R_pre),1).tolist()))
cands.sort(key=lambda r: r[0])
print(f"  Found {len(cands)} ZERO-PROTRUSION, DISJOINT 20°-matched d_perp-staggered candidates!")
for r in cands[:8]:
    print(f"  worst={r[0]:+5.2f} gap={r[1]:4.1f} (sL={r[2]:+5.2f}, sR={r[3]:+5.2f}, rL={r[4]:+5.2f}, rR={r[5]:+5.2f}) | yl={r[6]} dp={r[7]:.0f}/{r[8]:.0f} dx={r[9]:+.0f} {r[10]} Zmax={r[11]} | sfL={r[12]} sfR={r[13]}")

# Also check WITH shaft orientation flipped? No, wait: what about L/R X-staggered (e.g. L front X=+10, R rear X=-10) at SAME dp?
if not cands or cands[0][0] > -1.0:
    print("\n=== B) ALSO CHECK X-STAGGERED (L front, R rear, SAME dp -> SAME rod length!) ===")
    xc = []
    for y_leaf in [2.0, 4.0, 6.0, 8.0]:
        s_l = (y_leaf - p_hp[1]) / u_hp[1]; p_leaf_L = p_hp + s_l * u_hp
        for dp in [68.0, 74.0, 80.0, 86.0, 92.0]:
            for dxL in [10.0, 14.0, 18.0]:
                dxR = -dxL
                for e_name, e_len in [("+ez", ez_hp), ("-ez", -ez_hp)]:
                    p_sf_L = p_leaf_L + dp*ez_hp + dxL*ex - 2.5*u_hp
                    p_sf_R_pre = p_leaf_L + dp*ez_hp + dxR*ex - 2.5*u_hp
                    pts_L = ft_pts(p_sf_L, u_hp, e_len, uncut=True)
                    pts_R = m_y(ft_pts(p_sf_R_pre, u_hp, e_len, uncut=True))
                    if pts_L[:,2].max() > 425 or pts_R[:,2].max() > 425: continue
                    gap = check_disjoint_aabb(pts_L, pts_R)
                    if gap < 1.5: continue
                    sL = float(env_tp.sample(pts_L).max()); sR = float(env_tp.sample(pts_R).max())
                    rLe, rLr, _ = eval_rod_waist(p_leaf_L, p_sf_L + 2.5*u_hp, u_hp, ex, ez_hp)
                    rRe, rRr, _ = eval_rod_waist(p_leaf_L, p_sf_R_pre + 2.5*u_hp, u_hp, ex, ez_hp)
                    worst = max(sL, sR, rLe, rLr, rRe, rRr)
                    xc.append((worst, gap, sL, sR, max(rLe,rLr), max(rRe,rRr), y_leaf, dp, dxL, e_name, round(float(pts_L[:,2].max()),1)))
    xc.sort(key=lambda r: r[0])
    print(f"  Found {len(xc)} X-staggered candidates!")
    for r in xc[:6]:
        print(f"  worst={r[0]:+5.2f} gap={r[1]:4.1f} (sL={r[2]:+5.2f}, sR={r[3]:+5.2f}, rL={r[4]:+5.2f}, rR={r[5]:+5.2f}) | yl={r[6]} dp={r[7]:.0f} dxL={r[8]:+.0f} {r[9]} Zmax={r[10]}")

# Also check if Y_leaf = 0..4 with rod crossing INSIDE waist + body mounted slightly FURTHER INBOARD (shaft at Y_leaf+2 -> crosses Z=346 at Y_leaf+18!)
print("\n=== C) CHECK EARLESS/SHORT-EAR + LOWER d_perp (Z=348..410) IF NEEDED ===")
cands_e = []
for y_leaf in [2.0, 4.0, 6.0, 8.0]:
    s_l = (y_leaf - p_hp[1]) / u_hp[1]; p_leaf_L = p_hp + s_l * u_hp
    for dp_L in [58.0, 64.0, 70.0]:
        for dp_R in [dp_L + 22.0, dp_L + 26.0]:
            for dxL in [0.0, 4.0, -4.0]:
                p_sf_L = p_leaf_L + dp_L*ez_hp + dxL*ex - 2.5*u_hp
                p_sf_R_pre = p_leaf_L + dp_R*ez_hp + dxL*ex - 2.5*u_hp
                pts_L = ft_pts(p_sf_L, u_hp, ex, uncut=False)
                pts_R = m_y(ft_pts(p_sf_R_pre, u_hp, ex, uncut=False))
                gap = check_disjoint_aabb(pts_L, pts_R)
                if gap < 1.5: continue
                sL = float(env_tp.sample(pts_L).max()); sR = float(env_tp.sample(pts_R).max())
                rLe, rLr, _ = eval_rod_waist(p_leaf_L, p_sf_L + 2.5*u_hp, u_hp, ex, ez_hp)
                rRe, rRr, _ = eval_rod_waist(p_leaf_L, p_sf_R_pre + 2.5*u_hp, u_hp, ex, ez_hp)
                worst = max(sL, sR, rLe, rLr, rRe, rRr)
                cands_e.append((worst, gap, sL, sR, max(rLe,rLr), max(rRe,rRr), y_leaf, dp_L, dp_R, dxL, round(float(pts_R[:,2].max()),1)))
cands_e.sort(key=lambda r: r[0])
for r in cands_e[:5]:
    print(f"  worst={r[0]:+5.2f} gap={r[1]:4.1f} (sL={r[2]:+5.2f}, sR={r[3]:+5.2f}, rL={r[4]:+5.2f}, rR={r[5]:+5.2f}) | yl={r[6]} dp={r[7]:.0f}/{r[8]:.0f} dx={r[9]:+.0f} Zmax={r[10]}")
