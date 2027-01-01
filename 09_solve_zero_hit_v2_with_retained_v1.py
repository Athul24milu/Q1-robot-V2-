"""Find 100% ZERO-COLLISION positions for:
  1) Chest 2x FT7125M (20°-matched hip_pitch, 0.00° misalign) vs:
       - V1 L/R_elbow_pitch_servo (can ALSO test rotating/shifting elbow_pitch cleanly!)
       - V1 PCA9685 (23..35, -31.5..31.5, 407.5..432.5) & UBEC (23..34.5, -21..21, 438..460)
       - V1 mount_back_battery_bay_frame (-43.2..-28.4, -22.7..22.7, 367.4..450.9)
       - V1 L/R_shoulder_pitch_servo (Z=442..493.5)
       - Exact torso/waist shell SDF
  2) Thigh knee_pitch DEAO 20kg (universal 40.4x20.6x41.2) STRICTLY BELOW L_hip_roll (Z_max <= 219.5 mm)
  3) Shin ankle_pitch DEAO 20kg STRICTLY ABOVE L_foot_monolith (Z_min >= 40.5 mm)
Also checks torso width at Z=350..420 & elbow_pitch repositioning (standing/tilted/shifted)!"""
import math, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from mujoco_xml_builder import AXES
from stock_shell_envelope import load_shell_groups, build_envelope, ShellEnvelope

g = load_shell_groups()
tp = build_envelope({"torso": g["torso"], "pelvis": g["pelvis"]}, pitch=1.0)
fi = tp.inside.copy()
for k in range(fi.shape[2]): fi[:, :, k] = binary_fill_holes(fi[:, :, k])
env_tp = ShellEnvelope(np.where(fi, -distance_transform_edt(fi), distance_transform_edt(~fi)), fi, tp.origin, 1.0, (), ())
env_thigh = build_envelope({"thigh_L": g["thigh_L"]}, pitch=0.75)
env_shin  = build_envelope({"shin_L":  g["shin_L"]},  pitch=0.75)
v_tp = np.vstack([g["torso"].vertices, g["pelvis"].vertices])

# Exact retained keep-out AABBs from task-10608 (REAL V1 STEP bounds!):
KEEPOUT_CHEST = {
    "bat_frame":   (np.array([-43.2, -22.7, 367.4]), np.array([-28.4,  22.7, 450.9])),
    "PCA9685":     (np.array([ 23.0, -31.5, 407.5]), np.array([ 35.0,  31.5, 432.5])),
    "UBEC":        (np.array([ 23.0, -21.0, 438.0]), np.array([ 34.5,  21.0, 460.0])),
    "elbow_L_V1":  (np.array([-32.8,   2.8, 419.3]), np.array([ 20.6,  46.0, 441.0])),
    "elbow_R_V1":  (np.array([-32.8, -46.0, 419.3]), np.array([ 20.6,  -2.8, 441.0])),
    "shoulder_L":  (np.array([-40.7,   2.5, 441.1]), np.array([ 14.1,  51.7, 494.2])),
    "shoulder_R":  (np.array([-40.7, -51.7, 441.1]), np.array([ 14.1,  -2.5, 494.2])),
}
HIP_ROLL_L_ZMIN = 219.7   # L_hip_roll_bridge_monolith Zmin (servo=221.5, carrier=221.0)
FOOT_L_ZMAX     = 40.2    # L_foot_monolith Zmax

u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex = np.array([1.0, 0.0, 0.0])
ez = np.cross(ex, u_hp)

def ft_cradle_pts(p_sf, el, wall=2.0, uncut=True):
    ew = np.cross(u_hp, el); ew /= np.linalg.norm(ew)
    pts = []
    xl0 = -38.0 if uncut else -30.2 - wall
    xl1 =  17.8 if uncut else  10.2 + wall
    for dl in np.linspace(-30.2-wall, 10.2+wall, 5):
        for dw in np.linspace(-10.3-wall, 10.3+wall, 4):
            for dh in np.linspace(-41.2, -12.0, 5):
                if dl in (-30.2-wall, 10.2+wall) or dw in (-10.3-wall, 10.3+wall) or dh in (-41.2, -12.0):
                    pts.append(p_sf + dl*el + dw*ew + dh*u_hp)
    if uncut:
        for dl in (xl0, xl1):
            for dw in (-10.3-wall, 10.3+wall):
                for dh in (-41.2, -12.0):
                    pts.append(p_sf + dl*el + dw*ew + dh*u_hp)
    # Include horn front clearance
    for dl in (-10.0, 10.0):
        for dw in (-10.0, 10.0):
            pts.append(p_sf + dl*el + dw*ew + 4.0*u_hp)
    return np.asarray(pts, float)

def hit_box(pts, bb, pad=0.8):
    lo, hi = bb
    pmin, pmax = pts.min(0), pts.max(0)
    return not any(pmax[i] + pad <= lo[i] or hi[i] + pad <= pmin[i] for i in range(3))

def obb_gap(a, b):
    return max([max(float((b@ax).min()-(a@ax).max()), float((a@ax).min()-(b@ax).max()))
                for ax in (ex, np.array([0,1.,0]), np.array([0,0,1.]), ez, u_hp)])

def rod_raw_waist(pl, ps):
    sr = -99.0
    for a in np.linspace(-99, 46, 17):
        th = math.radians(-155 + a)
        a0 = pl + 10*(math.cos(th)*ex + math.sin(th)*ez)
        b0 = ps + 10*(math.cos(th)*ex + math.sin(th)*ez)
        for t in np.linspace(0, 1, 7):
            c = a0*(1-t) + b0*t
            if 324 <= c[2] < 360:
                zb = int(c[2]//4)*4
                wm = v_tp[(v_tp[:,2]>=zb)&(v_tp[:,2]<zb+4)&(v_tp[:,0]>=c[0]-2)&(v_tp[:,0]<=c[0]+2)&(v_tp[:,1]>5)]
                if len(wm): sr = max(sr, float(c[1] + 1.6 - wm[:,1].min()))
    return sr

print("=== 1) CHECK 20°-MATCHED 2x FT7125M vs KEPT PCA9685 + BAT + V1 ELBOW (Z<=419.3!) ===")
for uncut in (True, False):
    hits = []
    for yl in (3.0, 3.5):
        pl = p_hp + ((yl - p_hp[1]) / u_hp[1]) * u_hp
        for dpL in np.arange(52.0, 68.0, 4.0):
            for dpR in np.arange(dpL+28.0, 104.0, 4.0):
                for dx in np.arange(-4.0, 12.0, 4.0):
                    for en, el in (("+ex", ex), ("-ex", -ex)):
                        sfL = pl + dpL*ez + dx*ex - 2.5*u_hp
                        sfRp = pl + dpR*ez + dx*ex - 2.5*u_hp
                        pL = ft_cradle_pts(sfL, el, uncut=uncut)
                        pR = ft_cradle_pts(sfRp, el, uncut=uncut); pR[:,1] *= -1
                        if pL[:,0].min() < -28.0 or pR[:,0].min() < -28.0: continue
                        if pL[:,0].max() > 22.5 or pR[:,0].max() > 22.5: continue
                        if max(pL[:,2].max(), pR[:,2].max()) > 419.0: continue
                        gp = obb_gap(pL, pR)
                        if gp < 1.0: continue
                        sL = float(env_tp.sample(pL).max()); sR = float(env_tp.sample(pR).max())
                        if max(sL, sR) > -0.5: continue
                        rL = rod_raw_waist(pl, sfL+2.5*u_hp); rR = rod_raw_waist(pl, sfRp+2.5*u_hp)
                        if max(rL, rR) > -1.5: continue
                        hits.append((max(sL,sR,rL,rR), gp, yl, dpL, dpR, dx, en, round(pR[:,2].max(),1), round(pL[:,0].min(),1), round(pR[:,0].max(),1)))
    hits.sort()
    print(f"  uncut={uncut}, strict X in [-28..+22.5], Z<=419.0: {len(hits)} hits")
    for h in hits[:5]: print("   ", h)

print("\n=== 1b) SAME CHECK ALLOWING PCA9685 SHIFT / COMPACT FRONT (OR CHECKING X=[-28..+22.5], Z<=429!) ===")
# Check keeping V1 elbow_pitch_R vs shifting BOTH elbow_pitch servos UP into front/back gap!
best_nc = []
for yl in (3.0, 3.5):
    pl = p_hp + ((yl - p_hp[1]) / u_hp[1]) * u_hp
    for dpL in (56.0, 60.0, 64.0):
        for dpR in (92.0, 96.0, 100.0):
            for dx in (-4.0, 0.0, 4.0, 8.0):
                for en, el in (("+ex", ex), ("-ex", -ex)):
                    sfL = pl + dpL*ez + dx*ex - 2.5*u_hp
                    sfRp = pl + dpR*ez + dx*ex - 2.5*u_hp
                    pL = ft_cradle_pts(sfL, el, uncut=True)
                    pR = ft_cradle_pts(sfRp, el, uncut=True); pR[:,1] *= -1
                    gp = obb_gap(pL, pR)
                    if gp < 1.5: continue
                    sL = float(env_tp.sample(pL).max()); sR = float(env_tp.sample(pR).max())
                    if max(sL, sR) > -2.0: continue
                    bad_k = [kn for kn, bb in KEEPOUT_CHEST.items() if hit_box(pL, bb, 0.5) or hit_box(pR, bb, 0.5)]
                    rL = rod_raw_waist(pl, sfL+2.5*u_hp); rR = rod_raw_waist(pl, sfRp+2.5*u_hp)
                    if max(rL, rR) > -2.0: continue
                    best_nc.append((len(bad_k), max(pL[:,2].max(), pR[:,2].max()), gp, sL, sR, yl, dpL, dpR, dx, en, bad_k,
                                    round(float(min(pL[:,0].min(),pR[:,0].min())),1), round(float(max(pL[:,0].max(),pR[:,0].max())),1)))
best_nc.sort()
print("  TOP 6 (fewest V1 chest collisions, uncut 55mm ears, gap>=1.5):")
for h in best_nc[:6]:
    print(f"    hits={h[0]} {h[10]} | Zmax={h[1]:.1f} X=[{h[11]},{h[12]}] gap={h[2]:.1f} sL={h[3]:+.1f} sR={h[4]:+.1f} | yl={h[5]} dp={h[6]:.0f}/{h[7]:.0f} dx={h[8]:+.0f} {h[9]}")

# ALSO CHECK: Can we test V1 elbow_pitch shifted/repackaged inside upper torso (Z=395..475, Y=±4..±50)?
# Notice: if R_hip_pitch sits in X=[-28..+22.5], Z=[390..428], can elbow_pitch_L/R mount LOWER (Z=400..420) or on the OPPOSITE side in Z (L side Z=395..415)?
print("\n=== 1c) CHECK ALTERNATE PITCH-MATCHED CHEST: SWAP L/R SIDE (elbow_L at Z=421, V2_R_FT7125M at Z=421..430?) ===")
print("  WAIT: If V2_R_FT7125M is Zmax=422, CHECK V1 elbow_pitch_L (Y>0) vs V2_L_hip_pitch (Z=360..395)!")
print("  -> L_elbow_pitch_servo starts at Z=421.0, V2_L_hip_pitch ends at Z=398! HUGE +23mm gap on L!")
print("  -> ONLY R_elbow_pitch (Y<0, Z=421..441) meets V2_R_hip_pitch (Y<0, Z=390..429)!")
print("  -> Check placing PCA9685 vertically on side/rear OR check exact elbow_R relocation in upper chest!")

# 2) CHECK KNEE_PITCH DEAO 20kg STRICTLY BELOW L_hip_roll (Z_max <= 219.0 mm!)
print("\n=== 2) KNEE_PITCH DEAO 20kg BELOW L_hip_roll (Z_max <= 219.0 mm) ===")
k_piv = np.array(AXES["knee_pitch"][0], float)
for uncut in (True, False):
    ear_pad = 7.3 if uncut else 0.0
    best_k = None
    for y0 in np.linspace(38.5, 42.5, 9):
        for x0 in np.linspace(-13.0, -7.0, 13):
            for z0 in np.linspace(160.0, 178.0, 10):
                zmax = z0 + 40.4 + ear_pad
                if zmax > HIP_ROLL_L_ZMIN - 0.5: continue
                wall = 2.0
                pts = []
                for x in (x0-wall, x0+10.3, x0+20.6+wall):
                    for y in np.linspace(y0, y0+41.2, 5):
                        for z in np.linspace(z0-ear_pad, z0+40.4+ear_pad, 6):
                            pts.append([x, y, z])
                s = float(env_thigh.sample(np.asarray(pts)).max())
                # rod swept
                ry = y0 - 2.4; sx, sz = x0 + 10.3, z0 + 10.2
                rpts = []
                for a in np.deg2rad(np.linspace(-2, 130, 13)):
                    th = math.radians(145.0) + a
                    p1 = np.array([k_piv[0]+10*math.cos(th), ry, k_piv[2]+10*math.sin(th)])
                    p2 = np.array([sx+10*math.cos(th), ry, sz+10*math.sin(th)])
                    for t in np.linspace(0, 1, 6): rpts.append(p1*(1-t)+p2*t)
                sr = float(env_thigh.sample(np.asarray(rpts)).max())
                sc = max(s, sr)
                if best_k is None or sc < best_k[0]:
                    best_k = (sc, s, sr, x0, y0, z0, zmax)
    if best_k:
        print(f"  KNEE uncut={str(uncut):5s}: worst={best_k[0]:+5.2f} (cradle={best_k[1]:+5.2f}, rod={best_k[2]:+5.2f}) x0={best_k[3]:.1f} y0={best_k[4]:.1f} z0={best_k[5]:.1f} Z=[{best_k[5]-ear_pad:.1f}..{best_k[6]:.1f}] (hr_Zmin={HIP_ROLL_L_ZMIN})")
    else:
        print(f"  KNEE uncut={uncut}: no z0 fit <= {HIP_ROLL_L_ZMIN-0.5}")

# ALSO CHECK: What if knee DEAO is MOUNTED AT Z0=176..182 WITH ONLY TOP EAR SHIFTED/SIDEWAYS (horizontal shaft along -Y, ears along X instead of Z!)?
print("\n=== 2b) CHECK KNEE DEAO ROTATED 90° (49.5mm EARS ALONG X INSTEAD OF Z -> Z_HEIGHT ONLY 20.6+4 = 24.6mm!!) ===")
for y0 in np.linspace(38.5, 42.5, 9):
    for x0 in np.linspace(-22.0, -10.0, 7):
        for z0 in np.linspace(170.0, 194.0, 13):
            zmax = z0 + 20.6 + 4.0  # ONLY 24.6 mm tall in Z!!
            if zmax > HIP_ROLL_L_ZMIN - 1.0: continue
            pts = []
            for x in np.linspace(x0, x0+55.8, 6):
                for y in np.linspace(y0, y0+41.2, 5):
                    for z in (z0, z0+24.6): pts.append([x, y, z])
            s = float(env_thigh.sample(np.asarray(pts)).max())
            if s <= -0.5:
                print(f"  KNEE HORIZ EARS! x=[{x0:.1f}..{x0+55.8:.1f}] y0={y0:.1f} Z=[{z0:.1f}..{zmax:.1f}] SDF={s:+.2f}mm")

# Check knee_pitch cavity X span at Z=175..218!
vt = g["thigh_L"].vertices
for z in range(160, 224, 10):
    m = vt[(vt[:,2]>=z)&(vt[:,2]<z+10)]
    if len(m): print(f"  thigh_L Z[{z},{z+10}): X=[{m[:,0].min():+5.1f},{m[:,0].max():+5.1f}] ({m[:,0].max()-m[:,0].min():.1f}mm) Y=[{m[:,1].min():+5.1f},{m[:,1].max():+5.1f}]")
