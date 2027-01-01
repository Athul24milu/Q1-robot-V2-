"""Lock exact REAL-LIFE buildable, zero-dead-center, zero-protrusion 4-bar linkages for ALL 3 joints:
  1) chest hip_pitch (L & R, q=[-97..+46]°, check PCA9685 X<=+23 & bat_frame X>=-28.4!)
  2) thigh knee_pitch (q=[0..+130]°, R=9.0 vs 10.0, eye OD=6.8mm, full raw thigh_L sweep!)
  3) shin ankle_pitch (q=[-55..+23]°, 623ZZ Ø3mm torsion relay, Stage 1 Y=39.2 + Stage 2 Y=48.0,
                       BOTH 0.00° planar, full raw shin_L sweep!)"""
import math, sys
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from stock_shell_envelope import load_shell_groups
from mujoco_xml_builder import AXES

groups = load_shell_groups()
TABLES = {}
def build_table(g, z_lo, z_hi, x_lo=-32, x_hi=32):
    meshes = [trimesh.Trimesh(p.vertices, p.faces, process=False) for p in groups[g].parts]
    tbl = {}
    for zi in range(z_lo, z_hi + 1):
        segs = []
        for m in meshes:
            if m.bounds[0,2] <= zi <= m.bounds[1,2]:
                ln = trimesh.intersections.mesh_plane(m, [0,0,1], [0,0,float(zi)])
                if ln is not None and len(ln): segs.append(ln[:,:,:2])
        if not segs: continue
        s = np.vstack(segs)
        ylo = np.full(x_hi - x_lo + 1, 999.0); yhi = np.full(x_hi - x_lo + 1, -999.0)
        xs = np.arange(x_lo, x_hi + 1, dtype=float)
        for (x0, y0), (x1, y1) in s:
            xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
            i0 = max(0, int(np.ceil(xa - x_lo))); i1 = min(len(xs) - 1, int(np.floor(xb - x_lo)))
            if i1 >= i0:
                t = 0.5 if abs(x1 - x0) < 1e-9 else (xs[i0:i1+1] - x0) / (x1 - x0)
                yv = y0 + t * (y1 - y0)
                ylo[i0:i1+1] = np.minimum(ylo[i0:i1+1], yv)
                yhi[i0:i1+1] = np.maximum(yhi[i0:i1+1], yv)
        tbl[zi] = (x_lo, ylo, yhi)
    TABLES[g] = tbl

print("Precomputing fast exact shell Y-tables...", flush=True)
build_table("thigh_L", 145, 220)
build_table("shin_L", 45, 130)

def y_clr(g, x, y, z):
    zi = int(round(z))
    row = TABLES[g].get(zi)
    if row is None: return -99.0
    x_lo, ylo, yhi = row
    ix = int(round(x - x_lo))
    if ix < 0 or ix >= len(ylo) or ylo[ix] > 500.0: return -99.0
    return float(min(y - ylo[ix], yhi[ix] - y))

print("=== 1) HIP_PITCH: CHECK FWD vs BWD SWEEP X BOUNDS (bat_frame X=-28.4, PCA9685 X=+23.0) ===")
for side, dp in (("L", 54.0), ("R", 94.0)):
    ang_l = math.degrees(math.atan2(-dp, -8.0))
    for nm, th0 in (("FWD", ang_l + 90.0 - 25.5), ("BWD", ang_l - 90.0 - 25.5)):
        xs = [8.0 + 10.0*math.cos(math.radians(th0 - q)) for q in np.linspace(-97, 46, 73)]
        xs_j = [0.0 + 10.0*math.cos(math.radians(th0 - q)) for q in np.linspace(-97, 46, 73)]
        print(f"  hp_{side}_{nm}: th0={th0:+6.1f}° | servo_pin X=[{min(xs):+5.1f},{max(xs):+5.1f}] (+eye3.4 -> [{min(xs)-3.4:+5.1f},{max(xs)+3.4:+5.1f}]) | joint_pin X=[{min(xs_j):+5.1f},{max(xs_j):+5.1f}]")

print("\n=== 2) KNEE_PITCH: R=8.5, 9.0, 9.5, 10.0 mm FULL [0..+130°] SWEEP ===")
k_piv = np.array(AXES["knee_pitch"][0], float)
for x0, y0, z0 in [(-10.5, 41.2, 178.0), (-11.0, 41.2, 178.0), (-11.5, 41.2, 178.0)]:
    pk_s = np.array([x0 + 10.2, y0 - 2.1, z0 + 10.2])  # eye center = y0-2.1 (39.1), width 3.2 -> [37.5..40.7], 0.5mm clear of servo 41.2!
    ang_kl = math.degrees(math.atan2(k_piv[2]-pk_s[2], k_piv[0]-pk_s[0]))
    th0 = ang_kl + 90.0 + 65.0
    cb = min(y_clr("thigh_L", xx, y0+41.2, zz) for xx in (x0, x0+10.3, x0+20.6) for zz in (z0, z0+20.2, z0+40.4))
    for R in (8.5, 9.0, 9.5, 10.0):
        we = 999.0; wr = 999.0
        for q in np.linspace(0, 130, 53):
            th = math.radians(th0 - q)
            sx, sz = pk_s[0] + R*math.cos(th), pk_s[2] + R*math.sin(th)
            jx, jz = k_piv[0] + R*math.cos(th), k_piv[2] + R*math.sin(th)
            for dx, dz in ((0,0),(3.3,0),(-3.3,0),(0,3.3),(0,-3.3)):
                we = min(we, y_clr("thigh_L", sx+dx, y0-3.7, sz+dz))
            for t in np.linspace(0, 1, 10):
                rx, rz = (1-t)*sx+t*jx, (1-t)*sz+t*jz
                if rz >= 156:
                    wr = min(wr, y_clr("thigh_L", rx, y0-3.6, rz), y_clr("thigh_L", rx, y0-0.6, rz))
        if we > 0.3 and wr > 0.8:
            print(f"  WIN KNEE x0={x0} R={R:3.1f} th0={th0:+5.1f}°: body={cb:+4.2f} eye={we:+4.2f} rod={wr:+4.2f} L={np.linalg.norm(k_piv[:3:2]-pk_s[:3:2]):.2f}")

print("\n=== 3) ANKLE_PITCH: SEARCH 623ZZ TORSION RELAY INSIDE SHIN_L (q=[-55..+23°], BOTH 0.00° PLANAR!) ===")
a_piv = np.array(AXES["ankle_pitch"][0], float)
# Servo @ x0=-14.5, y0=40.5, z0=82.0 -> wait: try also y0=40.8 (clearer Y_eye=39.2 -> 37.6..40.4!)
for x0, y0, z0 in [(-14.5, 40.8, 82.0), (-14.5, 40.5, 82.0), (-13.5, 40.8, 82.0)]:
    pa_s = np.array([x0 + 10.2, y0 - 1.9, z0 + 10.2])  # eye width 3.0mm -> max Y = y0 - 0.4 (0.4mm clear!)
    cb = min(y_clr("shin_L", xx, y0+41.2, zz) for xx in (x0, x0+10.3, x0+20.6) for zz in (z0, z0+20.2, z0+40.4))
    y_ey = pa_s[1] - 1.5
    for rx in (-6.0, -4.0, -2.0, 0.0, 2.0):
        for rz in (68.0, 70.0, 72.0, 74.0):
            # Bearing OD 10mm (r=5mm) spanning Y=[y0+1.0 .. y0+15.0] (2x 623ZZ @ 42.5 & 52.5!)
            bc = min(y_clr("shin_L", rx+dx, yy, rz+dz) for dx in (-5,5) for dz in (-5,5) for yy in (y0+0.5, 55.0))
            if bc < 0.8: continue
            for R in (8.5, 9.5, 10.0):
                for side_dir in (+1, -1):  # +1 = +90° (FWD), -1 = -90° (BWD)
                    al1 = math.degrees(math.atan2(rz-pa_s[2], rx-pa_s[0]))
                    al2 = math.degrees(math.atan2(a_piv[2]-rz, a_piv[0]-rx))
                    th_r1 = al1 + side_dir*90.0 - 16.0
                    th_r2 = al2 + side_dir*90.0 - 16.0
                    # Relay rotates as ONE rigid shaft -> th_r1 & th_r2 MUST be identical angle (1:1 rigid coupler)!
                    # Check Stage 1 & Stage 2 transmission angles when using ONE shared relay angle th_r = 0.5*(al1+al2) + side_dir*90 - 16!
                    th_r = 0.5*(al1 + al2) + side_dir*90.0 - 16.0
                    g1 = min(min(abs(((th_r - q - al1 + 180)%360)-180), 180 - abs(((th_r - q - al1 + 180)%360)-180)) for q in np.linspace(-55, 23, 27))
                    g2 = min(min(abs(((th_r - q - al2 + 180)%360)-180), 180 - abs(((th_r - q - al2 + 180)%360)-180)) for q in np.linspace(-55, 23, 27))
                    # Check Stage 1 eye/rod vs shin_L (Y = y_ey) & Stage 2 rod vs shin_L (Y = 48.0, Z>=50)
                    w1 = 999.0; w2 = 999.0; hit = False
                    for q in np.linspace(-55, 23, 17):
                        th = math.radians(th_r - q)
                        dx, dz = R*math.cos(th), R*math.sin(th)
                        s1 = (pa_s[0]+dx, pa_s[2]+dz); r1 = (rx+dx, rz+dz); j2 = (a_piv[0]+dx, a_piv[2]+dz)
                        # Check servo eye & relay outer eye
                        for ex, ez in (s1, r1):
                            for ox, oz in ((0,0),(3.2,0),(-3.2,0),(0,3.2),(0,-3.2)):
                                w1 = min(w1, y_clr("shin_L", ex+ox, y_ey, ez+oz))
                        for t in np.linspace(0, 1, 8):
                            w1 = min(w1, y_clr("shin_L", (1-t)*s1[0]+t*r1[0], y_ey, (1-t)*s1[1]+t*r1[1]))
                            zx = (1-t)*r1[0]+t*j2[0]; zz = (1-t)*r1[1]+t*j2[1]
                            if zz >= 50:
                                w2 = min(w2, y_clr("shin_L", zx, 48.0-1.5, zz), y_clr("shin_L", zx, 48.0+1.5, zz))
                    if g1 >= 38 and g2 >= 38 and cb >= 0.8 and w1 >= 0.8 and w2 >= 1.5:
                        print(f"  WIN ANKLE x0={x0} y0={y0} rel=({rx:+.0f},{rz:.0f}) R={R:3.1f} dir={side_dir:+d} th0={th_r:+5.1f}°: body={cb:+4.2f} brg={bc:+4.2f} stg1={w1:+4.2f} stg2={w2:+4.2f} g=({g1:.0f}°, {g2:.0f}°)")
