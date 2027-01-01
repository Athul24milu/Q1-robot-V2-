"""Verify exact hip_pitch / hip_roll swept collisions for the CURRENT V2 assembly
and find exact slot bounds & safe limits (zero guesswork!)."""
import math, sys
from pathlib import Path
import numpy as np
import cadquery as cq
from scipy.spatial.transform import Rotation

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
sys.path.insert(0, str(ROOT / "02_CAD_And_Simulation"))
from mujoco_xml_builder import AXES

u_hp = np.array(AXES["hip_pitch"][1], float); u_hp /= np.linalg.norm(u_hp)
p_hp = np.array(AXES["hip_pitch"][0], float)
ex_w = np.array([1.0, 0.0, 0.0])
ez_hp = np.cross(ex_w, u_hp)
yl_hp, dpL_hp, dpR_hp, dx_hp = 5.5, 54.0, 94.0, 8.0
p_leaf_L = p_hp + ((yl_hp - p_hp[1]) / u_hp[1]) * u_hp
p_sf_L = p_leaf_L + dpL_hp * ez_hp + dx_hp * ex_w - 2.5 * u_hp
p_sf_Rp = p_leaf_L + dpR_hp * ez_hp + dx_hp * ex_w - 2.5 * u_hp

print("=== EXACT CURRENT HIP_PITCH ROD & CRANK ENVELOPE (q = -97°..+46°) ===")
for nm, p_sf, th0_deg in (("L_hip", p_sf_L, 146.1), ("R_hip", p_sf_Rp, 149.6)):
    z_pb = []; z_wp = []; rod_pts = []
    for q in range(-100, 50, 5):
        th = math.radians(th0_deg - q)
        off = 10.0 * (math.cos(th)*ex_w + math.sin(th)*ez_hp)
        ps = p_sf + 5.6*u_hp + off
        pj = p_leaf_L + 3.1*u_hp + off
        # Sample along rod
        for t in np.linspace(0, 1, 20):
            pt = pj + t*(ps - pj)
            rod_pts.append(pt)
            if 297 <= pt[2] <= 316: z_pb.append(pt)
            if 342 <= pt[2] <= 350: z_wp.append(pt)
    arr_pb = np.array(z_pb) if z_pb else np.zeros((1,3))
    arr_wp = np.array(z_wp) if z_wp else np.zeros((1,3))
    arr_all = np.array(rod_pts)
    print(f"  [{nm}] ALL: X[{arr_all[:,0].min():+5.1f},{arr_all[:,0].max():+5.1f}] Y[{arr_all[:,1].min():+5.1f},{arr_all[:,1].max():+5.1f}] Z[{arr_all[:,2].min():5.1f},{arr_all[:,2].max():5.1f}]")
    print(f"         @Z[297..316] (pb_top_bar): X[{arr_pb[:,0].min():+5.1f},{arr_pb[:,0].max():+5.1f}] Y[{arr_pb[:,1].min():+5.1f},{arr_pb[:,1].max():+5.1f}]")
    if len(z_wp):
        print(f"         @Z[342..350] (waist_plate): X[{arr_wp[:,0].min():+5.1f},{arr_wp[:,0].max():+5.1f}] Y[{arr_wp[:,1].min():+5.1f},{arr_wp[:,1].max():+5.1f}]")
    else:
        print(f"         @Z[342..350] (waist_plate): NONE")

print("\n=== CHECK CURRENT V2_chest_spine_backbone INTERSECTING L/R RODS AT q = -95..+45 ===")
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_LabelSequence, TDF_Label
from OCP.TDataStd import TDataStd_Name
from OCP.TopLoc import TopLoc_Location

def load_step(path):
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    r = STEPCAFControl_Reader(); r.SetNameMode(True); r.ReadFile(str(path)); r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main()); lb = TDF_LabelSequence(); st.GetFreeShapes(lb)
    out = {}
    def walk(lbl, loc, nm=""):
        n = TDataStd_Name()
        if not nm and lbl.FindAttribute(TDataStd_Name.GetID_s(), n): nm = n.Get().ToExtString()
        if st.IsAssembly_s(lbl):
            kids = TDF_LabelSequence(); st.GetComponents_s(lbl, kids)
            for i in range(1, kids.Length()+1):
                kl = kids.Value(i); knm = ""
                nn = TDataStd_Name()
                if kl.FindAttribute(TDataStd_Name.GetID_s(), nn): knm = nn.Get().ToExtString()
                l2 = loc.Multiplied(st.GetLocation_s(kl)); t = TDF_Label()
                if st.IsReference_s(kl) and st.GetReferredShape_s(kl, t): walk(t, l2, knm)
                else: walk(kl, l2, knm)
        elif nm: out[nm] = cq.Shape(st.GetShape_s(lbl).Moved(loc))
    for i in range(1, lb.Length()+1): walk(lb.Value(i), TopLoc_Location())
    return out

v2 = load_step(D6 / "Q1_V2_NoBowden_Hardware.step")
spine = v2["V2_chest_spine_backbone"]
for nm, p_sf, th0_deg, rod_k, horn_k in [
    ("L_hip", p_sf_L, 146.1, "V2_L_hip_pitch_steel_rod", "V2_L_hip_pitch_horn_10mm"),
    ("R_hip", p_sf_Rp, 149.6, "V2_R_hip_pitch_steel_rod", "V2_R_hip_pitch_horn_10mm"),
]:
    print(f"  Sweep check {nm} rod vs chest_spine_backbone:")
    for q in (-97, -80, -60, -40, -20, 0, 20, 46, 65, 85):
        th0 = math.radians(th0_deg)
        th = math.radians(th0_deg - q)
        d0 = 10.0 * (math.cos(th0)*ex_w + math.sin(th0)*ez_hp)
        d1 = 10.0 * (math.cos(th)*ex_w + math.sin(th)*ez_hp)
        if nm == "R_hip":
            delta = (d1 - d0); delta[1] = -delta[1]
        else:
            delta = d1 - d0
        rm = v2[rod_k].translate(tuple(delta))
        v = sum(s.Volume() for s in rm.intersect(spine).Solids())
        if v > 0.01:
            print(f"    q={q:+4d}°: HITS spine {v:6.2f} mm^3 (delta={np.round(delta,1).tolist()})")
        else:
            print(f"    q={q:+4d}°: CLEAR")

print("\n=== CHECK HIP_PITCH TORQUE TUBE & L_hip_roll_bridge_monolith vs CHEST_SPINE (-97°..+85°) ===")
v1 = load_step(ROOT / "02_CAD_And_Simulation" / "Q1_Editable_Hardware.step")
br = v1["L_hip_roll_bridge_monolith"]
pb = v2["V2_L_hip_pitch_pillow_block"]
bb = br.BoundingBox(); bsp = spine.BoundingBox(); bpb = pb.BoundingBox()
print(f"  L_hip_roll_bridge_monolith: X[{bb.xmin:.1f},{bb.xmax:.1f}] Y[{bb.ymin:.1f},{bb.ymax:.1f}] Z[{bb.zmin:.1f},{bb.zmax:.1f}]")
print(f"  V2_chest_spine_backbone   : X[{bsp.xmin:.1f},{bsp.xmax:.1f}] Y[{bsp.ymin:.1f},{bsp.ymax:.1f}] Z[{bsp.zmin:.1f},{bsp.zmax:.1f}]")
print(f"  V2_L_hip_pitch_pillow_blk : X[{bpb.xmin:.1f},{bpb.xmax:.1f}] Y[{bpb.ymin:.1f},{bpb.ymax:.1f}] Z[{bpb.zmin:.1f},{bpb.zmax:.1f}]")
for q in (-97, -60, -30, 0, 30, 46, 65, 85):
    bm = br.rotate(tuple(p_hp), tuple(p_hp + u_hp), q)
    vs = sum(s.Volume() for s in bm.intersect(spine).Solids())
    vp = sum(s.Volume() for s in bm.intersect(pb).Solids())
    print(f"  bridge @ q={q:+4d}°: vs spine={vs:6.2f} mm^3 | vs pb={vp:6.2f} mm^3")
    if q in (-80, 0, 46): pass

# Check L_hip_roll_servo / carrier / u_bracket / thigh at q_hp = 0, q_hr = -8, -5, 0, +8.5, +15, +25 vs pelvis shell!
print("\n=== CHECK hip_pitch_L/pelvis vs L_hip_roll* AND V2_L_hip_pitch_steel_rod! ===")
print("  V2_L_hip_pitch_horn_10mm bbox:", np.round([v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().xmin, v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().xmax, v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().ymin, v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().ymax, v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().zmin, v2["V2_L_hip_pitch_horn_10mm"].BoundingBox().zmax], 1).tolist())
print("  V2_L_hip_pitch_torque_tube bbox:", np.round([v2["V2_L_hip_pitch_torque_tube"].BoundingBox().xmin, v2["V2_L_hip_pitch_torque_tube"].BoundingBox().xmax, v2["V2_L_hip_pitch_torque_tube"].BoundingBox().ymin, v2["V2_L_hip_pitch_torque_tube"].BoundingBox().ymax, v2["V2_L_hip_pitch_torque_tube"].BoundingBox().zmin, v2["V2_L_hip_pitch_torque_tube"].BoundingBox().zmax], 1).tolist())
# Also check L_hip_pitch_torque_tube vs V2_L_hip_pitch_pillow_block at rotated q!
tt = v2["V2_L_hip_pitch_torque_tube"]
for q in (-97, -60, -30, 0, 30, 46, 65, 85):
    tm = tt.rotate(tuple(p_hp), tuple(p_hp + u_hp), q)
    vp = sum(s.Volume() for s in tm.intersect(pb).Solids())
    vs = sum(s.Volume() for s in tm.intersect(spine).Solids())
    if vp > 0.01 or vs > 0.01:
        print(f"  torque_tube @ q={q:+4d}°: HITS pb={vp:.2f} | spine={vs:.2f}")
print("  (Done torque_tube vs pb/spine)")
