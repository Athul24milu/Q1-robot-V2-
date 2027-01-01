"""Render 2 crisp VTK Phong-shaded sheets showing ALL v133 fixed zones from the EXACT user angles!"""
from pathlib import Path
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from PIL import Image, ImageDraw

D6 = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\06_Q1_V2_NoBowden_CAD")
STL = D6 / "printable_stls"
SH = D6 / "printable_stls_shells"
V123 = SH / "05_V123_HiddenFlangeM3_Exact_Q1"
V126 = SH / "07_V126_Exact_Stock_Q1_Shells_2pc"
HEAD = SH / "01_White_Shells_2pc" / "head_white_single.stl"
OUT_DIR = Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch")

def render_stl(path: Path, az_el=(35, 25), color=(0.35, 0.62, 0.88), size=(520, 420), label=""):
    reader = vtk.vtkSTLReader(); reader.SetFileName(str(path)); reader.Update()
    pd = reader.GetOutput()
    nrm = vtk.vtkPolyDataNormals(); nrm.SetInputData(pd); nrm.SetFeatureAngle(38.0)
    nrm.ConsistencyOn(); nrm.SplittingOn(); nrm.Update()
    mapper = vtk.vtkPolyDataMapper(); mapper.SetInputConnection(nrm.GetOutputPort())
    actor = vtk.vtkActor(); actor.SetMapper(mapper)
    prop = actor.GetProperty(); prop.SetColor(*color)
    prop.SetAmbient(0.24); prop.SetDiffuse(0.68); prop.SetSpecular(0.18); prop.SetSpecularPower(22.0)
    ren = vtk.vtkRenderer(); ren.SetBackground(0.12, 0.14, 0.18); ren.AddActor(actor)
    l1 = vtk.vtkLight(); l1.SetPosition(200, 180, 260); l1.SetIntensity(0.95); ren.AddLight(l1)
    l2 = vtk.vtkLight(); l2.SetPosition(-200, -140, 120); l2.SetIntensity(0.50); ren.AddLight(l2)
    l3 = vtk.vtkLight(); l3.SetPosition(0, 60, -250); l3.SetIntensity(0.35); ren.AddLight(l3)
    b = pd.GetBounds()
    cx, cy, cz = 0.5*(b[0]+b[1]), 0.5*(b[2]+b[3]), 0.5*(b[4]+b[5])
    diag = np.sqrt((b[1]-b[0])**2 + (b[3]-b[2])**2 + (b[5]-b[4])**2)
    dist = max(diag * 1.55, 20.0)
    az, el = np.radians(az_el[0]), np.radians(az_el[1])
    cam = ren.GetActiveCamera(); cam.SetFocalPoint(cx, cy, cz)
    cam.SetPosition(cx + dist*np.cos(el)*np.cos(az), cy + dist*np.cos(el)*np.sin(az), cz + dist*np.sin(el))
    cam.SetViewUp(0, 0, 1); ren.ResetCameraClippingRange()
    rw = vtk.vtkRenderWindow(); rw.SetOffScreenRendering(1); rw.SetSize(*size); rw.AddRenderer(ren); rw.Render()
    w2i = vtk.vtkWindowToImageFilter(); w2i.SetInput(rw); w2i.Update()
    img = w2i.GetOutput(); w, h, _ = img.GetDimensions()
    arr = vtk_to_numpy(img.GetPointData().GetScalars()).reshape(h, w, 3)[::-1].copy()
    pil = Image.fromarray(arr); dr = ImageDraw.Draw(pil)
    dr.rectangle([0, 0, w, 28], fill=(20, 24, 32)); dr.text((10, 6), label, fill=(235, 242, 250))
    return pil

def make_sheet(items, cols=4, out_name="v133.png"):
    tw, th = 520, 420; rows = (len(items)+cols-1)//cols
    canvas = Image.new("RGB", (cols*tw, rows*th), (24,28,36))
    for i, (p, az_el, col, lbl) in enumerate(items):
        if not p.exists(): continue
        canvas.paste(render_stl(p, az_el, col, (tw, th), lbl), ((i%cols)*tw, (i//cols)*th))
    out = OUT_DIR / out_name; canvas.save(out); print("Saved ->", out.name, out.stat().st_size//1024, "KB")

BLU = (0.34, 0.62, 0.90); WHT = (0.86, 0.87, 0.85); GRY = (0.60, 0.63, 0.68); DRK = (0.38, 0.41, 0.46)
make_sheet([
    (STL / "V2_chest_spine_backbone.stl",      (  35,  18), BLU, "Plate01 B-Rep Spine (FT7125M RESTORED!)"),
    (STL / "V2_chest_spine_backbone.stl",      (-145, -18), BLU, "Plate01 B-Rep Spine (back+pillars)"),
    (STL / "V2_L_upper_motor_unit.stl",        (  45,  24), BLU, "Plate07 L_upper_motor (reinforced ear)"),
    (STL / "V2_R_upper_motor_unit.stl",        ( -45,  24), BLU, "Plate07 R_upper_motor (reinforced ear)"),
    (STL / "V2_L_foot_monolith.stl",           (  35, -75), BLU, "Plate06 L_foot_monolith (bottom M3)"),
    (V126 / "foot_L_grey_sole_trim.stl",       ( -80, -80), DRK, "Plate19 L_foot_sole (3x stepped M3!)"),
    (V126 / "foot_L_white_upper.stl",          (-145,  20), WHT, "Plate20 L_foot_upper (heel+2 side M3!)"),
    (V126 / "foot_L_white_upper.stl",          (  45,  12), WHT, "Plate20 L_foot_upper (side M3 view)"),
], cols=4, out_name="v133_vtk_1.png")

make_sheet([
    (HEAD,                                     ( 115,  20), WHT, "Plate09 head_white_single (cheek smooth!)"),
    (V123 / "torso_torso_0_back.stl",          ( -50,  32), WHT, "Plate10 torso_0_back (TRUE thick + crack)"),
    (V123 / "torso_torso_0_front.stl",         (  45,  24), WHT, "Plate21 torso_0_front (TRUE thick + LED)"),
    (V123 / "upper_arm_R_upper_arm_back.stl",  ( -40,  22), WHT, "Plate11 R_upper_arm_back (TRUE thick)"),
    (V126 / "hip_pitch_L_white_front.stl",     ( -45,  22), WHT, "Plate13 hip_pitch_L_front"),
    (V126 / "thigh_L_white_back.stl",          (  40,  25), WHT, "Plate15 thigh_L_back (slot filled)"),
    (V123 / "shoulder_pitch_L_shoulder_front.stl",( 35, 22), GRY, "Plate17 shoulder_front (slits plugged)"),
    (V126 / "forearm_L_grey_cuff_upper.stl",   ( -35,  35), GRY, "Plate18 forearm_L_cuff_upper (dome plug)"),
    (V126 / "shin_R_grey_knee_back.stl",       ( -45,  24), GRY, "Plate18 shin_R_knee_back (trimmed)"),
    (V126 / "shin_R_grey_knee_front.stl",      (  45,  24), GRY, "Plate18 shin_R_knee_front (trimmed)"),
    (V126 / "torso_cosmetic_fixed_waist_trim.stl",(-45,28), GRY, "Plate19 waist_trim (100% smooth ring!)"),
    (V126 / "torso_slate_waist.stl",           ( -40,  32), GRY, "Plate19 slate_waist (pt3 beveled!)"),
], cols=4, out_name="v133_vtk_2.png")
