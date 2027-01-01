"""Generate isolated V2 MuJoCo model: 05_V2_FT7125M_StandUp/Q1_V2_FT7125M.xml
Derived directly from 02_CAD_And_Simulation/Q1_MuJoCo_Model.xml (ALL V1 MG996R files stay untouched!).
Budget hybrid: 4x FT7125M (L/R_hip_pitch + L/R_knee_pitch) + 10x MG996R (leveraged ankle_pitch & hip_roll + arms).
All torques include a conservative 0.85x real-world drivetrain efficiency factor at 7.4V (FT7125M) / 6.0V (MG996R)."""
import math, xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
SRC_XML = ROOT / r"02_CAD_And_Simulation\Q1_MuJoCo_Model.xml"
OUT_DIR = ROOT / "05_V2_FT7125M_StandUp"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_XML = OUT_DIR / "Q1_V2_FT7125M.xml"

tree = ET.parse(SRC_XML)
root = tree.getroot()
root.attrib["model"] = "Q1 V2 Stand-Up Hybrid (4x FT7125M + 10x MG996R, fixed ankle roll)"

# Update meshdir relative to 05_V2_FT7125M_StandUp/
comp = root.find("compiler")
comp.attrib["meshdir"] = "../02_CAD_And_Simulation/meshes"

# Exact joint range (rad) and realistic continuous-usable torque (N.m @ 0.85 efficiency)
# Sign check verified from Q1_MuJoCo_Model.xml:
#   L_hip_pitch (+Y axis):   - = flexion (leg forward / chest folds down), + = extension (leg back)
#   L_hip_roll  (+X axis):   - = inward (adduct), + = outward (abduct)
#   L_knee_pitch (+Y axis):  + = flexion (bend knee)
#   L_ankle_pitch (+Y axis): - = dorsiflexion (toes up), + = plantarflexion (toes down)
#   L_shoulder_pitch (+Y):   - = forward/overhead, + = backward
#   L_shoulder_roll  (+X):   + = lift arm outward
#   L_elbow_pitch    (+Y):   note home=1.501 rad (+86°)!
V2_JOINTS = {
    # 4x FT7125M @ 7.4V (25 kg.cm = 2.45 N.m stall -> 2.08 N.m @ 0.85 eff; knees also support 1.30:1 -> 2.71 N.m!)
    "L_hip_pitch":      (math.radians(-85.0),  math.radians(+85.0),  2.08, 22.0, 0.35),
    "R_hip_pitch":      (math.radians(-85.0),  math.radians(+85.0),  2.08, 22.0, 0.35),
    "L_knee_pitch":     (math.radians(-2.0),   math.radians(+122.0), 2.71, 24.0, 0.38),  # w/ 1.30:1 crank
    "R_knee_pitch":     (math.radians(-122.0), math.radians(+2.0),   2.71, 24.0, 0.38),
    # 2x MG996R @ 6.0V w/ 2.50:1 reduction on hip_roll (1.08 * 2.5 * 0.85 = 2.29 N.m)
    "L_hip_roll":       (math.radians(-8.0),   math.radians(+20.0),  2.29, 18.0, 0.30),
    "R_hip_roll":       (math.radians(-20.0),  math.radians(+8.0),   2.29, 18.0, 0.30),
    # 2x MG996R @ 6.0V w/ 1.65:1 crank lever on ankle_pitch (1.08 * 1.65 * 0.85 = 1.51 N.m)
    "L_ankle_pitch":    (math.radians(-50.0),  math.radians(+34.4),  1.51, 16.0, 0.25),
    "R_ankle_pitch":    (math.radians(-34.4),  math.radians(+50.0),  1.51, 16.0, 0.25),
    # 6x MG996R @ 6.0V on arms (1.08 * 0.85 = 0.92 N.m) — unlocked ranges for fall push-off
    "L_shoulder_pitch": (math.radians(-125.0), math.radians(+55.0),  0.92, 9.0,  0.18),
    "R_shoulder_pitch": (math.radians(-55.0),  math.radians(+125.0), 0.92, 9.0,  0.18),
    "L_shoulder_roll":  (math.radians(+3.0),   math.radians(+95.0),  0.92, 9.0,  0.18),
    "R_shoulder_roll":  (math.radians(-95.0),  math.radians(-3.0),   0.92, 9.0,  0.18),
    "L_elbow_pitch":    (math.radians(-54.4),  math.radians(+120.0), 0.92, 9.0,  0.18),
    "R_elbow_pitch":    (math.radians(-120.0), math.radians(+54.4),  0.92, 9.0,  0.18),
}

# Add +9.5g mass per FT7125M (2 on base/chest for L/R_hip_pitch, 1 on each L/R_hip_roll thigh for L/R_knee_pitch!)
delta_m = 0.0645 - 0.055  # +0.0095 kg
for b in root.iter("body"):
    nm = b.attrib.get("name")
    it = b.find("inertial")
    if it is None: continue
    if nm == "base":
        it.attrib["mass"] = f"{float(it.attrib['mass']) + 2 * delta_m:.9f}"
    elif nm in ("L_hip_roll", "R_hip_roll"):
        it.attrib["mass"] = f"{float(it.attrib['mass']) + delta_m:.9f}"

for j in root.iter("joint"):
    nm = j.attrib.get("name")
    if nm in V2_JOINTS:
        lo, hi, *_ = V2_JOINTS[nm]
        j.attrib["range"] = f"{lo:.6f} {hi:.6f}"

for a in root.iter("position"):
    jnm = a.attrib.get("joint")
    if jnm in V2_JOINTS:
        lo, hi, tau, kp, kv = V2_JOINTS[jnm]
        a.attrib["ctrlrange"] = f"{lo:.6f} {hi:.6f}"
        a.attrib["forcerange"] = f"{-tau:.3f} {tau:.3f}"
        a.attrib["kp"] = f"{kp:.1f}"
        a.attrib["kv"] = f"{kv:.2f}"

# Ensure floor & torso/head have crisp high-friction contact for push-ups & rolling
# (Already class="collision" friction=".8 .008 .0002" — bump friction slightly to 1.0 for rubber soles/pads on mat)
for g in root.iter("geom"):
    if g.attrib.get("class") == "collision" or g.attrib.get("name", "").endswith("_sole_collision"):
        g.attrib["friction"] = "1.0 0.01 0.0005"

tree.write(OUT_XML, encoding="utf-8", xml_declaration=True)
print(f"Wrote {OUT_XML}")
import mujoco
m = mujoco.MjModel.from_xml_path(str(OUT_XML))
print(f"Loaded OK! nq={m.nq}, nv={m.nv}, nu={m.nu}, total_mass={sum(m.body_mass):.3f} kg")
