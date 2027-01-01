"""Apply user's exact final v133 review status:
- 29 exact parts across 11 plates -> default_status = "fix" (RED, needs modification & fixes)
- ALL remaining 96 objects across 21 plates -> default_status = "ok" (GREEN, approved)
- Updates 06_Q1_V2_NoBowden_CAD/viewer/parts_manifest.json
- Writes 06_Q1_V2_NoBowden_CAD/PARTS_STATUS.json
- Generates comprehensive 06_Q1_V2_NoBowden_CAD/README.md grounded in exact JSON metrics!"""
import json
from pathlib import Path
from datetime import datetime

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
MF_PATH = D6 / "viewer" / "parts_manifest.json"
SL_PATH = D6 / "bambu_a1_plates" / "V2_SLICE_RESULTS.json"
SIM_PATH = D6 / "V2_NOBOWDEN_SIM_VERIFICATION.json"
WH_PATH = D6 / "V2_WEIGHT_HEADROOM_COMPENSATED.json"
PC_PATH = D6 / "Q1_V2_NoBowden_Parts_Check.json"

mf = json.loads(MF_PATH.read_text(encoding="utf-8"))
sl = json.loads(SL_PATH.read_text(encoding="utf-8"))
sim = json.loads(SIM_PATH.read_text(encoding="utf-8"))
wh = json.loads(WH_PATH.read_text(encoding="utf-8"))
sl_by_name = {p["plate"]: p for p in sl["plates"]}

# Exact 29 parts the user listed as needing modification
FIX_PARTS = {
    ("Plate01", "V2_chest_spine_backbone.stl"): "Rebuild/refine FT7125M motor mounts, rear battery bosses, front waist pillars, and check 2 overhang regions.",
    ("Plate07", "V2_L_upper_motor_unit.stl"): "Verify/refine reinforced outer elbow & shoulder screw ear flanges and mounting clearances.",
    ("Plate07", "V2_R_upper_motor_unit.stl"): "Verify/refine reinforced outer elbow & shoulder screw ear flanges (mirrored from L) and mounting clearances.",
    ("Plate09", "head_white_single.stl"): "Refine curved cheek/temple surface smoothness (preserve 1-piece shell, visor fit, cam taper, OLED rect, and speaker ring).",
    ("Plate10", "torso_torso_0_back.stl"): "Clean up shell cracks/seams & internal micro-void bubbles from inward thickening; verify smooth back exterior.",
    ("Plate11", "upper_arm_R_upper_arm_back.stl"): "Verify solid wall thickness, seal seam crack, and clean internal micro-void bubbles.",
    ("Plate11", "upper_arm_L_upper_arm_back.stl"): "Verify solid wall thickness and clean internal micro-void bubbles (mirror cleanly with R).",
    ("Plate11", "upper_arm_L_shoulder_roll_front.stl"): "Clean up ragged/notched top mating rim and snap seam edges cleanly.",
    ("Plate11", "upper_arm_R_shoulder_roll_front.stl"): "Clean up ragged/notched top mating rim and snap seam edges cleanly (mirror with L).",
    ("Plate13", "hip_pitch_L_white_front.stl"): "Remove remaining thin cutout extensions/strands and verify clean stepped M3 boss.",
    ("Plate13", "hip_pitch_R_white_front.stl"): "Clean circular rim notch, thin strands, and stepped M3 boss cleanly.",
    ("Plate13", "hip_pitch_L_white_back.stl"): "Clean shredded inner window strips, thin lips, and minor overhang region.",
    ("Plate13", "hip_pitch_R_white_back.stl"): "Clean shredded inner window strips and thin edge lips (mirror cleanly with L).",
    ("Plate15", "thigh_L_white_back.stl"): "Smooth and neatly blend the filled upper horizontal slot inside the curved thigh arch.",
    ("Plate16", "thigh_R_white_back.stl"): "Smooth and neatly blend the filled upper horizontal slot (mirror cleanly with L).",
    ("Plate16", "shin_R_white_back_pt1.stl"): "Clean bottom hook ear & upper seam edge cleanly to match approved L side.",
    ("Plate16", "shin_R_white_back_pt2.stl"): "Clean and strengthen torn right horseshoe arch tip to match approved L side.",
    ("Plate17", "pelvis_grey_collar_front.stl"): "Remove extra small jagged lower inner tabs/spurs cleanly.",
    ("Plate17", "shoulder_pitch_L_shoulder_front.stl"): "Finish blending the 2 plugged cheek slits so outer dome is glass-smooth.",
    ("Plate17", "shoulder_pitch_R_shoulder_front.stl"): "Finish blending the 2 plugged cheek slits so outer dome is glass-smooth.",
    ("Plate18", "shin_R_grey_knee_front.stl"): "Remove remaining unwanted edge overhangs/tabs cleanly around stepped M3 boss.",
    ("Plate18", "shin_L_grey_knee_front.stl"): "Remove remaining unwanted edge overhangs/tabs cleanly around stepped M3 boss.",
    ("Plate18", "forearm_L_grey_cuff_upper.stl"): "Clean outer dome seam & verify zero upper-rim slit openings (note: 2 symmetric half-domes).",
    ("Plate18", "forearm_R_grey_cuff_upper.stl"): "Clean outer dome seam & verify zero upper-rim slit openings (note: 2 symmetric half-domes).",
    ("Plate18", "forearm_R_grey_cuff_lower.stl"): "Clean outer dome slit area & bottom trailing lip cleanly (note: 2 symmetric half-domes).",
    ("Plate18", "forearm_L_grey_cuff_lower.stl"): "Clean outer dome slit area & bottom trailing lip cleanly (note: 2 symmetric half-domes).",
    ("Plate18", "shin_R_grey_knee_back.stl"): "Remove unwanted trailing flange ribbons/ears and leave clean solid 2.4 mm arch.",
    ("Plate18", "shin_L_grey_knee_back.stl"): "Remove unwanted trailing flange ribbons/ears and leave clean solid 2.4 mm arch.",
    ("Plate21", "torso_torso_0_front.stl"): "Smooth LED-corner seam notch and clean internal micro-void bubbles from inward thickening.",
}

fix_matched = set()
ok_list = []
fix_list = []

for pl in mf["plates"]:
    for pt in pl["parts"]:
        key = (pl["code"], pt["name"])
        if key in FIX_PARTS:
            fix_matched.add(key)
            pt["default_status"] = "fix"
            pt["default_tags"] = ["Needs Modification"]
            pt["default_note"] = f"NEEDS MODIFICATION: {FIX_PARTS[key]}"
            fix_list.append({
                "id": pt["id"], "plate": pl["code"], "plate_file": pl["filename"],
                "material": pl["material"], "name": pt["name"], "status": "fix",
                "ext_mm": pt["ext"], "vol_cm3": pt["vol_cm3"], "tris": pt["tris"],
                "comps": pt["comps"], "action": FIX_PARTS[key],
            })
        else:
            pt["default_status"] = "ok"
            pt["default_tags"] = []
            pt["default_note"] = "APPROVED (GREEN) — OK as-is in v133."
            ok_list.append({
                "id": pt["id"], "plate": pl["code"], "plate_file": pl["filename"],
                "material": pl["material"], "name": pt["name"], "status": "ok",
                "ext_mm": pt["ext"], "vol_cm3": pt["vol_cm3"], "tris": pt["tris"],
                "comps": pt["comps"],
            })

assert fix_matched == set(FIX_PARTS.keys()), f"Unmatched fix keys: {set(FIX_PARTS.keys()) - fix_matched}"
assert len(fix_list) == 29 and len(ok_list) == 96, f"Expected 29 fix / 96 ok, got {len(fix_list)} / {len(ok_list)}"

mf["status_summary"] = {
    "version": mf.get("version", "v133"),
    "total_objects": len(ok_list) + len(fix_list),
    "ok_green": len(ok_list),
    "needs_modification_red": len(fix_list),
    "pending": 0,
    "fabrication_ready": False,
}
MF_PATH.write_text(json.dumps(mf, indent=2), encoding="utf-8")

# Write PARTS_STATUS.json
status_obj = {
    "project": "Q1 V2 No-Bowden Humanoid Robot (593.15 mm Stock Exterior)",
    "cad_version": mf.get("version", "v133"),
    "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    "fabrication_ready": False,
    "rl_training_started": False,
    "summary": {
        "total_plates": mf["total_plates"],
        "total_unique_stls": 119,
        "total_plate_objects": len(ok_list) + len(fix_list),
        "ok_green_count": len(ok_list),
        "needs_modification_red_count": len(fix_list),
        "petg_g": sl["total_petg_g"],
        "pla_g": sl["total_pla_g"],
        "total_filament_g": sl["total_filament_g"],
        "total_print_time": sl["total_print_time_str"],
        "all_plates_sliced_ok": sl["all_ok"],
    },
    "needs_modification_red": fix_list,
    "ok_green": ok_list,
}
(D6 / "PARTS_STATUS.json").write_text(json.dumps(status_obj, indent=2), encoding="utf-8")

# Build Markdown tables for README.md
fix_rows = []
for f in fix_list:
    fix_rows.append(
        f"| 🔴 FIX | `{f['plate']}` | `{f['name']}` | {f['material']} | "
        f"{'×'.join(str(x) for x in f['ext_mm'])} | {f['vol_cm3']:.2f} | {f['tris']:,} | {f['action']} |"
    )

plate_rows = []
for pl in mf["plates"]:
    s = sl_by_name.get(pl["filename"], {})
    n_fix = sum(1 for pt in pl["parts"] if pt["default_status"] == "fix")
    n_ok = len(pl["parts"]) - n_fix
    badge = f"🟢 {n_ok}/{len(pl['parts'])} OK" if n_fix == 0 else f"🔴 {n_fix} FIX · 🟢 {n_ok} OK"
    warn = "⚠️ Overhang" if s.get("warning_message") else "✅ Clean"
    plate_rows.append(
        f"| `{pl['code']}` | `{pl['filename']}` | {pl['material']} | {pl['infill']}/{pl['walls']}w | "
        f"{len(pl['parts'])} | {s.get('filament_g', 0):.2f} g | {s.get('print_time_str', '—')} | {warn} | {badge} |"
    )

# Group OK green parts cleanly by plate
ok_by_plate = {}
for o in ok_list:
    ok_by_plate.setdefault(o["plate"], []).append(o["name"])
ok_lines = []
for pl in mf["plates"]:
    pc = pl["code"]
    names = ok_by_plate.get(pc, [])
    if not names:
        ok_lines.append(f"- **`{pc}`** ({pl['material']}): *(all {len(pl['parts'])} part(s) in this plate are marked 🔴 FIX above)*")
    else:
        joined = ", ".join(f"`{n}`" for n in names)
        ok_lines.append(f"- **`{pc}`** ({pl['material']} · 🟢 {len(names)}/{len(pl['parts'])} OK): {joined}")

# Walk 18 & fall results
w = sim["walk"]
fl = sim["falls"]
walk_rows = "\n".join([
    f"| `{k}` | {'PASS' if v['ok'] else 'FAIL'} | {v['X']:.2f} m | {v['pStd']:.2f}° | {v['avgRoll']:.2f}° | {v['avgRMS']:.1f}% | hp {v['hpRMS']:.1f}% · kp {v['kpRMS']:.1f}% · ap {v['apRMS']:.1f}% (pk {v['apPk']:.1f}%) |"
    for k, v in w.items()
])
fall_rows = "\n".join([
    f"| `{k}` | {'PASS' if v['ok'] else 'FAIL'} | {v['minZ']:.1f} mm | {v['maxTilt']:.2f}° | {v['t_s']:.1f} s | {v['avgRMS']:.1f}% | avg {v['avgSat']:.1f}% / max {v['maxSat']:.1f}% |"
    for k, v in fl.items()
])
wh_rows = "\n".join([
    f"| `{r['label']}` | {r['mass_kg']:.3f} kg | {r['pct']:+.1f}% | `{r['walk']}` (gs={r['walk_gs']}) | `{r['fall']}` (rgs={r['rise_gs']}, ags={r['arm_gs']}) | {', '.join(r['fall_fails']) if r['fall_fails'] else 'None'} |"
    for r in wh["results"]
])

readme = f"""# Q1 Humanoid Robot — V2 No-Bowden Build (`v133`)

> **⚠️ Status:** `fabrication_ready: false` · **RL training paused** until all **29 red-marked parts** are refined and physical bench checks (DEAO 20kg, M3 heat-set inserts, bearings, and power rails) pass.  
> **Scope:** **V2 only** — preserves the exact **593.15 mm** stock Q1 exterior silhouette (`196.84 × 211.61 × 593.10 mm` verified in `v133`), **14 DOF**, zero leg Bowdens, zero leg gears, and uncut `54.5 mm` factory servo mounting ears.

---

## Quick Stats

| Metric | Value |
| :--- | :--- |
| **CAD / Plate Version** | `v133` |
| **Total Bambu Lab A1 Plates** | **21** (`.3mf`, all **21/21 CLI-sliced `rc=0`**) |
| **Total Unique Active STLs** | **119** (`56` V2 PETG mechanical + `63` Q1 PLA outer shells) |
| **Total Plate Objects** | **125** *(multi-island STLs flattened to `Z = 0`)* |
| **🟢 Approved / OK (Green)** | **96 / 125** objects |
| **🔴 Needs Modification (Red)** | **29 / 125** objects *(across 11 plates)* |
| **Estimated Filament** | **PETG `583.10 g` + PLA `1,001.01 g` = `1,584.11 g`** |
| **Estimated Print Time** | **`136h 09m 22s`** *(Bambu Lab A1, `0.16 mm` layers)* |
| **Drivetrain Subtotal** | **~₹6,596** *(2× FT7125M + 4× DEAO 20kg + existing MG996R)* |
| **Simulation Status** | Walk `18` **6/6 PASS** · Supine `19` **PASS** · Falls **4/4 PASS** *(Prone V2)* · Weight headroom **4/4 falls up to +10% (3.44 kg)** |

---

## 1. Part Status Overview — 🔴 29 Parts Needing Modification

All **29** parts below are marked **`FIX` (red)** in [`viewer/parts_manifest.json`](viewer/parts_manifest.json) and [`PARTS_STATUS.json`](PARTS_STATUS.json) (and render red inside the interactive 3D Part Verifier).

| Status | Plate | STL Object | Mat | Size (mm) | Vol (cm³) | Tris | Required Modification / Fix |
| :---: | :---: | :--- | :---: | :---: | ---: | ---: | :--- |
{chr(10).join(fix_rows)}

---

## 2. Approved Parts — 🟢 96 Parts Marked OK (Green)

All **96** remaining plate objects are marked **`OK` (green)** in [`viewer/parts_manifest.json`](viewer/parts_manifest.json) and [`PARTS_STATUS.json`](PARTS_STATUS.json):

{chr(10).join(ok_lines)}

---

## 3. Complete 21-Plate Bambu Lab A1 Print Summary (`v133`)

Every `.3mf` plate uses `0.16 mm` layer height (`0.20 mm` first layer), `outer_only` brim, `tree_slim` supports (`0.24 mm` Z-gap, `35°` threshold), `timelapse_type = 0`, and was test-sliced in **Bambu Studio CLI (`--slice 0`)**. Combined master file: **`bambu_a1_plates/Q1_V2_All_21_Plates_Master_BambuA1.3mf`** (`18.61 MiB`).

| Plate | File (`.3mf`) | Mat | Infill/Walls | Objects | Filament | Print Time | CLI Slice | Status |
| :---: | :--- | :---: | :---: | :---: | ---: | :---: | :---: | :--- |
{chr(10).join(plate_rows)}

**5 minor unsupported-overhang notices** (tree supports enabled on all plates):
- `Plate01`: `V2_chest_spine_backbone.stl` (2 regions)
- `Plate07`: `V2_head_esp_rail_bracket.stl` (12 regions)
- `Plate08`: `V2_back_led_diffuser.stl` (1 region)
- `Plate12`: `forearm_R_white_lower.stl` (1 region)
- `Plate13`: `hip_pitch_L_white_back.stl` (1 region)

---

## 4. Drivetrain, Hardware & Power Architecture

| Joint (×2) | Actuator | Cost (pair) | Bearings & Shafts | Linkage / Pushrod (Z-bend, 1:1) | Power Rail |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **`hip_pitch`** (`-97°..+46°`) | **2× FT7125M** (`25 kg·cm @ 7.4 V`) | ~₹3,000 | **4× 625ZZ** (`5×16×5`), `Ø5 mm` steel axles, split spacer + 4-bolt output flange (`v131`) | `L_hip` `54.59 mm`: `Ø2.0 mm` stainless bike spoke (`SF=2.12×`) · `R_hip` `94.34 mm`: **`Ø3.0 mm` steel rod** (`SF=3.60×`) | **`2S LiPo` (`7.4–8.4 V` direct)** |
| **`knee_pitch`** (`-2°..+130°`) | **2× DEAO 20kg** (`20 kg·cm @ 6.8 V`) | ₹1,798 | **4× 625ZZ** (`5×16×5`), `Ø5 mm` steel axles, split crank arm + tongue hub (`v131`) | `31.47 mm`: `Ø2.0 mm` stainless bike spoke (`SF=7.58×`) | **`6.5–6.8 V` ≥12 A buck UBEC** |
| **`ankle_pitch`** (`-55°..+23°`) | **2× DEAO 20kg** (`20 kg·cm @ 6.8 V`) | ₹1,798 | **4× 625ZZ** main + **4× 623ZZ** (`3×10×4`) torsion relay + `1.43 mm` spacer washer | Stg1 `43.72 mm` & Stg2 `35.11 mm`: `Ø2.0 mm` stainless bike spokes (`SF=2.28× / 4.17×`) | **`6.5–6.8 V` ≥12 A buck UBEC** |
| **`hip_roll`** (`-5°..+8.5°`) | **2× MG996R** *(or drop-in DEAO 20kg)* | ₹0 *(existing)* | **2× 625ZZ** rear idler bearings on `Ø5 mm` stub axles (`V2_L/R_hip_roll_pelvis_yoke` — **required!**) | Direct 1:1 coaxial (`25T` horn disc) | **`6.0 V` ≥10 A buck UBEC** |
| **`shoulder_pitch` / `roll`** | **4× MG996R** *(270° drop-in opt.)* | ₹0 | Direct | Direct | **`6.0 V` ≥10 A buck UBEC** |
| **`elbow_pitch`** | **2× MG996R** | ₹0 | Drum | Steel-lined coil Bowden upgrade (kept on arms) | **`6.0 V` ≥10 A buck UBEC** |

> **⚡ CRITICAL POWER WARNING:** Never connect `DEAO 20kg` (`4.8–6.8 V`) or `MG996R` (`6.0 V`) straight to a charged `2S LiPo` (`8.4 V`). Only `FT7125M` connects directly to `2S LiPo`.

- **Total Bearings:** `14× 625ZZ` (`5×16×5 mm`) + `4× 623ZZ` (`3×10×4 mm`).
- **Feet (`v133`):** 3-point locking on `V2_L/R_foot_monolith.stl` (`M3×5×4` brass heat-set inserts at rear heel + bottom `X=6, 42` for the solid sole plate + side gussets `X=18, Z=8.6` for the white foot upper).
- **Head:** 1-piece `head_white_single.stl` (`head_visor_front.stl` separates; `V2_head_esp_rail_bracket.stl` stays separate).
- **Forearms (`Plate12`):** Full-length symmetric sculpted upper/lower clamshells (`117.8` / `133.0 mm`) with 4-finger fists and 8 solid `Ø9.6 mm` internal stepped M3 bosses.

---

## 5. Robot Simulation Tests (`18`, `19`, `20`, `21` & Weight Headroom)

All deterministic physics checks ran against the unchanged `Q1_V2_NoBowden.xml` (`3.127 kg` baseline, `nq=21, nv=20, nu=14`) with **zero RL training**.

### Reference Videos (`reference_videos/`)
| Video | Description | Metrics |
| :--- | :--- | :--- |
| **`18_WALK_V2_SOFT_2.2x_FINAL.mp4`** (`1.98 MiB`) | Soft V2 forward walk (`2.2×`) | `pitch std = 1.53°`, `avgRMS = 19.0%`, `0.0%` overload, `0` hits |
| **`19_SUPINE_SOFT_RECOVERY.mp4`** (`0.82 MiB`) | Soft supine stand-up recovery | `273.1 mm / 0.21°`, `avgRMS = 31.8%`, `maxSat = 29.5%` |
| **`20_ALL4_FALL_RECOVERY_PLUS10PCT_3.44kg.mp4`** (`0.96 MiB`) | 2×2 grid: Supine, Left, Right, Prone V2 @ **`+10%` (`3.44 kg`)** | **4/4 PASS** (`272.9 mm`, `0.33–0.35°`, worst RMS `41.4%`, max sat `53.3%`) |
| **`21_SUPINE_WEIGHT_COMPARE_0_vs_10_vs_20.mp4`** (`0.65 MiB`) | 3-panel supine compare: **`+0%` vs `+10%` vs `+20%`** | `+0%` PASS · `+10%` PASS · `+20%` FAIL (CoM/timing, `34.6%` sat) |

### Walk `18` Suite (`V2_NOBOWDEN_SIM_VERIFICATION.json`)
| Scenario | Result | Distance | Pitch Std | Avg Roll | Avg RMS | Per-Joint RMS |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
{walk_rows}

### Fall Recovery Suite (`V2_NOBOWDEN_SIM_VERIFICATION.json`)
| Scenario | Result | Final Z | Tilt | Time | Avg RMS | Saturation |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
{fall_rows}

*(Note: `PRONE_soft`/`PRONE_firm` above use the older initial roll sequence; the updated `PRONE V2` keyframe passed 4/4 at baseline and `+10%` as shown in video `20`.)*

### Extra-Weight Headroom Compensated Sweep (`V2_WEIGHT_HEADROOM_COMPENSATED.json`)
| Scenario | Mass | Δ Weight | Walk `18` | 4/4 Falls | Fall Failures |
| :--- | ---: | ---: | :---: | :---: | :--- |
{wh_rows}

![V2 Weight Headroom Chart](docs/weight_headroom_chart.png)

---

## 6. Interactive Viewers & Assembly Guide

Serve the repo root with a local static server (so STL/GLB fetch works without CORS issues):

```bash
python -m http.server 8766
```

- **3D Part-by-Part Verifier (shows 🟢 96 OK / 🔴 29 FIX):** `http://127.0.0.1:8766/viewer/parts.html`
  - Includes **Free Spin (`TrackballControls`)**, **Turntable (`OrbitControls`)**, **Cutaway Slice**, **Inside X-Ray**, **Snapshot / Upload / Ctrl+V drawing markup editor**, **`Issues Only` filter**, **`Select All OK`**, **`Hide OK`**, and JSON/HTML report export.
- **Full 3D Robot Assembly Viewer:** `http://127.0.0.1:8766/viewer/index.html`
- **18-Page Assembly Guide PDF:** `Q1_V2_Complete_Assembly_Guide.pdf` *(covers hardware, bearings, inserts, fasteners, and step-by-step build notes; note: figures are from `v131`, refresh after the 29 `v133` modifications finish).*

---

## 7. Running the MuJoCo Verification Scripts

In this standalone V2 repo, `Q1_V2_NoBowden.xml` points to `sim_meshes/` and `verify_v2_nobowden_all_4of4_and_walk.py` reads the parameter JSONs from `tests_data/`:

```bash
pip install mujoco numpy scipy matplotlib imageio[ffmpeg]
python verify_v2_nobowden_all_4of4_and_walk.py
```

Weight headroom scripts live in `tests_data/` (`test_v2_weight_headroom.py`, `test_v2_weight_comp_followup.py`, `record_weight_fall_videos.py`).

---

## 8. Repository Structure (V2-Only)

```text
Q1-robot-V2-/
├── README.md                              # This file (complete V2 build + 96 OK / 29 FIX status)
├── PARTS_STATUS.json                      # Machine-readable 96 green OK / 29 red FIX status list
├── V2_SPEC.md                             # Original V2 mechanical specification & margin gates
├── Q1_V2_Complete_Assembly_Guide.pdf      # 18-page PDF build & fastener guide (v131 renders)
├── Q1_V2_NoBowden_Hardware.step           # Master CadQuery B-Rep STEP hardware assembly
├── Q1_V2_NoBowden.xml                     # MuJoCo V2 model (meshdir="sim_meshes")
├── Q1_V2_NoBowden_Parts_Check.json        # CAD & safety gates (fabrication_ready: false)
├── build_v2_detailed_cad.py               # CadQuery mechanical generator
├── build_v2_bambu_plates.py               # 21-plate Bambu Lab A1 .3mf packer
├── verify_v2_nobowden_all_4of4_and_walk.py# Walk 18 + 4/4 falls MuJoCo verifier
├── bambu_a1_plates/                       # 21 ready-to-slice .3mf plates + Master + slice JSON
├── printable_stls/                        # 56 active V2 mechanical PETG STLs
├── printable_stls_shells/                 # 63 active Q1 PLA shell STLs (no superseded archives)
│   ├── 01_White_Shells_2pc/head_white_single.stl
│   ├── 02_Grey_Charcoal_Shells_2pc/head_visor_front.stl
│   ├── 05_V123_HiddenFlangeM3_Exact_Q1/   # 14 torso/arm/shoulder STLs
│   └── 07_V126_Exact_Stock_Q1_Shells_2pc/ # 47 pelvis/leg/foot/forearm/waist STLs
├── reference_videos/                      # 18 walk, 19 supine, 20 +10% 4/4, 21 weight compare MP4s
├── sim_meshes/                            # 283 MuJoCo OBJ meshes used by Q1_V2_NoBowden.xml
├── tests_data/                            # Walk/fall JSON params + weight headroom test scripts
├── docs/                                  # Weight headroom chart & VTK verification renders
└── viewer/                                # Interactive Three.js Assembly + 3D Part Verifier
    ├── parts.html                         # 96 OK (green) / 29 FIX (red) part verifier
    ├── index.html                         # Full robot 3D assembly viewer
    ├── parts_manifest.json                # Exact part diagnostics & OK/FIX defaults
    ├── q1_v2_nobowden.glb                 # Full interactive GLB scene
    └── plate_parts/                       # All 125 exact bed-oriented STL objects
```

---

## 9. Physical Bench Gates Before Fabrication Sign-Off / RL Training

1. Finish refining the **29 red-marked parts** listed in Section 1 and re-slice affected plates (`rc=0`).
2. Bench-test one **DEAO 20kg** at `6.5–6.8 V` for real torque, backlash, and caliper-check height/ear thickness before ordering all 4.
3. Verify all 3 power rails (`2S LiPo`, `6.5–6.8 V ≥12 A` buck, `6.0 V ≥10 A` buck) under load.
4. Cut/bend `Ø2.0 mm` stainless bicycle spokes (`54.59`, `31.47`, `43.72`, `35.11 mm` C-to-C) + `Ø3.0 mm` steel rod (`94.34 mm` for `R_hip`) and verify smooth manual full-sweep travel before powering servos.
5. Dry-fit `PETG` tolerances against real `FT7125M`, `DEAO 20kg`, `14× 625ZZ`, `4× 623ZZ`, `Ø5 mm` steel axles, and `M3×5×4` heat-set inserts before setting `fabrication_ready: true` or starting RL training.
"""

(D6 / "README.md").write_text(readme, encoding="utf-8")
print(f"UPDATED {MF_PATH.name}: {len(ok_list)} OK (green) | {len(fix_list)} FIX (red) | 0 pending")
print(f"WROTE {D6 / 'PARTS_STATUS.json'}")
print(f"WROTE {D6 / 'README.md'} ({len(readme)} chars)")
