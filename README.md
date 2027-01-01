# Q1 Humanoid Robot — V2 No-Bowden Build (`v133`)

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
| 🔴 FIX | `Plate01` | `V2_chest_spine_backbone.stl` | PETG | 43.8×125.7×59.5 | 41.37 | 86,100 | Rebuild/refine FT7125M motor mounts, rear battery bosses, front waist pillars, and check 2 overhang regions. |
| 🔴 FIX | `Plate07` | `V2_L_upper_motor_unit.stl` | PETG | 60.2×63.5×80.7 | 25.06 | 11,970 | Verify/refine reinforced outer elbow & shoulder screw ear flanges and mounting clearances. |
| 🔴 FIX | `Plate07` | `V2_R_upper_motor_unit.stl` | PETG | 60.2×63.5×80.7 | 23.17 | 12,054 | Verify/refine reinforced outer elbow & shoulder screw ear flanges (mirrored from L) and mounting clearances. |
| 🔴 FIX | `Plate09` | `head_white_single.stl` | PLA | 75.1×102.5×65.6 | 41.54 | 28,956 | Refine curved cheek/temple surface smoothness (preserve 1-piece shell, visor fit, cam taper, OLED rect, and speaker ring). |
| 🔴 FIX | `Plate10` | `torso_torso_0_back.stl` | PLA | 120.1×163.8×55.3 | 55.92 | 281,678 | Clean up shell cracks/seams & internal micro-void bubbles from inward thickening; verify smooth back exterior. |
| 🔴 FIX | `Plate11` | `upper_arm_R_upper_arm_back.stl` | PLA | 29.6×68.6×40.9 | 7.28 | 115,184 | Verify solid wall thickness, seal seam crack, and clean internal micro-void bubbles. |
| 🔴 FIX | `Plate11` | `upper_arm_L_upper_arm_back.stl` | PLA | 29.6×68.6×40.9 | 7.29 | 112,826 | Verify solid wall thickness and clean internal micro-void bubbles (mirror cleanly with R). |
| 🔴 FIX | `Plate11` | `upper_arm_L_shoulder_roll_front.stl` | PLA | 43.8×67.1×28.2 | 5.43 | 10,184 | Clean up ragged/notched top mating rim and snap seam edges cleanly. |
| 🔴 FIX | `Plate11` | `upper_arm_R_shoulder_roll_front.stl` | PLA | 43.8×67.1×28.2 | 5.44 | 10,286 | Clean up ragged/notched top mating rim and snap seam edges cleanly (mirror with L). |
| 🔴 FIX | `Plate13` | `hip_pitch_L_white_front.stl` | PLA | 54.5×80.9×26.8 | 6.55 | 7,662 | Remove remaining thin cutout extensions/strands and verify clean stepped M3 boss. |
| 🔴 FIX | `Plate13` | `hip_pitch_R_white_front.stl` | PLA | 54.5×80.3×26.6 | 5.96 | 6,046 | Clean circular rim notch, thin strands, and stepped M3 boss cleanly. |
| 🔴 FIX | `Plate13` | `hip_pitch_L_white_back.stl` | PLA | 54.5×78.4×24.7 | 6.66 | 6,148 | Clean shredded inner window strips, thin lips, and minor overhang region. |
| 🔴 FIX | `Plate13` | `hip_pitch_R_white_back.stl` | PLA | 54.5×78.1×24.3 | 6.03 | 6,528 | Clean shredded inner window strips and thin edge lips (mirror cleanly with L). |
| 🔴 FIX | `Plate15` | `thigh_L_white_back.stl` | PLA | 57.0×91.3×29.2 | 11.66 | 14,376 | Smooth and neatly blend the filled upper horizontal slot inside the curved thigh arch. |
| 🔴 FIX | `Plate16` | `thigh_R_white_back.stl` | PLA | 57.0×91.3×29.2 | 11.66 | 14,266 | Smooth and neatly blend the filled upper horizontal slot (mirror cleanly with L). |
| 🔴 FIX | `Plate16` | `shin_R_white_back_pt1.stl` | PLA | 51.0×73.9×30.1 | 7.77 | 5,904 | Clean bottom hook ear & upper seam edge cleanly to match approved L side. |
| 🔴 FIX | `Plate16` | `shin_R_white_back_pt2.stl` | PLA | 43.4×49.2×21.8 | 2.29 | 3,918 | Clean and strengthen torn right horseshoe arch tip to match approved L side. |
| 🔴 FIX | `Plate17` | `pelvis_grey_collar_front.stl` | PLA | 47.8×73.8×36.8 | 5.75 | 6,770 | Remove extra small jagged lower inner tabs/spurs cleanly. |
| 🔴 FIX | `Plate17` | `shoulder_pitch_L_shoulder_front.stl` | PLA | 33.9×49.0×24.2 | 6.45 | 9,016 | Finish blending the 2 plugged cheek slits so outer dome is glass-smooth. |
| 🔴 FIX | `Plate17` | `shoulder_pitch_R_shoulder_front.stl` | PLA | 33.9×49.0×24.2 | 6.45 | 9,044 | Finish blending the 2 plugged cheek slits so outer dome is glass-smooth. |
| 🔴 FIX | `Plate18` | `shin_R_grey_knee_front.stl` | PLA | 30.5×46.9×43.6 | 5.15 | 5,470 | Remove remaining unwanted edge overhangs/tabs cleanly around stepped M3 boss. |
| 🔴 FIX | `Plate18` | `shin_L_grey_knee_front.stl` | PLA | 30.4×46.9×43.6 | 4.75 | 4,750 | Remove remaining unwanted edge overhangs/tabs cleanly around stepped M3 boss. |
| 🔴 FIX | `Plate18` | `forearm_L_grey_cuff_upper.stl` | PLA | 42.0×44.1×20.2 | 3.67 | 5,120 | Clean outer dome seam & verify zero upper-rim slit openings (note: 2 symmetric half-domes). |
| 🔴 FIX | `Plate18` | `forearm_R_grey_cuff_upper.stl` | PLA | 42.0×44.1×20.2 | 3.62 | 4,502 | Clean outer dome seam & verify zero upper-rim slit openings (note: 2 symmetric half-domes). |
| 🔴 FIX | `Plate18` | `forearm_R_grey_cuff_lower.stl` | PLA | 42.0×44.1×20.2 | 3.41 | 3,804 | Clean outer dome slit area & bottom trailing lip cleanly (note: 2 symmetric half-domes). |
| 🔴 FIX | `Plate18` | `forearm_L_grey_cuff_lower.stl` | PLA | 42.0×44.1×20.2 | 3.59 | 4,334 | Clean outer dome slit area & bottom trailing lip cleanly (note: 2 symmetric half-domes). |
| 🔴 FIX | `Plate18` | `shin_R_grey_knee_back.stl` | PLA | 40.2×42.8×33.6 | 5.34 | 3,398 | Remove unwanted trailing flange ribbons/ears and leave clean solid 2.4 mm arch. |
| 🔴 FIX | `Plate18` | `shin_L_grey_knee_back.stl` | PLA | 41.6×42.7×33.6 | 5.35 | 3,356 | Remove unwanted trailing flange ribbons/ears and leave clean solid 2.4 mm arch. |
| 🔴 FIX | `Plate21` | `torso_torso_0_front.stl` | PLA | 120.1×161.5×55.7 | 52.16 | 137,412 | Smooth LED-corner seam notch and clean internal micro-void bubbles from inward thickening. |

---

## 2. Approved Parts — 🟢 96 Parts Marked OK (Green)

All **96** remaining plate objects are marked **`OK` (green)** in [`viewer/parts_manifest.json`](viewer/parts_manifest.json) and [`PARTS_STATUS.json`](PARTS_STATUS.json):

- **`Plate01`** (PETG · 🟢 3/4 OK): `V2_chest_front_brace.stl`, `V2_chest_electronics_tray.stl`, `V2_pelvis_dual_625zz_cradle.stl`
- **`Plate02`** (PETG · 🟢 2/2 OK): `V2_L_ankle_universal_carrier.stl`, `V2_L_knee_universal_carrier.stl`
- **`Plate03`** (PETG · 🟢 2/2 OK): `V2_R_ankle_universal_carrier.stl`, `V2_R_knee_universal_carrier.stl`
- **`Plate04`** (PETG · 🟢 26/26 OK): `V2_L_knee_tongue_hub.stl`, `V2_R_knee_tongue_hub.stl`, `V2_L_shoulder_pitch_hub.stl`, `V2_R_shoulder_pitch_hub.stl`, `V2_L_ankle_crank_leaf.stl`, `V2_R_ankle_crank_leaf.stl`, `V2_L_hip_pitch_output_flange.stl`, `V2_R_hip_pitch_output_flange.stl`, `V2_R_hip_pitch_torque_tube.stl`, `V2_R_hip_pitch_horn_10mm.stl`, `V2_L_hip_pitch_torque_tube.stl`, `V2_L_hip_pitch_horn_10mm.stl`, `V2_L_knee_crank_leaf.stl`, `V2_R_knee_crank_leaf.stl`, `V2_L_knee_horn_10mm.stl`, `V2_R_knee_horn_10mm.stl`, `V2_L_hip_pitch_spacer_sleeve.stl`, `V2_R_hip_pitch_spacer_sleeve.stl`, `V2_L_ankle_relay_arm_in.stl`, `V2_R_ankle_relay_arm_in.stl`, `V2_L_ankle_horn_10mm.stl`, `V2_R_ankle_horn_10mm.stl`, `V2_L_ankle_relay_arm_out.stl`, `V2_R_ankle_relay_arm_out.stl`, `V2_L_ankle_spacer_washer.stl`, `V2_R_ankle_spacer_washer.stl`
- **`Plate05`** (PETG · 🟢 6/6 OK): `V2_L_hip_roll_thigh_cradle.stl`, `V2_R_hip_roll_thigh_cradle.stl`, `V2_L_hip_roll_pelvis_yoke.stl`, `V2_R_hip_roll_pelvis_yoke.stl`, `V2_L_hip_roll_horn_disc.stl`, `V2_R_hip_roll_horn_disc.stl`
- **`Plate06`** (PETG · 🟢 2/2 OK): `V2_L_foot_monolith.stl`, `V2_R_foot_monolith.stl`
- **`Plate07`** (PETG · 🟢 8/10 OK): `V2_L_forearm_spar_beam.stl`, `V2_R_forearm_spar_beam.stl`, `V2_neck_post_core.stl`, `V2_head_esp_rail_bracket.stl`, `V2_L_forearm_shell_bracket_rear.stl`, `V2_R_forearm_shell_bracket_rear.stl`, `V2_L_forearm_shell_bracket_fwd.stl`, `V2_R_forearm_shell_bracket_fwd.stl`
- **`Plate08`** (PETG · 🟢 4/4 OK): `V2_back_battery_cartridge.stl`, `V2_back_battery_bay_frame.stl`, `V2_back_led_diffuser.stl`, `V2_back_dc_jack_bezel.stl`
- **`Plate09`** (PLA · 🟢 1/2 OK): `torso_torso_2_trim.stl`
- **`Plate10`** (PLA · 🟢 3/4 OK): `torso_torso_1_trim_pt3.stl`, `torso_torso_1_trim_pt1.stl`, `torso_torso_1_trim_pt2.stl`
- **`Plate11`** (PLA · 🟢 4/8 OK): `upper_arm_L_shoulder_roll_back.stl`, `upper_arm_R_shoulder_roll_back.stl`, `upper_arm_L_upper_arm_front.stl`, `upper_arm_R_upper_arm_front.stl`
- **`Plate12`** (PLA · 🟢 4/4 OK): `forearm_L_white_lower.stl`, `forearm_R_white_lower.stl`, `forearm_L_white_upper.stl`, `forearm_R_white_upper.stl`
- **`Plate13`** (PLA · 🟢 2/6 OK): `pelvis_white_front.stl`, `pelvis_white_back.stl`
- **`Plate14`** (PLA · 🟢 4/4 OK): `thigh_R_hip_roll_front.stl`, `thigh_L_hip_roll_back.stl`, `thigh_R_hip_roll_back.stl`, `thigh_L_hip_roll_front.stl`
- **`Plate15`** (PLA · 🟢 4/5 OK): `shin_L_white_front.stl`, `thigh_L_white_front.stl`, `shin_L_white_back_pt1.stl`, `shin_L_white_back_pt2.stl`
- **`Plate16`** (PLA · 🟢 2/5 OK): `shin_R_white_front.stl`, `thigh_R_white_front.stl`
- **`Plate17`** (PLA · 🟢 5/8 OK): `pelvis_grey_collar_back.stl`, `hip_pitch_L_grey_cap.stl`, `hip_pitch_R_grey_cap.stl`, `shoulder_pitch_R_shoulder_back.stl`, `shoulder_pitch_L_shoulder_back.stl`
- **`Plate18`** (PLA · 🟢 4/12 OK): `ankle_R_grey_cuff_front.stl`, `ankle_R_grey_cuff_back.stl`, `ankle_L_grey_cuff_front.stl`, `ankle_L_grey_cuff_back.stl`
- **`Plate19`** (PLA · 🟢 8/8 OK): `foot_L_grey_sole_trim.stl`, `foot_R_grey_sole_trim.stl`, `head_visor_front.stl`, `torso_cosmetic_fixed_waist_trim.stl`, `torso_slate_waist_pt2.stl`, `torso_slate_waist_pt3.stl`, `torso_slate_waist_pt1.stl`, `torso_blue_chest_indicator.stl`
- **`Plate20`** (PLA · 🟢 2/2 OK): `foot_L_white_upper.stl`, `foot_R_white_upper.stl`
- **`Plate21`** (PLA): *(all 1 part(s) in this plate are marked 🔴 FIX above)*

---

## 3. Complete 21-Plate Bambu Lab A1 Print Summary (`v133`)

Every `.3mf` plate uses `0.16 mm` layer height (`0.20 mm` first layer), `outer_only` brim, `tree_slim` supports (`0.24 mm` Z-gap, `35°` threshold), `timelapse_type = 0`, and was test-sliced in **Bambu Studio CLI (`--slice 0`)**. Combined master file: **`bambu_a1_plates/Q1_V2_All_21_Plates_Master_BambuA1.3mf`** (`18.61 MiB`).

| Plate | File (`.3mf`) | Mat | Infill/Walls | Objects | Filament | Print Time | CLI Slice | Status |
| :---: | :--- | :---: | :---: | :---: | ---: | :---: | :---: | :--- |
| `Plate01` | `Plate01_V2_Chest_Pelvis_Cage_PETG_4pcs.3mf` | PETG | 60%/5w | 4 | 133.36 g | 8h 27m 31s | ⚠️ Overhang | 🔴 1 FIX · 🟢 3 OK |
| `Plate02` | `Plate02_V2_Left_Leg_Carriers_PETG_2pcs.3mf` | PETG | 60%/5w | 2 | 46.91 g | 3h 31m 30s | ✅ Clean | 🟢 2/2 OK |
| `Plate03` | `Plate03_V2_Right_Leg_Carriers_PETG_2pcs.3mf` | PETG | 60%/5w | 2 | 47.35 g | 3h 33m 50s | ✅ Clean | 🟢 2/2 OK |
| `Plate04` | `Plate04_V2_Horns_Cranks_Tubes_PETG_26pcs.3mf` | PETG | 100%/6w | 26 | 15.22 g | 1h 32m 07s | ✅ Clean | 🟢 26/26 OK |
| `Plate05` | `Plate05_V2_HipRoll_Gimbals_PETG_6pcs.3mf` | PETG | 60%/5w | 6 | 82.41 g | 4h 54m 35s | ✅ Clean | 🟢 6/6 OK |
| `Plate06` | `Plate06_V2_Clean_Feet_PETG_2pcs.3mf` | PETG | 60%/5w | 2 | 78.79 g | 4h 45m 43s | ✅ Clean | 🟢 2/2 OK |
| `Plate07` | `Plate07_V2_UpperBody_Motors_Neck_Forearms_PETG_10pcs.3mf` | PETG | 60%/5w | 10 | 127.18 g | 8h 23m 04s | ⚠️ Overhang | 🔴 2 FIX · 🟢 8 OK |
| `Plate08` | `Plate08_V2_Battery_Cartridge_Trim_PETG_4pcs.3mf` | PETG | 40%/4w | 4 | 51.88 g | 5h 31m 33s | ⚠️ Overhang | 🟢 4/4 OK |
| `Plate09` | `Plate09_Q1_White_Head_Trim_PLA_2pcs.3mf` | PLA | 15%/3w | 2 | 71.74 g | 6h 43m 10s | ✅ Clean | 🔴 1 FIX · 🟢 1 OK |
| `Plate10` | `Plate10_Q1_White_TorsoBack_Trim_PLA_2pcs.3mf` | PLA | 15%/3w | 4 | 105.35 g | 11h 54m 43s | ✅ Clean | 🔴 1 FIX · 🟢 3 OK |
| `Plate11` | `Plate11_Q1_White_UpperArms_PLA_8pcs.3mf` | PLA | 15%/3w | 8 | 80.39 g | 8h 40m 59s | ✅ Clean | 🔴 4 FIX · 🟢 4 OK |
| `Plate12` | `Plate12_Q1_White_Forearms_Fists_PLA_4pcs.3mf` | PLA | 15%/3w | 4 | 96.14 g | 9h 26m 14s | ⚠️ Overhang | 🟢 4/4 OK |
| `Plate13` | `Plate13_Q1_White_Pelvis_HipPitch_PLA_6pcs.3mf` | PLA | 15%/3w | 6 | 80.71 g | 8h 33m 39s | ⚠️ Overhang | 🔴 4 FIX · 🟢 2 OK |
| `Plate14` | `Plate14_Q1_White_HipRoll_Shells_PLA_4pcs.3mf` | PLA | 15%/3w | 4 | 31.18 g | 3h 08m 04s | ✅ Clean | 🟢 4/4 OK |
| `Plate15` | `Plate15_Q1_White_Thighs_Shins_L_PLA_4pcs.3mf` | PLA | 15%/3w | 5 | 86.25 g | 8h 03m 36s | ✅ Clean | 🔴 1 FIX · 🟢 4 OK |
| `Plate16` | `Plate16_Q1_White_Thighs_Shins_R_PLA_4pcs.3mf` | PLA | 15%/3w | 5 | 85.70 g | 8h 06m 42s | ✅ Clean | 🔴 3 FIX · 🟢 2 OK |
| `Plate17` | `Plate17_Q1_Grey_Shoulders_Pelvis_Hips_PLA_8pcs.3mf` | PLA | 15%/3w | 8 | 76.15 g | 7h 38m 22s | ✅ Clean | 🔴 3 FIX · 🟢 5 OK |
| `Plate18` | `Plate18_Q1_Grey_Knees_Ankles_Forearms_PLA_12pcs.3mf` | PLA | 15%/3w | 12 | 67.59 g | 4h 46m 10s | ✅ Clean | 🔴 8 FIX · 🟢 4 OK |
| `Plate19` | `Plate19_Q1_Trim_Waist_Soles_Visor_LED_PLA_6pcs.3mf` | PLA | 20%/3w | 8 | 63.35 g | 3h 41m 44s | ✅ Clean | 🟢 8/8 OK |
| `Plate20` | `Plate20_Q1_White_Feet_Uppers_PLA_2pcs.3mf` | PLA | 15%/3w | 2 | 57.02 g | 4h 19m 36s | ✅ Clean | 🟢 2/2 OK |
| `Plate21` | `Plate21_Q1_White_TorsoFront_PLA_1pc.3mf` | PLA | 15%/3w | 1 | 99.44 g | 10h 26m 30s | ✅ Clean | 🔴 1 FIX · 🟢 0 OK |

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
| `nom_20s` | PASS | 4.57 m | 1.37° | 3.44° | 19.8% | hp 31.9% · kp 21.1% · ap 32.3% (pk 85.8%) |
| `mu_0.40` | PASS | 4.57 m | 1.37° | 3.44° | 19.8% | hp 31.9% · kp 21.1% · ap 32.3% (pk 85.8%) |
| `push_fwd_+4N` | PASS | 4.55 m | 2.34° | 3.42° | 20.1% | hp 31.2% · kp 22.4% · ap 34.1% (pk 100.0%) |
| `push_bwd_-4N` | PASS | 4.53 m | 2.64° | 3.41° | 20.4% | hp 31.5% · kp 23.7% · ap 33.2% (pk 93.3%) |
| `push_lat_+6N` | PASS | 4.49 m | 1.46° | 3.53° | 20.0% | hp 32.5% · kp 21.7% · ap 33.3% (pk 90.8%) |
| `push_lat_-3N` | PASS | 4.54 m | 1.61° | 3.55° | 20.0% | hp 32.1% · kp 21.8% · ap 32.9% (pk 85.8%) |

### Fall Recovery Suite (`V2_NOBOWDEN_SIM_VERIFICATION.json`)
| Scenario | Result | Final Z | Tilt | Time | Avg RMS | Saturation |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| `SUPINE` | PASS | 273.0 mm | 0.21° | 8.3 s | 33.2% | avg 6.2% / max 27.0% |
| `LEFT_SIDE` | PASS | 273.0 mm | 0.21° | 10.9 s | 32.8% | avg 7.1% / max 28.4% |
| `RIGHT_SIDE` | PASS | 273.0 mm | 0.21° | 10.9 s | 32.9% | avg 7.1% / max 28.3% |
| `PRONE_soft` | FAIL | 28.1 mm | 86.09° | 12.8 s | 30.1% | avg 4.0% / max 22.9% |
| `PRONE_firm` | FAIL | 28.1 mm | 86.10° | 12.8 s | 30.6% | avg 4.3% / max 24.0% |

*(Note: `PRONE_soft`/`PRONE_firm` above use the older initial roll sequence; the updated `PRONE V2` keyframe passed 4/4 at baseline and `+10%` as shown in video `20`.)*

### Extra-Weight Headroom Compensated Sweep (`V2_WEIGHT_HEADROOM_COMPENSATED.json`)
| Scenario | Mass | Δ Weight | Walk `18` | 4/4 Falls | Fall Failures |
| :--- | ---: | ---: | :---: | :---: | :--- |
| `BASE_0%` | 3.127 kg | +0.0% | `6/6` (gs=1.0) | `4/4` (rgs=0.55, ags=0.3) | None |
| `+10%_3.44kg` | 3.440 kg | +10.0% | `6/6` (gs=1.15) | `4/4` (rgs=1.05, ags=0.65) | None |
| `+15%_3.60kg` | 3.596 kg | +15.0% | `6/6` (gs=1.15) | `3/4` (rgs=1.8, ags=1.2) | RIGHT_SIDE |
| `+20%_3.75kg` | 3.753 kg | +20.0% | `6/6` (gs=1.35) | `0/4` (rgs=None, ags=None) | ALL |
| `+25%_3.91kg` | 3.909 kg | +25.0% | `6/6` (gs=1.35) | `0/4` (rgs=None, ags=None) | ALL |
| `+30%_4.07kg` | 4.065 kg | +30.0% | `6/6` (gs=1.5) | `0/4` (rgs=None, ags=None) | ALL |
| `+40%_4.38kg` | 4.378 kg | +40.0% | `6/6` (gs=2.0) | `0/4` (rgs=None, ags=None) | ALL |
| `REALISTIC_+690g` | 3.877 kg | +24.0% | `6/6` (gs=1.25) | `0/4` (rgs=None, ags=None) | ALL |
| `TOP_+250g` | 3.377 kg | +8.0% | `6/6` (gs=1.15) | `1/4` (rgs=1.25, ags=0.8) | LEFT_SIDE, RIGHT_SIDE, PRONE_V2 |
| `LEGS_+360g` | 3.487 kg | +11.5% | `6/6` (gs=1.35) | `3/4` (rgs=0.55, ags=0.3) | PRONE_V2 |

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
├── V2_SPEC.md                             # Reconciled v133 spec & torso overlap audit (historical 6-plate note)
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

- **Torso overlap reconciliation (`v133`, exact `manifold3d` check — details in [`V2_SPEC.md`](V2_SPEC.md#1-reconciled-torso--battery-bay-overlap-audit-v133-glb-vs-older-flag)):** The older `1,029.6 mm³` `V1__mount_back_battery_bay_frame` vs spine flag is **resolved** (`V2_back_battery_bay_frame` ^ `V2_chest_spine_backbone` = **`0.0000 mm³`**, `0.041 mm` min gap). Remaining minor items to fix with the 🔴 `Plate01` / `Plate21` updates: `top_L/R` battery-bay M3 pilot bores filled in (`35.25/35.25 mm³`), `side_L_hi/lo` sleeves partially clipped (`16.08/35.25 mm³`), `10.08 mm³` cartridge bottom-lip contact, `2.44 mm³` `front_brace ^ spine` strip, and `56.56 mm³` `V2_chest_front_brace ^ torso_torso_0_front`.
- **Artifact revision note:** `Q1_V2_NoBowden_Hardware.step` (`15.29 MB`, `2026-12-30`) is the pre-`v131`/`v133` B-Rep baseline (`spine+cradles = 35.29 cm³` vs `v133` `41.37 cm³`), and `Q1_V2_Complete_Assembly_Guide.pdf` holds `v131` renders.

1. Finish refining the **29 red-marked parts** listed in Section 1 and re-slice affected plates (`rc=0`).
2. Bench-test one **DEAO 20kg** at `6.5–6.8 V` for real torque, backlash, and caliper-check height/ear thickness before ordering all 4.
3. Verify all 3 power rails (`2S LiPo`, `6.5–6.8 V ≥12 A` buck, `6.0 V ≥10 A` buck) under load.
4. Cut/bend `Ø2.0 mm` stainless bicycle spokes (`54.59`, `31.47`, `43.72`, `35.11 mm` C-to-C) + `Ø3.0 mm` steel rod (`94.34 mm` for `R_hip`) and verify smooth manual full-sweep travel before powering servos.
5. Dry-fit `PETG` tolerances against real `FT7125M`, `DEAO 20kg`, `14× 625ZZ`, `4× 623ZZ`, `Ø5 mm` steel axles, and `M3×5×4` heat-set inserts before setting `fabrication_ready: true` or starting RL training.

## 10. Full V2 Inspection Archive

To keep the repository self-contained for full V2 inspection while excluding V1 assets and superseded STL archives, the following folders are also included:

- **`05_V2_FT7125M_StandUp/`** — Complete FT7125M stand-up, fall-recovery, and locomotion development suite:
  - `106` root scripts, MuJoCo XMLs (`meshdir` rewritten to `../sim_meshes` inside this repo), test result JSONs (including `WALK18_FINAL_RESULT.json`, `SUPINE19_SOFT_RESULT.json`, `FINAL_4OF4_VERIFIED.json`), and diagnostic PNG keyframe strips (`diag_prone_best.png`, `natural_walk_strip.png`, `prone_cases_ABC_strip.png`, `sit_strip.png`, `supine_final_strip.png`, `try_all_strip.png`, `v2_standup_keyframes.png`).
  - `videos/` — All **22 MP4 recordings** (`01` through `19` plus full compilation recordings `Q1_V2_ALL_FALLS_STANDUP_PASS_RECORDING.mp4`, `Q1_V2_Prone_StandUp_Test_Recording.mp4`, `Q1_V2_WALKING_TEST_RECORDING.mp4`).
- **`cad_scripts_v133/`** — Exact `v133` CAD/STL repair, Plate18 re-spacing, VTK sheet rendering, manifest builder, PDF assembly guide builder, and status/README generator scripts (`9` scripts).
- **Intentionally excluded (kept clean):** V1 directories (`02_CAD_And_Simulation/`, `03_Printable_STLs_Bambu_A1/`, `04_3D_Assembly_Viewer/`, `Q1 ROBOT LEG TEST PRINT/`), `153` superseded/legacy STL dumps (`_superseded_*`, old unused `v108`–`v124` shells), `__pycache__/`, and `concat_*.txt` helper files.
