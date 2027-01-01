# Q1 V2 No-Bowden Specification (`v133` — Reconciled with `README.md`)

- **Exterior reference:** Exact `593.15 mm` stock Q1 shell (`196.84 × 211.61 × 593.10 mm` verified in `v133`; source of truth `01_Reference_Models/Q1_594mm_Stock_Shell.3mf` in the main workspace).
- **Status:** `fabrication_ready: false` (**RL training paused** until the `29` red-marked parts are refined and physical bench dry-fit checks pass).
- **Active revision:** **`v133`** — **21 Bambu Lab A1 plates**, **119 unique active STLs** (`56` PETG mechanical + `63` PLA exterior shells), **125 plate objects** (**96 OK / green · 29 FIX / red**), **`1,584.11 g`** (`583.10 g` PETG + `1,001.01 g` PLA), **`136h 09m 22s`** (`V2_SLICE_RESULTS.json`, `all_ok: true`, `5` minor overhang notices).
- **Canonical live build & plate tables:** See [`README.md`](README.md) and [`PARTS_STATUS.json`](PARTS_STATUS.json). *(This document reconciles the earlier `2026-12-30` 6-plate mechanical-only draft below against `v133`.)*

---

## 1. Reconciled Torso & Battery-Bay Overlap Audit (`v133` GLB/STL vs Older Flag)

Earlier versions of this file flagged a **`1,029.6 mm³` overlap** between `V1__mount_back_battery_bay_frame` and `V2_chest_spine_backbone` (`X[-43.2..-28.4], Z[367.4..450.9]`).

Re-running an exact **`manifold3d` boolean intersection** directly against the current **`v133` assembled scene** (`viewer/q1_v2_nobowden.glb`, verified status-checked with `Error.NoError` — zero `merge_vertices()` distortion) gives:

| Part Pair (`v133` Assembled GLB) | Exact Overlap (`mm³`) | Status / Notes |
| :--- | :---: | :--- |
| **`V2_back_battery_bay_frame` ^ `V2_chest_spine_backbone`** | **`0.0000`** | **RESOLVED** — old `V1__mount_back_battery_bay_frame` removed & replaced by `V2_back_battery_bay_frame` (`Plate08`, `6.94 cm³`). Min sampled surface gap: **`0.041 mm`** at CAD `(-31.62, 15.04, 399.91)` vs `(-31.62, 15.00, 399.92)`. |
| `V2_back_battery_bay_frame` ^ `V2_back_battery_cartridge` | `0.0000` | Clean |
| `V2_back_battery_bay_frame` ^ `V2_chest_electronics_tray` | `0.0000` | Clean |
| `V2_back_battery_bay_frame` ^ `V2_L/R_upper_motor_unit` | `0.0000` / `0.0000` | Clean |
| `V2_back_battery_bay_frame` ^ `V2_L/R_hip_pitch_FT7125M_ref` | `0.0000` / `0.0000` | Clean |
| `V2_back_battery_bay_frame` ^ `torso_torso_0_back` | `0.0000` | Clean |
| `V2_back_battery_cartridge` ^ `torso_torso_0_back` | `0.0000` | Clean |
| `V2_L/R_upper_motor_unit` ^ `V2_chest_spine_backbone` | `0.0000` / `0.0000` | Clean |
| `V2_L/R_hip_pitch_FT7125M_ref` ^ `V2_L/R_upper_motor_unit` | `0.0000` / `0.0000` | Clean |
| `V2_chest_electronics_tray` ^ `V2_chest_spine_backbone` | `0.0000` | Clean |
| `V2_chest_electronics_tray` ^ `torso_torso_0_front` | `0.0000` | Clean |
| `V2_chest_spine_backbone` ^ `torso_torso_0_back` / `front` | `0.0000` / `0.0000` | Clean |
| **`V2_pelvis_dual_625zz_cradle` ^ `V2_chest_spine_backbone`** | `0.0442` | Negligible coplanar micro-touch (`CAD Z[296.0..315.3]`) |
| **`V2_chest_front_brace` ^ `V2_chest_spine_backbone`** | **`2.4392`** | Minor `0.20 mm` strip (`CAD X[27.20..27.40] Y[-15.40..12.00] Z[344.0..398.3]`) |
| **`V2_back_battery_cartridge` ^ `V2_chest_spine_backbone`** | **`10.0788`** | **OPEN (minor lip)** — `2` comps at `CAD X[-32.10..-31.59] Y[-15.00..15.00] Z[384.06..385.39]` |
| **`V2_chest_front_brace` ^ `torso_torso_0_front`** | **`56.5628`** | **OPEN** — `10` comps at `CAD X[26.91..30.80] Y[-15.15..15.10] Z[348.30..355.11]` (both `Plate01` & `Plate21` remain 🔴 `FIX`) |

### New Open Fastener Finding on `Plate01` (`V2_chest_spine_backbone.stl` — 🔴 `FIX`)
Checking the `4×` `M3×5×4` battery-bay-to-spine heat-set insert reference solids (`35.25 mm³` each) against `v133` `V2_chest_spine_backbone`:
- **`V2_ref_bay_spine_insert_side_L_hi`** (`CAD -26.50, 12.55, 408.00`) & **`side_L_lo`** (`-26.50, 12.55, 393.00`): **`16.08 / 35.25 mm³`** overlapping the spine (pocketed/partial sleeve — needs clean re-bore before printing `Plate01`).
- **`V2_ref_bay_spine_insert_top_L`** (`CAD -29.75, 10.50, 417.50`) & **`top_R`** (`-29.75, -17.00, 417.50`): **`35.25 / 35.25 mm³`** solid inside the spine (plus `V2_spine_top_hole_top_L/R` = `2.21 / 2.21 mm³` solid — pilot bores were filled back in by the `v133` rear-bar tie patch in `fix_v133_petg.py`).
- **Note on `FT7125M` ref mesh check:** `V2_L/R_hip_pitch_FT7125M_ref` are non-watertight reference shells; after hole-filling, `manifold3d` reports `-1.89` / `-0.02 mm³` winding-sign artifacts (pocket was explicitly subtracted in `fix_v133_petg.py`, still verify physically against real `FT7125M` servo cases).

### Artifact Revision Drift to Keep in Mind
- **`Q1_V2_NoBowden_Hardware.step`** (`15.29 MB`, `2026-12-30 15:07`, `107` solids; `spine + L/R cradles = 35.29 cm³`) is the **pre-`v131`/`v133` B-Rep mechanical baseline**, not the rebuilt `v133` `V2_chest_spine_backbone.stl` (`41.37 cm³`). Use the `printable_stls/`, `printable_stls_shells/`, and `bambu_a1_plates/` artifacts (and `viewer/q1_v2_nobowden.glb`) for the current `v133` geometry.
- **`Q1_V2_Complete_Assembly_Guide.pdf`** (`10.14 MB`, 18 pages) still contains `v131` renders.

---

## 2. Approved V2 Drivetrain (`14 DOF`, ₹6,596 high-torque subtotal, ZERO leg Bowdens, ZERO leg gears)

| Joint (×2) | Motor | Cost (pair) | Bearings & Axle | Low-Cost Pushrod (`1:1`, Z-Bend Ends) | Voltage rail | Verified `Walk 18` / `4/4 Falls` |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **`hip_pitch`** (`-97°..+46°` 4-bar) | **`2× FT7125M`** (`25 kg·cm @ 7.4V`) | `~₹3,000` | Monolithic `V2_pelvis_dual_625zz_cradle` (`4× 625ZZ`, `Y_in=14.0` → `Y_out=30.5 mm`, closed-box bottom U-arch) + split spacer sleeve & 4-bolt output flange (`v131`) + closed 4-post chest/waist roll cage | `L_hip` `54.59 mm`: **`Ø2.0 mm` bicycle spoke** (`SF=2.12×`) · `R_hip` `94.34 mm`: **`Ø3.0 mm` steel rod** (`SF=3.60×`*) | `2S LiPo` (`7.4–8.4 V` direct) | `hp 31.9%` / `4/4` PASS |
| **`knee_pitch`** (`-2°..+130°`) | **`2× DEAO 20kg`** (`20 kg·cm @ 6.8V`) | **`₹1,798`** *(Tomson)* | **`4× 625ZZ`** (`5×16×5`) dual-sided saddle, `Ø5 mm` steel axles, split crank arm + tongue hub (`v131`) | `31.47 mm`: **`Ø2.0 mm` stainless bicycle spoke** (`SF=7.58×`, `+1.88 mm` raw shell margin) | **`6.5–6.8 V` ≥12 A UBEC** *(NOT `8.4 V`!)* | `kp 21.1%` / `4/4` PASS |
| **`ankle_pitch`** (`-55°..+23°`) | **`2× DEAO 20kg`** (`20 kg·cm @ 6.8V`) | **`₹1,798`** *(Tomson)* | **`4× 625ZZ`** (`5×16×5`) main joint (`Ø5 mm` axles) + **`4× 623ZZ`** (`3×10×4`) internal torsion relay (`Z=70.5`, `ay0=42.3`) + `1.43 mm` spacer washer | Stg1 `43.72 mm` (`r=5.5 @ 145°`, `SF=2.28×`, `+0.17 mm` inside `shin_L` @ `-55°`) · Stg2 `35.11 mm` (`r=6.5 @ 180°`, `SF=4.17×`, `+5.67 mm` raw shell margin): **`Ø2.0 mm` bicycle spokes** | **`6.5–6.8 V` ≥12 A UBEC** *(NOT `8.4 V`!)* | `ap 32.3%` / `4/4` PASS |
| **`hip_roll`** (`-5.0°..+8.5°` safe) | `2× MG996R` *(or drop-in `DEAO 20kg`)* | existing *(₹0)* | V2 coaxial gimbal (`2× 625ZZ` rear idlers + `Ø5 mm` steel stubs + `25T` front horn discs + solid pelvis yokes bolted to `hip_pitch` 4-bolt flanges) | Direct `1:1` coaxial | `6.0 V` ≥10 A UBEC | `avgRoll 3.4–3.6°` PASS |
| **`shoulder_pitch`** | `2× 270° MG996R/DS3218` drop-in | drop-in | Direct | Direct | `6.0 V` ≥10 A UBEC | `207.8°` stand-up reach |
| **`shoulder_roll`** | `2× MG996R` | existing | Direct | Direct (`fixed 14°` walk) | `6.0 V` ≥10 A UBEC | `5.4%` RMS |
| **`elbow_pitch`** | `2× MG996R` | existing | V1 drum | Steel-lined coil Bowden upgrade (`113 N` stand-up, `15 N` walk) | `6.0 V` ≥10 A UBEC | `7.0%` RMS |

*\*`R_hip` uses `Ø3.0 mm` steel rod (`SF = 3.60×`, `882 N` Euler buckling) because a bare `94.3 mm` `Ø2.0 mm` spoke buckles at `174 N` (`SF = 0.71×`) under `245 N` `FT7125M` stall load.*

- **Total Bearings:** `14× 625ZZ` (`5×16×5 mm`) + `4× 623ZZ` (`3×10×4 mm`).
- **Uncut `54.5 mm` factory mounting ears (`4× M3` per servo):** All `8` leg servo cradles retain real uncut `54.5 mm` ears (`49.5 × 10.0 mm` pattern).
- **Power warning:** Never connect `DEAO 20kg` (`4.8–6.8 V`) or `MG996R` (`6.0 V`) directly to a charged `2S LiPo` (`8.4 V`). Only `FT7125M` runs directly on `2S LiPo`.
- **Tomson Electronics `DEAO 20kg` link:** https://www.tomsonelectronics.com/products/deao-20kg-high-torque-digital-servo?_pos=3&_sid=a76beec8e&_ss=r

---

## 3. Current `v133` Bambu Lab A1 Plates (21 Plates · 119 Unique STLs · 125 Objects)

All 21 plates sliced cleanly in Bambu Studio CLI (`V2_SLICE_RESULTS.json`, `all_ok: true`, `0.16 mm` layers, `outer_only` brim, `tree_slim` supports, `timelapse_type = 0`). Combined master: `bambu_a1_plates/Q1_V2_All_21_Plates_Master_BambuA1.3mf` (`18.61 MiB`).

- **PETG (`Plate01`–`Plate08`, `56` unique mechanical STLs):** **`583.10 g`**, **`40h 39m 53s`** *(overhang notices on `Plate01`, `Plate07`, `Plate08`)*.
- **PLA (`Plate09`–`Plate21`, `63` unique Q1 exterior shells → `69` plate objects):** **`1,001.01 g`**, **`95h 29m 29s`** *(overhang notices on `Plate12`, `Plate13`)*.
- **Combined total:** **`1,584.11 g`**, **`136h 09m 22s`** · **🟢 `96` OK / 🔴 `29` FIX** (see full per-plate table in [`README.md`](README.md#3-complete-21-plate-bambu-lab-a1-print-summary-v133)).

### Simulation Verification Summary (`Q1_V2_NoBowden.xml`, `3.127 kg`, `nq=21, nv=20, nu=14`)
- `reference_videos/18_WALK_V2_SOFT_2.2x_FINAL.mp4` (`1.98 MiB`): `6/6` PASS (`4.57 m`, `pitch std = 1.37–1.53°`, `avgRMS = 19.0–19.8%`, `0.0%` overload, `0` hits).
- `reference_videos/19_SUPINE_SOFT_RECOVERY.mp4` (`0.82 MiB`): PASS (`273.1 mm / 0.21°`, `avgRMS = 31.8%`, `maxSat = 29.5%`).
- `reference_videos/20_ALL4_FALL_RECOVERY_PLUS10PCT_3.44kg.mp4` (`0.96 MiB`): **4/4** falls PASS at **`+10%` (`3.44 kg`)** (`272.9 mm`, `0.33–0.35°`, worst RMS `41.4%`, max sat `53.3%`).
- `reference_videos/21_SUPINE_WEIGHT_COMPARE_0_vs_10_vs_20.mp4` (`0.65 MiB`): `+0%` PASS · `+10%` PASS · `+20%` FAIL (CoM/timing, `34.6%` sat).

---

## 4. Historical Baseline (`2026-12-30`, Pre-Shell 6-Plate Mechanical Draft)

Kept strictly for traceability of the original B-Rep kinematics and swept-clearance math (`Q1_V2_NoBowden_Hardware.step`, `107` solids, `33` STLs across 6 PETG plates = `375.45 g`, `23h 45m 23s`). Superseded by the `v133` 21-plate build above:
- **Swept 3D clearances (no ConvexHull):** `hip_pitch` `-97°..+46°` (`0.000 mm³`), `hip_roll` `-5°..+8.5°` (`0.000 mm³`), `ankle_pitch` `-55°..+23°` (`0.000 mm³`), `ankle_carrier` vs `knee_carrier` `-2°..+114°` (`0.000 mm³`; `0.14 mm³` @ `+115°`, `24.34 mm³` corner graze only @ `+130°`).
- **Original raw-shell margins:** `pelvis_dual_625zz_cradle` `+3.27 / +2.37 mm`, `spine_backbone` `+1.92 / +12.72 mm`, `front_brace` `+0.81 / +15.91 mm`, `L_hip_pitch_cradle` `+0.45 / +12.16 mm`, `R_hip_pitch_cradle` `+14.61 / +24.89 mm`, `pelvis_yoke` `+0.80 / +5.72 mm`, `thigh_cradle` `+5.16 / +7.56 mm`, `L_knee_carrier` `+8.38 / +9.57 mm`, `L_ankle_carrier` `+3.35 / +9.18 mm`, `V2_L_foot_monolith` `+7.03 / +5.14 mm`.
- **Full-sweep ankle raw-shell clearance:** `V2_L_ankle_spoke_rod_1` `+0.17 mm` @ `-55°`, `relay_arm_out` `+1.27 mm` @ `-55°`, `horn_10mm` `+5.12 mm` @ `-45°`, `DEAO_ref` `-0.23 mm` static at front-bottom corner `(X=8.8, Z=84.0)`.
- **Original outer-shell `M3×5×4` inserts:** `30/30` (`17/17` unique) at `100.3/100.3 mm³` full 360° sleeve (5 shifted insert coordinates: `hip_pitch_2 (15.6, 72.0, 275.5)`, `thigh_1 (-14.7, 73.1, 202.0)`, `shin_0 (13.8, 76.1, 94.0)`, `shin_3 (-14.2, 69.5, 128.8)`, `foot_0 (16.5, 67.9, 31.5)`).
- **Superseded open item:** `V1__mount_back_battery_bay_frame` vs `V2_chest_spine_backbone` (`1,029.6 mm³`) — replaced by `V2_back_battery_bay_frame` (`0.0000 mm³` in `v133`; see §1 above for the remaining minor `v133` items).

---

## 5. Physical Bench Gates Before `fabrication_ready: true` / RL Training

1. Resolve the **29 red-marked parts** (especially `Plate01` `V2_chest_spine_backbone.stl`: restore the `top_L/R` pilot bores, open the `side_L_hi/lo` M3 insert sleeves, trim the `10.08 mm³` cartridge lip, and clear the `56.56 mm³` `V2_chest_front_brace ^ torso_torso_0_front` overlap on `Plate21`).
2. Bench-test **one `DEAO 20kg`** at `6.5–6.8 V` for real torque, backlash, and caliper-verify base-to-flange height (`40.5–42.0 mm`) & ear thickness (`2.7 mm`) before buying all 4.
3. Verify all 3 power rails (`2S LiPo`, `6.5–6.8 V ≥12 A` buck, `6.0 V ≥10 A` buck) under load.
4. Cut/bend `4× Ø2.0 mm` stainless bicycle rim spokes (`54.59`, `31.47`, `43.72`, `35.11 mm` C-to-C) + `1× Ø3.0 mm` steel rod (`94.34 mm` for `R_hip`) with tight 90° Z-bends; check zero binding across full manual sweep before powering servos.
5. Test-fit printed `PETG` tolerances against real `FT7125M`, `DEAO 20kg`, `14× 625ZZ`, `4× 623ZZ`, `Ø5 mm` steel axles, and `4× M3` ear bolts per servo, and dry-fit the **3-point locked `V2_L/R_foot_monolith`** (`Plate06`, no drilling required) before final assembly or RL training.
