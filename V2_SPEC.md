# Q1 V2 No-Bowden Specification (`06_Q1_V2_NoBowden_CAD`)

- **Exterior reference:** Exact `593.15 mm` stock Q1 shell (`01_Reference_Models/Q1_594mm_Stock_Shell.3mf`).
- **Status:** `fabrication_ready: false` (physical bench checks and RL training wait until hardware tests pass).
- **V1 safety:** `02_CAD_And_Simulation/`, `Q1 ROBOT LEG TEST PRINT/`, `04_3D_Assembly_Viewer/`, and `05_V2_FT7125M_StandUp/` remain untouched.
- **Kept reference videos:**
  - `reference_videos/18_WALK_V2_SOFT_2.2x_FINAL.mp4` (`1.98 MiB`, `pitch std = 1.53°`, `avgRMS = 19.0%`, `0.0%` overload, `0` hits)
  - `reference_videos/19_SUPINE_SOFT_RECOVERY.mp4` (`0.82 MiB`, `273.1 mm / 0.21°`, `avgRMS = 31.8%`, `maxSat = 29.5%`)

## Approved V2 Drivetrain (`14 DOF`, ₹6,596 high-torque subtotal, ZERO leg Bowdens, ZERO leg gears)
| Joint (×2) | Motor | Cost (pair) | Bearings & Axle | Low-Cost Pushrod (`1:1`, Z-Bend Ends) | Voltage rail | Verified `Walk 18` / `4/4 Falls` |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **`hip_pitch`** (`-97°..+46°` 4-bar) | **`2× FT7125M`** (`25 kg·cm @ 7.4V`) | `~₹3,000` | **Monolithic `V2_pelvis_dual_625zz_cradle`** (`4× 625ZZ`, **wide-stance `Y_in=14.0` → `Y_out=30.5 mm`, `2.2×` bearing span**, closed-box bottom U-arch) + **closed 4-post chest/waist roll cage** (rear spine + twin front waist pillars + bolt-on `V2_chest_front_brace`) | `L_hip` `54.59 mm`: **`Ø2.0 mm` bicycle spoke** (`SF=2.12×`) · `R_hip` `94.34 mm`: **`Ø3.0 mm` steel rod** (`SF=3.60×`*) | `2S LiPo` (`7.4–8.4 V` direct) | `hp 31.9%` / `4/4` PASS |
| **`knee_pitch`** (`-2°..+130°`) | **`2× DEAO 20kg`** (`20 kg·cm @ 6.8V`) | **`₹1,798`** *(Tomson)* | **`4× 625ZZ`** (`5×16×5`) dual-sided saddle, `Ø5 mm` steel axles | `31.47 mm`: **`Ø2.0 mm` stainless bicycle spoke** (`SF=7.58×`, `+1.88 mm` raw shell margin) | **`6.5–6.8 V` ≥12 A UBEC** *(NOT `8.4 V`!)* | `kp 21.1%` / `4/4` PASS |
| **`ankle_pitch`** (`-55°..+23°`) | **`2× DEAO 20kg`** (`20 kg·cm @ 6.8V`) | **`₹1,798`** *(Tomson)* | **`4× 625ZZ`** (`5×16×5`) main joint (`Ø5 mm` axles) + **`4× 623ZZ`** (`3×10×4`) compact internal torsion relay (`Z=70.5`, `ay0=42.3`) | Stg1 `43.72 mm` (`r=5.5 @ 145°`, `SF=2.28×`, **`+0.17 mm` inside `shin_L` even at `-55°`!**) · Stg2 `35.11 mm` (`r=6.5 @ 180°`, `SF=4.17×`, `+5.67 mm` raw shell margin): **`Ø2.0 mm` bicycle spokes** | **`6.5–6.8 V` ≥12 A UBEC** *(NOT `8.4 V`!)* | `ap 32.3%` / `4/4` PASS |
| **`hip_roll`** (`-5.0°..+8.5°` safe) | `2× MG996R` *(or drop-in `DEAO 20kg`)* | existing *(₹0)* | **Brand-new V2 coaxial gimbal** (`2× 625ZZ` rear idlers + `Ø5 mm` steel stubs + `25T` front horn discs + solid pelvis yokes bolted directly to `hip_pitch` 4-bolt flanges — **ZERO old V1 `hip_roll_bridge_monolith` / Bowden coupler!**) | Direct `1:1` coaxial | `6.0 V` ≥10 A UBEC | `avgRoll 3.4–3.6°` PASS |
| **`shoulder_pitch`** | `2× 270° MG996R/DS3218` drop-in | drop-in | Direct | Direct | `6.0 V` ≥10 A UBEC | `207.8°` stand-up reach |
| **`shoulder_roll`** | `2× MG996R` | existing | Direct | Direct (`fixed 14°` walk) | `6.0 V` ≥10 A UBEC | `5.4%` RMS |
| **`elbow_pitch`** | `2× MG996R` | existing | V1 drum | Steel-lined coil Bowden upgrade (`113 N` stand-up, `15 N` walk) | `6.0 V` ≥10 A UBEC | `7.0%` RMS |

*\*Why `R_hip` uses `Ø3.0 mm` hardware steel rod instead of a `Ø2.0 mm` bicycle spoke:* Under max `FT7125M` stall (`2.45 Nm / 10 mm = 245 N`), Euler buckling for a `94.3 mm` bare `Ø2.0 mm` spoke is `174 N` (`SF = 0.71×` — buckles!). A `Ø3.0 mm` mild/stainless hardware steel rod (`~₹15–₹20`) gives `882 N` (`SF = 3.60×`). The other 4 shorter rods (`31.5–54.6 mm`) all clear `2.12×–7.58×` SF on standard `Ø2.0 mm` stainless bicycle rim spokes (`~₹5–₹10` each), cutting pushrod hardware from `₹800+` (ball-link rod-ends) down to `~₹50–₹80` total!

- **Why the ankle torsion relay keeps `4× 623ZZ`:** The `16 mm` OD `625ZZ` cannot fit the `12 mm` vertical pocket between the `DEAO` servo base (`Z = 84`) and the narrow shin waist (`Z = 60`). All 3 load-bearing main joints (`hip_pitch`, `knee_pitch`, `ankle_pitch`) plus both `hip_roll` rear idlers use **`14× 625ZZ`** (`5×16×5 mm`).
- **Elbow Bowden couplers kept on upper back:** `L/R_elbow_pitch_bowden_*` on the upper torso belong to the arm elbows (not `hip_pitch`). The old `hip_pitch` Bowden cable coupler (`mount_L/R_hip_saddle_bowden_stop` inside V1 `L/R_hip_roll_bridge_monolith`) and all `20` V1 `hip_roll` solids have been completely removed and replaced by V2 geometry.
- **Tomson Electronics `DEAO 20kg` link:** https://www.tomsonelectronics.com/products/deao-20kg-high-torque-digital-servo?_pos=3&_sid=a76beec8e&_ss=r
- **Uncut `54.5 mm` factory mounting ears (`4× M3` per servo):** ALL `8` leg servo cradles (`2× FT7125M` chest, `2× MG996R/DEAO` hip_roll, `2× DEAO 20kg` knee, `2× DEAO 20kg` ankle) now retain the **real uncut `54.5 mm` factory plastic ears** bolting straight down into solid PETG screw ledges (`49.5 × 10.0 mm` hole pattern, `z = -15.2..-12.5 mm` from spline) — **zero ear cutting**, zero cross-holes through the aluminum servo case.
- **Power warning:** Never connect `DEAO 20kg` (`4.8–6.8 V`) or `MG996R` (`6.0 V`) directly to a charged `2S LiPo` (`8.4 V`). Run `2× FT7125M` on `2S LiPo` direct, `4× DEAO 20kg` on `6.5–6.8 V` ≥12 A buck UBEC, and `8× MG996R` on `6.0 V` ≥10 A buck UBEC.

## Verified Digital Gates (Uncut `54.5 mm` Factory-Ear Cradles + `625ZZ` + Spokes + V2 `hip_roll` Gimbal)
- **STEP assembly:** `Q1_V2_NoBowden_Hardware.step` (`16,032.0 KB`, `107` solids) — **`60/60` checked solids `sol=1, val=1, OK`**, **dead-center `Ø5 mm` ankle-shaft `V2_L/R_foot_monolith` (`39.1 cm³`)**, **ALL `30/30` stock Q1 outer-shell `M3×5×4` brass heat-set inserts verified at `100.0%` full 360° PETG sleeve (`100.3/100.3 mm³`, `inner=[]`, `sleeve=[]`, `BAD INSERTS: []`) in rigid flat-sided gusseted solid-web flange brackets (ZERO round pipe stalks!)**:
  - `V2_pelvis_dual_625zz_cradle` (`4`): tapered front/rear center fins (`XZ` polygons, `Y[-3..+3]`) + flush floor/rear pads.
  - `V2_L/R_hip_roll_pelvis_yoke` (`6`): solid vertical medial drop-tab flanges + integrated lateral front arch pad.
  - `V2_L/R_knee_universal_carrier` (`4`): solid tapered triangular `XY` side-bracket gussets.
  - `V2_L/R_ankle_universal_carrier` (`8`): solid lateral buttress flange + **structural horizontal twin-strut cross-bridge shelf (`Z=51.2..58.8`)** + front-top triangular fin + integrated rear-top pad.
  - `V2_L/R_foot_monolith` (`8`): sculpted front-lateral fin (`r ≥ 10.8 mm` pocket clearance) + tapered rear-lateral buttress fin + **monolithic central heel counter fin** housing both rear `M3` inserts!
  - Plus **`32/32` unobstructed uncut-ear servo screw access (`BLOCKED = []`)**, **zero V1 `hip_roll` leftovers or old `hip_pitch` Bowden coupler**!
- **L/R & Internal interference:** L/R = **`0.000 mm³`** | Internal servo/bearing/axle/carrier/spine/front-brace/cradle/gimbal clearances = **`0.000 mm³`**.
- **Swept 3D collisions:**
  - `hip_pitch` (`-97°..+46°` rods, torque tubes, AND `V2_L_hip_roll_pelvis_yoke` vs spine & monolithic `V2_pelvis_dual_625zz_cradle`) = **`0.000 mm³`**!
  - `hip_roll` (`-5°..+8.5°` new `thigh_cradle` + `servo` + `idler` vs `pelvis_yoke` + `horn_disc`) = **`0.000 mm³`**!
  - `ankle_pitch` (`-55°..+23°` clean `V2_L_foot_monolith` vs `ankle_carrier` & `625ZZ`) = **`0.000 mm³`**!
  - `ankle_carrier` vs `knee_carrier` (`-2°..+114°`) = **`0.000 mm³`** (`0.14 mm³` at `+115°` and `24.34 mm³` pre-existing corner graze on `shin_clevis_L` only at extreme `+130°` tuck; `DEAO` vs `kc` = `0.000 mm³`).
- **Raw-shell margins (NO ConvexHull):**
  - Chest/Pelvis: `V2_pelvis_dual_625zz_cradle` **`+3.27 mm X / +2.37 mm Y`**, `V2_chest_spine_backbone` **`+1.92 mm X / +12.72 mm Y`**, `V2_chest_front_brace` **`+0.81 mm X / +15.91 mm Y`**, `V2_L_hip_pitch_cradle` **`+0.45 mm X / +12.16 mm Y`**, `V2_R_hip_pitch_cradle` **`+14.61 mm X / +24.89 mm Y`**, `L_FT7125M` **`+1.65 mm X / +6.17 mm Y`**, `R_FT7125M` **`+15.81 mm X / +9.00 mm Y`**.
  - Hip Roll: `pelvis_yoke` **`+0.80 mm X / +5.72 mm Y`**, `thigh_cradle` **`+5.16 mm X / +7.56 mm Y`**, `horn_disc` **`+7.43 mm X / +15.12 mm Y`**, `625ZZ` **`+1.05 mm X / +17.18 mm Y`**, `servo_ref` **`+6.76 mm X / +9.06 mm Y`**.
  - Knee/Ankle: `L_knee_carrier` **`+8.38 mm X / +9.57 mm Y`**, `L_knee_DEAO` **`+10.87 mm X / +2.18 mm Y`**, `L_ankle_carrier` **`+3.35 mm X / +9.18 mm Y`**, `L_ankle_DEAO` **`+12.13 mm X / +1.98 mm Y`**.
- **Retained V1 & electronics check (honest open item!):** `PCA9685` & `UBEC` vs `V2_chest_front_brace` = **`0 mm³`**, `V1__mount_chest_electronics_tray` vs `V2_chest_front_brace` = **`0 mm³`**, `L_elbow_pitch_*` = **`0.000 mm³`**.
  - **Open torso overlap to clear before printing `Plate01`:** `V1__mount_back_battery_bay_frame` (`X[-43.2..-28.4], Z[367.4..450.9]`) overlaps `V2_chest_spine_backbone` (`X[-32.1..-29.6], Z[355.5..414.0]`) by **`1,029.6 mm³`** (~`3.7 mm` on the rear spine face). Verify real `2S LiPo` pack thickness & trim/offset the spine or battery bay before printing `Plate01`.
  - **Stock `L/R_foot_monolith` replaced by rigid center-shaft `V2_L/R_foot_monolith` (Plate 06):** Zero hand drilling, zero round pipes, `0.000 mm³` swept `-55°..+23°`, raw shell margins `+7.03 mm X / +5.14 mm Y`.
- **Outer-shell `M3` heat-set inserts (360° sleeve verified!):** **`30/30` (`17/17` unique) at `100.3/100.3 mm³` (`100.0%` full 360° PETG sleeve, `inner=[]`, `sleeve=[]`, `BAD INSERTS: []`)** — zero eaten/half-cut collars, zero floating V1 `brass_*` or `cover_screw_*`. To clear internal servos/bearings/sweeps cleanly with zero exterior shell change, 5 insert centers shifted slightly inside the stock shell (`hip_pitch_2`: `(15.6, 72.0, 275.5)`, `thigh_1`: `(-14.7, 73.1, 202.0)`, `shin_0`: `(13.8, 76.1, 94.0)`, `shin_3`: `(-14.2, 69.5, 128.8)`, `foot_0`: `(16.5, 67.9, 31.5)` — match shell drill positions when fitting!). Raw-shell host margins: `pelvis_dual_625zz_cradle` **`+3.27 / +2.37 mm`**, `pelvis_yoke` **`+0.80 / +2.21 mm`** (`hip_pitch_2` zone `+1.07 mm`), `thigh_1` zone **`+2.92 mm`**, `shin_0` zone **`+1.51 mm`**, `shin_3` zone **`+2.81 mm`**, `foot_0` zone **`+6.50 mm`**.
- **Full-sweep `-55°..+23°` ankle raw-shell clearances (exact triangle slices, NO ConvexHull):** `V2_L_ankle_spoke_rod_1` **`+0.17 mm` @ `-55°`**, `V2_L_ankle_relay_arm_out` **`+1.27 mm` @ `-55°`**, `V2_L_ankle_horn_10mm` **`+5.12 mm` @ `-45°`**, `V2_L_ankle_DEAO_ref` **`-0.23 mm` static** at front-bottom corner `(X=8.8, Z=84.0)` — mathematically minimal for a full-size `DEAO` at `ax0=-11.5, ay0=42.3`.
- **Printable STLs (`printable_stls/`):** **`33/33`** watertight, single-component (`bad=[]`).
- **Interactive 3D viewer (`viewer/`):** `q1_v2_nobowden.glb` (`30.04 MB`, `shell=44, v1_kept=95, v2=107`), `viewer_v2.bundle.js?v=17`.
- **MuJoCo verification (unchanged `Q1_V2_NoBowden.xml`, `nq=21, nv=20, nu=14`):** `Walk 18` `6/6` PASS (`4.57 m`, `pStd=1.37°`, `avgRMS=19.8%`, `avgRoll=3.4–3.6°`) and `4/4` falls PASS (`273.0 mm / 0.21°`).

## Ready-to-Slice Bambu Lab A1 `Generic PETG` Plates (`bambu_a1_plates/`)
All 6 plates use `.6f` vertex precision, `0.16 mm` layers, `outer_only` `6 mm` brim, `tree_slim` `0.24 mm` Z-gap supports, `timelapse_type = 0`, `16.0 mm` safe XY gap, and were **test-sliced in Bambu Studio `02.09.02.65` CLI (`--slice 0`, `1.27 g/cm³` PETG)**:

| Plate (`.3mf`) | Parts | Strength | Exact Slice Time | PETG Weight | Layers |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Plate01_V2_Chest_Pelvis_Cage_PETG_5pcs.3mf` | `5` | `60%` gyroid / `5w` | **`6h 21m 31s`** | `106.64 g` | `760` |
| `Plate02_V2_Left_Leg_Carriers_PETG_2pcs.3mf` | `2` | `60%` gyroid / `5w` | **`3h 15m 10s`** | `45.38 g` | `862` |
| `Plate03_V2_Right_Leg_Carriers_PETG_2pcs.3mf` | `2` | `60%` gyroid / `5w` | **`3h 16m 18s`** | `45.53 g` | `861` |
| `Plate04_V2_Horns_Cranks_Tubes_PETG_16pcs.3mf` | `16` | `100%` zig-zag / `6w` | **`1h 29m 00s`** | `16.46 g` | `453` |
| `Plate05_V2_HipRoll_Gimbals_PETG_6pcs.3mf` | `6` | `60%` gyroid / `5w` | **`4h 50m 55s`** | `85.86 g` | `597` |
| `Plate06_V2_Clean_Feet_PETG_2pcs.3mf` | `2` | `60%` gyroid / `5w` | **`4h 32m 29s`** | `75.58 g` | `406` |

*(Total: **`23h 45m 23s` (`23h 45m`)**, **`375.45 g` PETG** — `33/33` STLs across 6 plates.)*

## Physical Bench Gates Before `fabrication_ready: true` / RL Training
1. Bench-test **one `DEAO 20kg`** at `6.5–6.8 V` for real torque, backlash, AND **caliper-verify real base-to-flange height (`40.5–42.0 mm`) & ear thickness (`2.7 mm`)** before buying all 4.
2. Verify all 3 power rails (`2S LiPo`, `6.5–6.8 V ≥12 A` buck, `6.0 V ≥10 A` buck) under load.
3. Drill V1 `L/R_foot_monolith` ankle bores `Ø3 → Ø5 mm` and ease the inner ankle arc `+2.2 mm` radius for `625ZZ`.
4. Bend/cut `4× Ø2.0 mm` stainless bicycle rim spokes (`54.59`, `31.47`, `43.72`, `35.11 mm` C-to-C) + `1× Ø3.0 mm` steel rod (`94.34 mm` for `R_hip`) with tight 90° Z-bends; check zero binding across full manual sweep before powering servos.
5. Test-fit printed `PETG` tolerances against real `FT7125M`, `DEAO 20kg`, `14× 625ZZ`, `4× 623ZZ`, `Ø5 mm` steel axles, and `4× M3` ear bolts per servo before full assembly or RL training.
