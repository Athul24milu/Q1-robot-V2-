"""Generate publication-grade 18-page illustrated Q1 V2 No-Bowden Assembly Guide PDF
with EVERY page featuring a crisp annotated 3D VTK assembly image, arrows, numbered markings,
exact bearing/insert/screw callouts, real-life torque-tube & pulley mounting guidance, and print tables."""
import json
from pathlib import Path
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib import colors
from reportlab.lib.units import mm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle,
    PageBreak, KeepTogether, HRFlowable,
)

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
IMGS = Path(r"C:\Users\worki\.gemini\antigravity\brain\256c531f-c068-46fc-b646-993bd95c2c6f\scratch\guide_imgs")
OUT_PDF = D6 / "Q1_V2_Complete_Assembly_Guide.pdf"

SLICE = json.loads((D6 / "bambu_a1_plates" / "V2_SLICE_RESULTS.json").read_text(encoding="utf-8"))
PARTS = json.loads((D6 / "Q1_V2_NoBowden_Parts_Check.json").read_text(encoding="utf-8"))

# Landscape A4 (297 x 210 mm) - HUGE crisp space for side-by-side 3D diagram + steps!
PW, PH = landscape(A4)
ML, MR, MT, MB = 12 * mm, 12 * mm, 16 * mm, 12 * mm

# Brand Engineering Palette
NAVY   = colors.HexColor("#162438")
SLATE  = colors.HexColor("#334B68")
BLUE   = colors.HexColor("#1E64A8")
TEAL   = colors.HexColor("#148C5A")
AMBER  = colors.HexColor("#C87212")
RED    = colors.HexColor("#C22E2E")
BG_ALT = colors.HexColor("#F2F6FA")
BG_WRN = colors.HexColor("#FFF4E6")
BG_RED = colors.HexColor("#FDECEC")
BG_OK  = colors.HexColor("#EAF8F0")
BORDER = colors.HexColor("#CFD9E5")
DARK_T = colors.HexColor("#1A2433")
MUTED  = colors.HexColor("#5B6B80")

ss = getSampleStyleSheet()
S_TITLE = ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=16.5, leading=20, textColor=NAVY, spaceAfter=2)
S_SUB   = ParagraphStyle("s", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=MUTED, spaceAfter=5)
S_H2    = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=BLUE, spaceBefore=5, spaceAfter=2.5)
S_BODY  = ParagraphStyle("b", fontName="Helvetica", fontSize=8.3, leading=11.6, textColor=DARK_T, spaceAfter=2.5)
S_SM    = ParagraphStyle("sm", fontName="Helvetica", fontSize=7.4, leading=9.8, textColor=DARK_T)
S_SM_B  = ParagraphStyle("smb", fontName="Helvetica-Bold", fontSize=7.4, leading=9.8, textColor=NAVY)
S_WARN  = ParagraphStyle("w", fontName="Helvetica-Bold", fontSize=7.8, leading=10.6, textColor=RED)
S_TIP   = ParagraphStyle("tp", fontName="Helvetica", fontSize=7.8, leading=10.6, textColor=colors.HexColor("#125E3D"))
S_TBL_H = ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=7.3, leading=9.2, textColor=colors.white)
S_TBL   = ParagraphStyle("td", fontName="Helvetica", fontSize=7.1, leading=9.2, textColor=DARK_T)

TOTAL_PAGES = 18

def header_footer(canvas, doc):
    p = canvas.getPageNumber()
    canvas.saveState()
    # Top accent bar
    canvas.setFillColor(NAVY)
    canvas.rect(0, PH - 11.5 * mm, PW, 11.5 * mm, stroke=0, fill=1)
    canvas.setFillColor(BLUE)
    canvas.rect(0, PH - 12.6 * mm, PW, 1.1 * mm, stroke=0, fill=1)
    canvas.setFillColor(colors.white)
    canvas.setFont("Helvetica-Bold", 9.0)
    canvas.drawString(ML, PH - 7.6 * mm, "Q1 V2 NO-BOWDEN HUMANOID  ·  REAL-LIFE MECHANICAL & SHELL ASSEMBLY GUIDE (v131)")
    canvas.setFont("Helvetica", 8.0)
    canvas.drawRightString(PW - MR, PH - 7.6 * mm, f"Exact 593.15 mm Stock Q1  |  14 DOF  |  18 Bearings  |  {SLICE['plates_sliced_ok']} Plates  |  Page {p} of {TOTAL_PAGES}")
    # Bottom bar
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(ML, 8.8 * mm, PW - MR, 8.8 * mm)
    canvas.setFillColor(MUTED)
    canvas.setFont("Helvetica", 7.0)
    canvas.drawString(ML, 5.2 * mm, "Status: Bench DEAO 20kg / M3 / Heat-Set Fit Check Pending  ·  Keep RL Training Paused Until Sign-Off (Page 18)")
    canvas.drawRightString(PW - MR, 5.2 * mm, f"Total Print Estimate: {SLICE['total_petg_g']} g PETG + {SLICE['total_pla_g']} g PLA = {SLICE['total_filament_g']} g  ({SLICE['total_print_time_str']})")
    canvas.restoreState()

def box_callout(text, kind="tip"):
    bg = BG_OK if kind == "tip" else (BG_RED if kind == "danger" else BG_WRN)
    bd = TEAL if kind == "tip" else (RED if kind == "danger" else AMBER)
    st = S_TIP if kind == "tip" else S_WARN
    t = Table([[Paragraph(text, st)]], colWidths=[116 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,-1), bg),
        ("LINEBEFORE", (0,0), (0,-1), 3.0, bd),
        ("BOX", (0,0), (-1,-1), 0.5, BORDER),
        ("LEFTPADDING", (0,0), (-1,-1), 7),
        ("RIGHTPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 4.5),
        ("BOTTOMPADDING", (0,0), (-1,-1), 4.5),
    ]))
    return t

def hw_chips(rows):
    """rows: list of (badge_label, spec_value)"""
    data = [[Paragraph("<b>ITEM</b>", S_TBL_H), Paragraph("<b>EXACT SPEC / QTY</b>", S_TBL_H)]]
    for a, b in rows:
        data.append([Paragraph(f"<b>{a}</b>", S_TBL), Paragraph(b, S_TBL)])
    t = Table(data, colWidths=[34 * mm, 82 * mm], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0,0), (-1,0), SLATE),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, BG_ALT]),
        ("GRID", (0,0), (-1,-1), 0.35, BORDER),
        ("LEFTPADDING", (0,0), (-1,-1), 4.5),
        ("RIGHTPADDING", (0,0), (-1,-1), 4.5),
        ("TOPPADDING", (0,0), (-1,-1), 2.8),
        ("BOTTOMPADDING", (0,0), (-1,-1), 2.8),
        ("VALIGN", (0,0), (-1,-1), "MIDDLE"),
    ]))
    return t

def img_fit(fname, max_w_mm, max_h_mm):
    p = IMGS / fname
    from PIL import Image as PILI
    with PILI.open(p) as im:
        iw, ih = im.size
    sc = min((max_w_mm * mm) / iw, (max_h_mm * mm) / ih)
    return RLImage(str(p), width=iw * sc, height=ih * sc)

def assembly_page(step_badge, title, subtitle, img_file, hw_rows, steps_list, callout_text, callout_kind="tip", img_w=152, img_h=156, extra_table=None):
    """Standard high-clarity landscape spread: LARGE annotated 3D diagram (left) + structured guide (right)."""
    left = [img_fit(img_file, img_w, img_h)]
    if extra_table is not None:
        left.append(Spacer(1, 3.5 * mm))
        left.append(extra_table)
    right = [
        Paragraph(f"<font color='#1E64A8' size='8'><b>{step_badge}</b></font>", S_SM_B),
        Paragraph(title, S_TITLE),
        Paragraph(subtitle, S_SUB),
        hw_chips(hw_rows),
        Spacer(1, 3.2 * mm),
        Paragraph("REAL-LIFE ASSEMBLY STEPS", S_H2),
    ]
    for i, st in enumerate(steps_list, 1):
        right.append(Paragraph(f"<b>{i}.</b> {st}", S_BODY))
    right.append(Spacer(1, 3 * mm))
    right.append(box_callout(callout_text, callout_kind))
    tbl = Table([[left, right]], colWidths=[154 * mm, 118 * mm])
    tbl.setStyle(TableStyle([
        ("VALIGN", (0,0), (-1,-1), "TOP"),
        ("LEFTPADDING", (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (-1,-1), 0),
        ("RIGHTPADDING", (0,0), (0,0), 5 * mm),
        ("TOPPADDING", (0,0), (-1,-1), 0),
        ("BOTTOMPADDING", (0,0), (-1,-1), 0),
    ]))
    return [tbl, PageBreak()]

story = []

# ==============================================================================
# PAGE 1: COVER HERO & OVERVIEW
# ==============================================================================
cov_right = [
    Paragraph("<font color='#C22E2E' size='8.5'><b>REVISED v131 · REAL-LIFE MECHANICS &amp; BEARING-STACK EDITION</b></font>", S_SM_B),
    Spacer(1, 2 * mm),
    Paragraph("Q1 V2 No-Bowden<br/>Assembly Manual", ParagraphStyle("ct", fontName="Helvetica-Bold", fontSize=26, leading=30, textColor=NAVY)),
    Spacer(1, 2.5 * mm),
    Paragraph("Exact <b>593.15 mm</b> stock Q1 exterior silhouette · Sculpted 4-finger fists · Zero leg Bowdens · Zero leg gears · All <b>14× 625ZZ</b> + <b>4× 623ZZ</b> bearing interfaces verified at <b>0.00 mm³</b> steel interference.", S_SUB),
    Spacer(1, 3 * mm),
    hw_chips([
        ("Envelope", "196.84 × 211.65 × 593.15 mm (0.00 mm diff)"),
        ("DOF / Servos", "14 DOF: 2× FT7125M + 4× DEAO 20kg + 8× MG996R"),
        ("Bearings", "14× 625ZZ (5×16×5) + 4× 623ZZ (3×10×4)"),
        ("Pushrods", "4× Ø2.0 mm bike spokes + 1× Ø3.0 mm R_hip rod"),
        ("Fasteners", "30× M3×5×4 brass inserts + M3 socket/button bolts"),
        ("Print Files", f"{SLICE['plates_sliced_ok']} Bambu A1 plates (56 PETG + 63 Shell STLs)"),
        ("Total Print", f"{SLICE['total_petg_g']} g PETG + {SLICE['total_pla_g']} g PLA = {SLICE['total_filament_g']} g ({SLICE['total_print_time_str']})"),
    ]),
    Spacer(1, 4 * mm),
    Paragraph("WHAT v131 FIXED FOR REAL-LIFE ASSEMBLY", S_H2),
    Paragraph("• <b>Split hip_pitch torque tube</b> into 3 bearing-stackable parts (crank arm + 12.40 mm spacer sleeve + 4-bolt output flange) - previously Ø7.3 mm tube could NOT pass through Ø5 mm 625ZZ bore!", S_BODY),
    Paragraph("• <b>Split knee crank leaf</b> into crank arm + center tongue hub (11.94 mm span between 625ZZ #1 &amp; #2) so nothing pushes through Ø5 mm bearings.", S_BODY),
    Paragraph("• <b>Cleared ankle relay arms</b> from 623ZZ #1 steel shield + added 1.43 mm spacer washers against 625ZZ #2.", S_BODY),
    Paragraph("• <b>Auto-flattened floating islands</b> (torso_0_back, waist trim, shin_back) to Z=0 and cleaned spine micro-triangles + Plate18/12/13/16 shells.", S_BODY),
    Spacer(1, 3 * mm),
    box_callout("STOP BEFORE ORDERING ALL 4× DEAO 20kg: Buy &amp; bench-test ONE unit first (caliper base-to-flange height &amp; ear thickness at 6.5-6.8 V). Never connect DEAO/MG996R to 8.4 V!", "danger"),
]
cov_tbl = Table([[img_fit("fig01_cover_hero.png", 150, 174), cov_right]], colWidths=[152 * mm, 120 * mm])
cov_tbl.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"), ("RIGHTPADDING",(0,0),(0,0),5*mm)]))
story += [cov_tbl, PageBreak()]

# ==============================================================================
# PAGE 2: COMPLETE BOM, BEARINGS, INSERTS, SCREWS & RODS
# ==============================================================================
bom_data = [
    [Paragraph("<b>Category</b>", S_TBL_H), Paragraph("<b>Part / Spec</b>", S_TBL_H), Paragraph("<b>Qty</b>", S_TBL_H), Paragraph("<b>Where Used</b>", S_TBL_H), Paragraph("<b>Critical Real-Life Note</b>", S_TBL_H)],
    ["Servo (HT)", "FT7125M (25 kg·cm @ 7.4V)", "2", "Chest L/R hip_pitch", "Direct 2S LiPo (7.4-8.4 V). Uncut 54.5 mm ears."],
    ["Servo (HT)", "DEAO 20kg (20 kg·cm @ 6.8V)", "4", "Knee L/R + Ankle L/R", "6.5-6.8 V ≥12 A UBEC ONLY (never 8.4 V!)."],
    ["Servo (Std)", "MG996R (270° on shoulder_pitch)", "8", "Hip roll (2), Arms (6)", "6.0 V ≥10 A UBEC. Optional DEAO on hip_roll."],
    ["Bearing", "625ZZ (5×16×5 mm, steel shielded)", "14", "Hip(4) Roll(2) Knee(4) Ank(4)", "Outer race press-fit; inner race clamped by spacers."],
    ["Bearing", "623ZZ (3×10×4 mm, steel shielded)", "4", "Ankle torsion relay (2/side)", "Fits tight 12 mm pocket below shin DEAO servo."],
    ["Steel Axle", "Ø5.0 mm ground steel rod (h6)", "8", "Hip(2) Roll(2) Knee(2) Ank(2)", "File small flat (D-cut) under EVERY M3 grub screw!"],
    ["Relay Shaft", "Ø3.0 mm stainless rod (~16 mm)", "2", "Ankle torsion relay L & R", "Press through 623ZZ bores + light Loctite 638/609."],
    ["Pushrods", "Ø2.0 mm SS bicycle rim spokes", "4", "L_hip 54.6 · Knee 31.5 · Ank 43.7/35.1", "Tight 90° Z-bend + keeper tail / shrink collar."],
    ["Pushrod", "Ø3.0 mm mild/SS hardware steel rod", "1", "R_hip ONLY (94.34 mm C-to-C)", "REQUIRED! Ø2.0 mm buckles at 0.71× stall force."],
    ["Inserts", "M3 × 5 mm OD × 4 mm L knurled brass", "30+", "Pelvis(4) HP(6) Th(2) Sh(8) Ft(8)+", "Install @ 220°C into Ø4.2 mm blind PETG bores."],
    ["Screws", "M3×6 button-head (low profile)", "10+", "Hidden torso/neck flanges & hubs", "Neck T_NECK needs ≤1.5 mm head height!"],
    ["Screws", "M3×8 / M3×10 socket cap (DIN 912)", "50+", "Shell steps, servo ears, brace, bay", "Use M3×8 in forearms & cuffs; M3×10 in deep ears."],
    ["Grub Screws", "M3×4 or M3×5 cup-point set screw", "10", "Split crank arms, flanges, foot hub", "Thread into Ø2.64 mm PETG tap bore onto axle flat!"],
    ["Hardware", "25T round aluminum servo horns", "8", "Leg/arm servo splines", "Bolt printed 10 mm horns & shoulder hubs via M3."],
    ["Power", "2S LiPo 850-1000 mAh + 2 UBECs", "1 set", "Back cartridge + chest tray", "Add 20 A inline fuse + 2200 µF cap on PCA9685."],
]
bom_tbl = Table([[Paragraph(str(c), S_TBL) if r > 0 else c for c in row] for r, row in enumerate(bom_data)],
                colWidths=[22*mm, 54*mm, 11*mm, 54*mm, 64*mm], repeatRows=1)
bom_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), NAVY),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, BG_ALT]),
    ("GRID", (0,0), (-1,-1), 0.35, BORDER),
    ("LEFTPADDING",(0,0),(-1,-1),4), ("RIGHTPADDING",(0,0),(-1,-1),4),
    ("TOPPADDING",(0,0),(-1,-1),2.6), ("BOTTOMPADDING",(0,0),(-1,-1),2.6),
    ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
]))
p2_top = [Paragraph("COMPLETE BILL OF MATERIALS, BEARINGS, INSERTS &amp; FASTENERS", S_TITLE),
          Paragraph("Verified hardware list for Q1 V2 No-Bowden (v131). High-torque drivetrain subtotal: ~Rs.6,596 (2× FT7125M ~Rs.3,000 + 4× DEAO 20kg Rs.1,798/pair × 2 = Rs.3,596).", S_SUB),
          img_fit("fig02_hardware_lineup.png", 268, 58), Spacer(1, 3*mm)]
story += p2_top + [bom_tbl, Spacer(1, 3*mm),
                   Paragraph("<b>Power Tip:</b> Always use <b>6.5-6.8 V ≥12 A</b> buck UBEC for the 4× DEAO 20kg servos, <b>6.0 V ≥10 A</b> buck UBEC for the 8× MG996R servos, and <b>5.0 V</b> (Mini560) for ESP32-CAM + OLED logic. See Page 14 schematic!", S_TIP), PageBreak()]

# ==============================================================================
# PAGE 3: TOOLS, HEAT-SET INSERTS & STEPPED SHELL HOLE RULES
# ==============================================================================
story += assembly_page(
    "FUNDAMENTALS · PAGE 3",
    "Tools, Prep &amp; Stepped M3 Bosses",
    "How every M3×5×4 brass insert and recessed stepped shell screw sits flush &amp; never cracks PLA/PETG.",
    "fig03_stepped_m3_section.png",
    [
        ("Soldering Iron", "210-230°C + M3 brass heat-set tip"),
        ("Drivers", "2.5 mm &amp; 1.5 mm hex (long shaft)"),
        ("Reamers / Drills", "Ø5.0, Ø4.2, Ø3.3, Ø2.2, Ø2.6 mm"),
        ("Adhesives", "Blue Loctite 242 + Green 609 + hot glue"),
        ("Consumables", "Fine file, deburr tool, caliper, grease"),
    ],
    [
        "<b>Clean every print first:</b> Remove tree supports and outer brims with a deburring tool. Lightly kiss-ream Ø5 mm bearing pockets ONLY if elephant's foot prevents straight entry - keep outer press-fit snug!",
        "<b>Install M3×5×4 brass inserts (yellow):</b> Set iron to <b>220°C (PETG)</b>. Hold insert perfectly perpendicular above the Ø4.2 mm blind bore. Press gently until the top face sits <b>0.0-0.2 mm BELOW</b> the PETG boss face - never pull sideways!",
        "<b>Square flush cool-down:</b> While still warm (1-2 sec), press a flat steel ruler against the insert face so it seats squarely. Let cool 30 sec before threading any screw.",
        "<b>Check stepped shell counterbores:</b> Outer PLA shells have a <b>Ø6.0 mm flat-bottom step</b> over a <b>Ø3.45 mm through-bore</b> backed by an internal standoff boss (e.g. Ø9.6 mm in forearms, leaving ≥1.6 mm solid shelf). Test-drop an M3 socket head - it must sit recessed below the skin!",
        "<b>Never over-torque into PLA/PETG:</b> Snug metal-to-brass joints firmly (~0.45-0.6 N·m with short end of Allen key) with a tiny dab of <b>blue Loctite 242</b> on metal-to-metal servo horn screws ONLY (never on bare plastic!).",
    ],
    "WARNING: Solvent threadlocker (Loctite 242/243) makes PLA and PETG brittle and cracks bosses! Keep threadlocker strictly inside brass inserts and metal aluminum servo horns - never let it touch printed plastic.",
    "danger",
)

# ==============================================================================
# PAGE 4: HOW PULLEYS, TORQUE TUBES, CRANKS & BEARINGS FIT IN REAL LIFE!
# ==============================================================================
story += assembly_page(
    "CRITICAL MECHANICS · PAGE 4",
    "Real-Life Bearing &amp; Torque-Tube Stack",
    "Why v131 split solid shafts - NEVER pass a Ø7.3 mm printed tube through a Ø5 mm 625ZZ bearing!",
    "fig04_bearing_stack_exploded.png",
    [
        ("625ZZ Spec", "ID 5.0 · IR-OD ~7.8 · OD 16.0 · W 5.0 mm"),
        ("623ZZ Spec", "ID 3.0 · IR-OD ~4.8 · OD 10.0 · W 4.0 mm"),
        ("Inner Spacer", "Ø7.8 OD / Ø5.24 ID × 12.40 mm (hip)"),
        ("Axle Keying", "D-flat ground on Ø5 mm rod + M3 grub"),
        ("Steel Hit Check", "0.00 mm³ on ALL 14×625ZZ + 4×623ZZ"),
    ],
    [
        "<b>Rule #1 - Outer race = FIXED to cradle:</b> Press each 625ZZ straight and square into its Ø16.16 mm PETG pocket using a flat socket matching the <b>OUTER race (16 mm)</b>. Pushing on the inner race ruins the balls!",
        "<b>Rule #2 - Inner race ONLY touches rotating collars:</b> Printed spacers (hip_pitch_spacer_sleeve Ø7.8 mm, ankle_relay_arm Ø4.5 mm boss) MUST be smaller than the metal shield inner lip so they never drag on the bearing seal.",
        "<b>Rule #3 - Slide order on Ø5 mm steel axle:</b> (1) Press both 625ZZ bearings into the cradle pockets. (2) Hold the green <b>Spacer Sleeve (12.40 mm)</b> centered between them. (3) Slide the <b>Ø5 mm D-flat steel axle</b> through Crank Arm -> 625ZZ #1 -> Spacer Sleeve -> 625ZZ #2 -> 4-Bolt Output Flange!",
        "<b>Rule #4 - Zero axial play &amp; anti-slip lock:</b> File a small flat spot on the Ø5 mm rod directly beneath EVERY M3 grub-screw hole (crank_hub, knee_crank, tongue_hub, foot_hub). Hand-spin first - must glide silky-smooth with zero shield rub!",
        "<b>Rule #5 - Z-bend spokes &amp; Elbow Pulley Drum:</b> Pass the Ø2.0 mm bent leg through the arm hole, leave a <b>2-3 mm bent keeper tail</b> or tiny heat-shrink collar so it cannot unhook under vibration. For the arm <b>elbow Bowden drum</b> (Page 11), wrap steel cable tightly in the groove and tie/crimp off in the side anchor hole!",
    ],
    "REAL-LIFE CHECK: Before gluing or locking any M3 grub screw, spin the joint ±60° by hand. If you feel clicking, roughness, or sideways wobble, check that the spacer sleeve is square and NOT rubbing the dark metal dust shield.",
    "tip",
)

# ==============================================================================
# PAGE 5: SUB-ASSEMBLY 1 - CHEST SPINE & 2x FT7125M
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 1 · PAGE 5",
    "Chest Spine, 2× FT7125M &amp; Front Brace",
    "Staggered chest hip_pitch actuators keeping UNCUT 54.5 mm factory ears (Plate01 + Plate04).",
    "fig05_chest_spine_ft7125m.png",
    [
        ("Plates", "Plate01 (PETG 60%) + Plate04 (PETG 100%)"),
        ("Servos", "2× FT7125M (25 kg·cm, 2S LiPo rail)"),
        ("Ear Bolts", "8× M3×10 socket cap (49.5 × 10.0 mm)"),
        ("Front Brace", "10× M3×8 socket cap into spine posts"),
        ("Horns", "L=146.1° · R=149.6° (10 mm arm, Plate04)"),
    ],
    [
        "<b>Inspect the spine first:</b> Test-fit both <b>FT7125M</b> bodies into the staggered pockets (R servo sits +38 mm higher in Z than L servo so both fit side-by-side inside the slim Q1 chest!).",
        "<b>Route servo cables UP first</b> toward the chest electronics tray bay before tightening the 8 ear screws. Do NOT pinch wires between the aluminum case and the rear spine wall.",
        "<b>Bolt uncut 54.5 mm ears:</b> Insert 4× M3×10 screws straight through each servo's factory ears into the thick PETG screw ledges (49.5 × 10.0 mm pattern). Check that ear holes line up squarely without bending the plastic flange.",
        "<b>Center BOTH servos electrically at 0° BEFORE fitting horns:</b> Power at 7.4 V, send 1500 µs neutral pulse, then bolt <b>V2_L/R_hip_pitch_horn_10mm</b> onto the 25T spline clocked at <b>L = 146.1°</b>, <b>R = 149.6°</b> (pointing rearward-up per diagram).",
        "<b>Hold off on V2_chest_front_brace:</b> Dry-fit with 4 corner M3×8 screws for now - you'll temporarily remove it when sliding the front electronics tray and routing pushrods (Page 6 &amp; 14).",
    ],
    "WARNING - 2S LiPo Voltage: Only the 2× FT7125M servos connect directly to 2S LiPo (7.4-8.4 V). Double-check wire labels ('HP-L 8.4V' / 'HP-R 8.4V') so you never accidentally plug a DEAO or MG996R here!",
    "danger",
)

# ==============================================================================
# PAGE 6: SUB-ASSEMBLY 2 - PELVIS 4× 625ZZ U-BRIDGE & HIP PUSHRODS
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 2 · PAGE 6",
    "Pelvis U-Bridge &amp; Hip Pushrods",
    "Wide-stance 4× 625ZZ pelvis cradle (Y=14.0..30.5 mm) + split torque stack + Ø2.0 / Ø3.0 rods.",
    "fig06_pelvis_ubridge.png",
    [
        ("Plates", "Plate01 (U-Bridge) + Plate04 (6 split pcs)"),
        ("Bearings", "4× 625ZZ (2 per side, 17.56 mm C-to-C)"),
        ("Inserts", "4× M3×5×4 flush (pelvis shell mounts)"),
        ("L_hip Rod", "Ø2.0 mm SS spoke · 54.59 mm C-to-C"),
        ("R_hip Rod", "Ø3.0 mm steel rod · 94.34 mm C-to-C!"),
    ],
    [
        "<b>Heat-set 4× M3×5×4 brass inserts</b> into the 4 pelvis flange pads (front lower Z=279.5, rear lower Z=285, front upper Z=306.5, rear upper Z=306.5) flush with each open face.",
        "<b>Press 4× 625ZZ bearings</b> squarely into the wide-stance cradle pockets (2 inboard at Y=±14.0, 2 outboard at Y=±30.5). Verify bearing faces sit dead-flush with pocket bottoms.",
        "<b>Assemble the v131 split hip stack (both L &amp; R):</b> Insert spacer_sleeve (12.40 mm) between #1 and #2, then slide the Ø5 mm D-flat steel axle through crank_arm -> 625ZZ #1 -> spacer_sleeve -> 625ZZ #2 -> output_flange. Lock both M3 grub screws onto the filed axle flat!",
        "<b>Bolt U-bridge onto chest spine:</b> Mate the 4 rear M3 holes + 2 front waist pillar M3 holes from Page 5 (V2_chest_spine_backbone). Tighten progressively in an X-pattern so the hip axis stays straight.",
        "<b>Install pushrods &amp; verify buckling rule:</b> Bend <b>L_hip Ø2.0 mm spoke</b> (54.59 mm C-to-C, SF=2.12×) and <b>R_hip Ø3.0 mm steel rod</b> (94.34 mm C-to-C, SF=3.60× - <b>DO NOT substitute a Ø2.0 mm spoke on R_hip!</b>) with tight 90° Z-bends. Sweep manually across <b>-97°..+46°</b> checking zero spine rub!",
    ],
    "WHY R_hip USES Ø3.0 mm STEEL ROD: Under FT7125M stall (245 N), a 94.3 mm bare Ø2.0 mm spoke buckles at 174 N (SF = 0.71×). A Rs.15-Rs.20 Ø3.0 mm steel rod pushes Euler buckling to 882 N (SF = 3.60×)!",
    "danger",
)

# ==============================================================================
# PAGE 7: SUB-ASSEMBLY 3 - HIP-ROLL COAXIAL GIMBAL
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 3 · PAGE 7",
    "Hip-Roll Coaxial Gimbal (L &amp; R)",
    "Zero-Bowden V2 gimbal bolting to the pelvis output flange with rear 625ZZ idler support (Plate05).",
    "fig07_hip_roll_gimbal.png",
    [
        ("Plate", "Plate05 (PETG 60% / 5w, 6 pcs total)"),
        ("Servos", "2× MG996R (6.0 V) or drop-in DEAO 20kg"),
        ("Rear Idler", "2× 625ZZ + 2× Ø5 mm stub axles (7.2 mm)"),
        ("Horn Disc", "25T hub disc (PCD 14 mm, 4× M3)"),
        ("Safe Limits", "-5.0° .. +8.5° (software enforced!)"),
    ],
    [
        "<b>Press 1× 625ZZ bearing</b> into the rear idler ear of each V2_L/R_hip_roll_pelvis_yoke. Insert <b>3× M3×5×4 brass inserts</b> into the 3 drop-tab flanges of each pelvis yoke (shell mounting points for hip_pitch covers).",
        "<b>Mount the servo inside thigh_cradle:</b> Slide the uncut-ear servo in with its spline pointing forward (+X). Bolt all 4 factory ears onto the open X=4.9 PETG ledges using 4× M3×8 screws.",
        "<b>Fit the rear Ø5 mm stub axle (7.2 mm):</b> Press the steel stub into the rear cradle boss, confirming it spins squarely inside the rear 625ZZ bearing inner race when mated into pelvis_yoke.",
        "<b>Center servo at 0°, then bolt horn disc:</b> Slip V2_L/R_hip_roll_horn_disc onto the 25T spline (front ear) and lock with center servo screw + 4× M3×6 screws (PCD 14 mm) clamping the front ear of pelvis_yoke.",
        "<b>Bolt yoke to pelvis output flange:</b> Align the 20°-tilted hub pilot socket onto the protruding Ø5 mm hip_pitch steel axle stub and secure with <b>4× M3×10 bolts</b> (PCD 12.0 mm). Verify smooth roll across -5°..+8.5°!",
    ],
    "TIP: Route the hip_roll servo cable straight out the rounded rear-bottom wire notch with a generous service loop so full -97°..+46° hip_pitch swing never pulls on the solder pads.",
    "tip",
)

# ==============================================================================
# PAGE 8: SUB-ASSEMBLY 4 - THIGH & KNEE-PITCH CARRIER
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 4 · PAGE 8",
    "Thigh &amp; Knee-Pitch Carrier (L &amp; R)",
    "DEAO 20kg + dual 625ZZ saddle + v131 split crank arm &amp; center tongue hub (Plate02/03 + Plate04).",
    "fig08_knee_pitch_assembly.png",
    [
        ("Plates", "Plate02 (L), Plate03 (R), Plate04 (split)"),
        ("Servo", "2× DEAO 20kg (6.5-6.8 V ≥12 A UBEC!)"),
        ("Bearings", "4× 625ZZ (2 per side) + 2× Ø5 mm axles"),
        ("Pushrod", "Ø2.0 mm SS spoke · 31.47 mm C-to-C (SF 7.6×)"),
        ("Clocking", "Horn + Crank @ 48.0° · Travel -2°..+130°"),
    ],
    [
        "<b>Heat-set 2× M3×5×4 brass inserts</b> into the triangular XY side-bracket gussets on each knee carrier (for white thigh outer shells).",
        "<b>Press 2× 625ZZ bearings</b> into each knee saddle cheek (Y_offset = ±8.55 mm). Confirm zero plastic burr inside the Ø16.16 mm seats.",
        "<b>Install DEAO 20kg servo</b> (short end up, uncut 54.5 mm ears bolted with 4× M3×10 screws). Center servo electrically at 6.5-6.8 V BEFORE attaching V2_L/R_knee_horn_10mm at <b>48.0°</b>.",
        "<b>Assemble the v131 split knee shaft:</b> Hold the orange <b>Center Tongue Hub (11.94 mm span)</b> strictly between the two 625ZZ bearings. Slide the Ø5 mm D-flat steel axle through <b>Split Crank Arm (outboard)</b> -> 625ZZ #2 -> Tongue Hub -> 625ZZ #1! Lock BOTH M3 grub screws onto axle flats.",
        "<b>Connect the 31.47 mm Z-bend spoke</b> between horn and crank arm (leave bent keeper tail). Bolt thigh_cradle (Page 7) onto the top deck using <b>3× M3×10 bolts</b> in the wide triangle pattern!",
    ],
    "WARNING: Do NOT push the old solid crank leaf through 625ZZ #2 - v131 splits it into Crank Arm + Tongue Hub so both inner races clamp cleanly with 0.00 mm³ steel interference!",
    "danger",
)

# ==============================================================================
# PAGE 9: SUB-ASSEMBLY 5 - SHIN, ANKLE-PITCH & 623ZZ TORSION RELAY
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 5 · PAGE 9",
    "Shin, Ankle &amp; 623ZZ Torsion Relay",
    "Dual 625ZZ main ankle joint + compact 4× 623ZZ relay + v131 spacer washers (Plate02/03/04).",
    "fig09_ankle_relay_assembly.png",
    [
        ("Plates", "Plate02 (L), Plate03 (R), Plate04 (relay+wash)"),
        ("Servo", "2× DEAO 20kg (6.5-6.8 V ≥12 A UBEC!)"),
        ("Bearings", "4× 625ZZ (main) + 4× 623ZZ (Z=70.5 relay)"),
        ("Pushrods", "Stg1: 43.72 mm (145°) · Stg2: 35.11 mm (180°)"),
        ("Washer (v131)", "1.43 mm Ø7.6/Ø5.2 spacer (per side)"),
    ],
    [
        "<b>Heat-set 4× M3×5×4 brass inserts</b> into the 4 rigid gusseted flange pads on each ankle_universal_carrier (for shin white shells &amp; knee cuffs).",
        "<b>Press 2× 625ZZ</b> into the lower ankle cheeks AND <b>2× 623ZZ</b> into the compact rounded relay barrel (Z=70.5, just 0.3 mm clear below the uncut bottom DEAO servo ear!).",
        "<b>Install v131 cleared relay arms on Ø3.0 mm rod (~16 mm):</b> Mount relay_arm_out at Y=40.7..42.1 (Ø4.5 mm boss touches inner race ONLY!) and relay_arm_in at Y=46.9..48.7 (0.4 mm clear of 623ZZ #1 shield - <b>0.00 mm³ rub!</b>). Clock Stg1 at <b>145°</b> and Stg2 at <b>180°</b>.",
        "<b>Mount DEAO 20kg servo</b> (short-end up, 4× M3×10 ear bolts), center electrically, fit ankle_horn_10mm at 145°, and snap in <b>Stg1 spoke (43.72 mm)</b>. Leave tight Z-bend tail flat inside shin wall clearance (+0.17 mm margin at -55°!).",
        "<b>Link ankle_crank_leaf + NEW 1.43 mm Spacer Washer:</b> Slide the red spacer washer between ankle_crank_leaf (Y=47.70) and 625ZZ #2 inner race (Y=49.18) so the crank tracks smoothly with zero drift! Connect <b>Stg2 spoke (35.11 mm)</b>. Bolt top clevis to knee_tongue_hub (2× M3×10).",
    ],
    "WHY 623ZZ STAYS ON THE RELAY: A 16 mm OD 625ZZ cannot physically fit the 12 mm vertical pocket between the DEAO servo base (Z=84) and narrow shin waist (Z=60). All 3 high-load main joints use 625ZZ.",
    "tip",
)

# ==============================================================================
# PAGE 10: SUB-ASSEMBLY 6 - CENTER-SHAFT FOOT MONOLITH
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 6 · PAGE 10",
    "Center-Shaft Foot Monolith (L &amp; R)",
    "Dead-center Ø5 mm ankle shaft + dual anti-slip torque cheek bolts + shell lockup (Plate06/19/20).",
    "fig10_foot_monolith.png",
    [
        ("Plates", "Plate06 (PETG 60%) + Plate19 + Plate20"),
        ("Axle Lock", "Ø5 mm press hub + front M3 grub screw"),
        ("Anti-Slip", "2× M3×10 cheek bolts -> ankle_crank_leaf"),
        ("Shell Inserts", "4× M3×5×4 per foot (8 total)"),
        ("Travel Check", "-55° .. +23° (0.00 mm³ carrier hit!)"),
    ],
    [
        "<b>Heat-set 4× M3×5×4 brass inserts</b> into the 4 rigid gusseted foot fins (1 forward-lateral, 1 rear-lateral, and 2 inside the monolithic central heel counter fin - zero round pipe stalks!).",
        "<b>Seat the foot hub between BOTH ankle 625ZZ cheeks:</b> Slide V2_L/R_foot_monolith's center pylon (11.2 mm wide) neatly into the 12.0 mm gap between bearings #1 and #2 (0.40 mm air gap each side!).",
        "<b>Drive the Ø5 mm D-flat steel ankle axle</b> through ankle_crank_leaf -> 1.43 mm spacer washer -> 625ZZ #2 -> foot center hub -> 625ZZ #1. Confirm the filed flat faces forward (+X)!",
        "<b>Lock torque TWICE (zero slip under walk loads!):</b> (a) Thread the front-face <b>M3×5 grub screw</b> into the foot hub onto the axle flat, AND (b) bolt the medial torque cheek directly to ankle_crank_leaf with <b>2× M3×8 bolts</b> (Z=24.30 &amp; 27.90).",
        "<b>Test full ankle pitch (-55°..+23°):</b> Check that Stg1 spoke clears the inner shin arc and the foot cheek clears the ankle saddle smoothly before installing foot_white_upper (Plate20) and foot_grey_sole_trim (Plate19).",
    ],
    "TIP: Check that the sole bottom is completely flat on your workbench - a 0.2 mm burr under foot_grey_sole_trim makes the humanoid wobble during standing balance!",
    "tip",
)

# ==============================================================================
# PAGE 11: SUB-ASSEMBLY 7 - ARMS, SHOULDER HUB & ELBOW BOWDEN DRUM
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 7 · PAGE 11",
    "Arms, Shoulder Hub &amp; Elbow Drum",
    "270° shoulder_pitch 25T hub + real-life elbow Bowden cable drum winding (Plate04/07/11/17).",
    "fig11_arm_shoulder_elbow_drum.png",
    [
        ("Plates", "Plate04 (hub), Plate07 (motors), P11, P17"),
        ("Servos", "2× 270° MG996R/DS3218 + 4× MG996R (6.0 V)"),
        ("Shoulder Hub", "25T round horn + printed hub (4× M3)"),
        ("Elbow Drum", "Ø16×4.4 mm groove (steel-lined Bowden!)"),
        ("Upper Shells", "v123 hidden flanges (0 exterior holes)"),
    ],
    [
        "<b>Assemble V2_L/R_upper_motor_unit (Plate07):</b> Seat the shoulder_pitch (270°), shoulder_roll, and elbow_pitch MG996R servos with uncut ears bolted firmly with M3×8 screws and cables exiting toward the torso center.",
        "<b>Mount V2_L/R_shoulder_pitch_hub (Plate04):</b> Bolt the printed Ø19.6 mm brass-colored hub disc to a 25T round metal horn (4× M3×6). Zero servo electrically before pressing onto the spline so the arm hangs straight down!",
        "<b>Real-life elbow Bowden drum wrapping (V1 drum retained on arms):</b> Thread two lengths of flexible stainless stranded cable (0.6-0.8 mm) through the anchor holes on the Ø16 mm drum. Wrap <b>1.5-2 tight turns</b> in opposite directions (agonist/antagonist) so tension stays balanced across 0°..120° elbow bend!",
        "<b>Route steel-lined Bowden outer jackets</b> gently from the chest brass collet stops into the upper-arm stops - NO sharp kinks (<20 mm bend radius spikes friction beyond 113 N stand-up load!).",
        "<b>Snap &amp; lock upper arm shells (Plate11 &amp; Plate17):</b> Slide the hidden-flange v123 shells together over the stepped inner lip, securing each hidden internal M3×6 screw before closing the forearm elbow.",
    ],
    "NOTE ON PULLEYS: Only the ARM elbows use cable drums + Bowden jackets in V2. ALL leg joints (hip, knee, ankle) are 100% Bowden-free direct 4-bar steel spoke linkages!",
    "tip",
)

# ==============================================================================
# PAGE 12: SUB-ASSEMBLY 8 - FOREARMS, SCULPTED FISTS & BOSSES
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 8 · PAGE 12",
    "Forearms &amp; Sculpted 4-Finger Fists",
    "Rebuilt v130/v131 Ø9.6 mm internal standoff bosses with ≥1.6 mm solid clamping shelves (Plate07/12/18).",
    "fig12_forearm_and_fist.png",
    [
        ("Plates", "Plate07 (spar/bkts), Plate12 (4 pcs), P18"),
        ("Internal Frame", "spar_beam + bracket_fwd + bracket_rear"),
        ("Stepped Holes", "Ø6.0 step / Ø3.45 bore · 1.56-1.70 mm shelf"),
        ("Fasteners", "8× M3×8 socket cap (4 per forearm)"),
        ("Wrist Cuffs", "Upper/Lower paired shells (Plate18)"),
    ],
    [
        "<b>Dry-fit the internal PETG forearm spar (Plate07):</b> Bolt forearm_shell_bracket_fwd and bracket_rear securely onto V2_L/R_forearm_spar_beam, checking alignment with the elbow hinge pin.",
        "<b>Heat-set M3×5×4 inserts</b> into both forearm brackets squarely at 220°C so the upper and lower sculpted white shells pull tightly together with zero seam gap.",
        "<b>Inspect the rebuilt stepped bosses (Plate12):</b> Look inside forearm_L/R_white_upper &amp; lower - every hole now sits inside a solid <b>Ø9.6 mm cylindrical standoff boss</b> mating flush to the bracket face (no floating tabs or punched-through walls!).",
        "<b>Clamshell close with 4× M3×8 socket screws per arm:</b> Drop each M3 head neatly into the Ø6.0 mm flat-bottom step, finger-start all 4 screws first, then snug alternately so the sculpted 4-finger fist halves align seamlessly.",
        "<b>Snap on grey elbow/wrist cuffs (Plate18):</b> Note each cuff STL prints as a clean left/right paired half; align over the elbow joint seam for the exact stock Q1 silhouette.",
    ],
    "PRINT CHECK: Plate12 has 1 minor overhang notice on forearm_L_white_lower.stl (wrist thumb pocket) - tree_slim supports pop out cleanly with needle-nose pliers. Do NOT pry against the thin fist fingers!",
    "tip",
)

# ==============================================================================
# PAGE 13: SUB-ASSEMBLY 9 - 1-PIECE HEAD, VISOR & ESP/OLED
# ==============================================================================
story += assembly_page(
    "SUB-ASSEMBLY 9 · PAGE 13",
    "1-Piece Head, Visor, OLED &amp; Speaker",
    "Single-piece white head shell + separate black visor + separate L/R ESP rail bracket (Plate07/09/19).",
    "fig13_head_and_neck.png",
    [
        ("Plates", "Plate07 (rails/neck), P09 (head), P19 (visor)"),
        ("Electronics", "ESP32-CAM + 1.3\" or 2×0.96\" OLED + 40 mm spkr"),
        ("Rails", "V2_head_esp_rail_bracket (2 separate L/R pcs)"),
        ("Neck Mount", "V2_neck_post_core + hidden M3×6 button"),
        ("Adhesive", "Hot glue on 40 mm speaker ring (no screw room)"),
    ],
    [
        "<b>Keep head_white_single.stl 1-piece:</b> Confirm the rear/side shell is intact and the tapered camera viewing aperture is smooth with zero support debris inside.",
        "<b>Mount the 40 mm speaker with hot glue:</b> Seat the speaker squarely against the integrated inner circular ring inside the head shell and run 4-5 neat beads of hot glue around the perimeter (tight space prevents screws).",
        "<b>Install separate L &amp; R ESP/OLED rails (Plate07):</b> The STL contains <b>2 separate rail pieces</b> (Left &amp; Right). Slide the ESP32-CAM (6 mm lens depth close to tapered face hole!) and OLED display into the rails so eyes sit vertically close behind the black visor.",
        "<b>Finish the front visor (Plate19):</b> Coat/inlay the eye shield window with tinted black resin if building illuminated animated OLED eyes, then clip/seat head_visor_front.stl cleanly into the front recess.",
        "<b>Join head to torso via V2_neck_post_core:</b> Feed display/camera/speaker wires down through the hollow neck center channel FIRST. Seat neck_post_core squarely and tighten the <b>2× low-profile M3×6 button-head flange screws</b> (T_NECK_L/R, ≤1.5 mm head height so ZERO black notch pokes through!).",
    ],
    "TIP: Test ESP32-CAM video orientation &amp; I2C OLED display animations on the bench BEFORE sealing the front visor permanently!",
    "tip",
)

# ==============================================================================
# PAGE 14: SUB-ASSEMBLY 10 - ELECTRONICS TRAY & BATTERY BAY
# ==============================================================================
story += [
    Paragraph("<font color='#1E64A8' size='8'><b>SUB-ASSEMBLY 10 · PAGE 14</b></font>", S_SM_B),
    Paragraph("Electronics Tray, Battery Cartridge &amp; 3-Rail Wiring", S_TITLE),
    Paragraph("Front PCA9685 + UBEC tray (Plate01), removable rear 2S LiPo cartridge with Q1 handle (Plate08), and STRICT 3-rail voltage isolation.", S_SUB),
    Table([[img_fit("fig14_electronics_battery.png", 134, 82), img_fit("fig18_power_rails_schematic.png", 134, 82)]], colWidths=[136*mm, 136*mm]),
    Spacer(1, 3*mm),
    Table([[
        [
            Paragraph("TRAY &amp; BATTERY ASSEMBLY STEPS", S_H2),
            Paragraph("<b>1.</b> Bolt <b>V2_chest_electronics_tray</b> to the front face of V2_chest_spine_backbone (4× M3×8) keeping cables neatly routed through center slots.", S_BODY),
            Paragraph("<b>2.</b> Mount <b>PCA9685</b>, <b>6.5-6.8 V ≥12 A UBEC</b>, <b>6.0 V ≥10 A UBEC</b>, and <b>5.0 V Mini560</b> on M2.5/M3 nylon standoffs so zero solder joints touch PETG or aluminum servo cases.", S_BODY),
            Paragraph("<b>3.</b> Bolt <b>V2_back_battery_bay_frame</b> to the rear spine bosses (verify pack thickness clears rear spine before tightening!).", S_BODY),
            Paragraph("<b>4.</b> Fit the DC charge jack bezel (V2_back_dc_jack_bezel), rocker power switch, and green status LED diffuser (V2_back_led_diffuser) into V2_back_battery_cartridge.", S_BODY),
            Paragraph("<b>5.</b> Slide your <b>2S 850-1000 mAh LiPo</b> inside the cartridge with foam padding and snap the XT30/XT60 lead cleanly to the switched distribution bus.", S_BODY),
        ],
        [
            Paragraph("CRITICAL PRE-POWER MULTIMETER CHECK", S_H2),
            box_callout("STOP! NEVER PLUG ANY SERVO IN UNTIL ALL 3 VOLTAGES READ CORRECTLY ON A MULTIMETER:<br/>• Rail 1 (FT7125M hip_pitch): 7.4-8.4 V (2S direct)<br/>• Rail 2 (DEAO 20kg knee/ankle): 6.50-6.80 V MAX!<br/>• Rail 3 (MG996R arms/roll): 6.00 V MAX · Logic: 5.00 V!", "danger"),
            Spacer(1, 2.5*mm),
            Paragraph("• Verify <b>continuity between ALL GNDs</b> (LiPo -, both UBECs -, PCA9685 GND, ESP32 GND) before applying PWM signals - floating ground makes servos twitch wildly at full torque!", S_BODY),
            Paragraph("• Add an inline <b>20 A mini blade fuse</b> on the positive LiPo wire and a <b>1000-2200 µF 10 V low-ESR cap</b> across PCA9685 V+/GND to absorb startup spikes.", S_BODY),
        ]
    ]], colWidths=[136*mm, 136*mm], style=TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"), ("RIGHTPADDING",(0,0),(0,0),4*mm)])),
    PageBreak(),
]

# ==============================================================================
# PAGE 15: OUTER SHELL INSTALLATION - TORSO & TRIM
# ==============================================================================
story += assembly_page(
    "OUTER SHELLS · PAGE 15",
    "Torso Shell, Hidden Flanges &amp; Trim",
    "Zero-exterior-screw v123 torso halves with stepped lip + Z=0 split trims (Plate09, 10, 19, 21).",
    "fig15_torso_shells.png",
    [
        ("Plates", "P09 (head/trim), P10 (back), P19, P21"),
        ("Flange Screws", "4× M3×6 button (T_WAIST + T_NECK)"),
        ("Split Parts", "torso_0_back (2), torso_1_trim (3), waist (3)"),
        ("Indicator", "torso_blue_chest_indicator (Plate19)"),
        ("Exterior Check", "0 blue pokes · 0 black neck notch!"),
    ],
    [
        "<b>Note v131 flat-on-bed trim splits:</b> torso_torso_0_back (2 pcs), torso_torso_1_trim (3 pcs), and torso_slate_waist (3 pcs) now print completely flat at <b>Z=0</b> - no 8 cm floating mid-air supports! Dry-fit each pair carefully.",
        "<b>Install blue chest LED lens (Plate19)</b> inside the front recess of torso_torso_0_front (Plate21) with a tiny dot of clear CA/epoxy from the inside ONLY.",
        "<b>Verify internal clearance before closing:</b> Confirm the 2S LiPo rear battery bay frame clears the rear handle cutout cleanly, and the PCA9685 harnesses tuck completely inside the chest pillars.",
        "<b>Engage the stepped perimeter lip:</b> Bring torso_torso_0_front and torso_torso_0_back together straight along X so the stepped inner lip seats flush with zero hairline crack.",
        "<b>Lock the 4 hidden M3×6 flange screws:</b> Tighten T_WAIST_L/R (Z=360.5) and T_NECK_L/R (Z=502.5, low-profile ≤1.5 mm button head!). Press/glue the 3 slate waist strips and shoulder collar trim flush along the stock seam lines.",
    ],
    "TIP: Leave the torso halves un-bolted until after you verify ALL 14 servos move cleanly under live PWM control (Page 18) - you'll save yourself re-opening the chest!",
    "tip",
)

# ==============================================================================
# PAGE 16: OUTER SHELL INSTALLATION - LEG SHELLS & CUFFS
# ==============================================================================
story += assembly_page(
    "OUTER SHELLS · PAGE 16",
    "Leg Outer Shells &amp; Grey Joint Cuffs",
    "Exact alignment of ALL stepped M3 counterbores onto their 30× brass inserts (Plates 13-20).",
    "fig16_leg_shells.png",
    [
        ("Plates", "P13-P18 + P20 (PLA 15%, 3 walls)"),
        ("Pelvis", "4× M3×8 -> pelvis_dual_625zz_cradle"),
        ("Hip Pitch", "3× M3×8 per side -> pelvis_yoke drop-tabs"),
        ("Thigh / Shin", "1× M3 (thigh) + 4× M3 (shin) per side"),
        ("Ankle / Knee", "Cleaned U-arch cuffs (Plate18, 0 warns!)"),
    ],
    [
        "<b>Pelvis (Plate13 + Plate17):</b> Fit pelvis_white_front/back over the 4 brass inserts on V2_pelvis_dual_625zz_cradle with 4× M3×8 socket screws (recessed below skin). Snap pelvis_grey_collar_front/back along the waist ring.",
        "<b>Hip Pitch (Plate13 + Plate17):</b> Align hip_pitch_L/R_white_front/back over the 3 drop-tab inserts on each pelvis_yoke (3× M3×8). Check that the top rim screw sits comfortably snug without distorting the outer arc.",
        "<b>Thigh (Plate14 + Plate15/16):</b> Fit hip_roll white covers, then clamp thigh_white_front/back onto the knee carrier's triangular side-bracket inserts (M3×8). Sweep knee 0°..120° before tightening fully!",
        "<b>Shin &amp; Knee Cuffs (Plate15/16 + Plate18):</b> Note shin_L/R_white_back prints as 2 clean flat-on-bed halves (main calf + lower heel cuff). Seat the rebuilt shin_grey_knee_front/back covers over the knee boss and fasten all 4× M3×8 stepped screws per shin.",
        "<b>Ankle Cuffs &amp; Foot Upper (Plate18 + Plate20):</b> Fit the smooth solid ankle_L/R_grey_cuff U-arches around the ankle joint. Note: the hidden bottom corner seats snugly inside foot_white_upper's side slot (~421 mm³ overlap kept intentionally to preserve solid cuff walls - lightly chamfer/sand if tight during dry-fit!).",
    ],
    "HONEST FIT NOTE: Every M3 shell hole MUST start easily by finger before using the Allen key. If a hole resists, pause and verify the PETG insert underneath isn't tilted - never force-cross-thread brass!",
    "tip",
)

# ==============================================================================
# PAGE 17: COMPLETE 21-PLATE BAMBU LAB A1 PRINT GUIDE
# ==============================================================================
pl_rows = [[Paragraph("<b>Plate</b>", S_TBL_H), Paragraph("<b>Mat</b>", S_TBL_H), Paragraph("<b>Weight</b>", S_TBL_H), Paragraph("<b>Time</b>", S_TBL_H), Paragraph("<b>Notice / Key Parts</b>", S_TBL_H)]]
for pl in SLICE["plates"]:
    short = pl["plate"].replace(".3mf", "").replace("_PETG", "").replace("_PLA", "")
    wn = "Overhang" if pl["warning_message"] else "OK"
    if pl["cached"]: wn += " (cached)"
    pl_rows.append([
        Paragraph(short, S_TBL),
        Paragraph(pl["material"], S_TBL),
        Paragraph(f"{pl['filament_g']:.1f} g", S_TBL),
        Paragraph(pl["print_time_str"], S_TBL),
        Paragraph(wn, S_TBL),
    ])
pl_tbl = Table(pl_rows, colWidths=[66*mm, 12*mm, 15*mm, 19*mm, 24*mm], repeatRows=1)
pl_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), NAVY),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, BG_ALT]),
    ("GRID", (0,0), (-1,-1), 0.3, BORDER),
    ("LEFTPADDING",(0,0),(-1,-1),3), ("RIGHTPADDING",(0,0),(-1,-1),3),
    ("TOPPADDING",(0,0),(-1,-1),1.8), ("BOTTOMPADDING",(0,0),(-1,-1),1.8),
]))
p17_tbl = Table([[
    [img_fit("fig17_key_plates_grid.png", 132, 102), Spacer(1, 3*mm),
     Paragraph("<b>PETG Plates (01-08):</b> 245°C nozzle / 75°C bed · 0.16 mm layers · 5-6 walls · 60% gyroid (100% zig-zag on Plate04!). <i>Dry PETG 4-6 h @ 60°C before printing!</i>", S_SM),
     Spacer(1, 1.5*mm),
     Paragraph("<b>PLA Shell Plates (09-21):</b> 220°C nozzle / 65°C bed · 0.16 mm layers · 3 walls · 15-20% gyroid · tree_slim supports. <b>Open individual Plate09-21 .3mf files</b> so each carries its exact PLA filament preset (zero AMS needed!).", S_SM),
     Spacer(1, 2*mm),
     box_callout(f"TOTALS ({SLICE['version']}): {SLICE['total_petg_g']} g PETG + {SLICE['total_pla_g']} g PLA = {SLICE['total_filament_g']} g  |  {SLICE['total_print_time_str']}  |  {SLICE['warnings_count']} minor overhang notices (all rc=0 Success).", "tip")],
    pl_tbl
]], colWidths=[134*mm, 138*mm])
p17_tbl.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"), ("RIGHTPADDING",(0,0),(0,0),4*mm)]))
story += [
    Paragraph("<font color='#1E64A8' size='8'><b>PRINT REFERENCE · PAGE 17</b></font>", S_SM_B),
    Paragraph("21-Plate Bambu Lab A1 Print Matrix &amp; Key Beds", S_TITLE),
    Paragraph("Exact slicer estimates from Bambu Studio 02.09.02.65 CLI (V2_SLICE_RESULTS.json). Bed previews show actual packed .3mf layouts.", S_SUB),
    p17_tbl, PageBreak(),
]

# ==============================================================================
# PAGE 18: PRE-POWER BENCH TEST, CALIBRATION & SIGN-OFF CHECKLIST
# ==============================================================================
chk_rows = [
    [Paragraph("<b>[  ]</b>", S_TBL_H), Paragraph("<b>Gate</b>", S_TBL_H), Paragraph("<b>Verification Step (Do NOT Skip!)</b>", S_TBL_H), Paragraph("<b>Pass Criteria / Measured Value</b>", S_TBL_H)],
    ["[  ]", "1. DEAO Caliper", "Measure 1× real DEAO 20kg servo before buying all 4", "Base-to-flange 40.5-42.0 mm, ear 2.7 mm: ________ mm"],
    ["[  ]", "2. Voltage Rails", "Measure all 3 power rails + 5 V logic BEFORE plugging servos", "R1: ____V (≤8.4)  R2: ____V (6.5-6.8)  R3: ____V (6.0)"],
    ["[  ]", "3. Bearing Press", "Press 14× 625ZZ + 4× 623ZZ squarely by OUTER race only", "Zero tilt, silky spin, zero dust-shield drag"],
    ["[  ]", "4. Split Stacks", "Assemble v131 hip spacer, knee tongue hub, ankle 1.43 mm washer", "0.00 mm³ steel hit · D-flats filed · grub screws tight"],
    ["[  ]", "5. Spoke Lengths", "Cut & Z-bend 4× Ø2.0 spokes + 1× Ø3.0 R_hip rod", "54.6 / 94.3 (Ø3!) / 31.5 / 43.7 / 35.1 mm C-to-C"],
    ["[  ]", "6. Neutral Clock", "Send 1500 µs neutral pulse BEFORE bolting ANY horn", "HP L146°/R150° · Knee 48° · Ank 145°/180°"],
    ["[  ]", "7. Manual Sweep", "Unpowered hand sweep on every joint before wiring PCA9685", "Hip -97°..+46° · Roll -5°..+8.5° · Ank -55°..+23°"],
    ["[  ]", "8. Current Limit", "First power-up with bench supply limited to 2 A (or 1 joint/time)", "Idle draw normal; zero buzzing against hard stops"],
    ["[  ]", "9. Inserts / Ears", "Test all 30× M3×5×4 inserts &amp; 32× servo ear bolts", "Flush heads, zero stripped plastic, zero cracks"],
    ["[  ]", "10. Shell Dry-Fit", "Verify ankle cuff hidden corner, waist trim &amp; battery cartridge", "Clean slide-out pack; zero exterior blue/black pokes"],
    ["[  ]", "11. Head / ESP", "Verify ESP32-CAM feed, OLED eyes, 40 mm speaker before visor seal", "Clear wide FOV through tapered cam aperture"],
    ["[  ]", "12. Sign-Off", "Set fabrication_ready: true &amp; unlock RL policy deployment!", "Signed: ____________________   Date: ____________"],
]
chk_tbl = Table([[Paragraph(c, S_TBL) if r > 0 else c for c in row] for r, row in enumerate(chk_rows)],
                colWidths=[11*mm, 30*mm, 128*mm, 102*mm], repeatRows=1)
chk_tbl.setStyle(TableStyle([
    ("BACKGROUND", (0,0), (-1,0), TEAL),
    ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, BG_ALT]),
    ("GRID", (0,0), (-1,-1), 0.35, BORDER),
    ("LEFTPADDING",(0,0),(-1,-1),4.5), ("RIGHTPADDING",(0,0),(-1,-1),4.5),
    ("TOPPADDING",(0,0),(-1,-1),4.2), ("BOTTOMPADDING",(0,0),(-1,-1),4.2),
    ("VALIGN",(0,0),(-1,-1),"MIDDLE"),
]))
story += [
    Paragraph("<font color='#148C5A' size='8'><b>FINAL GATE · PAGE 18</b></font>", S_SM_B),
    Paragraph("Pre-Power Bench Test &amp; Safety Sign-Off Checklist", S_TITLE),
    Paragraph("Print this page and check off each box with a pen on your workbench. Keep RL training paused until Gate 12 passes!", S_SUB),
    Spacer(1, 2*mm),
    chk_tbl,
    Spacer(1, 5*mm),
    Table([[
        Paragraph("<b>Quick Troubleshooting Reference</b><br/>• <b>Joint binds halfway through sweep?</b> Check Z-bend rod clearance &amp; verify spacer sleeve isn't thicker than bearing spacing (hip: 12.40 mm, knee tongue: 11.94 mm).<br/>• <b>Foot wobbles on flat desk?</b> Check foot_L/R_grey_sole_trim bottom flatness &amp; tighten both medial M3 torque-cheek bolts onto ankle_crank_leaf.", S_BODY),
        Paragraph("<b>Key Project Files</b><br/>• Master 21-plate 3MF: <font color='#1E64A8'>bambu_a1_plates/Q1_V2_All_21_Plates_Master_BambuA1.3mf</font><br/>• Slice report JSON: <font color='#1E64A8'>bambu_a1_plates/V2_SLICE_RESULTS.json</font><br/>• Spec &amp; CAD notes: <font color='#1E64A8'>06_Q1_V2_NoBowden_CAD/V2_SPEC.md</font><br/>• Live 3D viewer: <font color='#1E64A8'>http://127.0.0.1:8766/viewer/index.html?v=129</font>", S_BODY),
    ]], colWidths=[136*mm, 136*mm], style=TableStyle([
        ("BACKGROUND",(0,0),(-1,-1),BG_ALT),
        ("BOX",(0,0),(-1,-1),0.5,BORDER),
        ("VALIGN",(0,0),(-1,-1),"TOP"),
        ("LEFTPADDING",(0,0),(-1,-1),7), ("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),6), ("BOTTOMPADDING",(0,0),(-1,-1),6),
    ])),
]

doc = SimpleDocTemplate(str(OUT_PDF), pagesize=landscape(A4),
                        leftMargin=ML, rightMargin=MR, topMargin=MT, bottomMargin=MB,
                        title="Q1 V2 No-Bowden Complete Assembly Guide (v131)",
                        author="Antigravity CAD/Mechanical Engineering")
doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
print(f"PDF WRITTEN: {OUT_PDF} ({OUT_PDF.stat().st_size/1e6:.2f} MB)")
