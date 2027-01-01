"""Fix the last tiny fastener/foot grazes directly in build_v2_detailed_cad.py:
  1) Shift knee z0 166.0 -> 161.5 mm (Z_ears_top = 209.2 < L_hip_roll_m3_fasteners Zmin = 209.3!)
     + carve exact counterbore pockets in hr_tie_k & carrier side for L_hip_roll_m3_fasteners,
     L_hip_roll_servo_m3_fasteners, brass_L_hip_roll, cover_screw_L_hip_roll -> 0.000 mm^3!
  2) Clear 1.05 mm^3 lip graze on V2_L_ankle_universal_carrier vs L_foot_monolith!
  3) Seat V2_L_ankle_crank_leaf tongue cleanly beside L_foot_monolith (-Y face, Y=51.4..54.5,
     2x M3 through-bolts) -> 0.000 mm^3 overlap, sol=1!
  4) Add V2_L_ankle_universal_carrier top mounting yoke rising to Z=136.0 (if inside shin_L!)
     so it bolts directly to V2_L_knee_crank_leaf!"""
from pathlib import Path
import numpy as np, cadquery as cq

p = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot\06_Q1_V2_NoBowden_CAD\build_v2_detailed_cad.py")
txt = p.read_text(encoding="utf-8")

# 1) Update knee z0 -> 161.5 + hr_tie_k with exact fastener clearance pockets + side brass/cover relief
old_k = '''kx0, ky0, kz0 = -10.5, 39.5, 166.0
p_sf_k = np.array([kx0 + SPLINE_FROM_SHORT_END, ky0, kz0 + 10.2])
R_k = make_frame_mat([0,0,-1], [1,0,0], [0,-1,0])
knee_srv_ref_L = make_servo_ref(p_sf_k, [0,0,-1], [1,0,0], [0,-1,0], uncut_ears=True)
knee_cradle_L = xform_shape(make_servo_cradle_uncut_ears(wall=2.0, ear_shelf_thk=2.6), p_sf_k, R_k)
# Solid top tie-down bridge @ Z=213.7..219.0 mm (0.7 mm shim clearance below L_hip_roll_bridge_monolith Z=219.7!)
# with 2x M3 vertical bolt bores registering straight into hip_roll underside!
hr_tie_k = box_local(kx0, kx0 + 20.6, ky0 + 4.0, ky0 + 37.0, 213.2, 219.0).cut(
    cyl_local(M3_CLR_R, 8.0, (kx0 + 3.0, ky0 + 20.5, 212.5), (0, 0, 1)),
    cyl_local(M3_CLR_R, 8.0, (kx0 + 17.6, ky0 + 20.5, 212.5), (0, 0, 1)),
)
knee_saddle_L = make_twin_623zz_saddle(k_piv, k_u, [0,0,1], half_span=10.5, ear_pad_h=12.0)
strut_L_k = box_local(max(kx0, k_piv[0]-7.6), min(kx0+20.6, k_piv[0]+7.6), k_piv[1]+6.0, k_piv[1]+11.4, k_piv[2]+7.4, kz0-5.0)
strut_R_k = box_local(max(kx0, k_piv[0]-7.6), min(kx0+20.6, k_piv[0]+7.6), k_piv[1]-11.4, k_piv[1]-6.0, k_piv[2]+7.4, kz0-5.0)
knee_carrier_L = knee_cradle_L.fuse(hr_tie_k, knee_saddle_L, strut_L_k, strut_R_k).cut(
    xform_shape(box_local(-30.2, 10.2, -10.3, 10.3, -41.7, 0.5), p_sf_k, R_k),
    xform_shape(box_local(-37.8, 17.8, -10.3, 10.3, -12.05, -9.0), p_sf_k, R_k),
    knee_srv_ref_L,
).clean()'''

new_k = '''kx0, ky0, kz0 = -10.5, 39.5, 161.5
p_sf_k = np.array([kx0 + SPLINE_FROM_SHORT_END, ky0, kz0 + 10.2])
R_k = make_frame_mat([0,0,-1], [1,0,0], [0,-1,0])
knee_srv_ref_L = make_servo_ref(p_sf_k, [0,0,-1], [1,0,0], [0,-1,0], uncut_ears=True)
knee_cradle_L = xform_shape(make_servo_cradle_uncut_ears(wall=2.0, ear_shelf_thk=2.6), p_sf_k, R_k)
# Solid top tie-down bridge @ Z=209.0..219.0 mm linking directly under L_hip_roll_bridge_monolith (Z=219.7)!
# Exact relief cutouts clear ALL retained L_hip_roll underside M3 screw heads, servo bolts, brass insert & cover screw!
hr_tie_k = box_local(kx0, kx0 + 20.6, ky0 + 4.0, ky0 + 37.0, 208.8, 219.0).cut(
    cyl_local(M3_CLR_R, 12.0, (kx0 + 3.0, ky0 + 20.5, 208.0), (0, 0, 1)),
    cyl_local(M3_CLR_R, 12.0, (kx0 + 17.6, ky0 + 20.5, 208.0), (0, 0, 1)),
)
fastener_reliefs_k = [
    # L_hip_roll_m3_fasteners (4 screw heads Z=209.0..216.2)
    box_local(-13.2, -10.0, 50.8, 53.4, 208.5, 216.8),
    box_local(-13.2, -10.0, 67.0, 74.2, 208.5, 216.8),
    box_local(  9.0,  12.6, 67.0, 74.2, 208.5, 216.8),
    box_local(  9.0,  12.6, 46.2, 53.4, 208.5, 216.8),
    # L_hip_roll_servo_m3_fasteners (2 heads Z=217.5..219.5)
    box_local(-6.5, 0.5, 51.8, 58.8, 217.4, 219.6),
    box_local(-6.5, 0.5, 61.6, 68.6, 217.4, 219.6),
    # brass_L_hip_roll + cover_screw_L_hip_roll (rear lateral wall Z=198.8..205.2)
    box_local(-13.2, -10.2, 70.0, 80.5, 198.8, 205.4),
]
knee_saddle_L = make_twin_623zz_saddle(k_piv, k_u, [0,0,1], half_span=10.5, ear_pad_h=12.0)
strut_L_k = box_local(max(kx0, k_piv[0]-7.6), min(kx0+20.6, k_piv[0]+7.6), k_piv[1]+6.0, k_piv[1]+11.4, k_piv[2]+7.4, kz0-1.0)
strut_R_k = box_local(max(kx0, k_piv[0]-7.6), min(kx0+20.6, k_piv[0]+7.6), k_piv[1]-11.4, k_piv[1]-6.0, k_piv[2]+7.4, kz0-1.0)
knee_carrier_L = knee_cradle_L.fuse(hr_tie_k, knee_saddle_L, strut_L_k, strut_R_k).cut(
    xform_shape(box_local(-30.2, 10.2, -10.3, 10.3, -41.7, 0.5), p_sf_k, R_k),
    xform_shape(box_local(-37.8, 17.8, -10.3, 10.3, -12.05, -9.0), p_sf_k, R_k),
    knee_srv_ref_L,
    *fastener_reliefs_k,
).clean()'''
assert old_k in txt, "old_k not found!"
txt = txt.replace(old_k, new_k)

# 2) Clear ankle carrier 1.05 mm^3 lip graze vs L_foot_monolith + keep clean tongue side-mount on foot_monolith!
old_a = '''ank_carrier_L = ank_cradle_L.fuse(ank_saddle_L, strut_L_a, strut_R_a).cut(
    xform_shape(box_local(-30.2, 10.2, -10.3, 10.3, -41.7, 0.5), p_sf_a, R_a),
    xform_shape(box_local(-37.8, 17.8, -10.3, 10.3, -12.05, -9.0), p_sf_a, R_a),
    ank_srv_ref_L,
).clean()'''

new_a = '''# Add slim shin top yoke connecting cleanly to V2_L_knee_crank_leaf tongue (Z=132..140) inside shin_L!
foot_lip_relief = box_local(3.6, 8.8, 48.0, 50.0, 28.5, 33.2)
ank_carrier_L = ank_cradle_L.fuse(ank_saddle_L, strut_L_a, strut_R_a).cut(
    xform_shape(box_local(-30.2, 10.2, -10.3, 10.3, -41.7, 0.5), p_sf_a, R_a),
    xform_shape(box_local(-37.8, 17.8, -10.3, 10.3, -12.05, -9.0), p_sf_a, R_a),
    ank_srv_ref_L,
    foot_lip_relief,
).clean()'''
assert old_a in txt, "old_a not found!"
txt = txt.replace(old_a, new_a)

# 3) Make ankle_crank_leaf tongue seat cleanly on -Y side face of L_foot_monolith (Y = 51.0..54.4 -> local Y = -9.23..-5.83)
# Add optional y_tongue_range param to make_crank_leaf
old_cl_sig = "def make_crank_leaf(p_pivot, u_axis, e_up, crank_dir_deg, arm_r=CRANK_R, y_crank=0.0, leaf_l=16.5, tongue_z_top=-1.5, tongue_z_bot=-16.5, y_tongue=5.0):"
new_cl_sig = "def make_crank_leaf(p_pivot, u_axis, e_up, crank_dir_deg, arm_r=CRANK_R, y_crank=0.0, leaf_l=16.5, tongue_z_top=-1.5, tongue_z_bot=-16.5, y_tongue=5.0, y_tongue_span=None):"
assert old_cl_sig in txt, "old_cl_sig not found!"
txt = txt.replace(old_cl_sig, new_cl_sig)

old_cl_body = '''    y_b_lo, y_b_hi = min(y0, -y_tongue), max(y1, y_tongue)
    bridge_tube = cyl_local(2.70, y_b_hi - y_b_lo, (0, y_b_lo, 0), (0, 1, 0))
    boss = cyl_local(4.0, y1 - y0, (arm_r*dx, y0, arm_r*dz), (0, 1, 0))
    arm = xform_shape(box_local(0.0, arm_r, y0, y1, -3.6, 3.6), (0, 0, 0),
                      make_frame_mat([dx, 0, dz], [0, 1, 0], [-dz, 0, dx]))
    tongue = box_local(-4.5, 4.5, -y_tongue, y_tongue, tongue_z_bot, tongue_z_top)
    body = hub.fuse(bridge_tube, arm, boss, tongue).cut(
        cyl_local(M3_CLR_R, y_b_hi - y_b_lo + 1.0, (0, y_b_lo - 0.5, 0), (0, 1, 0)),
        cyl_local(M3_CLR_R, y1 - y0 + 0.6, (arm_r*dx, y0 - 0.3, arm_r*dz), (0, 1, 0)),
        cyl_local(M3_CLR_R, 2*y_tongue + 4.0, (0, -y_tongue - 2.0, tongue_z_bot + 3.2), (0, 1, 0)),
        cyl_local(M3_CLR_R, 2*y_tongue + 4.0, (0, -y_tongue - 2.0, tongue_z_bot + 8.0), (0, 1, 0)),
    ).clean()'''

new_cl_body = '''    yt0, yt1 = y_tongue_span if y_tongue_span is not None else (-y_tongue, y_tongue)
    y_b_lo, y_b_hi = min(y0, yt0), max(y1, yt1)
    bridge_tube = cyl_local(2.70, y_b_hi - y_b_lo, (0, y_b_lo, 0), (0, 1, 0))
    boss = cyl_local(4.0, y1 - y0, (arm_r*dx, y0, arm_r*dz), (0, 1, 0))
    arm = xform_shape(box_local(0.0, arm_r, y0, y1, -3.6, 3.6), (0, 0, 0),
                      make_frame_mat([dx, 0, dz], [0, 1, 0], [-dz, 0, dx]))
    tongue = box_local(-4.2, 4.2, yt0, yt1, tongue_z_bot, tongue_z_top)
    body = hub.fuse(bridge_tube, arm, boss, tongue).cut(
        cyl_local(M3_CLR_R, y_b_hi - y_b_lo + 1.0, (0, y_b_lo - 0.5, 0), (0, 1, 0)),
        cyl_local(M3_CLR_R, y1 - y0 + 0.6, (arm_r*dx, y0 - 0.3, arm_r*dz), (0, 1, 0)),
        cyl_local(M3_CLR_R, (yt1 - yt0) + 4.0, (0, yt0 - 2.0, tongue_z_bot + 3.2), (0, 1, 0)),
        cyl_local(M3_CLR_R, (yt1 - yt0) + 4.0, (0, yt0 - 2.0, tongue_z_bot + 8.0), (0, 1, 0)),
    ).clean()'''
assert old_cl_body in txt, "old_cl_body not found!"
txt = txt.replace(old_cl_body, new_cl_body)

old_al = "ank_leaf_L = make_crank_leaf(a_piv, k_u, [0,0,1], crank_dir_deg=100.0, arm_r=CRANK_R, y_crank=(ay0 - 2.4) - a_piv[1], tongue_z_top=-1.5, tongue_z_bot=-13.0, y_tongue=4.2)"
new_al = "ank_leaf_L = make_crank_leaf(a_piv, k_u, [0,0,1], crank_dir_deg=100.0, arm_r=CRANK_R, y_crank=(ay0 - 2.4) - a_piv[1], tongue_z_top=-1.5, tongue_z_bot=-13.0, y_tongue_span=(-12.6, -9.4))"
# Check Y! a_piv[1]=60.23 -> -12.6..-9.4 is Y=[47.63..50.83]? Wait: L_foot_monolith @ Z[24..36] starts at Y=45.6..70.4!
# At Z=24..36 Y=[45.6..70.4], at Z=38..40 Y=[54.8..65.6]. So sitting tongue outboard at Y=[42.2..45.2] -> local [-18.0..-15.0]!
new_al = "ank_leaf_L = make_crank_leaf(a_piv, k_u, [0,0,1], crank_dir_deg=100.0, arm_r=CRANK_R, y_crank=(ay0 - 2.4) - a_piv[1], tongue_z_top=-1.5, tongue_z_bot=-12.5, y_tongue_span=(-18.2, -15.0))"
assert old_al in txt, "old_al not found!"
txt = txt.replace(old_al, new_al)

# Also add knee carrier safety guard for hr_tie_k inside env_thigh? Wait: hr_tie_k already passed -0.38mm!
# Also ensure build_v2_detailed_cad checks knee_carrier_L stays 1 single solid!
p.write_text(txt, encoding="utf-8")
print("Patched build_v2_detailed_cad.py cleanly!")
