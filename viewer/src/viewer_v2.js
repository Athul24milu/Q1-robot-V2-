import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { TransformControls } from "three/addons/controls/TransformControls.js";

const viewport = document.getElementById("viewport");
const loadingEl = document.getElementById("loading");
const partInfo = document.getElementById("part-info");

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(36, viewport.clientWidth / viewport.clientHeight, 0.005, 10);
camera.position.set(0.68, 0.44, 0.72);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(viewport.clientWidth, viewport.clientHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
viewport.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.target.set(0.0, 0.28, 0.0);

const transform = new TransformControls(camera, renderer.domElement);
transform.setSpace("world");
transform.setSize(0.75);
const transformHelper = transform.getHelper();
scene.add(transformHelper);
const gizmoPivot = new THREE.Object3D();
scene.add(gizmoPivot);
let dragStartState = null;
transform.addEventListener("dragging-changed", (ev) => {
  controls.enabled = !ev.value;
  if (ev.value && selected) {
    dragStartState = {
      pivotPos: gizmoPivot.position.clone(),
      pivotQuat: gizmoPivot.quaternion.clone(),
      objWorldPos: selected.obj.getWorldPosition(new THREE.Vector3()),
      objWorldQuat: selected.obj.getWorldQuaternion(new THREE.Quaternion()),
    };
  } else {
    dragStartState = null;
  }
});

scene.add(new THREE.HemisphereLight(0xd9ecff, 0x26323e, 1.3));
const key = new THREE.DirectionalLight(0xffffff, 1.9);
key.position.set(0.9, 1.4, 0.8);
scene.add(key);
const fill = new THREE.DirectionalLight(0x8ec5ff, 0.9);
fill.position.set(-0.9, 0.6, -0.8);
scene.add(fill);
const rim = new THREE.DirectionalLight(0xffdfb0, 0.6);
rim.position.set(0.0, 0.5, -1.2);
scene.add(rim);

const grid = new THREE.GridHelper(1.2, 24, 0x2d4358, 0x182532);
scene.add(grid);

// Exact glTF transform: (x, y, z)_CAD_mm -> (x*0.001, z*0.001, -y*0.001)
const camTarget = (xMm, yMm, zMm) => new THREE.Vector3(xMm * 0.001, zMm * 0.001, -yMm * 0.001);
const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);

const PRESETS = {
  full:  { pos: new THREE.Vector3(0.72, 0.46, 0.68), tgt: camTarget(0, 0, 295) },
  head:  { pos: new THREE.Vector3(0.18, 0.59, 0.14), tgt: camTarget(16, 0, 550) },
  headtop: { pos: new THREE.Vector3(0.06, 0.72, 0.08), tgt: camTarget(-4, 0, 580) },
  chest: { pos: new THREE.Vector3(0.24, 0.42, 0.22), tgt: camTarget(0, 0, 382) },
  elbow: { pos: new THREE.Vector3(0.06, 0.445, -0.14), tgt: camTarget(4, 44, 434) },
  waist: { pos: new THREE.Vector3(0.24, 0.35, -0.22), tgt: camTarget(0, 0, 338) },
  hiproll: { pos: new THREE.Vector3(0.16, 0.29, -0.21), tgt: camTarget(0, 56, 260) },
  knee:  { pos: new THREE.Vector3(0.18, 0.21, -0.22), tgt: camTarget(-4, 58, 180) },
  ankle: { pos: new THREE.Vector3(0.16, 0.105, -0.20), tgt: camTarget(-4, 58, 70.5) },
  side:  { pos: new THREE.Vector3(0.0,  0.31, -0.92), tgt: camTarget(0, 0, 295) },
  back:  { pos: new THREE.Vector3(-1.08, 0.34, 0.08), tgt: camTarget(0, 0, 295) },
  front: { pos: new THREE.Vector3(1.08,  0.34, 0.08), tgt: camTarget(0, 0, 295) },
  split2pc: { pos: new THREE.Vector3(0.32, 0.49, 0.40), tgt: camTarget(0, 0, 448) },
};

// Exact CAD-registered 4-bar joint pivots & axes (glTF meters, Y-up, det = +1)
const RIG_DATA = {
  L: {
    hip_pitch:   { p: v3([ 0.000998, 0.288014, -0.044993]), a: v3([0.0, -0.34202, -0.939693]).normalize() },
    hip_roll:    { p: v3([ 0.000998, 0.258338, -0.060231]), a: v3([1.0,  0.0,      0.0     ]).normalize() },
    knee_pitch:  { p: v3([-0.008977, 0.148446, -0.060231]), a: v3([0.0,  0.0,     -1.0     ]).normalize() },
    ankle_pitch: { p: v3([ 0.001008, 0.035403, -0.060231]), a: v3([0.0,  0.0,     -1.0     ]).normalize() },
    hp_horn:     { p: v3([ 0.008998, 0.353166, -0.023875]), pin: v3([ 0.000697, 0.357689, -0.027756]) },
    knee_horn:   { p: v3([-0.000300, 0.178700, -0.039900]), pin: v3([ 0.006057, 0.185760, -0.037900]) },
    ank_horn:    { p: v3([-0.001300, 0.114200, -0.041400]), pin: v3([-0.005805, 0.117355, -0.039650]) },
    ank_relay:   { p: v3([ 0.000000, 0.070500, -0.044800]), pin2: v3([-0.006500, 0.070500, -0.044800]) },
    shoulder_pitch: { p: v3([-0.005653, 0.476552, -0.057746]), a: v3([0.0, 0.087156, -0.996195]).normalize() },
    shoulder_roll:  { p: v3([-0.005653, 0.478627, -0.081462]), a: v3([1.0, 0.0,      0.0     ]).normalize() },
    elbow_pitch:    { p: v3([ 0.000998, 0.382734, -0.081462]), a: v3([0.0, 0.0,     -1.0     ]).normalize() },
    elbow_drum:     { p: v3([ 0.004000, 0.431000, -0.043800]), a: v3([0.0, 0.0,     -1.0     ]).normalize() },
  },
  R: {
    hip_pitch:   { p: v3([ 0.000998, 0.288014,  0.044993]), a: v3([0.0, -0.34202,  0.939693]).normalize() },
    hip_roll:    { p: v3([ 0.000998, 0.258338,  0.060231]), a: v3([1.0,  0.0,      0.0     ]).normalize() },
    knee_pitch:  { p: v3([-0.008977, 0.148446,  0.060231]), a: v3([0.0,  0.0,      1.0     ]).normalize() },
    ankle_pitch: { p: v3([ 0.001008, 0.035403,  0.060231]), a: v3([0.0,  0.0,      1.0     ]).normalize() },
    hp_horn:     { p: v3([ 0.008998, 0.390754,  0.037556]), pin: v3([ 0.000372, 0.394620,  0.041730]) },
    knee_horn:   { p: v3([-0.000300, 0.178700,  0.039900]), pin: v3([ 0.006057, 0.185760,  0.037900]) },
    ank_horn:    { p: v3([-0.001300, 0.114200,  0.041400]), pin: v3([-0.005805, 0.117355,  0.039650]) },
    ank_relay:   { p: v3([ 0.000000, 0.070500,  0.044800]), pin2: v3([-0.006500, 0.070500,  0.044800]) },
    shoulder_pitch: { p: v3([-0.005653, 0.476552,  0.057746]), a: v3([0.0, 0.087156,  0.996195]).normalize() },
    shoulder_roll:  { p: v3([-0.005653, 0.478627,  0.081462]), a: v3([1.0, 0.0,      0.0     ]).normalize() },
    elbow_pitch:    { p: v3([ 0.000998, 0.382734,  0.081462]), a: v3([0.0, 0.0,      1.0     ]).normalize() },
    elbow_drum:     { p: v3([ 0.004000, 0.431000,  0.043800]), a: v3([0.0, 0.0,      1.0     ]).normalize() },
  },
};

// Build exact kinematic hierarchy groups (in glTF world space, parented with exact local offsets)
const rigNodes = { L: null, R: null };
const baseNode = new THREE.Group();
scene.add(baseNode);
// Removable Front Face sub-assembly (head_3 + integrated OLED/cam mounts + OLED + M2 screws + resin window)
const faceGroup = new THREE.Group();
baseNode.add(faceGroup);

function isFaceFrontPart(name) {
  return (
    name === "SHELL__head_head_3" ||
    name === "SHELL__head_head_4" ||
    name === "SHELL__head_camera_graphic" ||
    name.startsWith("SHELL_INT__head_3_") ||
    name.startsWith("V2__V2_ref_head_OLED_") ||
    name === "V2__V2_ref_head_resin_window" ||
    name.startsWith("V2__V2_ref_head_M2_screw_")
  );
}

function makePivot(parent, worldPos, parentWorldPos) {
  const g = new THREE.Group();
  g.position.copy(worldPos).sub(parentWorldPos);
  parent.add(g);
  return g;
}

for (const s of ["L", "R"]) {
  const d = RIG_DATA[s];
  const zero = new THREE.Vector3();
  const hp = makePivot(baseNode, d.hip_pitch.p, zero);
  const hr = makePivot(hp, d.hip_roll.p, d.hip_pitch.p);
  const kp = makePivot(hr, d.knee_pitch.p, d.hip_roll.p);
  const ap = makePivot(kp, d.ankle_pitch.p, d.knee_pitch.p);

  const hpHorn = makePivot(baseNode, d.hp_horn.p, zero);
  const kneeHorn = makePivot(hr, d.knee_horn.p, d.hip_roll.p);
  const ankHorn = makePivot(kp, d.ank_horn.p, d.knee_pitch.p);
  const ankRelay = makePivot(kp, d.ank_relay.p, d.knee_pitch.p);

  // Translating 4-bar parallel rod holders (exact pin-to-pin circular translation!)
  const hpRod = makePivot(baseNode, zero, zero);
  const kneeRod = makePivot(hr, d.hip_roll.p.clone().multiplyScalar(0), d.hip_roll.p);
  const ankRod1 = makePivot(kp, new THREE.Vector3(), d.knee_pitch.p);
  const ankRod2 = makePivot(kp, new THREE.Vector3(), d.knee_pitch.p);

  // Exact arm kinematic chain + coupled elbow chest pulley drum
  const sp = makePivot(baseNode, d.shoulder_pitch.p, zero);
  const sr = makePivot(sp, d.shoulder_roll.p, d.shoulder_pitch.p);
  const ep = makePivot(sr, d.elbow_pitch.p, d.shoulder_roll.p);
  const edrum = makePivot(baseNode, d.elbow_drum.p, zero);

  rigNodes[s] = { hp, hr, kp, ap, hpHorn, kneeHorn, ankHorn, ankRelay, hpRod, kneeRod, ankRod1, ankRod2, sp, sr, ep, edrum };
}

function classifyRigParent(name) {
  for (const s of ["L", "R"]) {
    const d = rigNodes[s];
    // V2 4-bar coupled parts first
    if (name === `V2__V2_${s}_hip_pitch_horn_10mm`) return { node: d.hpHorn, worldOf: RIG_DATA[s].hp_horn.p };
    if (name === `V2__V2_${s}_hip_pitch_spoke_rod` || name === `V2__V2_${s}_hip_pitch_steel_rod`) return { node: d.hpRod, worldOf: new THREE.Vector3() };
    if (name === `V2__V2_${s}_hip_pitch_torque_tube` || name === `V2__V2_${s}_hip_pitch_axle_5mm`) return { node: d.hp, worldOf: RIG_DATA[s].hip_pitch.p };
    if (name === `V2__V2_${s}_knee_horn_10mm`) return { node: d.kneeHorn, worldOf: RIG_DATA[s].knee_horn.p };
    if (name === `V2__V2_${s}_knee_spoke_rod` || name === `V2__V2_${s}_knee_steel_rod`) return { node: d.kneeRod, worldOf: new THREE.Vector3() };
    if (name === `V2__V2_${s}_knee_crank_leaf` || name === `V2__V2_${s}_knee_axle_5mm`) return { node: d.kp, worldOf: RIG_DATA[s].knee_pitch.p };
    if (name === `V2__V2_${s}_ankle_horn_10mm`) return { node: d.ankHorn, worldOf: RIG_DATA[s].ank_horn.p };
    if (name === `V2__V2_${s}_ankle_spoke_rod_1` || name === `V2__V2_${s}_ankle_steel_rod_1`) return { node: d.ankRod1, worldOf: new THREE.Vector3() };
    if (name === `V2__V2_${s}_ankle_spoke_rod_2` || name === `V2__V2_${s}_ankle_steel_rod_2`) return { node: d.ankRod2, worldOf: new THREE.Vector3() };
    if (name === `V2__V2_${s}_ankle_relay_arm_out` || name === `V2__V2_${s}_ankle_relay_arm_in` || name === `V2__V2_${s}_ankle_relay_shaft`) {
      return { node: d.ankRelay, worldOf: RIG_DATA[s].ank_relay.p };
    }
    if (name === `V2__V2_${s}_ankle_crank_leaf` || name === `V2__V2_${s}_ankle_axle_5mm`) return { node: d.ap, worldOf: RIG_DATA[s].ankle_pitch.p };

    // V2 carriers, servos, bearings
    if (name.startsWith(`V2__V2_${s}_knee_universal_carrier`) || name.startsWith(`V2__V2_${s}_knee_DEAO_ref`) || name.startsWith(`V2__V2_${s}_knee_625ZZ`) || name.startsWith(`V2__V2_${s}_knee_623ZZ`)) {
      return { node: d.hr, worldOf: RIG_DATA[s].hip_roll.p };
    }
    if (name.startsWith(`V2__V2_${s}_ankle_universal_carrier`) || name.startsWith(`V2__V2_${s}_ankle_DEAO_ref`) || name.startsWith(`V2__V2_${s}_ankle_625ZZ`) || name.startsWith(`V2__V2_${s}_ankle_623ZZ`) || name.startsWith(`V2__V2_${s}_ankle_relay_623ZZ`)) {
      return { node: d.kp, worldOf: RIG_DATA[s].knee_pitch.p };
    }

    // Brand-new V2 hip_roll gimbal parts (ZERO V1 bridge/Bowden leftovers!)
    if (
      name === `V2__V2_${s}_hip_roll_pelvis_yoke` ||
      name === `V2__V2_${s}_hip_roll_horn_disc` ||
      name === `V2__V2_${s}_hip_roll_625ZZ_ref` ||
      name.startsWith(`V2__V2_${s}_hip_pitch_brass_M3_`) ||
      name.startsWith(`SHELL__hip_pitch_${s}_`)
    ) {
      return { node: d.hp, worldOf: RIG_DATA[s].hip_pitch.p };
    }
    if (
      name === `V2__V2_${s}_hip_roll_thigh_cradle` ||
      name === `V2__V2_${s}_hip_roll_idler_5mm` ||
      name === `V2__V2_${s}_hip_roll_servo_ref` ||
      name.startsWith(`V2__V2_${s}_thigh_brass_M3_`) ||
      name.startsWith(`SHELL__thigh_${s}_`)
    ) {
      return { node: d.hr, worldOf: RIG_DATA[s].hip_roll.p };
    }
    if (name.startsWith(`V2__V2_${s}_shin_brass_M3_`) || name.startsWith(`SHELL__shin_${s}_`)) {
      return { node: d.kp, worldOf: RIG_DATA[s].knee_pitch.p };
    }
    if (name === `V2__V2_${s}_foot_monolith` || name.startsWith(`V2__V2_${s}_foot_brass_M3_`) || name.startsWith(`SHELL__ankle_${s}_`) || name.startsWith(`SHELL__foot_${s}_`)) {
      return { node: d.ap, worldOf: RIG_DATA[s].ankle_pitch.p };
    }

    // Arm hierarchy (shoulder_pitch -> shoulder_roll -> elbow_pitch + coupled chest drum!)
    if (name === `V1__${s}_elbow_pitch_motor_drum`) {
      return { node: d.edrum, worldOf: RIG_DATA[s].elbow_drum.p };
    }
    if (
      name.startsWith(`SHELL__forearm_${s}_`) ||
      name === `V1__${s}_elbow_pitch_pivot_leaf` ||
      name === `V1__${s}_elbow_pitch_pivot_pin` ||
      name.startsWith(`V2__V2_${s}_forearm_spar_beam`) ||
      name.startsWith(`V2__V2_${s}_forearm_shell_bracket_`) ||
      name.startsWith(`V2__V2_${s}_ref_forearm_`)
    ) {
      return { node: d.ep, worldOf: RIG_DATA[s].elbow_pitch.p };
    }
    if (
      name.startsWith(`SHELL__upper_arm_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_ins_SR_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_bolt_SR_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_ins_UA_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_bolt_UA_${s}_`) ||
      name === `V1__${s}_shoulder_roll_servo` ||
      name === `V1__${s}_shoulder_roll_carrier` ||
      name === `V1__${s}_shoulder_roll_bearing` ||
      name === `V1__${s}_shoulder_roll_m3_fasteners` ||
      name === `V1__${s}_elbow_pitch_pivot_saddle` ||
      name === `V1__${s}_elbow_pitch_pivot_left_bushing` ||
      name === `V1__${s}_elbow_pitch_pivot_right_bushing` ||
      name === `V1__mount_${s}_shoulder_roll_carrier_pad` ||
      name === `V1__mount_${s}_upper_arm_bowden_stop` ||
      name.startsWith(`V1__${s}_elbow_pitch_bowden_conn_arm_`) ||
      name.startsWith(`V1__${s}_elbow_pitch_arm_cable_`)
    ) {
      return { node: d.sr, worldOf: RIG_DATA[s].shoulder_roll.p };
    }
    if (
      name.startsWith(`SHELL__shoulder_pitch_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_ins_SP_${s}_`) ||
      name.startsWith(`V2__V2_ref_shell_bolt_SP_${s}_`) ||
      name === `V1__${s}_shoulder_pitch_u_bracket` ||
      name === `V1__${s}_shoulder_pitch_idler_pin` ||
      name === `V1__${s}_shoulder_pitch_horn_reference` ||
      name === `V1__${s}_shoulder_roll_u_bracket` ||
      name === `V1__${s}_shoulder_roll_idler_pin` ||
      name === `V1__${s}_shoulder_roll_horn_reference` ||
      name === `V1__mount_${s}_shoulder_pitch_roll_bridge` ||
      name === `V2__V2_${s}_shoulder_link_yoke` ||
      name === `V2__V2_${s}_shoulder_pitch_hub`
    ) {
      return { node: d.sp, worldOf: RIG_DATA[s].shoulder_pitch.p };
    }
  }
  if (isFaceFrontPart(name)) return { node: faceGroup, worldOf: new THREE.Vector3() };
  return { node: baseNode, worldOf: new THREE.Vector3() };
}

const armState = {
  sync: true,
  editSide: "L",
  L: { sp: 0, sr: 0, ep: 0 },
  R: { sp: 0, sr: 0, ep: 0 },
};

function applyArmPose() {
  for (const s of ["L", "R"]) {
    const sgn = s === "L" ? 1 : -1;
    const st = armState[s];
    const d = RIG_DATA[s];
    const n = rigNodes[s];
    const rSp = THREE.MathUtils.degToRad(sgn * st.sp);
    const rSr = THREE.MathUtils.degToRad(sgn * st.sr);
    const rEp = THREE.MathUtils.degToRad(sgn * st.ep);
    n.sp.quaternion.setFromAxisAngle(d.shoulder_pitch.a, rSp);
    n.sr.quaternion.setFromAxisAngle(d.shoulder_roll.a, rSr);
    n.ep.quaternion.setFromAxisAngle(d.elbow_pitch.a, rEp);
    // Coupled chest drum rotates with elbow pitch
    n.edrum.quaternion.setFromAxisAngle(d.elbow_drum.a, rEp);
    // Hide rigid static chest-to-arm Bowden sheaths/cables while arm moves off 0 deg rest so they never float detached
    const armMoved = Math.abs(st.sp) > 2 || Math.abs(st.sr) > 2;
    const catCb = document.querySelector('[data-cat="v1_kept"]');
    const catVis = catCb ? catCb.checked : true;
    for (const r of meshes) {
      if (
        r.name.startsWith(`V1__${s}_elbow_pitch_bowden_sheath_`) ||
        r.name.startsWith(`V1__${s}_elbow_pitch_bowden_cable_`)
      ) {
        r.obj.visible = catVis && !r.userHidden && !armMoved;
      }
    }
  }
}

function syncArmSlidersUI() {
  const st = armState[armState.sync ? "L" : armState.editSide];
  for (const k of ["sp", "sr", "ep"]) {
    const sl = document.getElementById(`sl-${k}`);
    const vl = document.getElementById(`val-${k}`);
    const v = Math.round(st[k]);
    sl.value = String(v);
    vl.textContent = `${v > 0 ? "+" : ""}${v}°`;
  }
}

function setArmPose(lPose, rPose = null) {
  stopAnim();
  if (+document.getElementById("explode-amount").value > 0) {
    document.getElementById("explode-amount").value = "0";
    applyExplode(0);
  }
  Object.assign(armState.L, lPose);
  Object.assign(armState.R, rPose || lPose);
  syncArmSlidersUI();
  applyArmPose();
}

const legState = {
  sync: true,
  editSide: "L",
  L: { hp: 0, hr: 0, kp: 0, ap: 0 },
  R: { hp: 0, hr: 0, kp: 0, ap: 0 },
  anim: false,
  animT: 0,
};

const _q = new THREE.Quaternion();
const _v = new THREE.Vector3();
function setRodDelta(rodNode, parentOrigin, pivotWorld, pinWorld, axis, angleRad) {
  _v.copy(pinWorld).sub(pivotWorld);
  const moved = _v.clone().applyAxisAngle(axis, angleRad).sub(_v);
  rodNode.position.copy(moved).sub(parentOrigin);
}

function applyLegPose() {
  for (const s of ["L", "R"]) {
    const sgn = s === "L" ? 1 : -1;
    const st = legState[s];
    const d = RIG_DATA[s];
    const n = rigNodes[s];

    const rHp = THREE.MathUtils.degToRad(sgn * st.hp);
    const rHr = THREE.MathUtils.degToRad(sgn * st.hr);
    const rKp = THREE.MathUtils.degToRad(sgn * st.kp);
    const rAp = THREE.MathUtils.degToRad(sgn * st.ap);

    n.hp.quaternion.setFromAxisAngle(d.hip_pitch.a, rHp);
    n.hr.quaternion.setFromAxisAngle(d.hip_roll.a, rHr);
    n.kp.quaternion.setFromAxisAngle(d.knee_pitch.a, rKp);
    n.ap.quaternion.setFromAxisAngle(d.ankle_pitch.a, rAp);

    // Real exact 4-bar parallel crank + rod translations!
    n.hpHorn.quaternion.setFromAxisAngle(d.hip_pitch.a, rHp);
    setRodDelta(n.hpRod, new THREE.Vector3(), d.hp_horn.p, d.hp_horn.pin, d.hip_pitch.a, rHp);

    n.kneeHorn.quaternion.setFromAxisAngle(d.knee_pitch.a, rKp);
    setRodDelta(n.kneeRod, d.hip_roll.p, d.knee_horn.p, d.knee_horn.pin, d.knee_pitch.a, rKp);

    n.ankHorn.quaternion.setFromAxisAngle(d.ankle_pitch.a, rAp);
    n.ankRelay.quaternion.setFromAxisAngle(d.ankle_pitch.a, rAp);
    setRodDelta(n.ankRod1, d.knee_pitch.p, d.ank_horn.p, d.ank_horn.pin, d.ankle_pitch.a, rAp);
    setRodDelta(n.ankRod2, d.knee_pitch.p, d.ank_relay.p, d.ank_relay.pin2, d.ankle_pitch.a, rAp);
  }
}

function syncSlidersUI() {
  const st = legState[legState.sync ? "L" : legState.editSide];
  for (const k of ["hp", "hr", "kp", "ap"]) {
    const sl = document.getElementById(`sl-${k}`);
    const vl = document.getElementById(`val-${k}`);
    const v = k === "hr" ? Math.round(st[k] * 2) / 2 : Math.round(st[k]);
    sl.value = String(v);
    vl.textContent = `${v > 0 ? "+" : ""}${v}°`;
  }
}

function stopAnim() {
  if (legState.anim) {
    legState.anim = false;
    document.getElementById("pose-anim").classList.remove("active");
    document.getElementById("pose-anim").textContent = "▶ Animate";
  }
}

function setPose(lPose, rPose = null) {
  stopAnim();
  if (+document.getElementById("explode-amount").value > 0) {
    document.getElementById("explode-amount").value = "0";
    applyExplode(0);
  }
  Object.assign(legState.L, lPose);
  Object.assign(legState.R, rPose || lPose);
  syncSlidersUI();
  applyLegPose();
}

let camAnim = null;
function goPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  document.querySelectorAll("[data-cam]").forEach((b) => b.classList.toggle("active", b.dataset.cam === name));
  camAnim = { p0: camera.position.clone(), t0: controls.target.clone(), p1: p.pos.clone(), t1: p.tgt.clone(), u: 0 };
}

let partsMeta = {};
const meshes = [];
const byCat = new Map();
let selected = null;
let origEmissive = null;

function smoothShellNormals(geom, creaseDeg = 42) {
  const pos = geom.getAttribute("position");
  if (!pos || pos.count === 0) return;
  const g = geom.index ? geom.toNonIndexed() : geom;
  const p = g.getAttribute("position");
  const nTri = Math.floor(p.count / 3);
  if (nTri === 0) return;
  const cosThr = Math.cos((creaseDeg * Math.PI) / 180);
  const fNorm = new Float32Array(nTri * 3);
  const buckets = new Map();
  const keyOf = (x, y, z) => `${Math.round(x * 1e5)}_${Math.round(y * 1e5)}_${Math.round(z * 1e5)}`;
  const ax = new THREE.Vector3(), bx = new THREE.Vector3(), cx = new THREE.Vector3();
  const e1 = new THREE.Vector3(), e2 = new THREE.Vector3(), fn = new THREE.Vector3();
  for (let t = 0; t < nTri; t++) {
    const i0 = t * 3;
    ax.fromBufferAttribute(p, i0);
    bx.fromBufferAttribute(p, i0 + 1);
    cx.fromBufferAttribute(p, i0 + 2);
    e1.subVectors(bx, ax);
    e2.subVectors(cx, ax);
    fn.crossVectors(e1, e2); // area-weighted face normal
    const len = fn.length();
    if (len < 1e-12) continue;
    fNorm[t * 3] = fn.x; fNorm[t * 3 + 1] = fn.y; fNorm[t * 3 + 2] = fn.z;
    for (let k = 0; k < 3; k++) {
      const vi = i0 + k;
      const key = keyOf(p.getX(vi), p.getY(vi), p.getZ(vi));
      let arr = buckets.get(key);
      if (!arr) { arr = []; buckets.set(key, arr); }
      arr.push(t);
    }
  }
  const outN = new Float32Array(p.count * 3);
  for (let t = 0; t < nTri; t++) {
    const nx = fNorm[t * 3], ny = fNorm[t * 3 + 1], nz = fNorm[t * 3 + 2];
    const nl = Math.hypot(nx, ny, nz);
    const ux = nl > 1e-12 ? nx / nl : 0, uy = nl > 1e-12 ? ny / nl : 1, uz = nl > 1e-12 ? nz / nl : 0;
    for (let k = 0; k < 3; k++) {
      const vi = t * 3 + k;
      const key = keyOf(p.getX(vi), p.getY(vi), p.getZ(vi));
      const nbrs = buckets.get(key) || [t];
      let sx = 0, sy = 0, sz = 0;
      for (const nt of nbrs) {
        const mx = fNorm[nt * 3], my = fNorm[nt * 3 + 1], mz = fNorm[nt * 3 + 2];
        const ml = Math.hypot(mx, my, mz);
        if (ml < 1e-12) continue;
        if ((ux * mx + uy * my + uz * mz) / ml >= cosThr) {
          sx += mx; sy += my; sz += mz;
        }
      }
      const sl = Math.hypot(sx, sy, sz);
      if (sl > 1e-12) {
        outN[vi * 3] = sx / sl; outN[vi * 3 + 1] = sy / sl; outN[vi * 3 + 2] = sz / sl;
      } else {
        outN[vi * 3] = ux; outN[vi * 3 + 1] = uy; outN[vi * 3 + 2] = uz;
      }
    }
  }
  g.setAttribute("normal", new THREE.BufferAttribute(outN, 3));
  if (g !== geom) {
    geom.dispose();
    return g;
  }
  return geom;
}

async function init() {
  const qs = window.location.search || "";
  const metaResp = await fetch("v2_scene_meta.json" + qs, { cache: "no-store" });
  partsMeta = (await metaResp.json()).parts || {};
  const loader = new GLTFLoader();
  loader.load(
    "q1_v2_nobowden.glb" + qs,
    (gltf) => {
      // Collect all mesh objects first so reparenting doesn't mutate traversal
      const found = [];
      gltf.scene.updateMatrixWorld(true);
      gltf.scene.traverse((obj) => {
        if (obj.isMesh) found.push(obj);
      });
      for (const obj of found) {
        const name = obj.name || obj.parent?.name || "";
        const fallbackCat = name.startsWith("SHELL__")
          ? "shell"
          : (name.startsWith("SHELL_INT__") || name.startsWith("V2__V2_head_") || name.startsWith("V2__V2_neck_") || name.startsWith("V2__V2_ref_head_") || name.startsWith("V2__V2_torso_neck_") || name.startsWith("V2__V2_ref_neck_"))
            ? "v2_head"
            : "v1_kept";
        const m = partsMeta[name] || partsMeta[normalizeShellKey(name)] || { cat: fallbackCat, label: name };
        obj.material = obj.material.clone();
        const wp = new THREE.Vector3();
        const wq = new THREE.Quaternion();
        const ws = new THREE.Vector3();
        obj.matrixWorld.decompose(wp, wq, ws);
        const box = new THREE.Box3().setFromObject(obj);
        const center = box.getCenter(new THREE.Vector3());

        const { node, worldOf } = classifyRigParent(name);
        node.add(obj);
        obj.position.copy(wp).sub(worldOf);
        obj.quaternion.copy(wq);
        obj.scale.copy(ws);

        const rec = {
          obj, name, meta: m,
          basePos: obj.position.clone(),
          baseQuat: obj.quaternion.clone(),
          userOffset: new THREE.Vector3(),
          userMoved: false,
          userHidden: false,
          explodeOffset: new THREE.Vector3(),
          splitOffset: new THREE.Vector3(),
          center,
          baseOpacity: obj.material.opacity ?? 1,
          baseColor: obj.material.color ? obj.material.color.clone() : null,
        };
        meshes.push(rec);
        if (!byCat.has(m.cat)) byCat.set(m.cat, []);
        byCat.get(m.cat).push(rec);
        if (m.cat === "shell") {
          const ng = smoothShellNormals(obj.geometry, 42);
          if (ng) obj.geometry = ng;
          obj.material.flatShading = false;
          obj.material.needsUpdate = true;
          obj.material.transparent = true;
          obj.material.depthWrite = false;
          obj.renderOrder = 10;
        }
      }
      loadingEl.style.display = "none";
      applyShellOpacity(100);
      applyShellSplit(0);
      applyLegPose();
      applyArmPose();
      goPreset("full");
    },
    (ev) => {
      if (ev.total) loadingEl.textContent = `Loading Q1 V2 3D assembly… ${Math.round((100 * ev.loaded) / ev.total)}%`;
    },
    (err) => {
      loadingEl.textContent = `Failed to load GLB: ${err.message || err}`;
      console.error(err);
    }
  );
}

function applyShellOpacity(pct) {
  document.getElementById("shell-val").textContent = `${pct}%`;
  if (typeof faceIsolated !== "undefined" && faceIsolated) return;
  const list = byCat.get("shell") || [];
  const vis = document.querySelector('[data-cat="shell"]').checked && pct > 0;
  for (const r of list) {
    r.obj.visible = vis && !r.userHidden;
    if (r.name === "SHELL__head_head_3") {
      // Smoked glossy obsidian Q1 visor stays translucent (~62%) at 100% and renders strictly AFTER opaque shells!
      const vo = Math.min(0.62, (pct / 100) * 0.62);
      r.obj.material.opacity = vo;
      r.obj.material.transparent = true;
      r.obj.material.depthWrite = false;
      r.obj.material.depthTest = true;
      r.obj.renderOrder = 12;
    } else {
      r.obj.material.opacity = pct / 100;
      r.obj.material.transparent = pct < 100;
      r.obj.material.depthWrite = pct >= 98;
      r.obj.renderOrder = pct >= 98 ? 0 : 8;
    }
  }
}

let shellSplitMm = 0;
let faceSlideMm = 0;

function normalizeShellKey(name) {
  return name.replace(/(?<=(_front|_back|_head_0))_\d+$/, "");
}

function computeShellSplitOffset(name, mm) {
  const d = mm * 0.001;
  const v = new THREE.Vector3();
  const base = normalizeShellKey(name);
  if (!mm || !base.startsWith("SHELL__") || base === "SHELL__head_head_3" || base === "SHELL__head_head_0") return v;
  const pn = base.slice(7);
  // Z-split forearm top/bottom pairs (CAD +Z = glTF +Y) so all 4 top/bottom M3 screws stay 100% whole!
  if (pn.startsWith("forearm_L_") || pn.startsWith("forearm_R_")) {
    if (pn.endsWith("_front") || pn.endsWith("_upper")) v.set(0, d, 0);
    else if (pn.endsWith("_back") || pn.endsWith("_lower")) v.set(0, -d, 0);
    return v;
  }
  // Y-split shoulder caps (CAD +Y = glTF -Z):
  if (pn.startsWith("shoulder_pitch_L_")) {
    if (pn.endsWith("_front")) v.set(0, 0, -d);
    else if (pn.endsWith("_back")) v.set(0, 0, d);
    return v;
  }
  if (pn.startsWith("shoulder_pitch_R_")) {
    if (pn.endsWith("_front")) v.set(0, 0, d);
    else if (pn.endsWith("_back")) v.set(0, 0, -d);
    return v;
  }
  if (pn.endsWith("_front") || pn.includes("_front_or_outer")) {
    v.set(d, 0, 0);
  } else if (pn.endsWith("_back") || pn.includes("_back_or_inner")) {
    v.set(-d, 0, 0);
  }
  return v;
}

function syncFacePosX() {
  // head_head_0 is a single solid piece (no 2pc split), so only Slide Face Forward separates the visor!
  faceGroup.position.x = faceSlideMm * 0.001;
}

function applyShellSplit(mm) {
  shellSplitMm = mm;
  const lbl = document.getElementById("split-val");
  if (lbl) lbl.textContent = `${mm} mm`;
  for (const r of meshes) {
    r.splitOffset.copy(computeShellSplitOffset(r.name, mm));
    r.obj.position.copy(r.basePos).add(r.explodeOffset).add(r.splitOffset).add(r.userOffset);
  }
  syncFacePosX();
}

function applyExplode(pct) {
  document.getElementById("explode-val").textContent = `${pct}%`;
  const f = pct / 100;
  for (const r of meshes) {
    if (r.meta.cat === "shell" || r.meta.cat === "v1_kept") {
      r.explodeOffset.set(0, 0, 0);
      r.obj.position.copy(r.basePos).add(r.splitOffset).add(r.userOffset);
      continue;
    }
    const dir = new THREE.Vector3();
    if (r.meta.cat === "v2_chest") dir.set(0.0, 0.02, 0.0);
    if (r.meta.cat === "v2_thigh") dir.set(0.0, 0.0, r.center.z < 0 ? -0.055 : 0.055);
    if (r.meta.cat === "v2_shin")  dir.set(0.0, -0.015, r.center.z < 0 ? -0.055 : 0.055);
    if (r.meta.cat === "v2_horn")  dir.set(0.04, 0.0, r.center.z < 0 ? -0.075 : 0.075);
    if (r.meta.cat === "v2_metal") dir.set(0.055, 0.0, r.center.z < 0 ? -0.085 : 0.085);
    if (r.meta.cat === "v2_mech")  dir.set(-0.035, 0.0, r.center.z < 0 ? -0.04 : 0.04);
    if (r.meta.cat === "v2_servo") dir.set(0.0, 0.03, r.center.z < 0 ? -0.02 : 0.02);
    r.explodeOffset.copy(dir).multiplyScalar(f);
    r.obj.position.copy(r.basePos).add(r.explodeOffset).add(r.splitOffset).add(r.userOffset);
  }
}

// --- Interactive Part Move / Rotate / Separate / Hide Tools ---
let toolMode = "view"; // "view" | "move" | "rot"
const hudTip = document.getElementById("hud-tip");
const btnView = document.getElementById("mode-view");
const btnMove = document.getElementById("mode-move");
const btnRot = document.getElementById("mode-rot");
const chkPickShell = document.getElementById("pick-shell");
const btnHide = document.getElementById("part-hide");
const btnShowAll = document.getElementById("part-showall");
const btnResetPart = document.getElementById("part-reset");
const movedBadge = document.getElementById("moved-badge");

function updatePartInfo() {
  if (!selected) {
    partInfo.className = "info-empty";
    partInfo.textContent = toolMode === "view"
      ? "Click any part in the 3D view to inspect its clearance, plate, and role."
      : "Click any part to attach 3D move/rotate handles and pull it aside.";
    btnHide.disabled = true;
    btnResetPart.disabled = true;
    return;
  }
  btnHide.disabled = false;
  btnResetPart.disabled = !selected.userMoved;
  const m = selected.meta;
  // Convert glTF delta (x, y, z)_m -> CAD mm (x*1000, -z*1000, y*1000)
  const dx = (selected.userOffset.x * 1000).toFixed(1);
  const dy = (-selected.userOffset.z * 1000).toFixed(1);
  const dz = (selected.userOffset.y * 1000).toFixed(1);
  const offStr = selected.userMoved
    ? `<div>Offset (CAD mm): <b style="color:#ffc361">ΔX ${dx} · ΔY ${dy} · ΔZ ${dz}</b></div>`
    : "";
  partInfo.className = "";
  partInfo.innerHTML =
    `<div><b>${m.label}</b></div>` +
    `<div>Layer: <code>${m.cat}</code></div>` +
    (m.owner ? `<div>Owner link: <code>${m.owner}</code></div>` : "") +
    offStr +
    (m.sdf_mm !== undefined && m.sdf_mm !== null ? `<div>Shell margin: <b style="color:#39d399">${m.sdf_mm} mm</b> (inside)</div>` : "") +
    (m.plate ? `<div>Print plate: ${m.plate}</div>` : "");
}

function updateMovedCounters() {
  const nMoved = meshes.filter((r) => r.userMoved).length;
  const nHidden = meshes.filter((r) => r.userHidden).length;
  movedBadge.textContent = `${nMoved} moved`;
  movedBadge.classList.toggle("hidden", nMoved === 0);
  btnShowAll.classList.toggle("hidden", nHidden === 0);
  btnShowAll.textContent = `Show Hidden (${nHidden})`;
  btnResetPart.disabled = !selected || !selected.userMoved;
}

function placePivotOnSelected() {
  if (!selected) return;
  const wc = new THREE.Box3().setFromObject(selected.obj).getCenter(new THREE.Vector3());
  gizmoPivot.position.copy(wc);
  gizmoPivot.quaternion.identity();
}

function syncGizmo() {
  if (selected && !selected.userHidden && (toolMode === "move" || toolMode === "rot")) {
    placePivotOnSelected();
    transform.setMode(toolMode === "rot" ? "rotate" : "translate");
    transform.attach(gizmoPivot);
  } else {
    transform.detach();
  }
}

function setToolMode(mode) {
  toolMode = mode;
  btnView.classList.toggle("active", mode === "view");
  btnMove.classList.toggle("active", mode === "move");
  btnRot.classList.toggle("active", mode === "rot");
  if (mode === "view") {
    hudTip.textContent = "Left-drag: rotate · Right-drag: pan · Scroll: zoom · Click part: inspect · M: move part";
  } else if (mode === "move") {
    hudTip.textContent = "Move Mode: click a part, then drag colored arrows/squares to pull it apart · Esc: View";
  } else {
    hudTip.textContent = "Rotate Mode: click a part, then drag colored rings to rotate · Esc: View";
  }
  syncGizmo();
  updatePartInfo();
}

function selectRecord(rec) {
  if (selected && origEmissive) selected.obj.material.emissive.copy(origEmissive);
  selected = rec || null;
  if (selected) {
    origEmissive = selected.obj.material.emissive.clone();
    selected.obj.material.emissive.setHex(0x2866aa);
  } else {
    origEmissive = null;
  }
  syncGizmo();
  updatePartInfo();
}

transform.addEventListener("objectChange", () => {
  if (!selected || !dragStartState) return;
  const parent = selected.obj.parent;
  const parentWorldQuat = parent ? parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion();
  const invParentQuat = parentWorldQuat.clone().invert();
  if (toolMode === "move") {
    const worldDelta = gizmoPivot.position.clone().sub(dragStartState.pivotPos);
    const nextWorldPos = dragStartState.objWorldPos.clone().add(worldDelta);
    const nextLocalPos = parent ? parent.worldToLocal(nextWorldPos) : nextWorldPos;
    selected.obj.position.copy(nextLocalPos);
    selected.userOffset.copy(selected.obj.position).sub(selected.basePos).sub(selected.explodeOffset).sub(selected.splitOffset);
  } else if (toolMode === "rot") {
    const dq = gizmoPivot.quaternion.clone().multiply(dragStartState.pivotQuat.clone().invert());
    const offset = dragStartState.objWorldPos.clone().sub(dragStartState.pivotPos).applyQuaternion(dq);
    const nextWorldPos = dragStartState.pivotPos.clone().add(offset);
    const nextLocalPos = parent ? parent.worldToLocal(nextWorldPos.clone()) : nextWorldPos;
    const nextWorldQuat = dq.multiply(dragStartState.objWorldQuat);
    selected.obj.position.copy(nextLocalPos);
    selected.obj.quaternion.copy(invParentQuat.clone().multiply(nextWorldQuat));
    selected.userOffset.copy(selected.obj.position).sub(selected.basePos).sub(selected.explodeOffset).sub(selected.splitOffset);
  }
  selected.userMoved =
    selected.userOffset.lengthSq() > 1e-8 ||
    selected.obj.quaternion.angleTo(selected.baseQuat) > 1e-4;
  updateMovedCounters();
  updatePartInfo();
});

function resetRecord(r) {
  r.userOffset.set(0, 0, 0);
  r.userMoved = false;
  r.obj.position.copy(r.basePos).add(r.explodeOffset).add(r.splitOffset);
  r.obj.quaternion.copy(r.baseQuat);
  if (r.userHidden) {
    r.userHidden = false;
    const cb = document.querySelector(`[data-cat="${r.meta.cat}"]`);
    if (r.meta.cat === "shell") {
      applyShellOpacity(+document.getElementById("shell-opacity").value);
    } else if (cb) {
      r.obj.visible = cb.checked;
    } else {
      r.obj.visible = true;
    }
  }
}

btnView.addEventListener("click", () => setToolMode("view"));
btnMove.addEventListener("click", () => setToolMode("move"));
btnRot.addEventListener("click", () => setToolMode("rot"));
btnHide.addEventListener("click", () => {
  if (!selected) return;
  selected.userHidden = true;
  selected.obj.visible = false;
  selectRecord(null);
  updateMovedCounters();
});
btnShowAll.addEventListener("click", () => {
  for (const r of meshes) {
    if (r.userHidden) {
      r.userHidden = false;
      const cb = document.querySelector(`[data-cat="${r.meta.cat}"]`);
      if (r.meta.cat !== "shell") r.obj.visible = cb ? cb.checked : true;
    }
  }
  applyShellOpacity(+document.getElementById("shell-opacity").value);
  updateMovedCounters();
});
btnResetPart.addEventListener("click", () => {
  if (!selected) return;
  resetRecord(selected);
  if (toolMode === "move" || toolMode === "rot") placePivotOnSelected();
  updateMovedCounters();
  updatePartInfo();
});
btnResetPart.title = "Reset selected part to CAD position";
document.getElementById("part-resetall").addEventListener("click", () => {
  for (const r of meshes) resetRecord(r);
  if (selected && (toolMode === "move" || toolMode === "rot")) placePivotOnSelected();
  updateMovedCounters();
  updatePartInfo();
});
window.addEventListener("keydown", (e) => {
  if (e.target && (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA")) return;
  const k = e.key.toLowerCase();
  if (k === "v") setToolMode("view");
  else if (k === "m") setToolMode("move");
  else if (k === "r") setToolMode("rot");
  else if (k === "h" && selected) btnHide.click();
  else if (k === "escape") {
    selectRecord(null);
    setToolMode("view");
  }
});

// Raycast part selection (+ direct screen-plane click-drag on an already-selected part in Move mode? Gizmo handles it cleanly!)
const ray = new THREE.Raycaster();
const ptr = new THREE.Vector2();
renderer.domElement.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || transform.dragging || transform.axis !== null) return;
  const downX = e.clientX, downY = e.clientY;
  const onUp = (ev) => {
    window.removeEventListener("pointerup", onUp);
    if (transform.dragging || Math.hypot(ev.clientX - downX, ev.clientY - downY) > 5) return;
    const rect = renderer.domElement.getBoundingClientRect();
    ptr.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
    ptr.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    ray.setFromCamera(ptr, camera);
    const allowShell = chkPickShell.checked;
    const pickable = meshes
      .filter((r) => r.obj.visible && (allowShell || r.meta.cat !== "shell"))
      .map((r) => r.obj);
    const hits = ray.intersectObjects(pickable, false);
    if (!hits.length) {
      selectRecord(null);
      return;
    }
    const rec = meshes.find((r) => r.obj === hits[0].object);
    selectRecord(rec);
  };
  window.addEventListener("pointerup", onUp);
});

// Leg slider wiring
document.getElementById("leg-sync").addEventListener("click", () => {
  legState.sync = true;
  Object.assign(legState.R, legState.L);
  document.getElementById("leg-sync").classList.add("active");
  document.getElementById("leg-indep").classList.remove("active");
  document.getElementById("leg-side-tabs").classList.add("hidden");
  syncSlidersUI();
  applyLegPose();
});
document.getElementById("leg-indep").addEventListener("click", () => {
  legState.sync = false;
  document.getElementById("leg-indep").classList.add("active");
  document.getElementById("leg-sync").classList.remove("active");
  document.getElementById("leg-side-tabs").classList.remove("hidden");
  syncSlidersUI();
});
document.querySelectorAll("[data-lside]").forEach((b) => {
  b.addEventListener("click", () => {
    legState.editSide = b.dataset.lside;
    document.querySelectorAll("[data-lside]").forEach((x) => x.classList.toggle("active", x === b));
    syncSlidersUI();
  });
});
for (const k of ["hp", "hr", "kp", "ap"]) {
  document.getElementById(`sl-${k}`).addEventListener("input", (e) => {
    stopAnim();
    if (+document.getElementById("explode-amount").value > 0) {
      document.getElementById("explode-amount").value = "0";
      applyExplode(0);
    }
    const v = +e.target.value;
    if (legState.sync) {
      legState.L[k] = v;
      legState.R[k] = v;
    } else {
      legState[legState.editSide][k] = v;
    }
    document.getElementById(`val-${k}`).textContent = `${v > 0 ? "+" : ""}${v}°`;
    applyLegPose();
  });
}
document.getElementById("leg-reset").addEventListener("click", () => setPose({ hp: 0, hr: 0, kp: 0, ap: 0 }));
document.getElementById("pose-walk").addEventListener("click", () => {
  setPose({ hp: -32, hr: 3, kp: 44, ap: -14 }, { hp: 18, hr: -2, kp: 12, ap: -26 });
});
document.getElementById("pose-squat").addEventListener("click", () => {
  setPose({ hp: -52, hr: 6, kp: 95, ap: -42 });
});
document.getElementById("pose-tuck").addEventListener("click", () => {
  setPose({ hp: -92, hr: 8.5, kp: 95, ap: -48 });
});
document.getElementById("pose-anim").addEventListener("click", () => {
  if (+document.getElementById("explode-amount").value > 0) {
    document.getElementById("explode-amount").value = "0";
    applyExplode(0);
  }
  legState.anim = !legState.anim;
  const btn = document.getElementById("pose-anim");
  btn.classList.toggle("active", legState.anim);
  btn.textContent = legState.anim ? "■ Stop" : "▶ Animate";
});

// Arm slider wiring
document.getElementById("arm-sync").addEventListener("click", () => {
  armState.sync = true;
  Object.assign(armState.R, armState.L);
  document.getElementById("arm-sync").classList.add("active");
  document.getElementById("arm-indep").classList.remove("active");
  document.getElementById("arm-side-tabs").classList.add("hidden");
  syncArmSlidersUI();
  applyArmPose();
});
document.getElementById("arm-indep").addEventListener("click", () => {
  armState.sync = false;
  document.getElementById("arm-indep").classList.add("active");
  document.getElementById("arm-sync").classList.remove("active");
  document.getElementById("arm-side-tabs").classList.remove("hidden");
  syncArmSlidersUI();
});
document.querySelectorAll("[data-aside]").forEach((b) => {
  b.addEventListener("click", () => {
    armState.editSide = b.dataset.aside;
    document.querySelectorAll("[data-aside]").forEach((x) => x.classList.toggle("active", x === b));
    syncArmSlidersUI();
  });
});
for (const k of ["sp", "sr", "ep"]) {
  document.getElementById(`sl-${k}`).addEventListener("input", (e) => {
    stopAnim();
    if (+document.getElementById("explode-amount").value > 0) {
      document.getElementById("explode-amount").value = "0";
      applyExplode(0);
    }
    const v = +e.target.value;
    if (armState.sync) {
      armState.L[k] = v;
      armState.R[k] = v;
    } else {
      armState[armState.editSide][k] = v;
    }
    document.getElementById(`val-${k}`).textContent = `${v > 0 ? "+" : ""}${v}°`;
    applyArmPose();
  });
}
document.getElementById("arm-reset").addEventListener("click", () => setArmPose({ sp: 0, sr: 0, ep: 0 }));
document.getElementById("apose-tpose").addEventListener("click", () => setArmPose({ sp: 0, sr: 90, ep: 0 }));
document.getElementById("apose-reach").addEventListener("click", () => setArmPose({ sp: -85, sr: 6, ep: -20 }));
document.getElementById("apose-wave").addEventListener("click", () => {
  armState.sync = false;
  document.getElementById("arm-indep").classList.add("active");
  document.getElementById("arm-sync").classList.remove("active");
  document.getElementById("arm-side-tabs").classList.remove("hidden");
  setArmPose({ sp: -35, sr: 18, ep: 30 }, { sp: -115, sr: 85, ep: -35 });
});

// Removable Front Face controls (Remove / Isolate / Slide Forward along +X)
let faceRemoved = false;
let faceIsolated = false;
let hideFaceBoards = false;
const btnFaceRemove = document.getElementById("face-remove");
const btnFaceIsolate = document.getElementById("face-isolate");
const btnFaceEmpty = document.getElementById("face-empty");
const slFace = document.getElementById("sl-face");
const valFace = document.getElementById("val-face");

function isFaceBoardPart(name) {
  return (
    name.startsWith("V2__V2_ref_head_OLED_") ||
    name.startsWith("V2__V2_ref_head_M2_screw_") ||
    name === "V2__V2_ref_head_resin_window"
  );
}

function syncFaceUI() {
  faceGroup.visible = !faceRemoved;
  btnFaceRemove.classList.toggle("active", faceRemoved);
  btnFaceRemove.textContent = faceRemoved ? "Show Face" : "Remove Face";
  btnFaceIsolate.classList.toggle("active", faceIsolated);
  btnFaceIsolate.textContent = faceIsolated ? "Show Full Robot" : "Isolate Face";
  btnFaceEmpty.classList.toggle("active", hideFaceBoards);
  btnFaceEmpty.textContent = hideFaceBoards ? "Show OLED/Cam" : "Hide OLED/Cam";
  if (faceIsolated) {
    for (const r of meshes) {
      const inFace = isFaceFrontPart(r.name);
      r.obj.visible = inFace && !r.userHidden && !(hideFaceBoards && isFaceBoardPart(r.name));
      if (inFace && r.name === "SHELL__head_head_3") {
        r.obj.material.opacity = 1.0;
        r.obj.material.transparent = false;
        r.obj.material.depthWrite = true;
        r.obj.material.needsUpdate = true;
      }
    }
  } else {
    for (const r of meshes) {
      if (r.meta.cat === "shell") continue;
      const cb = document.querySelector(`[data-cat="${r.meta.cat}"]`);
      r.obj.visible = !r.userHidden && (cb ? cb.checked : true) && !(hideFaceBoards && isFaceBoardPart(r.name));
    }
    applyShellOpacity(+document.getElementById("shell-opacity").value);
    faceGroup.visible = !faceRemoved;
  }
}

btnFaceEmpty.addEventListener("click", () => {
  hideFaceBoards = !hideFaceBoards;
  syncFaceUI();
});

btnFaceRemove.addEventListener("click", () => {
  faceIsolated = false;
  faceRemoved = !faceRemoved;
  syncFaceUI();
  goPreset("head");
});
btnFaceIsolate.addEventListener("click", () => {
  faceRemoved = false;
  faceIsolated = !faceIsolated;
  syncFaceUI();
  if (faceIsolated) {
    slFace.value = "0";
    valFace.textContent = "0 mm";
    faceSlideMm = 0;
    syncFacePosX();
    camAnim = { p0: camera.position.clone(), t0: controls.target.clone(), p1: new THREE.Vector3(-0.04, 0.56, 0.11), t1: camTarget(34, 0, 546), u: 0 };
  } else {
    syncFacePosX();
    goPreset("head");
  }
});
slFace.addEventListener("input", (e) => {
  const mm = +e.target.value;
  faceSlideMm = mm;
  valFace.textContent = `${mm} mm`;
  syncFacePosX();
});

function applySeamTint(on) {
  for (const r of meshes) {
    if (r.meta.cat !== "shell" || !r.baseColor || !r.obj.material.color) continue;
    const base = normalizeShellKey(r.name);
    const isBack = base.endsWith("_back") || base.includes("_back_or_inner") || base.endsWith("_lower");
    if (on && isBack) {
      r.obj.material.color.setHex(0x9ec4e6);
    } else {
      r.obj.material.color.copy(r.baseColor);
    }
  }
}

document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", () => goPreset(b.dataset.cam)));
document.getElementById("shell-opacity").addEventListener("input", (e) => applyShellOpacity(+e.target.value));
document.getElementById("shell-split").addEventListener("input", (e) => applyShellSplit(+e.target.value));
document.getElementById("tint-seam").addEventListener("change", (e) => applySeamTint(e.target.checked));
document.getElementById("btn-split2pc").addEventListener("click", () => {
  faceIsolated = false;
  faceRemoved = false;
  syncFaceUI();
  document.getElementById("shell-opacity").value = "100";
  applyShellOpacity(100);
  document.getElementById("shell-split").value = "28";
  applyShellSplit(28);
  const ts = document.getElementById("tint-seam");
  if (ts) { ts.checked = true; applySeamTint(true); }
  goPreset("split2pc");
});
document.getElementById("explode-amount").addEventListener("input", (e) => applyExplode(+e.target.value));
document.querySelectorAll("[data-cat]").forEach((cb) => {
  cb.addEventListener("change", () => {
    const cat = cb.dataset.cat;
    if (cat === "shell") {
      applyShellOpacity(+document.getElementById("shell-opacity").value);
      return;
    }
    for (const r of byCat.get(cat) || []) r.obj.visible = cb.checked;
  });
});

const vbox = document.getElementById("video-box");
const vEl = document.getElementById("ref-video");
const vTitle = document.getElementById("video-title");
function showVid(src, title) {
  vbox.classList.remove("hidden");
  vTitle.textContent = title;
  vEl.src = src;
  vEl.play().catch(() => {});
}
document.getElementById("open-walk18").addEventListener("click", () => showVid("../reference_videos/18_WALK_V2_SOFT_2.2x_FINAL.mp4", "Walk 18 (1.37° pStd, 19.8% RMS)"));
document.getElementById("open-supine19").addEventListener("click", () => showVid("../reference_videos/19_SUPINE_SOFT_RECOVERY.mp4", "Recovery 19 (273 mm / 0.21°)"));
document.getElementById("close-video").addEventListener("click", () => { vEl.pause(); vbox.classList.add("hidden"); });

window.addEventListener("resize", () => {
  camera.aspect = viewport.clientWidth / viewport.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(viewport.clientWidth, viewport.clientHeight);
});

let lastT = performance.now();
function animate(now = performance.now()) {
  requestAnimationFrame(animate);
  const dt = Math.min(0.05, (now - lastT) * 0.001);
  lastT = now;

  if (legState.anim) {
    legState.animT += dt * 1.1;
    const phL = legState.animT * Math.PI * 2;
    const phR = phL + Math.PI;
    const bL = Math.max(0, Math.sin(phL));
    const bR = Math.max(0, Math.sin(phR));
    legState.L.hp = -14 - 22 * Math.cos(phL) - 18 * bL;
    legState.R.hp = -14 - 22 * Math.cos(phR) - 18 * bR;
    legState.L.kp = 18 + 38 * bL;
    legState.R.kp = 18 + 38 * bR;
    legState.L.ap = -legState.L.hp - legState.L.kp + 14 * Math.cos(phL);
    legState.R.ap = -legState.R.hp - legState.R.kp + 14 * Math.cos(phR);
    legState.L.ap = Math.max(-55, Math.min(23, legState.L.ap));
    legState.R.ap = Math.max(-55, Math.min(23, legState.R.ap));
    legState.L.hr = 3 * Math.sin(phL);
    legState.R.hr = -legState.L.hr;
    syncSlidersUI();
    applyLegPose();
  }

  if (camAnim) {
    camAnim.u = Math.min(1, camAnim.u + 0.055);
    const s = camAnim.u * camAnim.u * (3 - 2 * camAnim.u);
    camera.position.lerpVectors(camAnim.p0, camAnim.p1, s);
    controls.target.lerpVectors(camAnim.t0, camAnim.t1, s);
    if (camAnim.u >= 1) camAnim = null;
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();
init();
