import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { TrackballControls } from "three/examples/jsm/controls/TrackballControls.js";
import { STLLoader } from "three/examples/jsm/loaders/STLLoader.js";
import * as BufferGeometryUtils from "three/examples/jsm/utils/BufferGeometryUtils.js";

const STORAGE_KEY = "q1_v2_parts_review_v133_status";
const IDB_NAME = "q1_v2_parts_images_db";
const IDB_STORE = "part_images";
const wrap = document.getElementById("canvas-wrap");

// === THREE.JS SETUP (preserveDrawingBuffer:true enables 1-click 3D snapshots!) ===
const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.localClippingEnabled = true;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
wrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x162030);

const camera = new THREE.PerspectiveCamera(35, 1, 0.5, 4000);
camera.up.set(0, 0, 1);

// BOTH controls available: Trackball (FREE 360° hand-spin, zero pole lock!) + Orbit (Z-up turntable)
const tbControls = new TrackballControls(camera, renderer.domElement);
tbControls.rotateSpeed = 2.6;
tbControls.zoomSpeed = 1.25;
tbControls.panSpeed = 0.85;
tbControls.staticMoving = false;
tbControls.dynamicDampingFactor = 0.16;
tbControls.enabled = true;

const orbControls = new OrbitControls(camera, renderer.domElement);
orbControls.enableDamping = true;
orbControls.dampingFactor = 0.14;
orbControls.rotateSpeed = 0.7;
orbControls.panSpeed = 0.9;
orbControls.zoomSpeed = 1.1;
orbControls.screenSpacePanning = true;
orbControls.minPolarAngle = 0.04;
orbControls.maxPolarAngle = Math.PI - 0.04;
orbControls.enabled = false;

let ctrlMode = "trackball"; // Default to silky pole-free hand-spinning!
function activeCtrl() { return ctrlMode === "trackball" ? tbControls : orbControls; }
function setCtrlMode(mode) {
  const prevT = activeCtrl().target.clone();
  ctrlMode = mode;
  tbControls.enabled = (mode === "trackball");
  orbControls.enabled = (mode === "orbit");
  if (mode === "orbit") {
    camera.up.set(0, 0, 1);
    orbControls.target.copy(prevT);
    orbControls.update();
  } else {
    tbControls.target.copy(prevT);
    tbControls.update();
  }
  document.querySelectorAll("[data-ctrl]").forEach(b => b.classList.toggle("active", b.dataset.ctrl === mode));
}

// 3-point studio lighting
scene.add(new THREE.HemisphereLight(0xdcebff, 0x263244, 0.75));
const keyL = new THREE.DirectionalLight(0xffffff, 1.35); keyL.position.set(260, -240, 320); scene.add(keyL);
const rimL = new THREE.DirectionalLight(0x8ec5ff, 0.65); rimL.position.set(-240, 220, 180); scene.add(rimL);
const botL = new THREE.DirectionalLight(0xffe7c2, 0.35); botL.position.set(0, 180, -200); scene.add(botL);

const gridSingle = new THREE.GridHelper(240, 24, 0x3b5374, 0x223248);
gridSingle.rotation.x = Math.PI / 2; scene.add(gridSingle);

const bedPlate = new THREE.Mesh(
  new THREE.BoxGeometry(256, 256, 1.6),
  new THREE.MeshStandardMaterial({ color: 0x243041, roughness: 0.78, metalness: 0.1 })
);
bedPlate.position.set(128, 128, -0.9); bedPlate.visible = false; scene.add(bedPlate);

const bedGrid = new THREE.GridHelper(256, 16, 0x4b6a94, 0x2e425e);
bedGrid.rotation.x = Math.PI / 2; bedGrid.position.set(128, 128, -0.05); bedGrid.visible = false; scene.add(bedGrid);

const group = new THREE.Group(); scene.add(group);
const loader = new STLLoader();
const clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 10000);
let activeClipAxis = "none";

let manifest = null, allParts = [], reviews = {}, imagesByPart = {};
let activeFilter = "all", hideOk = false, shadeMode = "smooth", showEdges = false;
const selectedOkIds = new Set();
let currentPart = null, currentPlate = null;
let currentBounds = new THREE.Box3();
const stlCache = new Map();
const raycaster = new THREE.Raycaster(), pointer = new THREE.Vector2();

function resize() {
  const w = wrap.clientWidth, h = wrap.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  tbControls.handleResize();
}
window.addEventListener("resize", resize);
resize();

function animate() {
  requestAnimationFrame(animate);
  // Keep key light softly anchored to camera so underside never turns pitch-black when spinning!
  keyL.position.copy(camera.position).add(new THREE.Vector3(40, -40, 80));
  activeCtrl().update();
  renderer.render(scene, camera);
}
animate();

// === INDEXEDDB FOR LARGE ANNOTATED IMAGES (NO 5 MB localStorage LIMIT!) ===
let idb = null;
function openImageDB() {
  return new Promise((resolve) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) db.createObjectStore(IDB_STORE);
    };
    req.onsuccess = (e) => { idb = e.target.result; resolve(idb); };
    req.onerror = () => resolve(null);
  });
}
function loadAllImagesFromDB() {
  return new Promise((resolve) => {
    if (!idb) return resolve({});
    const tx = idb.transaction(IDB_STORE, "readonly");
    const st = tx.objectStore(IDB_STORE);
    const out = {};
    const cur = st.openCursor();
    cur.onsuccess = (e) => {
      const c = e.target.result;
      if (c) { out[c.key] = c.value; c.continue(); }
      else resolve(out);
    };
    cur.onerror = () => resolve(out);
  });
}
function savePartImagesDB(partId) {
  if (!idb) return;
  const tx = idb.transaction(IDB_STORE, "readwrite");
  const arr = imagesByPart[partId] || [];
  if (arr.length) tx.objectStore(IDB_STORE).put(arr, partId);
  else tx.objectStore(IDB_STORE).delete(partId);
}

// === GEOMETRY & SHADING ===
function buildSmoothGeometry(rawGeom) {
  const g = rawGeom.clone(); g.deleteAttribute("normal");
  const welded = BufferGeometryUtils.mergeVertices(g, 1e-4);
  const smooth = BufferGeometryUtils.toCreasedNormals(welded, (42 * Math.PI) / 180);
  g.dispose(); return smooth;
}
function makeMaterials(matColor) {
  const clip = activeClipAxis === "none" ? [] : [clipPlane];
  if (shadeMode === "flat") {
    return [new THREE.MeshStandardMaterial({ color: matColor, roughness: 0.48, metalness: 0.12, flatShading: true, side: THREE.DoubleSide, clippingPlanes: clip })];
  }
  if (shadeMode === "wire") {
    return [new THREE.MeshBasicMaterial({ color: 0x74b9ff, wireframe: true, clippingPlanes: clip })];
  }
  if (shadeMode === "inside") {
    return [
      new THREE.MeshStandardMaterial({ color: 0xaabed4, roughness: 0.55, metalness: 0.08, side: THREE.FrontSide, clippingPlanes: clip }),
      new THREE.MeshStandardMaterial({ color: 0xff2f2f, roughness: 0.4, metalness: 0.0, side: THREE.BackSide, clippingPlanes: clip }),
    ];
  }
  return [new THREE.MeshStandardMaterial({ color: matColor, roughness: 0.42, metalness: 0.10, flatShading: false, side: THREE.DoubleSide, clippingPlanes: clip })];
}
function loadGeom(url) {
  if (stlCache.has(url)) return Promise.resolve(stlCache.get(url));
  return new Promise((res, rej) => {
    loader.load(url, (raw) => {
      raw.computeBoundingBox();
      const entry = { raw, smooth: buildSmoothGeometry(raw) };
      stlCache.set(url, entry); res(entry);
    }, undefined, rej);
  });
}
function clearGroup() {
  while (group.children.length) {
    const c = group.children.pop();
    if (c.material) { Array.isArray(c.material) ? c.material.forEach(m => m.dispose()) : c.material.dispose(); }
    if (c.isLineSegments && c.geometry) c.geometry.dispose();
  }
}
function addMeshWithModes(geomEntry, colorHex, partMeta, offset = [0, 0, 0]) {
  const srcGeom = shadeMode === "smooth" ? geomEntry.smooth : geomEntry.raw;
  makeMaterials(colorHex).forEach((m) => {
    const mesh = new THREE.Mesh(srcGeom, m);
    mesh.position.set(offset[0], offset[1], offset[2]);
    mesh.userData = { part: partMeta };
    group.add(mesh);
  });
  if (showEdges) {
    const eg = new THREE.EdgesGeometry(geomEntry.raw, 28);
    const lines = new THREE.LineSegments(eg, new THREE.LineBasicMaterial({
      color: 0x0b1119, transparent: true, opacity: 0.55,
      clippingPlanes: activeClipAxis === "none" ? [] : [clipPlane],
    }));
    lines.position.set(offset[0], offset[1], offset[2]);
    group.add(lines);
  }
}
function updateClipPlane() {
  const sl = document.getElementById("clip-slider"), valEl = document.getElementById("clip-val");
  if (activeClipAxis === "none" || currentBounds.isEmpty()) { sl.disabled = true; valEl.textContent = "Off"; return; }
  sl.disabled = false;
  const frac = Number(sl.value) / 100; valEl.textContent = `${sl.value}%`;
  const b0 = currentBounds.min, b1 = currentBounds.max;
  if (activeClipAxis === "z") clipPlane.set(new THREE.Vector3(0, 0, -1), b0.z + (b1.z - b0.z) * frac + 0.2);
  else if (activeClipAxis === "y") clipPlane.set(new THREE.Vector3(0, -1, 0), b0.y + (b1.y - b0.y) * frac + 0.2);
  else if (activeClipAxis === "x") clipPlane.set(new THREE.Vector3(-1, 0, 0), b0.x + (b1.x - b0.x) * frac + 0.2);
}
function snapCamera(dirName = "iso") {
  if (currentBounds.isEmpty()) return;
  const c = new THREE.Vector3(), sz = new THREE.Vector3();
  currentBounds.getCenter(c); currentBounds.getSize(sz);
  const r = Math.max(sz.length() * 0.55, 8);
  const d = (r / Math.tan(THREE.MathUtils.degToRad(17.5))) * 0.92;
  const dirs = {
    iso: [1.0, -1.15, 0.72], front: [1, 0, 0.02], back: [-1, 0, 0.02],
    left: [0, 1, 0.02], right: [0, -1, 0.02], top: [0.001, -0.01, 1], bottom: [0.001, 0.01, -1],
  };
  const v = new THREE.Vector3(...(dirs[dirName] || dirs.iso)).normalize();
  camera.up.set(0, 0, 1);
  tbControls.target.copy(c);
  orbControls.target.copy(c);
  camera.position.copy(c).addScaledVector(v, d);
  camera.lookAt(c);
  activeCtrl().update();
}
function partColor(part, plate) {
  const rv = getReview(part.id);
  if (rv.status === "fix") return 0xd47d7d;
  if (rv.status === "ok") return 0x6ec79a;
  if (plate.material === "PETG") return 0x5c9ce6;
  if (part.name.includes("grey") || part.name.includes("slate") || part.name.includes("visor")) return 0x8d97a6;
  return 0xe6e9ef;
}

async function showPart(part, plate, keepCam = false) {
  currentPart = part; currentPlate = plate;
  gridSingle.visible = true; bedPlate.visible = false; bedGrid.visible = false;
  const ge = await loadGeom(part.stl_url);
  clearGroup();
  const bb = ge.raw.boundingBox.clone();
  const ctr = new THREE.Vector3(); bb.getCenter(ctr);
  const off = [-ctr.x, -ctr.y, -bb.min.z];
  addMeshWithModes(ge, partColor(part, plate), part, off);
  currentBounds = bb.clone().translate(new THREE.Vector3(...off));
  gridSingle.position.set(0, 0, -0.05);
  updateClipPlane();
  if (!keepCam) snapCamera("iso");
  document.getElementById("pb-plate").textContent = `${plate.code} · ${plate.material}`;
  document.getElementById("pb-name").textContent = part.name;
  document.getElementById("pb-dims").textContent = `${part.ext.join(" × ")} mm · ${part.vol_cm3} cm³`;
  updateRightPanel(part, plate);
  highlightActiveRow();
}

async function showPlateBed(plate, keepCam = false) {
  currentPlate = plate; currentPart = null;
  gridSingle.visible = false; bedPlate.visible = true; bedGrid.visible = true;
  clearGroup();
  const geoms = await Promise.all(plate.parts.map(p => loadGeom(p.stl_url)));
  currentBounds = new THREE.Box3(new THREE.Vector3(0, 0, 0), new THREE.Vector3(256, 256, 40));
  geoms.forEach((ge, i) => {
    const pt = plate.parts[i];
    addMeshWithModes(ge, partColor(pt, plate), pt, pt.bed_pos);
    currentBounds.union(ge.raw.boundingBox.clone().translate(new THREE.Vector3(...pt.bed_pos)));
  });
  updateClipPlane();
  if (!keepCam) snapCamera("iso");
  document.getElementById("pb-plate").textContent = `${plate.code} BED · ${plate.material}`;
  document.getElementById("pb-name").textContent = `${plate.parts.length} parts (${plate.filament_g} g · ${plate.print_time})`;
  document.getElementById("pb-dims").textContent = "Double-click any part on the bed to inspect it alone";
  highlightActiveRow();
}

function redrawCurrent() {
  if (currentPart && currentPlate) showPart(currentPart, currentPlate, true);
  else if (currentPlate) showPlateBed(currentPlate, true);
}

// === REVIEW & IMAGES PERSISTENCE ===
function loadReviews() { try { reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch { reviews = {}; } }
function saveReviews() {
  localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
  document.getElementById("saved-ind").textContent = "Saved ✓ " + new Date().toLocaleTimeString();
  updateStats();
}
function getReview(id) {
  if (!reviews[id]) {
    const p = allParts.find(x => x.id === id);
    reviews[id] = { status: p ? p.default_status : "pending", tags: p ? [...p.default_tags] : [], note: p ? p.default_note : "" };
  }
  return reviews[id];
}
function totalImageCount() { return Object.values(imagesByPart).reduce((a, arr) => a + arr.length, 0); }
function updateStats() {
  let ok = 0, fix = 0, pend = 0;
  allParts.forEach(p => { const st = getReview(p.id).status; if (st === "ok") ok++; else if (st === "fix") fix++; else pend++; });
  document.getElementById("st-ok").textContent = `${ok} OK`;
  document.getElementById("st-fix").textContent = `${fix} Fix`;
  document.getElementById("st-pend").textContent = `${pend} Pending`;
  document.getElementById("st-img").textContent = `${totalImageCount()} Pics`;
  document.querySelectorAll(".part-row").forEach(el => {
    const id = el.dataset.id;
    const dot = el.querySelector(".dot");
    if (dot) dot.className = `dot ${getReview(id).status}`;
    const n = (imagesByPart[id] || []).length;
    let pb = el.querySelector(".pic-badge");
    if (n > 0) {
      if (!pb) { pb = document.createElement("span"); pb.className = "pic-badge"; el.appendChild(pb); }
      pb.textContent = `📷${n}`;
    } else if (pb) pb.remove();
  });
}

function renderGallery(partId) {
  const gal = document.getElementById("img-gallery");
  const arr = imagesByPart[partId] || [];
  gal.innerHTML = "";
  if (!arr.length) {
    gal.innerHTML = `<div class="img-empty">No images attached to this part yet.</div>`;
    return;
  }
  arr.forEach((item, idx) => {
    const card = document.createElement("div"); card.className = "img-card";
    const img = document.createElement("img"); img.src = item.dataUrl; img.title = "Click to re-open & draw more markup";
    img.onclick = () => openMarkupModal(item.rawUrl || item.dataUrl, item.caption || "", idx);
    const meta = document.createElement("div"); meta.className = "img-meta";
    meta.innerHTML = `<div class="img-cap">${escapeHtml(item.caption || "(no caption)")}</div><div class="img-ts">${item.ts || ""}</div>`;
    const del = document.createElement("button"); del.className = "img-del"; del.textContent = "×"; del.title = "Remove image";
    del.onclick = () => {
      imagesByPart[partId].splice(idx, 1);
      savePartImagesDB(partId);
      renderGallery(partId);
      updateStats();
    };
    card.append(img, meta, del);
    gal.appendChild(card);
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function updateRightPanel(part, plate) {
  document.getElementById("d-ext").textContent = part.ext.join("×");
  document.getElementById("d-vol").textContent = `${part.vol_cm3} cm³`;
  document.getElementById("d-tris").textContent = part.tris.toLocaleString();
  const cEl = document.getElementById("d-comps"); cEl.textContent = part.comps; cEl.className = part.comps > 1 ? "bad" : "good";
  const tEl = document.getElementById("d-tiny"); tEl.textContent = part.tiny_tris.toLocaleString(); tEl.className = part.tiny_tris > 1500 ? "bad" : "";
  const svEl = document.getElementById("d-sv"); svEl.textContent = part.sv_ratio; svEl.className = part.sv_ratio > 2.0 ? "bad" : "";
  const wtEl = document.getElementById("d-wt"); wtEl.textContent = part.watertight && part.winding_ok ? "Yes ✓" : "NO!"; wtEl.className = part.watertight && part.winding_ok ? "good" : "bad";
  document.getElementById("d-spec").textContent = `${plate.material} ${plate.infill}/${plate.walls}w`;
  const fbox = document.getElementById("auto-flags"); fbox.innerHTML = "";
  if (part.auto_flags.length) part.auto_flags.forEach(f => { const s = document.createElement("span"); s.className = "aflag"; s.textContent = f; fbox.appendChild(s); });
  else { const s = document.createElement("span"); s.className = "aflag ok"; s.textContent = "Clean geometry ✓"; fbox.appendChild(s); }
  const rv = getReview(part.id);
  document.querySelectorAll(".vbtn").forEach(b => b.classList.toggle("active", b.dataset.v === rv.status));
  document.querySelectorAll("#tag-box input").forEach(cb => cb.checked = rv.tags.includes(cb.value));
  document.getElementById("note-box").value = rv.note || "";
  renderGallery(part.id);
}

// === IMAGE ANNOTATION / DRAWING MODAL ===
const mkModal = document.getElementById("markup-modal");
const mkCanvas = document.getElementById("mk-canvas");
const mkCtx = mkCanvas.getContext("2d");
let mkBaseImg = null, mkRawUrl = "", mkEditIdx = -1;
let mkTool = "arrow", mkColor = "#ff3b30", mkSize = 5;
let mkOps = [], mkCurOp = null, mkDrawing = false;

function drawOp(ctx, op) {
  ctx.save();
  ctx.strokeStyle = op.color; ctx.fillStyle = op.color;
  ctx.lineWidth = op.size; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.shadowColor = "rgba(0,0,0,0.45)"; ctx.shadowBlur = 3;
  if (op.type === "pen" && op.pts.length > 1) {
    ctx.beginPath(); ctx.moveTo(op.pts[0][0], op.pts[0][1]);
    for (let i = 1; i < op.pts.length; i++) ctx.lineTo(op.pts[i][0], op.pts[i][1]);
    ctx.stroke();
  } else if (op.type === "arrow") {
    const [x0, y0] = op.p0, [x1, y1] = op.p1;
    const dx = x1 - x0, dy = y1 - y0, L = Math.hypot(dx, dy);
    if (L > 4) {
      ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      const ang = Math.atan2(dy, dx), head = Math.max(14, op.size * 3.2);
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x1 - head * Math.cos(ang - 0.45), y1 - head * Math.sin(ang - 0.45));
      ctx.lineTo(x1 - head * Math.cos(ang + 0.45), y1 - head * Math.sin(ang + 0.45));
      ctx.closePath(); ctx.fill();
    }
  } else if (op.type === "circle") {
    const [x0, y0] = op.p0, [x1, y1] = op.p1;
    ctx.beginPath();
    ctx.ellipse((x0 + x1) / 2, (y0 + y1) / 2, Math.abs(x1 - x0) / 2, Math.abs(y1 - y0) / 2, 0, 0, Math.PI * 2);
    ctx.stroke();
  } else if (op.type === "rect") {
    const [x0, y0] = op.p0, [x1, y1] = op.p1;
    ctx.strokeRect(Math.min(x0, x1), Math.min(y0, y1), Math.abs(x1 - x0), Math.abs(y1 - y0));
  }
  ctx.restore();
}

function redrawMarkup() {
  if (!mkBaseImg) return;
  mkCtx.clearRect(0, 0, mkCanvas.width, mkCanvas.height);
  mkCtx.drawImage(mkBaseImg, 0, 0, mkCanvas.width, mkCanvas.height);
  mkOps.forEach(op => drawOp(mkCtx, op));
  if (mkCurOp) drawOp(mkCtx, mkCurOp);
}

function openMarkupModal(srcDataUrl, caption = "", editIdx = -1) {
  if (!currentPart) { alert("Select a specific part first so this image attaches to it!"); return; }
  mkRawUrl = srcDataUrl; mkEditIdx = editIdx; mkOps = []; mkCurOp = null;
  document.getElementById("mk-title").textContent = `Annotate Issue — ${currentPart.plate} · ${currentPart.name}`;
  document.getElementById("mk-caption").value = caption;
  const img = new Image();
  img.onload = () => {
    const maxW = 960;
    const sc = img.width > maxW ? maxW / img.width : 1;
    mkCanvas.width = Math.round(img.width * sc);
    mkCanvas.height = Math.round(img.height * sc);
    mkBaseImg = img;
    redrawMarkup();
    mkModal.classList.remove("hidden");
  };
  img.src = srcDataUrl;
}

function canvasPt(ev) {
  const r = mkCanvas.getBoundingClientRect();
  return [(ev.clientX - r.left) * (mkCanvas.width / r.width), (ev.clientY - r.top) * (mkCanvas.height / r.height)];
}
mkCanvas.addEventListener("pointerdown", (ev) => {
  mkDrawing = true; mkCanvas.setPointerCapture(ev.pointerId);
  const pt = canvasPt(ev);
  if (mkTool === "pen") mkCurOp = { type: "pen", color: mkColor, size: mkSize, pts: [pt] };
  else mkCurOp = { type: mkTool, color: mkColor, size: mkSize, p0: pt, p1: pt };
  redrawMarkup();
});
mkCanvas.addEventListener("pointermove", (ev) => {
  if (!mkDrawing || !mkCurOp) return;
  const pt = canvasPt(ev);
  if (mkCurOp.type === "pen") mkCurOp.pts.push(pt);
  else mkCurOp.p1 = pt;
  redrawMarkup();
});
function finishStroke() {
  if (!mkDrawing) return;
  mkDrawing = false;
  if (mkCurOp) { mkOps.push(mkCurOp); mkCurOp = null; redrawMarkup(); }
}
mkCanvas.addEventListener("pointerup", finishStroke);
mkCanvas.addEventListener("pointercancel", finishStroke);

document.querySelectorAll(".mk-tool").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".mk-tool").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); mkTool = b.dataset.tool;
}));
document.querySelectorAll(".mk-col").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".mk-col").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); mkColor = b.dataset.col;
}));
document.getElementById("mk-size").addEventListener("input", e => mkSize = Number(e.target.value));
document.getElementById("mk-undo").addEventListener("click", () => { mkOps.pop(); redrawMarkup(); });
document.getElementById("mk-clear").addEventListener("click", () => { mkOps = []; redrawMarkup(); });
document.getElementById("mk-cancel").addEventListener("click", () => mkModal.classList.add("hidden"));
document.getElementById("mk-close").addEventListener("click", () => mkModal.classList.add("hidden"));

document.getElementById("mk-save").addEventListener("click", () => {
  if (!currentPart) return;
  const dataUrl = mkCanvas.toDataURL("image/jpeg", 0.80);
  const caption = document.getElementById("mk-caption").value.trim();
  if (!imagesByPart[currentPart.id]) imagesByPart[currentPart.id] = [];
  const rec = { dataUrl, rawUrl: dataUrl, caption, ts: new Date().toLocaleTimeString() };
  if (mkEditIdx >= 0) imagesByPart[currentPart.id][mkEditIdx] = rec;
  else imagesByPart[currentPart.id].push(rec);
  savePartImagesDB(currentPart.id);
  // Automatically mark part as Fix Needed if still pending so it lands in your report!
  const rv = getReview(currentPart.id);
  if (rv.status === "pending") { rv.status = "fix"; saveReviews(); }
  mkModal.classList.add("hidden");
  updateRightPanel(currentPart, currentPlate);
  updateStats();
  redrawCurrent();
});

function captureSnapshot() {
  renderer.render(scene, camera);
  const snap = renderer.domElement.toDataURL("image/jpeg", 0.85);
  openMarkupModal(snap, "");
}
document.getElementById("btn-snap-side").addEventListener("click", captureSnapshot);
document.getElementById("btn-snap-top").addEventListener("click", captureSnapshot);
document.getElementById("btn-upload-img").addEventListener("click", () => document.getElementById("file-img-input").click());
document.getElementById("file-img-input").addEventListener("change", (ev) => {
  const f = ev.target.files[0]; if (!f) return;
  const fr = new FileReader();
  fr.onload = () => openMarkupModal(fr.result, "");
  fr.readAsDataURL(f); ev.target.value = "";
});
window.addEventListener("paste", (ev) => {
  if (!mkModal.classList.contains("hidden")) return;
  const items = (ev.clipboardData || {}).items || [];
  for (const it of items) {
    if (it.type && it.type.startsWith("image/")) {
      const f = it.getAsFile(); if (!f) continue;
      const fr = new FileReader();
      fr.onload = () => openMarkupModal(fr.result, "");
      fr.readAsDataURL(f);
      ev.preventDefault();
      break;
    }
  }
});

// === LIST & FILTERS ===
function matchesFilter(part, plate, q) {
  if (q && !(`${part.name} ${plate.code} ${plate.title}`).toLowerCase().includes(q)) return false;
  const rv = getReview(part.id);
  if (hideOk && rv.status === "ok" && activeFilter !== "ok") return false;
  if (activeFilter === "issues") return rv.status !== "ok";
  if (activeFilter === "fix") return rv.status === "fix";
  if (activeFilter === "ok") return rv.status === "ok";
  if (activeFilter === "pending") return rv.status === "pending";
  if (activeFilter === "hasimg") return (imagesByPart[part.id] || []).length > 0;
  if (activeFilter === "flagged") return part.auto_flags.length > 0;
  if (activeFilter === "PETG") return plate.material === "PETG";
  if (activeFilter === "PLA") return plate.material === "PLA";
  return true;
}
function updateOkSelBar() {
  const bar = document.getElementById("ok-sel-bar");
  const info = document.getElementById("ok-sel-info");
  if (!bar || !info) return;
  if (selectedOkIds.size > 0) {
    bar.classList.remove("hidden");
    info.textContent = `${selectedOkIds.size} OK part${selectedOkIds.size > 1 ? "s" : ""} selected`;
  } else {
    bar.classList.add("hidden");
  }
}
function renderList() {
  const listEl = document.getElementById("plate-list");
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  listEl.innerHTML = "";
  manifest.plates.forEach(plate => {
    const vis = plate.parts.filter(p => matchesFilter(p, plate, q));
    if (!vis.length) return;
    const grp = document.createElement("div"); grp.className = "plate-grp";
    const hdr = document.createElement("div"); hdr.className = "plate-hdr";
    hdr.innerHTML = `<div class="pl-left"><b>${plate.code} (${vis.length}/${plate.parts.length})</b><small>${plate.filament_g}g · ${plate.print_time}</small></div><span class="mat-pill ${plate.material}">${plate.material}</span>`;
    hdr.onclick = () => showPlateBed(plate);
    grp.appendChild(hdr);
    const itemsDiv = document.createElement("div"); itemsDiv.className = "plate-items";
    vis.forEach(p => {
      const rv = getReview(p.id);
      const row = document.createElement("div");
      row.className = "part-row" + (selectedOkIds.has(p.id) ? " selected-ok" : "");
      row.dataset.id = p.id;
      const nImg = (imagesByPart[p.id] || []).length;
      const chk = document.createElement("input");
      chk.type = "checkbox"; chk.className = "ok-chk";
      chk.checked = selectedOkIds.has(p.id);
      chk.title = "Select part (use Select All OK above to batch-select & hide OK parts)";
      chk.onclick = (ev) => {
        ev.stopPropagation();
        if (chk.checked) selectedOkIds.add(p.id); else selectedOkIds.delete(p.id);
        row.classList.toggle("selected-ok", chk.checked);
        updateOkSelBar();
      };
      const dot = document.createElement("i"); dot.className = `dot ${rv.status}`;
      const pn = document.createElement("span"); pn.className = "pn"; pn.title = p.name; pn.textContent = p.name;
      row.append(chk, dot, pn);
      if (p.auto_flags.length) {
        const pf = document.createElement("span"); pf.className = "pf"; pf.textContent = "!"; row.appendChild(pf);
      }
      if (nImg) {
        const pb = document.createElement("span"); pb.className = "pic-badge"; pb.textContent = `📷${nImg}`; row.appendChild(pb);
      }
      row.onclick = () => showPart(p, plate);
      itemsDiv.appendChild(row);
    });
    grp.appendChild(itemsDiv); listEl.appendChild(grp);
  });
  highlightActiveRow();
  updateOkSelBar();
}
function highlightActiveRow() {
  document.querySelectorAll(".part-row").forEach(el => el.classList.toggle("active", Boolean(currentPart && el.dataset.id === currentPart.id)));
}
function stepPart(delta) {
  const q = document.getElementById("search-box").value.trim().toLowerCase();
  const visible = [];
  manifest.plates.forEach(pl => pl.parts.forEach(p => { if (matchesFilter(p, pl, q)) visible.push([p, pl]); }));
  if (!visible.length) return;
  let idx = currentPart ? visible.findIndex(([p]) => p.id === currentPart.id) : -1;
  idx = (idx + delta + visible.length) % visible.length;
  showPart(visible[idx][0], visible[idx][1]);
}

function buildReportText() {
  const lines = [];
  manifest.plates.forEach(pl => pl.parts.forEach(p => {
    const rv = getReview(p.id);
    const pics = imagesByPart[p.id] || [];
    if (rv.status === "fix" || pics.length || (rv.note && rv.note.trim())) {
      const t = rv.tags.length ? ` [${rv.tags.join(", ")}]` : "";
      lines.push(`- ${pl.code} · ${p.name} (${rv.status.toUpperCase()})${t}: ${rv.note || "(no note)"}`);
      pics.forEach((im, i) => lines.push(`   • Image #${i + 1}: ${im.caption || "(no caption)"}`));
    }
  }));
  return lines.length ? `Q1 V2 Parts Review (${manifest.version}) — ${lines.length} entries:\n` + lines.join("\n") : "No parts marked for fix yet!";
}

function downloadVisualHtml() {
  const cards = [];
  manifest.plates.forEach(pl => pl.parts.forEach(p => {
    const rv = getReview(p.id); const pics = imagesByPart[p.id] || [];
    if (rv.status === "fix" || pics.length || (rv.note && rv.note.trim())) {
      const picHtml = pics.map((im, i) => `<figure style="margin:8px 0"><img src="${im.dataUrl}" style="max-width:100%;border-radius:6px;border:1px solid #ccd"/><figcaption style="font-size:12px;color:#334;margin-top:3px"><b>Image #${i + 1}:</b> ${escapeHtml(im.caption || "")}</figcaption></figure>`).join("");
      cards.push(`<section style="background:#fff;border:1px solid #cfd9e5;border-radius:8px;padding:12px 16px;margin-bottom:14px">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <h3 style="margin:0;color:#162438">${pl.code} · ${escapeHtml(p.name)}</h3>
          <span style="padding:2px 8px;border-radius:10px;font-size:11px;font-weight:700;background:${rv.status==='fix'?'#fdecec':'#eaf8f0'};color:${rv.status==='fix'?'#c22e2e':'#148c5a'}">${rv.status.toUpperCase()}</span>
        </div>
        <p style="font-size:12px;color:#556;margin:4px 0">${pl.material} · ${p.ext.join("×")} mm · ${p.vol_cm3} cm³ · ${p.tris.toLocaleString()} tris · Tags: <b>${escapeHtml(rv.tags.join(", ") || "none")}</b></p>
        <p style="font-size:13px;color:#1a2433;margin:6px 0"><b>Notes:</b> ${escapeHtml(rv.note || "(none)")}</p>
        ${picHtml}
      </section>`);
    }
  }));
  const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>Q1 V2 Parts Visual Review (${manifest.version})</title></head>
  <body style="font-family:Segoe UI,sans-serif;background:#f2f6fa;padding:24px;max-width:980px;margin:auto">
  <h1 style="color:#162438">Q1 V2 Parts Visual Review Report (${manifest.version})</h1>
  <p style="color:#556">Exported ${new Date().toLocaleString()} · ${cards.length} part(s) flagged or annotated.</p>
  ${cards.join("") || "<p>No parts flagged.</p>"}</body></html>`;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([html], { type: "text/html" }));
  a.download = "q1_v2_visual_review_report.html"; a.click();
}

// === EVENTS ===
document.getElementById("search-box").addEventListener("input", renderList);
document.querySelectorAll(".fbtn").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll(".fbtn").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); activeFilter = b.dataset.f; renderList();
}));
document.querySelectorAll("[data-ctrl]").forEach(b => b.addEventListener("click", () => setCtrlMode(b.dataset.ctrl)));
document.querySelectorAll("[data-view]").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("[data-view]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); snapCamera(b.dataset.view);
}));
document.getElementById("btn-center").addEventListener("click", () => snapCamera("iso"));
document.querySelectorAll("[data-shade]").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("[data-shade]").forEach(x => x.classList.remove("active"));
  b.classList.add("active"); shadeMode = b.dataset.shade; redrawCurrent();
}));
document.getElementById("btn-edges").addEventListener("click", (e) => { showEdges = !showEdges; e.target.classList.toggle("active", showEdges); redrawCurrent(); });
document.getElementById("btn-prev").addEventListener("click", () => stepPart(-1));
document.getElementById("btn-next").addEventListener("click", () => stepPart(1));
document.getElementById("btn-show-plate").addEventListener("click", () => { if (currentPlate) showPlateBed(currentPlate); });
document.getElementById("clip-axis").addEventListener("change", (e) => { activeClipAxis = e.target.value; updateClipPlane(); redrawCurrent(); });
document.getElementById("clip-slider").addEventListener("input", updateClipPlane);

document.querySelectorAll(".vbtn").forEach(b => b.addEventListener("click", () => {
  if (!currentPart) return;
  getReview(currentPart.id).status = b.dataset.v;
  if (b.dataset.v !== "ok") selectedOkIds.delete(currentPart.id);
  saveReviews();
  if ((hideOk || activeFilter === "issues") && b.dataset.v === "ok") {
    renderList();
    stepPart(1);
    return;
  }
  updateRightPanel(currentPart, currentPlate);
  renderList();
  redrawCurrent();
}));
// Select All OK / Hide OK / Import JSON
const btnSelAllOk = document.getElementById("btn-sel-all-ok");
const btnHideOk = document.getElementById("btn-hide-ok");
const btnOkHideSel = document.getElementById("btn-ok-hide-sel");
const btnOkClearSel = document.getElementById("btn-ok-clear-sel");
const btnImport = document.getElementById("btn-import-json");
const fileImport = document.getElementById("file-import-json");

function setHideOkState(val) {
  hideOk = val;
  if (btnHideOk) {
    btnHideOk.classList.toggle("active", hideOk);
    btnHideOk.textContent = hideOk ? "👁 Show OK" : "🙈 Hide OK";
  }
  renderList();
  if (hideOk && currentPart && getReview(currentPart.id).status === "ok") stepPart(1);
}
if (btnSelAllOk) btnSelAllOk.addEventListener("click", () => {
  selectedOkIds.clear();
  allParts.forEach(p => { if (getReview(p.id).status === "ok") selectedOkIds.add(p.id); });
  renderList();
});
if (btnHideOk) btnHideOk.addEventListener("click", () => setHideOkState(!hideOk));
if (btnOkHideSel) btnOkHideSel.addEventListener("click", () => {
  activeFilter = "issues";
  document.querySelectorAll(".fbtn").forEach(x => x.classList.toggle("active", x.dataset.f === "issues"));
  setHideOkState(true);
});
if (btnOkClearSel) btnOkClearSel.addEventListener("click", () => { selectedOkIds.clear(); renderList(); });
if (btnImport && fileImport) {
  btnImport.addEventListener("click", () => fileImport.click());
  fileImport.addEventListener("change", (ev) => {
    const f = ev.target.files[0]; if (!f) return;
    const fr = new FileReader();
    fr.onload = () => {
      try {
        const obj = JSON.parse(fr.result);
        if (obj.reviews && typeof obj.reviews === "object") {
          reviews = { ...reviews, ...obj.reviews };
          saveReviews();
        }
        if (obj.images && typeof obj.images === "object") {
          Object.entries(obj.images).forEach(([pid, arr]) => {
            if (Array.isArray(arr) && arr.length) {
              imagesByPart[pid] = arr;
              savePartImagesDB(pid);
            }
          });
        }
        renderList(); updateStats();
        if (currentPart) updateRightPanel(currentPart, currentPlate);
        redrawCurrent();
      } catch (err) { alert("Could not import review JSON: " + err); }
    };
    fr.readAsText(f); ev.target.value = "";
  });
}
document.querySelectorAll("#tag-box input").forEach(cb => cb.addEventListener("change", () => {
  if (!currentPart) return;
  getReview(currentPart.id).tags = Array.from(document.querySelectorAll("#tag-box input:checked")).map(x => x.value);
  saveReviews();
}));
document.getElementById("note-box").addEventListener("input", (e) => {
  if (!currentPart) return; getReview(currentPart.id).note = e.target.value; saveReviews();
});

document.getElementById("btn-copy").addEventListener("click", async () => {
  const txt = buildReportText(); const prev = document.getElementById("report-preview");
  prev.value = txt; prev.classList.remove("hidden");
  try { await navigator.clipboard.writeText(txt); } catch {}
  const b = document.getElementById("btn-copy"); const old = b.textContent; b.textContent = "✓ Copied Report!"; setTimeout(() => b.textContent = old, 1800);
});
document.getElementById("btn-dl-html").addEventListener("click", downloadVisualHtml);
document.getElementById("btn-dl").addEventListener("click", () => {
  const out = { version: manifest.version, exported_at: new Date().toISOString(), reviews, images: imagesByPart };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" }));
  a.download = "q1_v2_parts_review_with_images.json"; a.click();
});
document.getElementById("btn-reset-notes").addEventListener("click", () => {
  if (!confirm("Reset local verdicts, notes, AND attached images?")) return;
  localStorage.removeItem(STORAGE_KEY); reviews = {}; imagesByPart = {};
  if (idb) idb.transaction(IDB_STORE, "readwrite").objectStore(IDB_STORE).clear();
  updateStats(); if (currentPart) updateRightPanel(currentPart, currentPlate); redrawCurrent();
});

renderer.domElement.addEventListener("dblclick", (ev) => {
  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointer, camera);
  const hits = raycaster.intersectObjects(group.children.filter(c => c.isMesh), false);
  if (hits.length && hits[0].object.userData.part) showPart(hits[0].object.userData.part, currentPlate);
});

window.addEventListener("keydown", (e) => {
  if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement.tagName)) return;
  if (!mkModal.classList.contains("hidden")) { if (e.key === "Escape") mkModal.classList.add("hidden"); return; }
  if (e.key === "ArrowRight" || e.key.toLowerCase() === "j") stepPart(1);
  if (e.key === "ArrowLeft" || e.key.toLowerCase() === "k") stepPart(-1);
  if (e.key.toLowerCase() === "f") snapCamera("iso");
});

// === BOOT ===
Promise.all([fetch("parts_manifest.json?ts=" + Date.now()).then(r => r.json()), openImageDB().then(() => loadAllImagesFromDB())])
  .then(([data, imgs]) => {
    manifest = data; imagesByPart = imgs || {}; allParts = [];
    manifest.plates.forEach(pl => pl.parts.forEach(p => allParts.push(p)));
    document.getElementById("ver-badge").textContent = manifest.version;
    document.getElementById("summary-line").textContent = `${manifest.total_plates} plates · ${manifest.total_parts} parts · ${manifest.total_filament_g} g · ${manifest.total_print_time}`;
    loadReviews(); renderList(); updateStats();
    const sp = manifest.plates[0].parts.find(p => p.name.includes("spine")) || manifest.plates[0].parts[0];
    showPart(sp, manifest.plates[0]);
  })
  .catch(err => { document.getElementById("pb-name").textContent = "Failed to load manifest: " + err; });
