// Moorlight – browser viewer. Coot 0.9-style controls on top of three.js.
import * as THREE from "three";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { marked } from "marked";

const $ = (s) => document.querySelector(s);
const ELEMENT_COLORS = { C: 0xe6c229, N: 0x3060ff, O: 0xff2020, S: 0xe0e000, P: 0xff8000, H: 0xdddddd,
  SE: 0xe0a000, FE: 0xe07000, MG: 0x20e020, ZN: 0x8080c0, CA: 0x40c040, NA: 0x8040ff, CL: 0x20f020, K: 0x8040c0, MN: 0x9c7ac7 };
const CARBON_BY_MOL = [0xe6c229, 0x60c0ff, 0x80e080, 0xff80c0, 0xc0a0ff, 0xffffff];
const INTERMEDIATE = 0xf0f0f0;

// ------------------------------------------------------------------ state
const S = {
  mols: new Map(),       // id -> {data, group, residues, xyz}
  maps: new Map(),       // id -> {info, obj(Group), lastCenter, lastLevel}
  activeMol: null,
  scrollMap: null,
  refinementMap: null,
  center: new THREE.Vector3(),
  zoom: 30, slab: 9,
  labels: new Map(),     // "mol:idx" -> div
  distances: [],
  selection: [],         // [{mol, idx}]
  clicked: null,         // {mol, idx}
  tool: null, toolClicks: [],
  rsr: null,             // {mol, idx:[], xyz:Float32Array|null}
  cross: true,
};

// ------------------------------------------------------------------ three
const vp = $("#viewport");
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(window.devicePixelRatio);
vp.prepend(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x000000);
scene.fog = new THREE.Fog(0x000000, 20, 40);
const camera = new THREE.PerspectiveCamera(30, 1, 1, 1000);
const rot = new THREE.Group();     // rotation about the centre
const world = new THREE.Group();   // translation (-centre)
rot.add(world); scene.add(rot);
const overlay = new THREE.Group(); world.add(overlay);
// morph frames of the Kinetic tab's delay series (see morphFrame); declared here, before anything draws maps
const MORPH = { on: false, shown: false, busy: false, want: null, stepping: false };
scene.add(new THREE.AmbientLight(0xffffff, 1.1));
const keyLight = new THREE.DirectionalLight(0xffffff, 2.0);
keyLight.position.set(0.4, 0.6, 1);  // fixed relative to the viewer (the model rotates, not the camera)
scene.add(keyLight);
const lineMaterials = new Set();

function lineMat(width, opts = {}) {
  const m = new LineMaterial({ linewidth: width, vertexColors: true, worldUnits: false, ...opts });
  lineMaterials.add(m);
  return m;
}

// A tab opened while the browser pane is hidden has a 0×0 viewport: keep the last size (or none yet) and size the
// canvas once it is shown, instead of setting a NaN aspect that leaves the view empty.
let sized = false;   // the canvas has had a real size at least once
function resize() {
  const w = vp.clientWidth, h = vp.clientHeight;
  if (!w || !h) return false;
  sized = true;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  for (const m of lineMaterials) m.resolution.set(w * devicePixelRatio, h * devicePixelRatio);
  return true;
}
window.addEventListener("resize", resize);
document.addEventListener("visibilitychange", () => { if (!document.hidden && resize()) { redraw(); scheduleContour(true); } });

function updateCamera() {
  camera.position.set(0, 0, S.zoom);
  camera.near = Math.max(0.5, S.zoom - S.slab);
  camera.far = S.zoom + S.slab;
  camera.updateProjectionMatrix();
  scene.fog.near = S.zoom - S.slab * 0.3;
  scene.fog.far = S.zoom + S.slab * 1.05;
  world.position.copy(S.center).multiplyScalar(-1);
}

// centre cross
const crossObj = (() => {
  const g = new THREE.BufferGeometry();
  const s = 0.5;
  g.setAttribute("position", new THREE.Float32BufferAttribute([-s,0,0, s,0,0, 0,-s,0, 0,s,0, 0,0,-s, 0,0,s], 3));
  const o = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xbbbbbb, fog: false }));
  rot.add(o);
  return o;
})();

let needsRender = true;
function render() {
  requestAnimationFrame(render);
  animateCenter();
  if (!needsRender) return;
  needsRender = false;
  updateCamera();
  updateSlice();
  crossObj.visible = S.cross && !S.preview;
  renderer.render(scene, camera);
  updateLabels();
  if (S.preview) updatePreviewLabels();
}
const redraw = () => (needsRender = true);

// ------------------------------------------------------------- networking
let ws;
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = (ev) => onServer(JSON.parse(ev.data));
  ws.onclose = () => { status("connection lost – retrying…"); setTimeout(connect, 1500); };
  ws.onopen = () => status("connected");
}
const send = (m) => ws && ws.readyState === 1 && ws.send(JSON.stringify(m));

async function cmd(name, args = {}) {
  const r = await fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cmd: name, args, source: "ui" }) }).then((r) => r.json());
  if (!r.ok) { status("⚠ " + r.error); throw new Error(r.error); }
  return r.result;
}

let viewTimer = null;
function pushView() {
  clearTimeout(viewTimer);
  viewTimer = setTimeout(() => {
    const maps = {};
    for (const [id, m] of S.maps) maps[id] = { visible: m.info.visible, level_sigma: m.info.level_sigma };
    const sel = S.selection.filter((s) => s.mol === S.activeMol).map((s) => s.idx);
    const c = anim ? anim.to : S.center;   // while animating, report where the view is going
    send({ type: "view", center: c.toArray().map((v) => +v.toFixed(2)), zoom: +S.zoom.toFixed(2), slab: +S.slab.toFixed(2),
      orient: rot.quaternion.toArray().map((v) => +v.toFixed(5)),
      selection: sel, clicked: S.clicked ? atomLabel(S.clicked.mol, S.clicked.idx) : null,
      labelled: [...S.labels.keys()].map((k) => k.split(":").map(Number)),
      active_map: S.scrollMap, maps });
  }, 150);
}

function onServer(m) {
  switch (m.type) {
    case "model": setMolecule(m.mol); renderRsrSelects(); ligCache = null; if (KIN.st) renderMixture(); break;
    case "close_molecule": removeMolecule(m.mol); break;
    case "active_molecule": S.activeMol = m.mol; renderMolList(); break;
    case "maps": setMaps(m.maps, m.refinement_map); renderRsrSelects(); break;
    case "rsr_settings": setRsrSettings(m.settings); break;
    case "maps_changed": for (const mm of S.maps.values()) mm.lastCenter = null; SLICE.box = null; scheduleContour(true); break;
    case "view_cmd":
      if (m.center) moveTo(new THREE.Vector3(...m.center));
      if (m.orient) { rot.quaternion.set(...m.orient); needsRender = true; }   // long axis of the side chain horizontal, flat face to the viewer
      if (m.fit_radius) {   // frame a sphere of fit_radius Å: distance so that it fits the smaller screen dimension; slab = depth half-thickness
        const half = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.min(1, camera.aspect);
        S.zoom = Math.min(400, Math.max(4, m.fit_radius / half));
        S.slab = Math.min(200, Math.max(1, m.slab || m.fit_radius));
      } else {              // restored view: zoom and slab as saved
        if (m.zoom) S.zoom = m.zoom;
        if (m.slab) S.slab = m.slab;
      }
      redraw(); scheduleContour(true); pushView();
      break;
    case "mol_display": applyDisplay(m.mol, m); break;
    case "slice": applySlice(m); break;
    case "figure_preview": setPreview(m.on, m.radius); break;
    case "figure_dir": S.figureDir = m.dir; break;
    case "ui": if (m.quick_tools) setQuickTools(m.quick_tools); if ("ribbon_collapsed" in m || m.ribbon_tab) applyRibbon(m); break;
    case "annotate": annotate(m); break;
    case "select": applySelect(m); break;
    case "tour": renderTour(m); break;
    case "kinetic": setKinetic(m.state); break;
    case "mixtures": setMixtures(m); break;
    case "analysis": setAnalysis(m.state); break;
    case "log": addLog(m.text); break;
    case "status": status(m.text); if (!$("#open-dlg").classList.contains("hidden")) openMsg(m.text); break;
    case "rsr_start": startRSR(m); renderUndo(); break;
    case "rsr_coords": rsrCoords(m); break;
    case "rsr_status": rsrStatus(m); break;
    case "rsr_end": endRSR(); renderUndo(); break;
    case "view_request":
      send({ type: "reply", id: m.id, data: { center: (anim ? anim.to : S.center).toArray(), orient: rot.quaternion.toArray(),
        zoom: S.zoom, slab: S.slab, aspect: camera.aspect || 1 } });
      break;
    case "figure_request":
      renderFigure(m).then((data) => send({ type: "reply", id: m.id, data }),
        (err) => { console.error(err); send({ type: "reply", id: m.id, data: `error: ${err}` }); });
      break;
    case "screenshot_request":
      takeScreenshot(m).then((data) => send({ type: "reply", id: m.id, data }), (err) => send({ type: "reply", id: m.id, data: `error: ${err}` }));
      break;
    case "remote_cmd": status(`Claude: ${m.cmd} ${JSON.stringify(m.args).slice(0, 120)}`); break;
    case "chat": chatAdd(m); break;
    case "chat_delta_start": chatStreamStart(); break;
    case "chat_delta": chatStreamDelta(m.text); break;
    case "chat_busy": chatBusy(m.busy); break;
    case "chat_done": $("#chat-status").textContent = `${m.seconds}s${m.cost ? ` · $${m.cost.toFixed(3)}` : ""}`; break;
    case "chat_settings": $("#chat-bash").checked = m.settings.allow_bash; break;
    case "chat_reset": $("#chat-log").innerHTML = ""; break;
  }
}
function render1() { updateCamera(); updateSlice(); renderer.render(scene, camera); }

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Screenshot after the view has settled: centre animation done and every visible map contoured for this centre/level.
async function takeScreenshot(opt = {}) {
  if (opt.wait !== false) {
    for (let t = 0; anim && t < 100; t++) await sleep(20);
    for (let t = 0; t < 600; t++) {
      clearTimeout(contourTimer);
      while (contourBusy) await sleep(30);
      await contourAll();
      const stale = (SLICE.style !== "slice" && [...S.maps.values()].some((m) => m.info.visible &&
        !(m.lastCenter && m.lastCenter.distanceTo(S.center) < 0.5 && m.lastLevel === m.info.level_sigma))) ||
        (SLICE.style === "slice" && !(await sliceReady()));
      if (!stale && !anim) break;
      await sleep(50);
    }
  }
  resize();
  const src = renderer.domElement;
  if (!sized)
    throw new Error("the viewer tab is hidden or has zero size (it was opened while the browser pane was hidden); show it and retry");
  needsRender = false;
  render1(); updateLabels();
  const W = src.width, H = src.height, k = src.clientWidth ? W / src.clientWidth : devicePixelRatio;
  const cv = document.createElement("canvas");
  cv.width = W; cv.height = H;
  const g = cv.getContext("2d");
  g.drawImage(src, 0, 0);
  if (opt.labels !== false && S.preview) {      // figure preview: its placed labels
    const half_w = S.zoom * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
    const labs = figureLabels(camera, src.clientWidth, src.clientHeight, 13, half_w);
    g.save(); g.scale(k, k); drawLabels(g, labs, 13, "white"); g.restore();
  } else if (opt.labels !== false) {   // the labels are HTML on top of the canvas: draw them in
    g.font = `${12 * k}px ui-monospace, Menlo, monospace`;
    g.textBaseline = "middle";
    g.shadowColor = "#000"; g.shadowBlur = 3 * k;
    const drawDiv = (div, color) => {
      if (div.style.display === "none" || div.style.visibility === "hidden") return;
      g.fillStyle = color;
      g.fillText(div.textContent, parseFloat(div.style.left) * k + 6 * k, parseFloat(div.style.top) * k);
    };
    for (const div of S.labels.values()) drawDiv(div, "#ffffff");
    for (const d of S.distances) drawDiv(d.div, "#99ffff");
  }
  let [cx, cy, cw, ch] = [0, 0, W, H];
  if (Array.isArray(opt.crop) && opt.crop.length === 4) {
    const [fx, fy, fw, fh] = opt.crop.map(Number);
    cx = Math.round(fx * W); cy = Math.round(fy * H); cw = Math.round(fw * W); ch = Math.round(fh * H);
  }
  const outW = Math.round(opt.width || Math.min(cw, 1000)), outH = Math.round(ch * outW / cw);
  const out = document.createElement("canvas");
  out.width = outW; out.height = outH;
  const go = out.getContext("2d");
  go.imageSmoothingQuality = "high";
  go.drawImage(cv, cx, cy, cw, ch, 0, 0, outW, outH);
  return out.toDataURL("image/png");
}

// --------------------------------------------------------------- molecules
function carbonColor(molId) {
  const own = S.mols.get(molId)?.color;
  if (own) return new THREE.Color(own).getHex();
  const ids = [...S.mols.keys()].sort((a, b) => a - b);
  const k = Math.max(0, ids.indexOf(molId));
  return CARBON_BY_MOL[k % CARBON_BY_MOL.length];
}
function elColor(el, molId) {
  el = (el || "").toUpperCase();
  if (el === "C") return carbonColor(molId);
  return ELEMENT_COLORS[el] ?? 0xff40ff;
}

function setMolecule(data) {
  let mol = S.mols.get(data.id);
  if (!mol) {
    mol = { group: new THREE.Group(), hideH: true, style: "sticks" };
    world.add(mol.group);
    S.mols.set(data.id, mol);
    if (S.activeMol == null) S.activeMol = data.id;
  }
  mol.data = data;
  mol.xyz = Float32Array.from(data.xyz);
  mol.fixed = new Set(data.fixed);
  mol.residues = buildResidues(data);
  setDisplayFields(mol, data.display ?? { visible: data.visible });
  rebuildMolGeometry(data.id);
  forgetAtoms(data.id, data.atoms.length);   // e.g. after deleting atoms, or a molecule id reused after a restart
  renderMolList();
  redraw();
}

// display settings owned by the server (set_molecule), so `state` reports what the user sees
function setDisplayFields(mol, d) {
  mol.group.visible = d.visible !== false;
  if (mol.data) mol.data.visible = mol.group.visible;   // one truth: the copy from the last full model message goes stale
  mol.color = d.color || null;
  if ("style" in d) mol.style = d.style || "sticks";   // null = the default style (also after a figure look is undone)
  if (d.hydrogens != null) mol.hideH = !d.hydrogens;
  if ("zone" in d) mol.zone = d.zone ? new Set(d.zone) : null;
}
function applyDisplay(id, d) {
  const mol = S.mols.get(id);
  if (!mol) return;
  const before = `${mol.color}|${mol.style}|${mol.hideH}|${mol.zone ? [...mol.zone].join(",") : ""}`;
  setDisplayFields(mol, d);
  if (`${mol.color}|${mol.style}|${mol.hideH}|${mol.zone ? [...mol.zone].join(",") : ""}` !== before) rebuildMolGeometry(id);
  renderMolList(); redraw();
}

function renderUndo() {
  const d = S.mols.get(S.activeMol)?.data;
  const u = d?.undo ?? 0, r = d?.redo ?? 0;
  $("#btn-undo").textContent = u ? `↶ ${u}` : "↶";          // compact in the quick access row; the count is the undo depth
  $("#btn-redo").textContent = r ? `↷ ${r}` : "↷";
  $("#btn-undo").disabled = !u && !S.rsr;
  $("#btn-redo").disabled = !r;
}

// Forget the clicked atom, selection, labels and distances that point at atoms of molecule molId at index n or above
// (n = 0: the molecule is gone). They are kept as (molecule id, atom index), so a stale one would label the wrong atom
// or, for the clicked atom, make every view update to the server throw.
function forgetAtoms(molId, n) {
  const gone = (p) => p && p.mol === molId && p.idx >= n;
  if (gone(S.clicked)) S.clicked = null;
  S.selection = S.selection.filter((p) => !gone(p));
  for (const [k, div] of S.labels) {
    const [mol, idx] = k.split(":").map(Number);
    if (gone({ mol, idx })) { div.remove(); S.labels.delete(k); }
  }
  S.distances = S.distances.filter((d) => {
    if (!gone(d.a) && !gone(d.b)) return true;
    d.div.remove(); overlay.remove(d.line);
    return false;
  });
}

function removeMolecule(id) {
  const mol = S.mols.get(id);
  if (!mol) return;
  forgetAtoms(id, 0);
  world.remove(mol.group);
  S.mols.delete(id);
  if (S.activeMol === id) S.activeMol = S.mols.keys().next().value ?? null;
  renderMolList(); redraw();
}

function buildResidues(data) {
  const res = [];
  let last = null;
  data.atoms.forEach((a, i) => {
    const key = `${a[0]}/${a[1]}${a[2]}`;
    if (!last || last.key !== key) { last = { key, chain: a[0], num: a[1], icode: a[2], name: a[3], atoms: [], ca: i }; res.push(last); }
    last.atoms.push(i);
    if (a[4] === "CA") last.ca = i;
  });
  return res;
}

function bondGeometry(xyz, bonds, elements, molId, include = null, color = null) {
  const pos = [], col = [];
  const c = new THREE.Color();
  for (let b = 0; b < bonds.length; b += 2) {
    const i = bonds[b], j = bonds[b + 1];
    if (include && !(include.has(i) || include.has(j))) continue;
    const xi = xyz[3*i], yi = xyz[3*i+1], zi = xyz[3*i+2];
    const xj = xyz[3*j], yj = xyz[3*j+1], zj = xyz[3*j+2];
    const mx = (xi + xj) / 2, my = (yi + yj) / 2, mz = (zi + zj) / 2;
    pos.push(xi, yi, zi, mx, my, mz, mx, my, mz, xj, yj, zj);
    c.setHex(color ?? elColor(elements[i], molId)); col.push(c.r, c.g, c.b, c.r, c.g, c.b);
    c.setHex(color ?? elColor(elements[j], molId)); col.push(c.r, c.g, c.b, c.r, c.g, c.b);
  }
  return { pos, col };
}

function crossGeometry(xyz, indices, elements, molId, size) {
  const pos = [], col = [];
  const c = new THREE.Color();
  for (const i of indices) {
    const x = xyz[3*i], y = xyz[3*i+1], z = xyz[3*i+2];
    const s = size(i);
    pos.push(x-s,y,z, x+s,y,z, x,y-s,z, x,y+s,z, x,y,z-s, x,y,z+s);
    c.setHex(elColor(elements[i], molId));
    for (let k = 0; k < 6; k++) col.push(c.r, c.g, c.b);
  }
  return { pos, col };
}

function makeLines(pos, col, width) {
  const g = new LineSegmentsGeometry();
  if (pos.length) { g.setPositions(pos); g.setColors(col); }
  const o = new LineSegments2(g, lineMat(width));
  o.material.resolution.set(vp.clientWidth * devicePixelRatio, vp.clientHeight * devicePixelRatio);
  return o;
}

function rebuildMolGeometry(id) {
  const mol = S.mols.get(id);
  const d = mol.data;
  for (const ch of [...mol.group.children]) { mol.group.remove(ch); ch.traverse((o) => o.geometry?.dispose()); }
  const isH = (i) => d.element[i] === "H";
  const out = (i) => mol.zone && !mol.zone.has(i);     // outside the shown zone (show_zone)
  // cartoon: the main chain as a tube through CA, side chains from CA as sticks
  const cartoon = mol.style === "cartoon" ? cartoonResidues(mol) : null;
  const hiddenBB = (i) => cartoon && cartoon.bb.has(i);
  const isMetal = (i) => METALS.has((d.element[i] || "").toUpperCase());
  const keep = [];  // bond indices to draw
  const coord = []; // metal-ligand bonds: drawn dashed
  for (let k = 0; k < d.bonds.length / 2; k++) {
    const i = d.bonds[2*k], j = d.bonds[2*k+1];
    if (mol.hideH && (isH(i) || isH(j))) continue;
    if (out(i) || out(j)) continue;
    if (isMetal(i) !== isMetal(j)) { coord.push(i, j); continue; }
    if (hiddenBB(i) || hiddenBB(j)) continue;
    keep.push(k);
  }
  const bonded = new Uint8Array(d.atoms.length);
  for (let k = 0; k < d.bonds.length / 2; k++) {
    const i = d.bonds[2*k], j = d.bonds[2*k+1];
    if (isMetal(i) === isMetal(j)) { bonded[i] = 1; bonded[j] = 1; }
  }
  const lone = [];
  for (let i = 0; i < d.atoms.length; i++) if (!bonded[i] && !(mol.hideH && isH(i)) && !out(i)) lone.push(i);
  if (mol.style === "lines") {
    const bonds = [];
    for (const k of keep) bonds.push(d.bonds[2*k], d.bonds[2*k+1]);
    const b = bondGeometry(mol.xyz, bonds, d.element, id);
    mol.group.add(makeLines(b.pos, b.col, 3));
    const isWater = (i) => ["HOH", "WAT", "DOD"].includes(d.atoms[i][3]);
    const cr = crossGeometry(mol.xyz, lone, d.element, id, (i) => (isWater(i) ? 0.3 : 0.55));
    if (cr.pos.length) mol.group.add(makeLines(cr.pos, cr.col, 2));
    if (coord.length) {
      const pos = [], col = [];
      for (let n = 0; n < coord.length; n += 2) for (const [a, b] of dashes(P3(mol, coord[n]), P3(mol, coord[n+1]))) {
        pos.push(a.x, a.y, a.z, b.x, b.y, b.z); col.push(0.6, 0.6, 0.6, 0.6, 0.6, 0.6);
      }
      mol.group.add(makeLines(pos, col, 2));
    }
  } else {
    for (const o of stickMeshes(mol, id, keep, lone, cartoon)) mol.group.add(o);
    if (coord.length) mol.group.add(dashedSticks(coord.map((i) => P3(mol, i)), COORD_COLOR, 0.055));
    mol.hasCoord = coord.length > 0;
    if (cartoon) mol.group.add(cartoonTube(mol, id, cartoon));
  }
  // fixed atoms: magenta crosses
  if (mol.fixed.size) {
    const pos = [], col = [];
    for (const i of mol.fixed) {
      const x = mol.xyz[3*i], y = mol.xyz[3*i+1], z = mol.xyz[3*i+2], s = 0.35;
      pos.push(x-s,y-s,z, x+s,y+s,z, x-s,y+s,z, x+s,y-s,z);
      for (let k = 0; k < 4; k++) col.push(1, 0.2, 1);
    }
    mol.group.add(makeLines(pos, col, 2));
  }
}

// ------------------------------------------------- cartoon, dashed bonds
const METALS = new Set(["LI", "NA", "K", "RB", "CS", "MG", "CA", "SR", "BA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG",
  "PT", "PD", "AG", "AU", "MO", "W", "V", "CR", "AL", "GA"]);
const COORD_COLOR = 0x9a9a9a;
const BACKBONE = new Set(["N", "C", "O", "OXT", "H", "HA", "H1", "H2", "H3", "HA2", "HA3"]);
const P3 = (mol, i) => new THREE.Vector3(mol.xyz[3*i], mol.xyz[3*i+1], mol.xyz[3*i+2]);
// [start, end] pairs of the dashes between a and b
function dashes(a, b, dash = 0.2, gap = 0.14) {
  const len = a.distanceTo(b), dir = b.clone().sub(a).normalize(), out = [];
  for (let t = 0.05; t < len - 0.05; t += dash + gap) {
    const e = Math.min(t + dash, len - 0.05);
    out.push([a.clone().addScaledVector(dir, t), a.clone().addScaledVector(dir, e)]);
  }
  return out;
}
// dashed sticks for pairs of points [a0, b0, a1, b1, ...]
function dashedSticks(pts, color, r, dash, gap) {
  const segs = [];
  for (let n = 0; n < pts.length; n += 2) segs.push(...dashes(pts[n], pts[n+1], dash, gap));
  const im = new THREE.InstancedMesh(S.preview ? FIG.cyl : cylGeo, S.preview ? FIG.mat : solidMat, Math.max(1, segs.length));
  im.count = segs.length;
  segs.forEach(([p, q], n) => {
    _v.subVectors(q, p);
    const len = _v.length();
    _q.setFromUnitVectors(_up, _v.normalize());
    _m.compose(p.clone().add(q).multiplyScalar(0.5), _q, _s.set(r, len, r));
    im.setMatrixAt(n, _m);
    im.setColorAt(n, _c.setHex(color));
  });
  im.frustumCulled = false;
  return im;
}
// protein residues drawn as cartoon: their main-chain atoms are hidden (side chains start at CA). Within a zone the
// tube runs three residues past the zone on both sides so it reads as a chain.
function cartoonResidues(mol) {
  const d = mol.data, bb = new Set(), tube = [];
  const prot = mol.residues.filter((r) => r.atoms.some((i) => d.atoms[i][4] === "N") && r.atoms.some((i) => d.atoms[i][4] === "C")
    && d.atoms[r.ca][4] === "CA");
  const inZone = (r) => !mol.zone || r.atoms.some((i) => mol.zone.has(i));
  const shown = new Set();
  prot.forEach((r, k) => { if (inZone(r)) for (let j = Math.max(0, k - 3); j <= Math.min(prot.length - 1, k + 3); j++) shown.add(j); });
  prot.forEach((r, k) => {
    for (const i of r.atoms) if (BACKBONE.has(d.atoms[i][4])) bb.add(i);
    if (shown.has(k)) tube.push(r);
  });
  return { bb, tube, ca: new Set(prot.map((r) => r.ca)) };
}
function cartoonTube(mol, id, cartoon) {
  const grp = new THREE.Group();
  let seg = [], last = null;
  const flush = () => {
    if (seg.length >= 2) {
      const curve = new THREE.CatmullRomCurve3(seg, false, "centripetal");
      const g = new THREE.TubeGeometry(curve, Math.max(8, seg.length * 8), 0.24, 14, false);
      grp.add(new THREE.Mesh(g, cartoonMat(id)));
    }
    seg = [];
  };
  for (const r of cartoon.tube) {
    const p = P3(mol, r.ca);
    if (last && (last.r.chain !== r.chain || last.p.distanceTo(p) > 4.3)) flush();
    seg.push(p);
    last = { r, p };
  }
  flush();
  return grp;
}
const cartoonMats = new Map();
function cartoonMat(id) {
  const c = carbonColor(id);
  if (!cartoonMats.has(c)) cartoonMats.set(c, new THREE.MeshPhongMaterial({ color: new THREE.Color(c).lerp(new THREE.Color(0xffffff), 0.25),
    shininess: 30, specular: 0x222222, side: THREE.DoubleSide }));
  return cartoonMats.get(c);
}

// ---------------------------------------------------------- ball & stick
const STICK_R = 0.13, BALL_R = 0.24, H_STICK_R = 0.07, H_BALL_R = 0.12, WATER_R = 0.28, ION_R = 0.6;
const sphereGeo = new THREE.SphereGeometry(1, 12, 8);
const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 10, 1, true);
const solidMat = new THREE.MeshLambertMaterial({ color: 0xffffff });
const _m = new THREE.Matrix4(), _q = new THREE.Quaternion(), _v = new THREE.Vector3(), _s = new THREE.Vector3();
const _up = new THREE.Vector3(0, 1, 0), _c = new THREE.Color();

function stickMeshes(mol, id, keep, lone, cartoon = null) {
  const d = mol.data, x = mol.xyz;
  const P = (i) => new THREE.Vector3(x[3*i], x[3*i+1], x[3*i+2]);
  const isH = (i) => d.element[i] === "H";
  const isWater = (i) => ["HOH", "WAT", "DOD"].includes(d.atoms[i][3]);
  // neighbours (heavy atoms) for placing the second line of double bonds
  const nb = new Map();
  for (const k of keep) {
    const i = d.bonds[2*k], j = d.bonds[2*k+1];
    if (isH(i) || isH(j)) continue;
    (nb.get(i) || nb.set(i, []).get(i)).push(j);
    (nb.get(j) || nb.set(j, []).get(j)).push(i);
  }
  const cyl = [];  // [p, q, r, color]
  for (const k of keep) {
    const i = d.bonds[2*k], j = d.bonds[2*k+1];
    const pi = P(i), pj = P(j), mid = pi.clone().add(pj).multiplyScalar(0.5);
    const r = isH(i) || isH(j) ? H_STICK_R : STICK_R;
    const ci = elColor(d.element[i], id), cj = elColor(d.element[j], id);
    cyl.push([pi, mid, r, ci], [mid, pj, r, cj]);
    const order = d.orders ? d.orders[k] : 1;
    if (order === 2 || order === 3 || order === 4) {
      // offset towards a neighbour (inside of rings), shortened at both ends, like Coot
      const axis = pj.clone().sub(pi);
      const c = (nb.get(i) || []).find((n) => n !== j) ?? (nb.get(j) || []).find((n) => n !== i);
      let off;
      if (c !== undefined) {
        const pc = P(c);
        const ref = (nb.get(i) || []).includes(c) ? pi : pj;
        off = pc.sub(ref);
        off.sub(axis.clone().multiplyScalar(off.dot(axis) / axis.lengthSq()));
      }
      if (!off || off.lengthSq() < 1e-6) off = new THREE.Vector3(1, 0, 0).cross(axis);
      if (off.lengthSq() < 1e-6) off = new THREE.Vector3(0, 1, 0).cross(axis);
      off.normalize().multiplyScalar(0.27);
      const a = pi.clone().lerp(pj, 0.15).add(off), b = pj.clone().lerp(pi, 0.15).add(off);
      const m2 = a.clone().add(b).multiplyScalar(0.5);
      cyl.push([a, m2, r * 0.6, ci], [m2, b, r * 0.6, cj]);
      if (order === 3) {
        const a3 = pi.clone().lerp(pj, 0.15).sub(off), b3 = pj.clone().lerp(pi, 0.15).sub(off);
        const m3 = a3.clone().add(b3).multiplyScalar(0.5);
        cyl.push([a3, m3, r * 0.6, ci], [m3, b3, r * 0.6, cj]);
      }
    }
  }
  const out = [];
  if (cyl.length) {
    const im = new THREE.InstancedMesh(S.preview ? FIG.cyl : cylGeo, S.preview ? FIG.mat : solidMat, cyl.length);
    cyl.forEach(([p, q, r, col], n) => {
      _v.subVectors(q, p);
      const len = _v.length();
      _q.setFromUnitVectors(_up, _v.normalize());
      _m.compose(p.clone().add(q).multiplyScalar(0.5), _q, _s.set(r, len, r));
      im.setMatrixAt(n, _m);
      im.setColorAt(n, _c.setHex(col));
    });
    im.frustumCulled = false;
    out.push(im);
  }
  const loneSet = new Set(lone);
  const allBalls = [];
  for (let i = 0; i < d.atoms.length; i++) {
    if ((mol.hideH && isH(i)) || (mol.zone && !mol.zone.has(i))) continue;
    if (cartoon && (cartoon.bb.has(i) || cartoon.ca.has(i))) continue;   // the tube carries the main chain
    allBalls.push(i);
  }
  if (allBalls.length) {
    const im = new THREE.InstancedMesh(S.preview ? FIG.sphere : sphereGeo, S.preview ? FIG.mat : solidMat, allBalls.length);
    allBalls.forEach((i, n) => {
      let r = isH(i) ? H_BALL_R : BALL_R;
      if (loneSet.has(i)) r = isWater(i) ? WATER_R : (isH(i) ? H_BALL_R : ION_R);
      _m.compose(P(i), _q.identity(), _s.set(r, r, r));
      im.setMatrixAt(n, _m);
      im.setColorAt(n, _c.setHex(elColor(d.element[i], id)));
    });
    im.frustumCulled = false;
    out.push(im);
  }
  return out;
}

function atomLabel(molId, i) {
  const a = S.mols.get(molId)?.data.atoms[i];
  if (!a) return null;          // the atom no longer exists (never let the view update to the server throw)
  return `${a[0]}/${a[1]}${a[2]} ${a[3]} ${a[4]}${a[5] ? ":" + a[5] : ""}`;
}
function atomInfo(molId, i) {
  const a = S.mols.get(molId).data.atoms[i];
  const x = S.mols.get(molId).xyz;
  return `${atomLabel(molId, i)}  occ ${a[6].toFixed(2)}  B ${a[7].toFixed(1)}  ` +
    `(${x[3*i].toFixed(2)}, ${x[3*i+1].toFixed(2)}, ${x[3*i+2].toFixed(2)})  mol ${molId}`;
}

// --------------------------------------------------------------------- maps
function setMaps(list, refinementMap) {
  S.refinementMap = refinementMap;
  const seen = new Set();
  for (const info of list) {
    seen.add(info.id);
    let m = S.maps.get(info.id);
    if (!m) {
      m = { obj: new THREE.Group(), lastCenter: null, lastLevel: null };
      world.add(m.obj);
      S.maps.set(info.id, m);
    }
    const near = (a, b) => Math.abs(a - b) <= 1e-6 * Math.max(Math.abs(a), Math.abs(b), 1e-12);
    const touched = performance.now() - (m.levelTouched || 0) < 1000;
    const changed = !m.info || (!touched && !near(m.info.level_sigma, info.level_sigma)) || m.info.radius !== info.radius || m.info.color !== info.color;
    const newValues = m.info && m.info.version !== info.version;
    // an echo of our own level, or a level the user is still changing here: keep it (no jump back, no redraw)
    if (m.info && (near(m.info.level_sigma, info.level_sigma) || performance.now() - (m.levelTouched || 0) < 1000)) {
      info.level_sigma = m.info.level_sigma;
    }
    m.info = info;
    if (changed && !newValues) {
      m.lastCenter = null;
      for (const ch of [...m.obj.children]) { m.obj.remove(ch); ch.geometry.dispose(); }   // no stale contour at the old level
      redraw();
    } else if (changed || newValues) m.lastCenter = null;   // new values (a morph frame, a re-phased map: their level
    // in map rms moves with them): contoured again, and the old lines stay until the new ones replace them
  }
  for (const [id, m] of S.maps) if (!seen.has(id)) {
    for (const ch of m.obj.children) ch.geometry.dispose();
    world.remove(m.obj); S.maps.delete(id); redraw();
  }
  if (S.scrollMap == null || !S.maps.has(S.scrollMap)) {
    const vis = [...S.maps.values()].filter((m) => m.info.visible);
    S.scrollMap = vis.length ? vis[0].info.id : (S.maps.keys().next().value ?? null);
  }
  applyMapVisibility();
  renderMapList();
  if (typeof renderKinDatasets === "function" && KIN.st) { renderKinDatasets(); renderRun(); }
  scheduleContour(true);
}
// mesh contours are drawn in Mesh style only (Slice style shows the map on the slice plane instead)
function applyMapVisibility() {
  for (const m of S.maps.values()) m.obj.visible = m.info.visible && SLICE.style !== "slice";
  redraw();
}

let contourTimer = null, contourBusy = false;
// Contours follow a change after 120 ms of quiet, but at least every CONTOUR_EVERY ms while changes keep coming
// (a trackpad scroll or pan is a stream of events: a plain debounce would not redraw until the stream stops).
const CONTOUR_EVERY = 150;
let contourStarted = -1e9;
function scheduleContour(now = false) {
  clearTimeout(contourTimer);
  const due = now || performance.now() - contourStarted > CONTOUR_EVERY;
  contourTimer = setTimeout(contourAll, due ? 0 : 120);
}
let contourAgain = false;      // a change arrived while contouring: run once more when done
async function contourAll() {
  if (contourBusy) { contourAgain = true; return; }
  contourBusy = true;
  contourAgain = false;
  contourStarted = performance.now();
  try {   // all visible maps at once: the server contours them in parallel
    const todo = [...S.maps].filter(([id, m]) => m.info.visible && SLICE.style !== "slice" &&
      !(m.lastCenter && m.lastCenter.distanceTo(S.center) < 0.5 && m.lastLevel === m.info.level_sigma));
    await Promise.all(todo.map(([id]) => contourMap(id)));
  } finally {
    contourBusy = false;
    if (contourAgain) scheduleContour();   // a change arrived meanwhile (e.g. a scroll still going on)
  }
}
// Line segments of a mesh payload (u32 header length, JSON header, f32 vertices / u32 edges per mesh): difference maps
// green (+) and red (-), other maps in their colour.
function meshLines(buf, color, diff) {
  const hlen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen;
  const lines = [];
  for (const mesh of header.meshes) {
    const verts = new Float32Array(buf, off, mesh.nverts * 3); off += mesh.nverts * 12;
    const edges = new Uint32Array(buf, off, mesh.nedges); off += mesh.nedges * 4;
    if (!mesh.nverts) continue;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(verts.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(edges.slice(), 1));
    lines.push(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: diff ? (mesh.sign > 0 ? "#00d000" : "#e00000") : color })));
  }
  return { header, lines };
}
async function contourMap(id) {
  const m = S.maps.get(id);
  const c = S.center.clone();
  const level = m.info.level_sigma, version = m.info.version;
  const url = `/api/map/${id}/mesh?x=${c.x}&y=${c.y}&z=${c.z}&r=${m.info.radius}&level=${level}`;
  const resp = await fetch(url);
  if (!resp.ok) {   // e.g. a column that is not in the MTZ: report once, do not retry for this view
    status(`⚠ map ${id} (${m.info.name}): ${(await resp.text()).slice(0, 200)}`);
    m.lastCenter = c; m.lastLevel = level;
    return;
  }
  const buf = await resp.arrayBuffer();
  const hlen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  if (header.max_sigma != null && m.info.max_sigma == null) { m.info.max_sigma = header.max_sigma; updateLevelUI(m); }
  let off = 4 + hlen;
  for (const ch of [...m.obj.children]) { m.obj.remove(ch); ch.geometry.dispose(); }
  for (const mesh of header.meshes) {
    const verts = new Float32Array(buf, off, mesh.nverts * 3); off += mesh.nverts * 12;
    const edges = new Uint32Array(buf, off, mesh.nedges); off += mesh.nedges * 4;
    if (!mesh.nverts) continue;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(verts.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(edges.slice(), 1));
    let color = m.info.color;
    if (m.info.kind === "diff") color = mesh.sign > 0 ? "#00d000" : "#e00000";
    m.obj.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color })));
  }
  m.lastCenter = c; m.lastLevel = level; m.contouredVersion = version;
  redraw();
}

// ------------------------------------------------------------- navigation
let anim = null;
function moveTo(target) {
  anim = { from: S.center.clone(), to: target.clone(), t0: performance.now(), dur: 350 };
}
function animateCenter() {
  if (!anim) return;
  const t = Math.min(1, (performance.now() - anim.t0) / anim.dur);
  const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  S.center.lerpVectors(anim.from, anim.to, e);
  needsRender = true;
  if (t >= 1) { anim = null; scheduleContour(); pushView(); }
}
function setCenterNow(v) { S.center.copy(v); redraw(); scheduleContour(); pushView(); }

function currentResidue() {
  const mol = S.mols.get(S.clicked?.mol ?? S.activeMol);
  if (!mol) return null;
  if (S.clicked) return { mol, res: mol.residues.find((r) => r.atoms.includes(S.clicked.idx)) };
  let best = null, bd = Infinity;
  for (const r of mol.residues) {
    const i = r.ca, dx = mol.xyz[3*i] - S.center.x, dy = mol.xyz[3*i+1] - S.center.y, dz = mol.xyz[3*i+2] - S.center.z;
    const d = dx*dx + dy*dy + dz*dz;
    if (d < bd) { bd = d; best = r; }
  }
  return { mol, res: best };
}
function stepResidue(dir) {
  const cr = currentResidue();
  if (!cr || !cr.res) return;
  const list = cr.mol.residues;
  let k = list.indexOf(cr.res) + dir;
  if (k < 0 || k >= list.length) return;
  const r = list[k];
  S.clicked = { mol: cr.mol.data.id, idx: r.ca };
  const x = cr.mol.xyz;
  moveTo(new THREE.Vector3(x[3*r.ca], x[3*r.ca+1], x[3*r.ca+2]));
  status(atomInfo(cr.mol.data.id, r.ca));
}

// screen projection / picking
function projectAtom(mol, i, out) {
  out.set(mol.xyz[3*i], mol.xyz[3*i+1], mol.xyz[3*i+2]).applyMatrix4(world.matrixWorld).project(camera);
  return out;
}
function pick(clientX, clientY, maxPx = 12, onlyMoving = false) {
  updateCamera(); scene.updateMatrixWorld();
  const rect = renderer.domElement.getBoundingClientRect();
  const v = new THREE.Vector3();
  let best = null, bd = maxPx * maxPx;
  const consider = (molId, xyz, i) => {
    v.set(xyz[3*i], xyz[3*i+1], xyz[3*i+2]).applyMatrix4(world.matrixWorld).project(camera);
    if (v.z < -1 || v.z > 1) return;
    const sx = (v.x + 1) / 2 * rect.width, sy = (1 - v.y) / 2 * rect.height;
    const d = (sx - (clientX - rect.left)) ** 2 + (sy - (clientY - rect.top)) ** 2;
    if (d < bd || (best && Math.abs(d - bd) < 4 && v.z < best.z)) { bd = d; best = { mol: molId, idx: i, z: v.z }; }
  };
  if (S.rsr && S.rsr.xyz) {
    const full = S.rsr.full;
    for (const i of S.rsr.idx) consider(S.rsr.mol, full, i);
    if (best || onlyMoving) return best;
  }
  for (const [id, mol] of S.mols) {
    if (!mol.group.visible) continue;
    const el = mol.data.element;
    for (let i = 0; i < mol.data.atoms.length; i++) if (!(mol.hideH && el[i] === "H")) consider(id, mol.xyz, i);
  }
  return best;
}

// labels
function toggleLabel(molId, idx) {
  const k = `${molId}:${idx}`;
  if (S.labels.has(k)) { S.labels.get(k).remove(); S.labels.delete(k); }
  else {
    const div = document.createElement("div");
    div.className = "label"; div.textContent = atomLabel(molId, idx);
    $("#labels").appendChild(div); S.labels.set(k, div);
  }
  redraw();
}
function addLabel(molId, idx) {
  if (!S.labels.has(`${molId}:${idx}`) && S.mols.get(molId)) toggleLabel(molId, idx);
}
// a selection made by a command (e.g. the Claude chat's select_atoms): the same as clicking the atoms
function applySelect(m) {
  if (m.mode === "replace") {
    for (const div of S.labels.values()) div.remove();
    S.labels.clear();
    S.selection = [];
  }
  for (const p of m.atoms || []) {
    if (!S.mols.get(p.mol)) continue;
    const k = S.selection.findIndex((x) => x.mol === p.mol && x.idx === p.idx);
    if (m.mode === "remove") {
      if (k >= 0) S.selection.splice(k, 1);
      const div = S.labels.get(`${p.mol}:${p.idx}`);
      if (div) { div.remove(); S.labels.delete(`${p.mol}:${p.idx}`); }
    } else if (k < 0) {
      S.selection.push(p);
      if (!S.labels.has(`${p.mol}:${p.idx}`)) addLabel(p.mol, p.idx);
    }
  }
  const mols = [...new Set((m.atoms || []).map((p) => p.mol))];      // as a click: their molecule becomes the active one
  if (m.mode !== "remove" && mols.length === 1 && mols[0] !== S.activeMol && S.mols.get(mols[0])) {
    S.activeMol = mols[0];
    cmd("set_active_molecule", { mol: mols[0] }).catch(() => {});
    renderMolList();
  }
  labelCountUI();
  pushView();
  redraw();
  if (S.preview) refreshPreviewSoon();
}
function annotate(m) {
  if (m.clear_labels) { for (const div of S.labels.values()) div.remove(); S.labels.clear(); S.selection = []; labelCountUI(); }
  if (m.clear_distances) { for (const d of S.distances) { d.div.remove(); overlay.remove(d.line); } S.distances = []; }
  for (const l of m.labels || []) addLabel(l.mol, l.idx);
  for (const d of m.distances || []) if (S.mols.get(d.a.mol) && S.mols.get(d.b.mol)) addDistance(d.a, d.b, d.style, d.label);
  if (S.preview) previewDistances();
  redraw();
}
function updateLabels() {
  const rect = renderer.domElement.getBoundingClientRect();
  const v = new THREE.Vector3();
  scene.updateMatrixWorld();
  for (const [k, div] of S.labels) {
    const [mid, idx] = k.split(":").map(Number);
    const mol = S.mols.get(mid);
    if (!mol) continue;
    projectAtom(mol, idx, v);
    const vis = v.z > -1 && v.z < 1;
    div.style.display = vis ? "" : "none";
    div.style.left = `${(v.x + 1) / 2 * rect.width}px`;
    div.style.top = `${(1 - v.y) / 2 * rect.height}px`;
  }
  for (const d of S.distances) {
    const a = S.mols.get(d.a.mol), b = S.mols.get(d.b.mol);
    if (!a || !b) continue;
    const pa = projectAtom(a, d.a.idx, new THREE.Vector3()), pb = projectAtom(b, d.b.idx, new THREE.Vector3());
    d.div.style.left = `${((pa.x + pb.x) / 2 + 1) / 2 * rect.width}px`;
    d.div.style.top = `${(1 - (pa.y + pb.y) / 2) / 2 * rect.height + 11}px`;   // just below the line, clear of atom labels
  }
}
function clearLabels() {
  for (const div of S.labels.values()) div.remove();
  S.labels.clear();
  for (const d of S.distances) { d.div.remove(); overlay.remove(d.line); }
  S.distances = [];
  redraw();
}
// Clear labels (button, L): the drawn labels and distances, the labelled-atom selection (what "around the labelled
// atoms" uses) and the labels kept on the server (views, tours, figures)
function clearAllLabels() {
  clearLabels();
  S.selection = [];
  labelCountUI();
  pushView();
  cmd("clear_annotations").catch(() => {});
  if (S.preview) refreshPreviewSoon();
}
function labelCountUI() {
  const n = S.selection.length, el = document.getElementById("svd-nlab");
  if (el) el.textContent = n ? `${n} labelled atom${n === 1 ? "" : "s"}` : "no atoms labelled: click atoms in the view";
}
function addDistance(a, b, style = "distance", showLabel = true) {
  const A = S.mols.get(a.mol).xyz, B = S.mols.get(b.mol).xyz;
  const pa = new THREE.Vector3(A[3*a.idx], A[3*a.idx+1], A[3*a.idx+2]);
  const pb = new THREE.Vector3(B[3*b.idx], B[3*b.idx+1], B[3*b.idx+2]);
  const g = new THREE.BufferGeometry().setFromPoints([pa, pb]);
  const hb = style === "hbond";
  const line = new THREE.LineSegments(g, new THREE.LineDashedMaterial({ color: hb ? 0x6fa8ff : 0x99ffff, dashSize: hb ? 0.12 : 0.2, gapSize: hb ? 0.12 : 0.15 }));
  line.computeLineDistances();
  overlay.add(line);
  const div = document.createElement("div");
  div.className = "label dist"; div.textContent = `${pa.distanceTo(pb).toFixed(2)} Å`;
  $("#labels").appendChild(div);
  if (!showLabel) div.style.visibility = "hidden";
  S.distances.push({ a, b, line, div, style, label: showLabel });
  status(`${atomLabel(a.mol, a.idx)} – ${atomLabel(b.mol, b.idx)}: ${pa.distanceTo(pb).toFixed(3)} Å`);
  redraw();
}

// -------------------------------------------------------------- refinement
function startRSR(m) {
  const mol = S.mols.get(m.mol);
  S.rsr = { mol: m.mol, idx: m.idx, set: new Set(m.idx), full: Float32Array.from(mol.xyz), xyz: true, obj: null };
  $("#refine-banner").classList.remove("hidden");
  $("#refine-text").textContent = `Refining ${m.idx.length} atoms${m.altloc ? " (alt " + m.altloc + ")" : ""}` +
    `${m.space === "reciprocal" ? " in reciprocal space" : " (real-space fit)"} – drag atoms to pull`;
  drawRSR();
}
function rsrCoords(m) {
  if (!S.rsr || S.rsr.mol !== m.mol) return;
  const f = S.rsr.full;
  m.idx.forEach((i, k) => { f[3*i] = m.xyz[3*k]; f[3*i+1] = m.xyz[3*k+1]; f[3*i+2] = m.xyz[3*k+2]; });
  drawRSR();
}
function drawRSR() {
  const r = S.rsr;
  if (!r) return;
  if (r.obj) { overlay.remove(r.obj); r.obj.geometry.dispose(); }
  const mol = S.mols.get(r.mol);
  const b = bondGeometry(r.full, mol.data.bonds, mol.data.element, r.mol, r.set, INTERMEDIATE);
  r.obj = makeLines(b.pos, b.col, 3.5);
  overlay.add(r.obj);
  redraw();
}
function rsrStatus(m) {
  if (!S.rsr) return;
  $("#refine-text").textContent = `Refining ${S.rsr.idx.length} atoms · ` +
    (m.r_work != null ? `R ${m.r_work.toFixed(4)} (${m.r_work_start.toFixed(4)}) · Rfree ${m.r_free.toFixed(4)} (${m.r_free_start.toFixed(4)}) · ` : "") +
    `bonds ${m.bond_rmsd?.toFixed(3)} Å · angles ${m.angle_rmsd_deg?.toFixed(1)}°` +
    (m.mean_density_sigma != null ? ` · density ${m.mean_density_sigma.toFixed(2)}σ` : "") +
    (m.diff_cc != null ? ` · Δ CC ${m.diff_cc.toFixed(2)}` : "");
}
function endRSR() {
  if (S.rsr?.obj) { overlay.remove(S.rsr.obj); S.rsr.obj.geometry.dispose(); }
  S.rsr = null;
  $("#refine-banner").classList.add("hidden");
  redraw();
}

// ------------------------------------------------------------------- input
// Three control schemes. A mouse keeps Moorlight's Coot-style controls. A trackpad and a touch screen get the
// controls of shared pages: on a trackpad two-finger scroll sets the level (in proportion to the finger travel),
// pinch zooms, two-finger click-drag pans; on a touch screen one finger rotates, two fingers pinch and pan, tap is a
// click and double-tap centres. Pointer events say "mouse" for a trackpad too, so trackpad vs mouse is told from
// the wheel events; the choice can be fixed in the help (?).
const el = renderer.domElement;
const INPUT = { kind: "mouse", forced: null };
const TRACKPAD_LEVEL_RATE = 0.00105;  // level factor exp(-rate * finger travel in px): a 500 px swipe ~ 1.7x
try {
  const f = localStorage.getItem("moorlight-input");
  if (["mouse", "trackpad", "touch"].includes(f)) INPUT.forced = f;
} catch { /* storage blocked */ }
INPUT.kind = INPUT.forced || (matchMedia("(pointer: coarse)").matches ? "touch" : "mouse");
const INPUT_HINT = {
  mouse: "Mouse controls: left drag rotates, middle or Ctrl/⌘ drag pans, right drag zooms, the wheel sets the level of the only map shown, or of the ● map",
  trackpad: "Trackpad controls: drag rotates, two-finger click-drag or ⌘ drag pans, pinch zooms, two-finger scroll sets the level of the only map shown, or of the ● map",
  touch: "Touch controls: one finger rotates, two fingers pinch to zoom and move to pan, tap labels, double-tap centres",
};
function setInput(kind, why) {
  if (INPUT.kind === kind) return;
  INPUT.kind = kind;
  renderInputHelp();
  status(INPUT_HINT[kind] + (why ? ` (${why})` : ""));
}
const detected = (kind, why) => { if (!INPUT.forced) setInput(kind, why); };
function wheelKind(e) {
  if (e.ctrlKey) return null;                        // pinch on a trackpad or Ctrl+wheel with a mouse: zoom in both
  if (e.deltaMode !== 0) return "mouse";             // line or page steps
  if (e.deltaX !== 0 || !Number.isInteger(e.deltaY)) return "trackpad";
  if (e.wheelDeltaY) {                               // Chromium/WebKit legacy value
    if (e.wheelDeltaY === -3 * e.deltaY) return "trackpad";
    if (e.wheelDeltaY % 120 === 0) return "mouse";   // wheel notches (also Safari's small accelerated ones)
  }
  return Math.abs(e.deltaY) >= 50 ? "mouse" : "trackpad";   // a notch is ~100 px; finger scrolling comes in small steps
}
function renderInputHelp() {
  document.querySelectorAll("#help tbody[data-input]").forEach((tb) => tb.classList.toggle("hidden", tb.dataset.input !== INPUT.kind));
  document.querySelectorAll("#input-choice button").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.input === (INPUT.forced || "auto"))));
  const auto = $("#input-choice button[data-input='auto']");
  if (auto) auto.textContent = INPUT.forced ? "Auto" : `Auto (${INPUT.kind})`;
}
document.querySelectorAll("#input-choice button").forEach((b) => b.addEventListener("click", (e) => {
  e.stopPropagation();                               // the help closes on a click anywhere else
  INPUT.forced = b.dataset.input === "auto" ? null : b.dataset.input;
  try { if (INPUT.forced) localStorage.setItem("moorlight-input", INPUT.forced); else localStorage.removeItem("moorlight-input"); }
  catch { /* storage blocked */ }
  if (INPUT.forced) INPUT.kind = INPUT.forced;
  renderInputHelp();
}));
renderInputHelp();

function panBy(dx, dy) {
  const h = 2 * S.zoom * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const s = h / el.clientHeight;
  S.center.add(new THREE.Vector3(-dx * s, dy * s, 0).applyQuaternion(rot.quaternion.clone().invert()));
  redraw(); scheduleContour();
}
const setZoom = (z) => { S.zoom = Math.min(400, Math.max(4, z)); redraw(); };

const pointers = new Map();    // pointers down on the view (several only with touch)
let drag = null, lastTap = null;
// Two fingers that click-drag the view on a trackpad also send scroll events, and macOS keeps sending them for about a
// second after the fingers lift (momentum). Those must not change the map level: scroll events during a drag, and a
// stream of them starting within WHEEL_AFTER_DRAG_MS after it, are ignored until the stream pauses for WHEEL_GAP_MS.
const WHEEL_AFTER_DRAG_MS = 400, WHEEL_GAP_MS = 150;
let wheelQuietUntil = 0;
el.addEventListener("contextmenu", (e) => e.preventDefault());
el.addEventListener("pointerdown", (e) => {
  e.preventDefault();
  if (document.activeElement && document.activeElement !== document.body) document.activeElement.blur();
  if (e.pointerType === "touch" || e.pointerType === "pen") detected("touch", "touch");
  else if (e.button === 1) detected("mouse", "middle button");
  try { el.setPointerCapture(e.pointerId); } catch { /* ignore */ }
  pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pointers.size > 1) {     // a second finger: pinch and pan, no click and no pull
    if (drag) {
      if (drag.pull) send({ type: "pull", atom: drag.pull.idx, xyz: null });
      Object.assign(drag, { multi: true, moved: true, pull: null });
    }
    return;
  }
  const touch = e.pointerType !== "mouse";
  drag = { x0: e.clientX, y0: e.clientY, t0: performance.now(), button: e.button, ctrl: e.ctrlKey || e.metaKey,
           touch, moved: false, multi: false, pull: null };
  if (e.button === 0 && S.rsr && !drag.ctrl) {
    const p = pick(e.clientX, e.clientY, touch ? 24 : 12, true);
    if (p) {
      const f = S.rsr.full;
      const w = new THREE.Vector3(f[3*p.idx], f[3*p.idx+1], f[3*p.idx+2]).applyMatrix4(world.matrixWorld).project(camera);
      drag.pull = { idx: p.idx, ndcZ: w.z, last: 0 };
      status("pulling " + atomLabel(p.mol, p.idx));
    }
  }
});
el.addEventListener("pointermove", (e) => {
  const pt = pointers.get(e.pointerId);
  if (!pt || !drag) return;
  const prev = { x: pt.x, y: pt.y };
  if (pointers.size >= 2) {    // two fingers: the change in their distance zooms, their midpoint pans
    const others = [...pointers.entries()].filter(([id]) => id !== e.pointerId).map(([, q]) => q);
    const geom = (me) => {
      const ps = [me, ...others];
      return { cx: ps.reduce((a, q) => a + q.x, 0) / ps.length, cy: ps.reduce((a, q) => a + q.y, 0) / ps.length,
               d: Math.hypot(ps[0].x - ps[1].x, ps[0].y - ps[1].y) };
    };
    const before = geom(prev), after = geom({ x: e.clientX, y: e.clientY });
    pt.x = e.clientX; pt.y = e.clientY;
    if (before.d > 0 && after.d > 0) setZoom(S.zoom * before.d / after.d);
    panBy(after.cx - before.cx, after.cy - before.cy);
    return;
  }
  pt.x = e.clientX; pt.y = e.clientY;
  if (!drag.moved && Math.hypot(e.clientX - drag.x0, e.clientY - drag.y0) < (drag.touch ? 8 : 3)) return;
  drag.moved = true;
  const dx = e.clientX - prev.x, dy = e.clientY - prev.y;
  if (drag.pull) {
    const now = performance.now();
    if (now - drag.pull.last < 30) return;
    drag.pull.last = now;
    const rect = el.getBoundingClientRect();
    const ndc = new THREE.Vector3((e.clientX - rect.left) / rect.width * 2 - 1, -(e.clientY - rect.top) / rect.height * 2 + 1, drag.pull.ndcZ);
    ndc.unproject(camera);
    ndc.applyMatrix4(new THREE.Matrix4().copy(world.matrixWorld).invert());
    send({ type: "pull", atom: drag.pull.idx, xyz: ndc.toArray() });
    return;
  }
  // right drag: a mouse zooms (Coot); on a trackpad it is a two-finger click-drag and pans (as in shared pages)
  const panning = drag.button === 1 || drag.ctrl || (drag.button === 2 && INPUT.kind !== "mouse");
  if (panning) panBy(dx, dy);
  else if (drag.button === 2) setZoom(S.zoom * Math.exp(-dy * 0.01));
  else if (drag.button === 0) {
    const axis = new THREE.Vector3(dy, dx, 0);
    const ang = axis.length() * 0.008;
    if (ang > 0) {
      rot.quaternion.premultiply(new THREE.Quaternion().setFromAxisAngle(axis.normalize(), ang));
      redraw();
    }
  }
});
function endPointer(e) {
  if (!pointers.has(e.pointerId)) return;
  pointers.delete(e.pointerId);
  if (pointers.size || !drag) return;
  const d = drag;
  drag = null;
  if (d.moved || d.multi) wheelQuietUntil = performance.now() + WHEEL_AFTER_DRAG_MS;
  if (d.pull) { send({ type: "pull", atom: d.pull.idx, xyz: null }); return; }
  if (d.moved || d.multi) { scheduleContour(); pushView(); return; }
  if (e.type === "pointercancel") return;
  const p = pick(e.clientX, e.clientY, d.touch ? 24 : 12);
  if (d.touch) {               // tap = click; a second tap on the same atom = centre on it
    const now = performance.now();
    if (p && lastTap && lastTap.mol === p.mol && lastTap.idx === p.idx && now - lastTap.t < 400) {
      lastTap = null;
      centerOnAtom(p);
      return;
    }
    lastTap = p ? { ...p, t: now } : null;
    if (p) onAtomClick(p, e); else missedAtom();
    return;
  }
  if (d.button === 1) { if (p) centerOnAtom(p); return; }
  if (d.button === 0) { if (p) onAtomClick(p, e); else missedAtom(); }
}
// a tool waits for an atom: say so when a click lands between atoms instead of doing nothing
function missedAtom() { if (S.tool) status(`${TOOL_HELP[S.tool].split(":")[0]}: no atom there; click on an atom (Esc cancels)`); }
el.addEventListener("pointerup", endPointer);
el.addEventListener("pointercancel", endPointer);
el.addEventListener("dblclick", (e) => {
  if (lastTap === null && drag === null) { const p = pick(e.clientX, e.clientY); if (p) centerOnAtom(p); }
});
let wheelLevel = null;         // unrounded level while scrolling on a trackpad, so small steps add up
el.addEventListener("wheel", (e) => {
  e.preventDefault();
  const now = performance.now();
  // Learn the device from every scroll event, also the ones ignored below: a two-finger click-drag can be the first
  // trackpad gesture after the page loads, and it has to pan, not zoom as a mouse right-drag does. Scrolling during a
  // right-button drag is that gesture.
  const k = drag && drag.button === 2 && !e.ctrlKey ? "trackpad" : wheelKind(e);
  if (k) detected(k, k === "trackpad" ? "two-finger scroll" : "mouse wheel");
  if (!e.ctrlKey && (drag || now < wheelQuietUntil)) {   // the dragging fingers, or their momentum: not a level change
    wheelQuietUntil = Math.max(wheelQuietUntil, now + WHEEL_GAP_MS);
    return;
  }
  if (e.ctrlKey) {             // pinch on a trackpad; Ctrl+wheel with a mouse
    setZoom(S.zoom * Math.exp(e.deltaY * (INPUT.kind === "mouse" ? 0.002 : 0.01)));
    pushView();
    return;
  }
  const m = levelMap();
  if (!m) return;
  if (INPUT.kind === "mouse") {          // one notch = 0.1 σ (Shift: 0.5 σ), as in Coot
    changeLevel(m, (e.shiftKey ? 0.5 : 0.1) * (e.deltaY > 0 ? -1 : 1));
    return;
  }
  const unit = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? el.clientHeight : 1;
  if (!wheelLevel || wheelLevel.m !== m || Math.abs(wheelLevel.v - m.info.level_sigma) > 0.011) wheelLevel = { m, v: m.info.level_sigma };
  const [, hi] = levelRange(m);
  wheelLevel.v = Math.min(hi, Math.max(0.1, wheelLevel.v * Math.exp(-e.deltaY * unit * TRACKPAD_LEVEL_RATE * (e.shiftKey ? 3 : 1))));
  setLevel(m, wheelLevel.v, "wheel");
}, { passive: false });

function changeLevel(m, step) { setLevel(m, m.info.level_sigma + step); }
// The map the scroll wheel, trackpad scroll and the + / - keys set: the only map shown when exactly one is, else the ● map.
function levelMap() {
  const shown = [...S.maps.values()].filter((m) => m.info.visible);
  return shown.length === 1 ? shown[0] : S.maps.get(S.scrollMap);
}

function centerOnAtom(p) {
  const x = p.mol === S.rsr?.mol && S.rsr.set.has(p.idx) ? S.rsr.full : S.mols.get(p.mol).xyz;
  moveTo(new THREE.Vector3(x[3*p.idx], x[3*p.idx+1], x[3*p.idx+2]));
  S.clicked = p;
  status(atomInfo(p.mol, p.idx));
}

function residueOf(p) {
  const a = S.mols.get(p.mol).data.atoms[p.idx];
  return { chain: a[0], resseq: a[1], resname: a[3], altloc: a[5], mol: p.mol };
}

// ------------------------------------------------------------------- tools
const TOOL_HELP = {
  refine_zone: "Refine zone: click the first atom, then the last atom",
  refine_triple: "Refine triple: click an atom",
  refine_sphere: "Sphere refine: click an atom",
  altconf: "Alt conf: click an atom of the residue to split",
  rotamers: "Rotamers: click a residue",
  mutate: "Mutate: click a residue",
  flip: "Pepflip: click an atom of residue i (flips peptide i/i+1)",
  add_residue: "Add residue: click an atom of the terminal residue",
  fix: "Fix atoms: click atoms to toggle (Shift-click: whole residue)",
  delete: "Delete: click residues one after another (Shift: atom only, Alt: side chain only; Undo restores)",
  distance: "Distance: click two atoms",
  trace: "Trace site: click an atom; its mean density in a sphere over the delay series, with a fit (stays on until Esc)",
};
function setTool(t) {
  S.tool = S.tool === t ? null : t;
  S.toolClicks = [];
  document.querySelectorAll("#toolbar [data-tool], #side [data-tool]").forEach((b) => b.classList.toggle("active", b.dataset.tool === S.tool));
  document.querySelectorAll("#ribbon-tabs [data-rtab]").forEach((t) =>      // the tab holding the active tool is lit
    t.classList.toggle("has-active", !!S.tool && !!$(`#rp-${t.dataset.rtab} [data-tool="${S.tool}"]`)));
  if (S.tool) ribbonPeek(false);       // a collapsed ribbon's open band closes once a tool is picked
  const mb = $("#mode-banner");
  if (S.tool) { mb.textContent = TOOL_HELP[S.tool] + "  ·  Esc cancels"; mb.classList.remove("hidden"); }
  else mb.classList.add("hidden");
}
document.querySelectorAll("#ribbon [data-tool]").forEach((b) => b.addEventListener("click", () => setTool(b.dataset.tool)));

// ------------------------------------------------------------- ribbon and quick access
// Office-style: tabs in the top row, the selected tab's tools as captioned groups in the band below. Ribbon buttons keep
// the toolbar's ids and data-tool, so every handler above applies to them. Quick access (top row, after undo/redo) holds
// the tools the user adds with a right-click; a quick button sets its tool or clicks its ribbon button. The quick tools,
// the last tab and whether the ribbon is collapsed are per-user settings on the server (~/.moorlight/ui.json), the same
// in every viewer.
const RIB = { tab: "refine", collapsed: false, peek: false };
function showTab(name) {
  RIB.tab = name;
  document.querySelectorAll("#ribbon-tabs [data-rtab]").forEach((t) => t.setAttribute("aria-selected", String(t.dataset.rtab === name)));
  document.querySelectorAll("#ribbon .rpanel").forEach((p) => (p.hidden = p.id !== `rp-${name}`));
}
function ribbonPeek(on) {
  RIB.peek = on && RIB.collapsed;
  $("#toolbar").classList.toggle("peek", RIB.peek);
}
function applyRibbon(ui) {
  if (ui?.ribbon_tab && $(`#rp-${ui.ribbon_tab}`)) showTab(ui.ribbon_tab);
  RIB.collapsed = !!ui?.ribbon_collapsed;
  $("#toolbar").classList.toggle("collapsed", RIB.collapsed);
  ribbonPeek(false);
  resize?.();
}
document.querySelectorAll("#ribbon-tabs [data-rtab]").forEach((t) => {
  t.addEventListener("click", () => {
    const same = t.dataset.rtab === RIB.tab;
    showTab(t.dataset.rtab);
    if (t.dataset.rtab === "kinetic") showSideTab("kinetic");
    if (RIB.collapsed) ribbonPeek(!(same && RIB.peek));
    else if (!same) cmd("set_ribbon", { tab: t.dataset.rtab }).catch(() => {});
  });
  t.addEventListener("dblclick", () => {            // Office: double-click a tab collapses or expands the ribbon
    showTab(t.dataset.rtab);
    cmd("set_ribbon", { collapsed: !RIB.collapsed, tab: t.dataset.rtab }).catch(() => {});
  });
});
// a collapsed ribbon's band closes after a plain button (not the space switch) and on a click elsewhere
$("#ribbon").addEventListener("click", (e) => { if (e.target.closest("button[id^='btn-']")) ribbonPeek(false); });
document.addEventListener("mousedown", (e) => {
  if (RIB.peek && !e.target.closest("#toolbar")) ribbonPeek(false);
  if (!e.target.closest("#qa-menu")) $("#qa-menu").classList.add("hidden");
});
// key hints on the buttons
document.querySelectorAll("#ribbon [data-key]").forEach((b) => b.insertAdjacentHTML("beforeend", `<kbd>${b.dataset.key}</kbd>`));

// right-click: add to / remove from quick access
function qaMenu(e, key) {
  e.preventDefault();
  const on = S.quickTools.includes(key), m = $("#qa-menu"), act = $("#qa-menu-act");
  act.textContent = on ? "Remove from quick access" : "Add to quick access";
  act.onclick = () => {
    m.classList.add("hidden");
    cmd("set_quick_tools", { tools: on ? S.quickTools.filter((k) => k !== key) : [...S.quickTools, key] });
  };
  const tb = $("#toolbar").getBoundingClientRect();
  m.style.left = `${Math.min(e.clientX - tb.left, tb.width - 190)}px`;
  m.style.top = `${e.clientY - tb.top + 4}px`;
  m.classList.remove("hidden");
}
document.querySelectorAll("#ribbon [data-q]").forEach((b) => b.addEventListener("contextmenu", (e) => qaMenu(e, b.dataset.q)));
S.quickTools = [];
function setQuickTools(list) {
  S.quickTools = (list || []).filter((k) => document.querySelector(`#ribbon [data-q="${k}"]`));
  const bar = $("#quickbar");
  bar.innerHTML = "";
  for (const k of S.quickTools) {
    const item = document.querySelector(`#ribbon [data-q="${k}"]`);
    const b = document.createElement("button");
    b.textContent = item.dataset.label || item.textContent;
    b.title = `${item.title || b.textContent}${item.dataset.key ? ` (${item.dataset.key})` : ""} · right-click: remove from quick access`;
    b.dataset.for = k;
    if (item.dataset.tool) { b.dataset.tool = item.dataset.tool; b.classList.toggle("active", item.dataset.tool === S.tool); }
    b.addEventListener("click", () => (item.dataset.tool ? setTool(item.dataset.tool) : item.click()));
    b.addEventListener("contextmenu", (e) => qaMenu(e, k));
    bar.appendChild(b);
  }
  syncQuickStates();
}
function syncQuickStates() {     // a quick button shows what its ribbon button shows: disabled, pressed (Preview)
  for (const b of $("#quickbar").children) {
    const item = document.querySelector(`#ribbon [data-q="${b.dataset.for}"]`);
    if (!item) continue;
    b.disabled = item.disabled;
    if (item.hasAttribute("aria-pressed")) {
      b.setAttribute("aria-pressed", item.getAttribute("aria-pressed"));
      b.classList.toggle("active", item.getAttribute("aria-pressed") === "true");
    }
  }
}
new MutationObserver(syncQuickStates).observe($("#ribbon"), { subtree: true, attributes: true, attributeFilter: ["disabled", "aria-pressed"] });

async function onAtomClick(p, e) {
  S.clicked = p;
  status(atomInfo(p.mol, p.idx));
  const r = residueOf(p);
  const tool = S.tool;
  if (!tool) {
    toggleLabel(p.mol, p.idx);
    const k = S.selection.findIndex((s) => s.mol === p.mol && s.idx === p.idx);
    if (k >= 0) S.selection.splice(k, 1); else S.selection.push(p);
    S.selection = S.selection.slice(-20);
    labelCountUI();
    if (p.mol !== S.activeMol) { S.activeMol = p.mol; cmd("set_active_molecule", { mol: p.mol }).catch(() => {}); }
    pushView();
    if (S.preview) refreshPreviewSoon();
    return;
  }
  S.toolClicks.push(p);
  try {
    if (tool === "refine_zone") {
      if (S.toolClicks.length < 2) { status("first atom: " + atomLabel(p.mol, p.idx) + " – now click the last atom"); return; }
      const a = residueOf(S.toolClicks[0]), b = residueOf(S.toolClicks[1]);
      if (a.chain !== b.chain) throw new Error("zone must be within one chain");
      setTool(null);
      await cmd("refine", { chain: a.chain, start: Math.min(a.resseq, b.resseq), end: Math.max(a.resseq, b.resseq), altloc: a.altloc || b.altloc || null, mol: p.mol });
    } else if (tool === "refine_triple") {
      setTool(null); await refineTriple(r);
    } else if (tool === "refine_sphere") {
      setTool(null); await cmd("refine", { chain: r.chain, start: r.resseq, sphere_radius: 4.5, mol: p.mol });
    } else if (tool === "altconf") {
      setTool(null);
      const alt = await cmd("add_altconf", { chain: r.chain, resseq: r.resseq, mol: p.mol });
      await cmd("refine", { chain: r.chain, start: r.resseq, end: r.resseq, altloc: alt, mol: p.mol });
    } else if (tool === "rotamers") {
      setTool(null); await rotamerPopup(r);
    } else if (tool === "mutate") {
      setTool(null); mutatePopup(r);
    } else if (tool === "flip") {
      setTool(null); await cmd("flip_peptide", { chain: r.chain, resseq: r.resseq, mol: p.mol });
    } else if (tool === "add_residue") {
      setTool(null); await addResidueAt(p);
    } else if (tool === "fix") {
      const mol = S.mols.get(p.mol);
      const idx = e.shiftKey ? mol.residues.find((x) => x.atoms.includes(p.idx)).atoms : [p.idx];
      const fix = !mol.fixed.has(p.idx);
      send({ type: "fix", idx, fix });
    } else if (tool === "delete") {
      S.toolClicks = [];            // stays on: delete one thing after another until Esc or Delete again
      if (e.shiftKey) await cmd("delete", { chain: r.chain, start: r.resseq, atom: S.mols.get(p.mol).data.atoms[p.idx][4], mol: p.mol });
      else if (e.altKey) await cmd("delete", { chain: r.chain, start: r.resseq, side_chain_only: true, mol: p.mol });
      else await cmd("delete", { chain: r.chain, start: r.resseq, mol: p.mol });
    } else if (tool === "trace") {
      S.toolClicks = [];            // stays on: trace one site after another until Esc
      await kinTrace({ atom: `${p.mol}#${atomLabel(p.mol, p.idx)}` });
    } else if (tool === "distance") {
      if (S.toolClicks.length === 2) {      // through the server, so views, tours and figures keep it
        const [a, b] = S.toolClicks;
        S.toolClicks = [];
        await cmd("show_distance", { a: `${a.mol}#${atomLabel(a.mol, a.idx)}`, b: `${b.mol}#${atomLabel(b.mol, b.idx)}` });
      }
    }
  } catch (err) { status("⚠ " + err.message); }
}

async function refineTriple(r) {
  await cmd("refine", { chain: r.chain, start: r.resseq - 1, end: r.resseq + 1, altloc: r.altloc || null, mol: r.mol });
}

async function addResidueAt(p) {
  const mol = S.mols.get(p.mol);
  const r = residueOf(p);
  const chainRes = mol.residues.filter((x) => x.chain === r.chain && mol.data.atoms[x.ca][4] === "CA");
  const first = chainRes[0], last = chainRes[chainRes.length - 1];
  const terminus = first && first.num === r.resseq ? "N" : "C";
  if (last && terminus === "C" && last.num !== r.resseq) status("note: not the last residue – adding after the chain's C terminus");
  const res = await cmd("add_residue", { chain: r.chain, terminus, mol: p.mol });
  await cmd("refine", { chain: r.chain, start: Math.min(res.resseq, r.resseq), end: Math.max(res.resseq, r.resseq), mol: p.mol });
}

function popup(html) {
  const pp = $("#popup");
  pp.innerHTML = html;
  pp.classList.remove("hidden");
  return pp;
}
const closePopup = () => $("#popup").classList.add("hidden");

async function rotamerPopup(r) {
  const res = await cmd("rotamers", { chain: r.chain, resseq: r.resseq, altloc: r.altloc || "", mol: r.mol });
  if (!res || !res.rotamers) { status(`no rotamers for ${r.resname}`); return; }
  let applied = 0;
  const pp = popup(`<h4>${r.chain}/${r.resseq} ${r.resname} rotamers</h4>` +
    `<div class="hint">current χ: ${res.current_chis.map((c) => c.toFixed(0)).join(", ")}</div>` +
    res.rotamers.map((x, i) => `<div class="opt" data-i="${i}"><span>${x.name}</span><span>${x.density == null ? "" : x.density.toFixed(2) + "σ"}</span></div>`).join("") +
    `<div class="row" style="margin-top:6px"><button id="rot-ok">Accept</button><button id="rot-refine">Accept + refine</button><button id="rot-cancel">Cancel</button></div>` +
    `<div class="hint">, and . cycle</div>`);
  let cur = -1;
  const choose = async (i) => {
    if (i < 0 || i >= res.rotamers.length) return;
    cur = i;
    pp.querySelectorAll(".opt").forEach((o) => o.classList.toggle("sel", +o.dataset.i === i));
    if (applied) { await cmd("undo", { mol: r.mol }); applied--; }
    await cmd("set_rotamer", { chain: r.chain, resseq: r.resseq, name: res.rotamers[i].name, altloc: r.altloc || "", mol: r.mol });
    applied++;
  };
  pp.querySelectorAll(".opt").forEach((o) => o.addEventListener("click", () => choose(+o.dataset.i)));
  S.popupKeys = (k) => { if (k === ".") choose(cur + 1); else if (k === ",") choose(cur - 1); };
  $("#rot-ok").onclick = () => { closePopup(); S.popupKeys = null; };
  $("#rot-refine").onclick = async () => { closePopup(); S.popupKeys = null; await refineTriple(r); };
  $("#rot-cancel").onclick = async () => { closePopup(); S.popupKeys = null; if (applied) await cmd("undo", { mol: r.mol }); };
  choose(0);
}

const AA = ["ALA","ARG","ASN","ASP","CYS","GLN","GLU","GLY","HIS","ILE","LEU","LYS","MET","PHE","PRO","SER","THR","TRP","TYR","VAL"];
function mutatePopup(r) {
  const pp = popup(`<h4>Mutate ${r.chain}/${r.resseq} ${r.resname}</h4>` +
    AA.map((a) => `<div class="opt" data-a="${a}"><span>${a}</span></div>`).join("") +
    `<div class="row"><button id="mut-cancel">Cancel</button></div>`);
  pp.querySelectorAll(".opt").forEach((o) => o.addEventListener("click", async () => {
    closePopup();
    await cmd("mutate", { chain: r.chain, resseq: r.resseq, resname: o.dataset.a, mol: r.mol });
  }));
  $("#mut-cancel").onclick = closePopup;
}

function promptPopup(title, fields, onOk) {
  const pp = popup(`<h4>${title}</h4>` + fields.map((f) =>
    `<div class="row"><label style="width:70px">${f.label}</label><input data-k="${f.key}" value="${f.value ?? ""}" style="flex:1"></div>`).join("") +
    `<div class="row"><button id="pp-ok">OK</button><button id="pp-cancel">Cancel</button></div>`);
  const first = pp.querySelector("input"); first && first.focus();
  const ok = async () => {
    const v = {};
    pp.querySelectorAll("input").forEach((i) => (v[i.dataset.k] = i.value.trim()));
    closePopup();
    try { await onOk(v); } catch (e) { status("⚠ " + e.message); }
  };
  $("#pp-ok").onclick = ok;
  $("#pp-cancel").onclick = closePopup;
  pp.querySelectorAll("input").forEach((i) => i.addEventListener("keydown", (e) => { if (e.key === "Enter") ok(); if (e.key === "Escape") closePopup(); }));
}

$("#btn-water").onclick = () => cmd("add_water");
$("#btn-ion").onclick = () => promptPopup("Add ion at centre", [{ key: "element", label: "element", value: "MG" }], (v) => cmd("add_ion", { element: v.element }));
$("#btn-ligand").onclick = () => promptPopup("Add ligand at centre", [{ key: "cif", label: "CIF path" }, { key: "comp_id", label: "comp id" }],
  (v) => cmd("add_ligand", { cif: v.cif, comp_id: v.comp_id || null }));
$("#btn-renumber").onclick = () => {
  const cr = currentResidue();
  promptPopup("Renumber residues", [{ key: "chain", label: "chain", value: cr?.res?.chain ?? "A" },
    { key: "start", label: "from", value: cr?.res?.num ?? "" }, { key: "end", label: "to", value: cr?.res?.num ?? "" },
    { key: "offset", label: "offset", value: "1" }],
  (v) => cmd("renumber", { chain: v.chain, start: +v.start, end: +v.end, offset: +v.offset }));
};
$("#btn-undo").onclick = () => cmd("undo");
$("#btn-redo").onclick = () => cmd("redo");
$("#btn-save").onclick = () => {
  const mol = S.mols.get(S.activeMol);
  const src = mol?.data.origin || mol?.data.path;      // a model opened over SSH is saved back there by default
  const def = src ? src.replace(/(\.[^./]+)$/, "_coot$1") : "model.pdb";
  promptPopup("Save model", [{ key: "path", label: "path", value: def }], async (v) => status("saved " + await cmd("save_model", { path: v.path })));
};
$("#btn-save-session").onclick = () => promptPopup("Save session (models, maps, levels, view)",
  [{ key: "path", label: "file", value: S.sessionPath || "session.moorlight.json" }, { key: "title", label: "title", value: "" }],
  async (v) => {
    const r = await cmd("save_session", { path: v.path, title: v.title || null });
    S.sessionPath = v.path;
    status(`session saved: ${r.path} (${r.models} models, ${r.maps} maps; File > Open… reopens it)`);
  });
function openFigureDialog(tour) {
  const dlg = $("#figure-dlg");
  dlg.dataset.mode = tour ? "tour" : "single";
  $("#figure-head").textContent = tour ? "Figures of every tour stop" : "Publication figure";
  dlg.querySelectorAll(".single-only").forEach((e) => e.classList.toggle("hidden", !!tour));
  dlg.querySelectorAll(".tour-only").forEach((e) => e.classList.toggle("hidden", !tour));
  $("#figure-dir").value = S.figureDir || "";
  dlg.classList.remove("hidden");
}
const selSpecs = () => S.selection.map((p) => `${p.mol}#${atomLabel(p.mol, p.idx)}`);
$("#btn-zone").onclick = async () => {
  if (!S.selection.length) { status("Click atoms first (they get labels); the zone is drawn around them."); return; }
  const r = await cmd("show_zone", { atoms: selSpecs(), radius: +$("#zone-radius").value || 5 });
  status(`Showing ${Object.values(r.residues).reduce((n, x) => n + x.length, 0)} residues within ${r.radius} Å of the clicked atoms.`);
};
$("#btn-zone-clear").onclick = () => cmd("show_zone", { clear: true });
$("#btn-hbonds").onclick = async () => {
  if (!S.selection.length) { status("Click an atom of each residue whose H-bonds you want."); return; }
  const res = [...new Set(S.selection.map((p) => { const a = S.mols.get(p.mol).data.atoms[p.idx]; return `${p.mol}#${a[0]}/${a[1]}${a[2]}`; }))];
  const r = await cmd("show_hbonds", { atoms: res });
  status(r.length ? `${r.length} H-bonds: ` + r.slice(0, 6).map((h) => `${h.a} – ${h.b} ${h.distance} Å`).join("; ") : "No N/O contacts within 3.3 Å.");
};
$("#btn-figure").onclick = () => openFigureDialog(false);
$("#tour-figures").onclick = () => openFigureDialog(true);
$("#figure-cancel").onclick = () => $("#figure-dlg").classList.add("hidden");
$("#figure-form").onsubmit = async (e) => {
  e.preventDefault();
  const f = new FormData(e.target), args = {};
  for (const [k, v] of f.entries()) if (v !== "") args[k] = v;
  args.dpi = +args.dpi; args.carve = +args.carve; args.pymol = f.has("pymol"); args.look = f.has("look");
  args.look_radius = +args.look_radius || 5;
  if (args.levels) {
    const lv = args.levels.split(/[ ,;]+/).map(Number).filter((x) => x > 0);
    if (lv.length) args.levels = lv; else delete args.levels;
  }
  const tour = $("#figure-dlg").dataset.mode === "tour";
  $("#figure-dlg").classList.add("hidden");
  status(tour ? "Making one figure per tour stop…" : "Making the figure…");
  try {
    if (tour) {
      for (const k of ["name", "text"]) delete args[k];
      const r = await cmd("figure_tour", { options: args });
      status(`Figures: ${r.figures.length} in ${r.folder}`);
      addLog(`figures written to ${r.folder} (legends in figures.md)`);
      for (const fg of r.figures) for (const w of fg.warnings) addLog(`⚠ ${fg.stop}: ${w}`);
    } else {
      const r = await cmd("figure", args);
      status(`Figure: ${r.files.png}${r.warnings.length ? "  ⚠ " + r.warnings.join("; ") : ""}`);
      addLog(`figure written: ${Object.values(r.files).join(", ")}`);
      for (const w of r.warnings) addLog("⚠ " + w);
    }
  } catch (err) { /* cmd shows the error */ }
};
// ------------------------------------------------------------- Open dialog: local folders and remote ones over SSH
const OPEN = { loc: "local", path: null, parent: null, entries: [], shown: [], sel: -1, busy: false, remotes: [], last: {} };
try { OPEN.last = JSON.parse(localStorage.getItem("moorlight.open") || "{}"); } catch { OPEN.last = {}; }
const OPENABLE = new Set(["folder", "model", "cif", "mtz", "map", "session"]);
const escHtml = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

async function api(name, args = {}) {      // like cmd, but errors stay in the dialog instead of the status line
  const r = await fetch("/api/cmd", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ cmd: name, args, source: "ui" }) }).then((r) => r.json());
  if (!r.ok) throw new Error(r.error.replace(/^(RemoteError|ValueError|FileNotFoundError|NotADirectoryError|PermissionError): /, ""));
  return r.result;
}
function openMsg(text, err = false) {
  const el = $("#open-msg");
  el.textContent = text || "";
  el.classList.toggle("err", err);
}
function rememberOpen() {
  try { localStorage.setItem("moorlight.open", JSON.stringify(OPEN.last)); } catch {}
}
const fmtSize = (n) => n < 1e3 ? `${n} B` : n < 1e6 ? `${(n / 1e3).toFixed(0)} kB` : n < 1e9 ? `${(n / 1e6).toFixed(1)} MB` : `${(n / 1e9).toFixed(2)} GB`;
function fmtDate(t) {
  const d = new Date(t * 1000), p = (v) => String(v).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

async function loadRemotes() {
  try { OPEN.remotes = await api("remotes_list"); } catch { OPEN.remotes = []; }
  $("#open-loc").innerHTML = `<option value="local">This computer</option>` +
    OPEN.remotes.map((r) => `<option value="${escHtml(r.name)}">${escHtml(r.name)}  (${escHtml(r.host)}, SSH)</option>`).join("") +
    `<option value="+add">Add a remote folder (SSH)…</option>`;
}
async function openDialog(mode = "open") {
  OPEN.mode = mode === "data" || mode === "run" ? mode : "open";
  const data = OPEN.mode === "data";
  $("#open-head").textContent = data ? "Add data sets" : OPEN.mode === "run" ? "Open a kinetic run" : "Open";
  $("#open-data-row").classList.toggle("hidden", !data);
  $("#open-dir").classList.toggle("hidden", data);
  $("#open-dir").textContent = OPEN.mode === "run" ? "Open this folder as the run" : "Open this folder";
  $("#open-dlg").classList.remove("hidden");
  $("#open-add").classList.add("hidden");
  await loadRemotes();
  const known = (l) => l === "local" || OPEN.remotes.some((r) => r.name === l);
  const loc = known(OPEN.last.loc) ? OPEN.last.loc : "local";
  await setLocation(loc, OPEN.last.paths?.[loc]);
}
function closeOpenDialog() { $("#open-dlg").classList.add("hidden"); }

async function setLocation(loc, path) {
  if (loc === "+add") {
    $("#open-loc").value = OPEN.loc;
    $("#open-add").classList.remove("hidden");
    $("#open-add-msg").textContent = "";
    $("#open-add-name").focus();
    return;
  }
  OPEN.loc = loc;
  $("#open-loc").value = loc;
  $("#open-loc-remove").classList.toggle("hidden", loc === "local");
  OPEN.last.loc = loc;
  rememberOpen();
  if (!(await browseTo(path || (loc === "local" ? null : `${loc}:`))) && path) await browseTo(loc === "local" ? null : `${loc}:`);
}

async function browseTo(path) {
  if (OPEN.busy) return false;
  OPEN.busy = true;
  const r0 = OPEN.remotes.find((r) => r.name === OPEN.loc);
  openMsg(r0 ? `Listing on ${r0.host}… (the first connection can take a few seconds)` : "Listing…");
  try {
    const r = await api("browse", path ? { path } : {});
    Object.assign(OPEN, { path: r.path, parent: r.parent, entries: r.entries, sel: -1 });
    $("#open-path").value = r.path;
    (OPEN.last.paths ||= {})[OPEN.loc] = r.path;
    rememberOpen();
    renderOpenList();
    openMsg("");
    return true;
  } catch (e) {
    openMsg(e.message, true);
    return false;
  } finally {
    OPEN.busy = false;
  }
}

function renderOpenList() {
  const all = $("#open-all").checked;
  OPEN.shown = OPEN.entries.filter((e) => all || OPENABLE.has(e.kind))
    .sort((a, b) => (b.dir - a.dir) || a.name.localeCompare(b.name, undefined, { numeric: true }));
  const list = $("#open-list");
  if (!OPEN.shown.length) {
    list.innerHTML = `<div class="empty">${OPEN.entries.length ? "No models, maps or folders here (tick “all files”)." : "Empty folder."}</div>`;
    return;
  }
  list.innerHTML = OPEN.shown.map((e, i) =>
    `<div class="ent${e.dir ? " dir" : ""}${OPENABLE.has(e.kind) ? "" : " dim"}${i === OPEN.sel ? " sel" : ""}" data-i="${i}" title="${escHtml(e.path)}">` +
    `<span class="nm">${escHtml(e.name)}${e.dir ? "/" : ""}</span><span class="kd">${e.dir ? "" : escHtml(e.kind || "")}</span>` +
    `<span class="sz">${e.dir ? "" : fmtSize(e.size)}</span><span class="dt">${fmtDate(e.mtime)}</span></div>`).join("");
}

async function openEntry(e) {
  if (!e || OPEN.busy) return;
  if (e.dir) { await browseTo(e.path); return; }
  if (!OPENABLE.has(e.kind)) return;
  await openTarget(e.path, e.name);
}
async function addDataTarget(path, name) {
  if (!/\.mtz$/i.test(path)) { openMsg("Data sets are MTZ files with observed data (F/SIGF or I/SIGI).", true); return; }
  OPEN.busy = true;
  openMsg(`Adding ${name || path}…`);
  try {
    const r = await api("kinetic_add_data", { paths: [path] });
    if (r.errors.length) openMsg(r.errors.join("; "), true);
    else openMsg(`added ${r.added.map((d) => `${d.name}${d.delay != null ? ` (${fmtDelay(d.delay)})` : ""}`).join(", ")}; add more, or Close`);
    showSideTab("kinetic");
  } catch (err) {
    openMsg(err.message, true);
  } finally {
    OPEN.busy = false;
  }
}
async function openRunTarget(path) {
  OPEN.busy = true;
  openMsg(`Opening the run ${path}… (models, phases and maps of every data set)`);
  try {
    await api("kinetic_open_run", { path });
    closeOpenDialog();
    showSideTab("kinetic");
  } catch (err) {
    openMsg(err.message, true);
  } finally {
    OPEN.busy = false;
  }
}
async function openTarget(path, name) {
  if (OPEN.mode === "data") return addDataTarget(path, name);
  if (OPEN.mode === "run") {          // a folder, or a file in it (history.json, predictions.npz)
    const isFolder = path === OPEN.path || !/\.[A-Za-z0-9]+$/.test(path.split("/").pop());
    return openRunTarget(isFolder ? path : path.replace(/\/[^/]*$/, ""));
  }
  OPEN.busy = true;
  openMsg(`Opening ${name || path}…`);
  try {
    await api("open_path", { path });
    closeOpenDialog();
    status(`opened ${path}`);
  } catch (err) {
    openMsg(err.message, true);
  } finally {
    OPEN.busy = false;
  }
}
function selectEntry(i) {
  if (!OPEN.shown.length) return;
  OPEN.sel = Math.max(0, Math.min(OPEN.shown.length - 1, i));
  renderOpenList();
  $(`#open-list .ent[data-i="${OPEN.sel}"]`)?.scrollIntoView({ block: "nearest" });
}

$("#btn-open").onclick = openDialog;
$("#open-cancel").onclick = closeOpenDialog;
$("#open-dlg").addEventListener("mousedown", (e) => { if (e.target === $("#open-dlg")) closeOpenDialog(); });
$("#open-dlg").addEventListener("keydown", (e) => {
  e.stopPropagation();                       // keep viewer shortcuts (Space, Esc, W…) out of the dialog
  if (e.key === "Escape") closeOpenDialog();
});
$("#open-loc").onchange = (e) => setLocation(e.target.value, OPEN.last.paths?.[e.target.value]);
$("#open-up").onclick = () => OPEN.parent && browseTo(OPEN.parent);
$("#open-all").onchange = renderOpenList;
$("#open-dir").onclick = () => OPEN.path && openTarget(OPEN.path, OPEN.path.split("/").pop() || OPEN.path);
$("#open-add-all").onclick = async () => {
  if (!OPEN.path || OPEN.busy) return;
  OPEN.busy = true;
  const pattern = $("#open-pattern").value.trim() || "*.mtz", csv = $("#open-csv").value.trim();
  openMsg(`Adding ${pattern} of ${OPEN.path}…`);
  try {
    const r = await api("kinetic_add_folder", { folder: OPEN.path, pattern, ...(csv ? { delays_csv: csv } : {}) });
    const nod = r.added.filter((d) => d.delay == null).length;
    openMsg(`added ${r.added.length} data sets` + (nod ? `, ${nod} without a delay (type them in the Kinetic panel)` : "") +
      (r.errors.length ? `; not added: ${r.errors.join("; ")}` : ""), !!r.errors.length);
    showSideTab("kinetic");
  } catch (err) {
    openMsg(err.message, true);
  } finally {
    OPEN.busy = false;
  }
};
const goPath = () => {
  const p = $("#open-path").value.trim();
  if (!p) return;
  if (/\.(pdb|ent|cif|mmcif|mtz|map|ccp4|mrc|json)$/i.test(p)) openTarget(p);
  else browseTo(p);
};
$("#open-go").onclick = goPath;
$("#open-path").addEventListener("keydown", (e) => { if (e.key === "Enter") goPath(); });
$("#open-list").addEventListener("click", (e) => {
  const row = e.target.closest(".ent");
  if (row) openEntry(OPEN.shown[+row.dataset.i]);
});
$("#open-list").addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { e.preventDefault(); selectEntry(OPEN.sel + 1); }
  else if (e.key === "ArrowUp") { e.preventDefault(); selectEntry(OPEN.sel - 1); }
  else if (e.key === "Enter" && OPEN.sel >= 0) openEntry(OPEN.shown[OPEN.sel]);
  else if (e.key === "Backspace" && OPEN.parent) { e.preventDefault(); browseTo(OPEN.parent); }
});
$("#open-loc-remove").onclick = async () => {
  if (!confirm(`Forget the remote "${OPEN.loc}"? Files already fetched stay in the cache.`)) return;
  try { await api("remote_remove", { name: OPEN.loc }); } catch (e) { openMsg(e.message, true); return; }
  await loadRemotes();
  await setLocation("local", OPEN.last.paths?.local);
};
$("#open-add-cancel").onclick = () => $("#open-add").classList.add("hidden");
$("#open-add-ok").onclick = async () => {
  const name = $("#open-add-name").value.trim(), host = $("#open-add-host").value.trim(), path = $("#open-add-path").value.trim() || "~";
  const msg = $("#open-add-msg");
  if (!name || !host) { msg.textContent = "Give a name and a host."; msg.classList.add("err"); return; }
  msg.classList.remove("err");
  msg.textContent = `Connecting to ${host}… (a first login can take a few seconds)`;
  $("#open-add-ok").disabled = true;
  try {
    await api("remote_add", { name, host, path });
    $("#open-add").classList.add("hidden");
    await loadRemotes();
    await setLocation(name);
  } catch (e) {
    msg.textContent = e.message;
    msg.classList.add("err");
  } finally {
    $("#open-add-ok").disabled = false;
  }
};
$("#open-add").addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.tagName === "INPUT") $("#open-add-ok").click(); });
$("#btn-accept").onclick = () => cmd("accept_refinement");
$("#space-recip").onclick = () => cmd("set_refinement_options", { space: "reciprocal" });
$("#space-real").onclick = () => cmd("set_refinement_options", { space: "real" });
$("#btn-phases").onclick = async () => {
  const b = $("#btn-phases");
  b.disabled = true;
  status("Updating phases from the model…");
  try {
    const r = await cmd("update_phases");
    status(`Phases updated: R ${r.r_work.toFixed(4)}, Rfree ${r.r_free.toFixed(4)} · ${r.maps.join(", ")}`);
  } catch (e) { /* cmd shows the error */ } finally { b.disabled = false; }
};
$("#btn-reject").onclick = () => cmd("reject_refinement");
$("#btn-help").onclick = () => $("#help").classList.remove("hidden");
$("#help").onclick = () => $("#help").classList.add("hidden");
$("#btn-clear-fixed").onclick = () => cmd("unfix_atoms");
$("#rsr-weight").onchange = (e) => cmd("set_refinement_options", { weight: +e.target.value });
$("#rsr-diff-weight").onchange = (e) => cmd("set_refinement_options", { diff_weight: +e.target.value });
$("#rsr-target").onchange = (e) => cmd("set_refinement_options", { target: e.target.value });
$("#rsr-diff-map").onchange = (e) => cmd("set_refinement_options", { diff_map: +e.target.value });
$("#rsr-dark").onchange = (e) => cmd("set_refinement_options", { dark_model: +e.target.value });
$("#rsr-nonbonded").onchange = (e) => cmd("set_refinement_options", { nonbonded: e.target.checked });

function setRsrSettings(st) {
  S.rsrSettings = st;
  $("#rsr-space").textContent = st.space === "reciprocal"
    ? `Reciprocal space on ${st.device}: TorchRef ML against ${st.data} (${st.data_columns}); only the zone's coordinates move`
    : st.target !== "map" ? "Real space: fit to the difference map (the difference target is real space only)"
    : st.reciprocal_available ? "Real space: fit to the R map (Reciprocal would refine against " + st.data + ")"
    : "Real space: fit to the R map (no observed data loaded: open an MTZ with F/SIGF for reciprocal space)";
  const recip = $("#space-recip");
  recip.disabled = !st.reciprocal_available;
  recip.title = st.reciprocal_available
    ? `Refine in reciprocal space: TorchRef's full loss against ${st.data} (${st.data_columns}), only the zone's coordinates move`
    : st.target !== "map" ? "Reciprocal space needs the map target (the difference target is real space only)"
    : "Reciprocal space needs observed data: open an MTZ with F/SIGF or I/SIGI";
  recip.setAttribute("aria-pressed", String(st.space === "reciprocal"));
  $("#space-real").setAttribute("aria-pressed", String(st.space === "real"));
  $("#btn-phases").disabled = !st.data;
  $("#rsr-target").value = st.target;
  $("#rsr-weight").value = st.weight;
  $("#rsr-diff-weight").value = st.diff_weight;
  $("#rsr-nonbonded").checked = st.nonbonded;
  renderRsrSelects();
  mapPanelsChanged();          // the R / Δ marks of every map's controls (Maps list, Kinetic, Decomp)
  renderMolList();             // the D marks of the models
  if (KIN.st) renderMixture();
}
// Δ on a map: real-space difference refinement against that map (any map); with the map target chosen, the target
// becomes difference. Δ on the current Δ map stops using it (and a difference-only target goes back to the map).
async function setDiffMap(id) {
  const st = S.rsrSettings || {};
  try {
    if (st.diff_map === id) {
      await cmd("set_refinement_options", { diff_map: 0, ...(st.target === "difference" ? { target: "map" } : {}) });
      status("No Δ map: refinement fits the R map");
      return;
    }
    await cmd("set_refinement_options", { diff_map: id, ...(st.target === "map" ? { target: "difference" } : {}) });
    const m = S.maps.get(id);
    status(`Δ map [${id}] ${m?.info.name ?? ""}: real-space refinement now fits the model's light − dark density to it` +
      (S.rsrSettings?.dark_model ? "" : " (dark: other altlocs, else the starting coordinates)"));
  } catch (e) { /* cmd shows the error */ }
}
function renderRsrSelects() {
  const st = S.rsrSettings || {};
  const dm = $("#rsr-diff-map");
  // any map can be the Δ map; difference maps first
  const maps = [...S.maps.values()].sort((a, b) => (a.info.kind !== "diff") - (b.info.kind !== "diff"));
  dm.innerHTML = `<option value="0">—</option>` + maps.map((m) => `<option value="${m.info.id}">[${m.info.id}] ` +
    `${escHtml(m.info.name)}${m.info.kind === "diff" ? "" : " (density map)"}</option>`).join("");
  dm.value = st.diff_map ?? 0;
  const dk = $("#rsr-dark");
  dk.innerHTML = `<option value="0">other altlocs / start coords</option>` + [...S.mols.values()]
    .map((m) => `<option value="${m.data.id}">${m.data.id}: ${m.data.name}</option>`).join("");
  dk.value = st.dark_model ?? 0;
}

function gotoText(t) {
  const m = t.trim().match(/^([A-Za-z0-9]+)?[\s/:]*(-?\d+)([A-Za-z]?)$/);
  if (!m) { status("format: A 45"); return; }
  const chain = m[1] ?? (currentResidue()?.res?.chain ?? "A");
  cmd("goto", { chain, resseq: +m[2], icode: m[3] || "" }).then(() => {
    const mol = S.mols.get(S.activeMol);
    const r = mol?.residues.find((x) => x.chain === chain && x.num === +m[2]);
    if (r) { S.clicked = { mol: S.activeMol, idx: r.ca }; status(atomInfo(S.activeMol, r.ca)); }
  }).catch(() => {});
}
$("#btn-goto").onclick = () => gotoText($("#goto").value);

// ligand navigation: list fetched per molecule, refreshed after model changes
let ligCache = null, ligIndex = -1;
async function stepLigand(dir) {
  if (!ligCache || ligCache.mol !== S.activeMol) {
    ligCache = { mol: S.activeMol, list: await cmd("ligands", { mol: S.activeMol }) };
  }
  const list = $("#lig-all").checked ? ligCache.list : ligCache.list.filter((l) => l.relevant);
  if (!list.length) { status(ligCache.list.length ? "only additives here – tick 'incl. additives'" : "no ligands"); return; }
  ligIndex = (ligIndex + dir + list.length) % list.length;
  const l = list[ligIndex];
  moveTo(new THREE.Vector3(...l.center));
  const mol = S.mols.get(S.activeMol);
  const r = mol?.residues.find((x) => x.chain === l.chain && x.num === l.resseq && x.icode === l.icode);
  if (r) S.clicked = { mol: S.activeMol, idx: r.atoms[0] };
  status(`ligand ${ligIndex + 1}/${list.length}: ${l.chain}/${l.resseq}${l.icode} ${l.resname}` +
    (l.relevant ? "" : `  (${l.reason})`) + (l.reason.startsWith("metal") ? `  – ${l.reason}` : ""));
}
$("#btn-lig-next").onclick = () => stepLigand(1);
$("#btn-lig-prev").onclick = () => stepLigand(-1);
$("#lig-all").onchange = () => { ligIndex = -1; };
$("#goto").addEventListener("keydown", (e) => { if (e.key === "Enter") gotoText(e.target.value); });

// --------------------------------------------------------------- keyboard
window.addEventListener("keydown", async (e) => {
  if (e.key === "Escape" && (RIB.peek || !$("#qa-menu").classList.contains("hidden"))) {   // Esc closes an open band first
    ribbonPeek(false); $("#qa-menu").classList.add("hidden"); return;
  }
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
  const k = e.key;
  if (S.popupKeys && (k === "," || k === ".")) { S.popupKeys(k); return; }
  const cr = () => (S.clicked ? residueOf(S.clicked) : null);
  try {
    if (k === " ") { e.preventDefault(); stepResidue(e.shiftKey ? -1 : 1); }
    else if (k === "Enter" && S.rsr) await cmd("accept_refinement");
    else if (k === "Escape") {
      if (S.rsr) await cmd("reject_refinement");
      else if (S.tool) setTool(null);
      else { closePopup(); $("#help").classList.add("hidden"); }
    }
    else if ((k === "g" || k === "G") && !e.metaKey) { e.preventDefault(); $("#goto").focus(); $("#goto").select(); }
    else if (k === "+" || k === "=") { const m = levelMap(); m && changeLevel(m, 0.1); }
    else if (k === "-" || k === "_") { const m = levelMap(); m && changeLevel(m, -0.1); }
    else if (k === "n" || k === "N") { S.zoom = Math.max(4, S.zoom * 0.9); redraw(); }
    else if (k === "m" || k === "M") { S.zoom = Math.min(400, S.zoom * 1.1); redraw(); }
    else if (k === "d" || k === "D") { S.slab = Math.max(1, S.slab * 0.85); redraw(); pushView(); }
    else if (k === "f" || k === "F") { S.slab = Math.min(200, S.slab * 1.15); redraw(); pushView(); }
    else if (k === "c" || k === "C") { S.cross = !S.cross; redraw(); }
    else if (k === "l" || k === "L") clearAllLabels();
    else if (k === "?") $("#help").classList.toggle("hidden");
    else if (k === "[") await kinStep(-1);
    else if (k === "]") await kinStep(1);
    else if ((k === "t" || k === "T") && !e.metaKey && !e.ctrlKey) setTool("trace");
    else if (k === "\\") toggleSidePanel();
    else if ((k === "z" || k === "Z") && (e.metaKey || e.ctrlKey)) { e.preventDefault(); await cmd(e.shiftKey ? "redo" : "undo"); }
    else if (k === "u" || k === "U") await cmd("undo");
    else if (k === "w" || k === "W") await cmd("add_water");
    else if (k === "r" && cr()) await refineTriple(cr());
    else if (k === "R" && cr()) { const r = cr(); await cmd("refine", { chain: r.chain, start: r.resseq, sphere_radius: 4.5, mol: r.mol }); }
    else if ((k === "y" || k === "Y") && S.clicked) await addResidueAt(S.clicked);
    else if ((k === "q" || k === "Q") && cr()) { const r = cr(); await cmd("flip_peptide", { chain: r.chain, resseq: r.resseq, mol: r.mol }); }
    else if ((k === "a" || k === "A") && cr()) {
      const r = cr();
      const res = await cmd("rotamers", { chain: r.chain, resseq: r.resseq, altloc: r.altloc || "", mol: r.mol });
      if (res?.rotamers?.length) {
        await cmd("set_rotamer", { chain: r.chain, resseq: r.resseq, name: res.rotamers[0].name, altloc: r.altloc || "", mol: r.mol });
        await refineTriple(r);
      }
    }
  } catch (err) { /* status already shows the error */ }
});

// ------------------------------------------------------------------ panels
function renderMolList() {
  renderUndo();
  const box = $("#mol-list");
  box.innerHTML = "";
  // the models; each mixed model as a parent with its dark and light under it (a model that is part of a mixed model
  // is listed there, not again at the top; one shared by two mixed models is under both)
  const inMix = new Set((S.mixtures || []).flatMap((x) => [x.dark, ...(x.lights || []).map((c) => c.mol)]));
  for (const [id, mol] of S.mols) if (!inMix.has(id)) box.appendChild(molItem(id, mol));
  for (const mx of S.mixtures || []) box.appendChild(mixItem(mx, "list", !MIXFOLD.has(mx.id), true));
  renderKinMixModels();          // the same rows in the Kinetic tab: one redraw keeps every tick in step
}
// Mixed models (server: mixture.py): session objects as models and maps are, a dark and a light model with a light
// fraction α; one is current (click its name): D / L on model rows and the Kinetic tab use it. Its row: ▾ (folds
// its components away), a tick that shows or hides both its models, its name, α, PDB (write it as one model with
// altlocs), close; under it its dark and light as model rows (folded: listed by number on the row).
const MIXFOLD = new Set();
const curMix = () => (S.mixtures || []).find((x) => x.current) ?? null;
function setMixtures(m) {
  S.mixtures = m.mixtures || [];
  renderMolList();
  if (KIN.st) { renderMixture(); renderRefine(); }
}
function mixItem(mx, owner, open = false, foldable = false) {
  const wrap = document.createElement("div");
  wrap.className = "mixitem" + (mx.current ? " mix-current" : "");
  const comps = [mx.dark, ...(mx.lights || []).map((c) => c.mol)].map((id) => S.mols.get(id));
  const div = document.createElement("div");
  div.className = "item";
  div.innerHTML = (foldable ? `<button type="button" class="kin-exp" aria-expanded="${open}" title="${open ? "Fold" : "Unfold"} its models">${open ? "▾" : "▸"}</button>` : "") +
    `<input type="checkbox" ${comps.every((m) => m?.group.visible) ? "checked" : ""}>` +
    `<span class="swatch mix-swatch">M</span><span class="name"></span>` +
    (open ? `<span class="mix-parts"></span>` : `<span class="mix-parts"><span class="mix-d"></span> · <span class="mix-l"></span></span>`) +
    `<button type="button" class="mix-dup" title="Duplicate: a new mixed model with the same models (none is copied), fractions and freezes">⧉</button>` +
    `<button type="button" title="Write it as one model with alternative conformers (where lights differ from the dark: the dark's at occupancy × (1 − their αs), each light's at × its α) and open it">PDB</button>` +
    `<button type="button" title="Close the mixed model (its models stay)">×</button>`;
  const [cb] = div.querySelectorAll("input");
  cb.title = "show / hide its dark and lights";
  const nm = div.querySelector(".name");
  nm.textContent = `M${mx.id}: ${mx.name}`;
  nm.title = (mx.current ? "the current mixed model: D / L on model rows and the Kinetic tab use it"
    : "click: make it the current mixed model (D / L on model rows, the Kinetic tab)") +
    ` · dark ${mx.dark_name ?? "(closed)"} + light ${mx.light_name ?? "(closed)"}` + (mx.note ? ` · ${mx.note}` : "");
  const M = String(mx.id);
  nm.onclick = () => { if (!mx.current) cmd("mixture_set", { mixture: M, current: true }).catch(() => {}); };
  nm.title += " · double-click: rename";
  inlineRename(nm, mx.name, (v) => cmd("mixture_set", { mixture: M, name: v }));
  div.querySelector(".mix-dup").onclick = () => mixCmd("mixture_duplicate", { mixture: M });
  const fb = foldable ? div.querySelector(".kin-exp") : null;
  if (fb) fb.onclick = () => { if (MIXFOLD.has(mx.id)) MIXFOLD.delete(mx.id); else MIXFOLD.add(mx.id); renderMolList(); };
  cb.onchange = () => {
    for (const m of comps) if (m) m.group.visible = cb.checked;
    redraw();
    renderMolList();
    cmd("mixture_set", { mixture: M, visible: cb.checked }).catch(() => {});
  };
  if (open) div.querySelector(".mix-parts").textContent = `Σα ${+(100 * (mx.alpha || 0)).toFixed(3)} %`;
  if (!open) {                    // the components, listed: dark and light by model number
    const md = div.querySelector(".mix-d"), ml = div.querySelector(".mix-l");
    md.textContent = `dark ${mx.dark ?? "–"}`;
    ml.textContent = (mx.lights || []).map((c) => `light ${c.mol} (${+(100 * c.alpha).toFixed(3)} %)`).join(" · ");
    md.title = mx.dark_name ?? "closed";
    ml.title = (mx.lights || []).map((c) => c.name ?? "closed").join(", ");
  }
  div.querySelector("button[title^='Write it']").onclick = () => mixCmd("mixture_write", { mixture: M, load: true });
  div.querySelector("button[title^='Close the mixed']").onclick = () => cmd("mixture_close", { mixture: M }).catch(() => {});
  wrap.appendChild(div);
  if (open) {
    const comps = document.createElement("div");
    comps.className = "mix-comps";
    const parts = [["dark", mx.dark, null]].concat((mx.lights || []).map((c, i) => [`light ${i + 1}`, c.mol, c]));
    for (const [role, id, c] of parts) {
      const m = S.mols.get(id);
      if (m) {
        const row = molItem(id, m, role);
        const frozen = c ? !!c.frozen : !!mx.frozen?.dark;
        const fz = document.createElement("button");
        fz.type = "button";
        fz.className = "mix-freeze" + (frozen ? " on" : "");
        fz.textContent = "❄";
        fz.setAttribute("aria-pressed", String(frozen));
        fz.title = frozen ? `frozen: difference refinement leaves the ${role} as it is (click: refine it)`
          : `refined by difference refinement (click: freeze the ${role})`;
        fz.onclick = () => cmd("mixture_set", c ? { mixture: M, component: id, freeze_light: !frozen } : { mixture: M, freeze_dark: !frozen }).catch(() => {});
        row.insertBefore(fz, row.children[1]);
        if (c) {                     // a light: its own fraction, and ⊖ to drop it from the mixed model
          const al = document.createElement("label");
          al.className = "mix-alpha";
          al.innerHTML = `α <input type="number" step="0.5" min="0.1" max="100"> %`;
          const inp = al.querySelector("input");
          inp.value = +(100 * c.alpha).toFixed(3);
          inp.title = "its fraction α: F_mix = F_dark + Σ αᵢ·(F_lightᵢ − F_dark)";
          inp.setAttribute("aria-label", `Fraction of ${role} (%)`);
          inp.onchange = () => { const v = +inp.value; if (v > 0 && v <= 100) mixCmd("mixture_set", { mixture: M, component: id, alpha: v / 100 }); };
          const rm = document.createElement("button");
          rm.type = "button";
          rm.className = "mix-remove";
          rm.textContent = "⊖";
          rm.title = "drop this light from the mixed model (the model stays)";
          rm.disabled = (mx.lights || []).length < 2;
          rm.onclick = () => mixCmd("mixture_set", { mixture: M, remove_light: id });
          const anchor = row.querySelector(".abs");
          row.insertBefore(al, anchor);
          row.insertBefore(rm, anchor);
        }
        comps.appendChild(row);
        continue;
      }
      const d = document.createElement("div");
      d.className = "item";
      d.innerHTML = `<span class="role-label">${role}</span><span class="hint" style="flex:1">model closed: ${role === "dark" ? "D on another model" : "⊖ drops it"}</span>`;
      comps.appendChild(d);
    }
    wrap.appendChild(comps);
  }
  return wrap;
}
function renderKinMixModels() {
  const box = $("#kin-mix-models");
  if (!box) return;
  box.innerHTML = "";
  const own = KIN.st?.mix?.own ? (S.mixtures || []).find((x) => x.id === KIN.st.mix.id) : null;
  const mx = own || curMix();     // the current group's mixed model
  if (mx) { box.appendChild(mixItem(mx, "kin", true)); return; }
  box.innerHTML = `<div class="hint">No mixed model: New mixed model (the dark state, else the phase model, and a copy of it as the light), or L on a model's row</div>`;
}
// One model's row (visibility, carbon colour, size, hydrogens, style, edit, close), as in the Models list; label
// names its role where a panel shows it for one (the Kinetic tab's mixed model). D and L, as R and Δ on a map: D the
// dark state (the reference of difference refinement and the mixed model's dark), L the mixed model's light.
function molItem(id, mol, label = null) {
  const d = mol.data;
  const div = document.createElement("div");
  div.className = "item" + (id === S.activeMol ? " active-mol" : "");
  const sw = `#${carbonColor(id).toString(16).padStart(6, "0")}`;
  const mix = curMix(), darkId = mix ? mix.dark : S.rsrSettings?.dark_model;
  const isDark = darkId === id, isLight = !!mix?.lights?.some((c) => c.mol === id);
  div.innerHTML = (label ? `<span class="role-label">${label}</span>` : "") +
    `<input type="checkbox" ${mol.group.visible ? "checked" : ""}>` +
    `<span class="swatch" style="background:${sw}"></span><span class="name"></span>` +
    `<span class="abs">${d.atoms.length} at</span>` +
    (d.element.includes("H") ? `<label title="show hydrogens"><input type="checkbox" ${mol.hideH ? "" : "checked"}>H</label>` : "") +
    `<span class="role" data-role="dark" style="color:${isDark ? "#9aa7ff" : "#444"}">D</span>` +
    `<span class="role" data-role="light" style="color:${isLight ? "#ffb347" : "#444"}">L</span>` +
    `<button title="Style: sticks → cartoon (main chain as a tube, side chains as sticks) → lines">${mol.style || "sticks"}</button>` +
    `<button title="Make active (edits apply here)">edit</button><button title="Close">×</button>`;
  const nm = div.querySelector(".name");
  nm.textContent = `${id}: ${d.name}`;
  nm.title = `${d.origin ?? d.path ?? ""} · double-click: rename`;
  inlineRename(nm, d.name, (v) => cmd("rename_molecule", { mol: id, name: v }));
  const dk = div.querySelector("[data-role=dark]"), lt = div.querySelector("[data-role=light]");
  dk.title = isDark ? "the dark state: reference of difference refinement" + (mix ? " and the mixed model's dark" : "; click to stop using it")
    : "make this the dark state: reference of difference refinement" + (mix ? " and the mixed model's dark" : "");
  lt.title = isLight ? "a light of the current mixed model (⊖ on its row there drops it)" : "add this as a further light of the current mixed model (its own fraction)";
  dk.onclick = () => setDarkModel(id);
  lt.onclick = () => setLightModel(id);
  const [cb, hcb] = div.querySelectorAll("input");
  const swatch = div.querySelector(".swatch");
  swatch.title = "Change the carbon colour";
  swatch.style.cursor = "pointer";
  swatch.onclick = () => {
    const pick = document.createElement("input");
    pick.type = "color"; pick.value = sw;
    Object.assign(pick.style, { position: "fixed", left: "50%", top: "40%", opacity: "0", width: "1px", height: "1px" });
    document.body.appendChild(pick);
    pick.onchange = () => { cmd("set_molecule", { mol: id, color: pick.value }); pick.remove(); };
    pick.onblur = () => setTimeout(() => pick.remove(), 500);
    pick.click();
  };
  const styleBtn = div.querySelector("button[title^='Style:']");
  styleBtn.onclick = () => cmd("set_molecule", { mol: id, style: { sticks: "cartoon", cartoon: "lines", lines: "sticks" }[mol.style] || "sticks" });
  if (hcb) hcb.onchange = () => cmd("set_molecule", { mol: id, hydrogens: hcb.checked });
  const act = div.querySelector("button[title^='Make active']"), close = div.querySelector("button[title='Close']");
  cb.onchange = () => { mol.group.visible = cb.checked; redraw(); renderMolList(); cmd("set_molecule", { mol: id, visible: cb.checked }); };
  act.onclick = () => cmd("set_active_molecule", { mol: id });
  close.onclick = () => cmd("close_molecule", { mol: id });
  return div;
}
const modelName = (id) => `${id}: ${S.mols.get(id)?.data.name ?? "?"}`;
// double-click a name to rename it in place (Enter or leaving the field keeps it, Escape drops it)
function inlineRename(span, current, apply) {
  span.ondblclick = (e) => {
    e.stopPropagation();
    const inp = document.createElement("input");
    inp.value = current;
    inp.className = "inline-rename";
    inp.spellcheck = false;
    inp.setAttribute("aria-label", "New name");
    span.replaceWith(inp);
    inp.focus();
    inp.select();
    let done = false;
    const finish = (ok) => {
      if (done) return;
      done = true;
      const v = inp.value.trim();
      if (ok && v && v !== current) Promise.resolve(apply(v)).catch(() => {}).finally(() => renderMolList());
      else renderMolList();
    };
    inp.onkeydown = (ev) => { if (ev.key === "Enter") finish(true); if (ev.key === "Escape") finish(false); };
    inp.onblur = () => finish(true);
  };
}
async function setDarkModel(id) {
  const mix = curMix();
  try {
    if (mix) {
      if (mix.dark === id) { status(`${mix.name} needs a dark state: D on another model, or close it (× on its row)`); return; }
      if (mix.lights?.some((c) => c.mol === id)) { status(`${modelName(id)} is a light of ${mix.name}: ⊖ it first`); return; }
      await cmd("mixture_set", { dark: id });
    } else if (S.rsrSettings?.dark_model === id) {
      await cmd("set_refinement_options", { dark_model: 0 });
      status("No dark model: difference refinement takes the residue's other altlocs, else the starting coordinates");
      return;
    } else {
      await cmd("set_refinement_options", { dark_model: id });
    }
    status(`${modelName(id)}: the dark state (reference of difference refinement${mix ? ", the mixed model's dark" : ""})`);
  } catch (e) { /* cmd shows the error */ }
}
async function setLightModel(id) {
  const mix = curMix();
  try {
    if (mix?.lights?.some((c) => c.mol === id)) { status(`${modelName(id)} is a light of ${mix.name} already (⊖ on its row drops it)`); return; }
    if ((mix ? mix.dark : S.rsrSettings?.dark_model) === id) { status(`${modelName(id)} is the dark state: D on another model first`); return; }
    const r = await cmd(mix ? "mixture_set" : "mixture_new", mix ? { add_light: id } : { light: id });
    status(`${modelName(id)}: a light of ${r.name} (${r.lights.length} light${r.lights.length > 1 ? "s" : ""}, α ${r.lights.map((c) => +(100 * c.alpha).toFixed(3)).join(" + ")} %)`);
  } catch (e) { /* cmd shows the error */ }
}

function renderMapList() {
  const box = $("#map-list");
  box.innerHTML = "";
  const sel = $("#peak-map");
  const prev = sel.value;
  sel.innerHTML = "";
  let seriesHidden = 0;
  for (const [id, m] of S.maps) {
    const i = m.info;
    m.uis = (m.uis || []).filter((u) => u.owner !== "list");
    if (i.series && !i.visible) { seriesHidden++; continue; }
    box.appendChild(mapItem(id, m, "list"));
    const o = document.createElement("option");
    o.value = id; o.textContent = `[${id}] ${i.name}`;
    sel.appendChild(o);
  }
  if (seriesHidden) {
    const more = document.createElement("div");
    more.className = "hint kin-more";
    more.textContent = `+ ${seriesHidden} more maps of the delay series: Kinetic tab, [ / ] to step`;
    more.onclick = () => showSideTab("kinetic");
    box.appendChild(more);
  }
  if (prev) sel.value = prev;
  else { const d = [...S.maps.values()].find((m) => m.info.kind === "diff" && m.info.visible); if (d) sel.value = d.info.id; }
  renderSliceMapUI();
  renderMorphMap();
  if (KIN.st) renderRefineMaps();
  if (KIN.st) kinCurrentText();
}
// the morph map (while morphing) also gets its controls under the delay series player
function renderMorphMap() {
  const box = $("#kin-morph-map");
  if (!box) return;
  for (const m of S.maps.values()) m.uis = (m.uis || []).filter((u) => u.owner !== "morph");
  box.innerHTML = "";
  for (const [id, m] of S.maps) if (m.info.kin === "morph") box.appendChild(mapItem(id, m, "morph"));
}

// One map's controls (visibility, scroll-wheel radio, R / Δ, level slider, blur, close), as in the Maps list; owner
// names the panel it is shown in, so the same map can have controls in two panels that all follow its level.
function mapItem(id, m, owner) {
  {
    const i = m.info;
    const wrap = document.createElement("div");
    wrap.className = "mapitem";
    const div = document.createElement("div");
    div.className = "item";
    const color = i.kind === "diff" ? "linear-gradient(90deg,#00d000 50%,#e00000 50%)" : i.color;
    div.innerHTML = `<input type="radio" name="scroll-${owner}" title="with several maps shown, the scroll wheel changes this one" ${S.scrollMap === id ? "checked" : ""}>` +
      `<input type="checkbox" ${i.visible ? "checked" : ""}>` +
      `<span class="swatch" style="background:${color}"></span>` +
      `<span class="name"></span>` +
      `<span title="refinement map (target: map)" style="cursor:pointer;color:${S.refinementMap === id ? "#e6c229" : "#444"}">R</span>` +
      `<span title="${S.rsrSettings?.diff_map === id ? "the Δ map of real-space difference refinement; click to stop using it"
        : "refine against this map in real space with the difference target (the model's light − dark density fitted to it)"}" style="cursor:pointer;color:${S.rsrSettings?.diff_map === id ? "#4fd0ff" : "#444"}">Δ</span>` +
      `<button type="button" class="blur-toggle" aria-expanded="false">B</button>` +
      (i.kin === "series" ? "" : `<button title="Close">×</button>`);     // a data set's map goes with its data set
    const nm = div.querySelector(".name");
    nm.textContent = `[${id}] ${i.name}`;
    nm.title = `${i.source}: ${i.f} / ${i.phi}`;
    const closeBtn = div.querySelector("button[title='Close']");
    if (closeBtn) closeBtn.onclick = () => cmd("close_map", { map_id: id });
    const [radio, cb] = div.querySelectorAll("input");
    const rbtn = div.querySelector("span[title^='refinement map']");
    const dbtn = div.querySelector("span[title^='the Δ map'], span[title^='refine against this map']");
    dbtn.onclick = () => setDiffMap(id);
    radio.onchange = () => { S.scrollMap = id; pushView(); mapPanelsChanged(null); };
    cb.onchange = () => { i.visible = cb.checked; applyMapVisibility(); m.lastCenter = null; scheduleContour(true); pushView(); redraw();
      if (i.series) seriesFollow(id, cb.checked);
      mapPanelsChanged(owner); };
    rbtn.onclick = () => cmd("set_map", { map_id: id, refinement_map: true });
    const lvl = document.createElement("div");
    lvl.className = "lvl";
    lvl.innerHTML = `<button type="button" aria-label="Lower contour level">&minus;</button>` +
      `<input type="range" min="0" max="1000" step="1">` +
      `<button type="button" aria-label="Raise contour level">+</button>` +
      `<input type="number" step="0.1" title="contour level (σ)">`;
    const [down, up] = lvl.querySelectorAll("button");
    const [range, num] = lvl.querySelectorAll("input");
    range.setAttribute("aria-label", `Contour level of ${i.name}`);
    down.onclick = () => changeLevel(m, -levelStep(m));
    up.onclick = () => changeLevel(m, levelStep(m));
    range.addEventListener("input", () => setLevel(m, posToLevel(m, +range.value), range));
    range.addEventListener("change", () => scheduleContour(true));
    num.onchange = () => setLevel(m, +num.value, num);
    const scale = document.createElement("div");
    scale.className = "scale";
    // blur (B > 0) / sharpen (B < 0): the map's coefficients times exp(-B/(4 d²)), applied to the map as read.
    // Hidden until the map's B button opens it; the button shows the B while one is applied.
    const blur = document.createElement("div");
    blur.className = "blur";
    const [blo, bhi] = i.b_limits || [-300, 1000];
    blur.innerHTML = `<label title="B in Å²: > 0 blurs, < 0 sharpens, 0 = map as read. Allowed here: ${fmtB(blo)} to ${fmtB(bhi)}.">` +
        `Blur / sharpen B <input type="number" step="any" min="${blo}" max="${bhi}"> Å²</label>` +
      `<button type="button" title="Apply this B to the map as read (Enter)">Apply</button>`;
    const apply = blur.querySelector("button");
    const bnum = blur.querySelector("input");
    bnum.setAttribute("aria-label", `Blur / sharpen B of ${i.name} (Å²)`);
    bnum.value = blurDraft.has(id) ? blurDraft.get(id) : (i.b_blur || 0);    // a redraw keeps what is being typed
    blur.classList.toggle("on", !!i.b_blur);
    const toggle = div.querySelector(".blur-toggle");
    const showToggle = () => {
      const open = blurOpen.has(id), b = i.b_blur || 0;
      blur.hidden = !open;
      toggle.setAttribute("aria-expanded", String(open));
      toggle.classList.toggle("on", !!b);
      toggle.textContent = b ? `B ${fmtB(b)}` : "B";
      toggle.title = (open ? "Hide" : "Show") + " blur / sharpen" + (b ? ` (this map: B ${fmtB(b)} Å²)` : "");
    };
    toggle.onclick = () => {
      if (blurOpen.has(id)) blurOpen.delete(id); else blurOpen.add(id);
      showToggle();
      if (blurOpen.has(id)) bnum.focus();
    };
    showToggle();
    const doApply = async () => {
      // a number field reports text that is not a number as "": never apply that as B = 0
      const raw = bnum.value.trim();
      if (bnum.validity.badInput || (raw !== "" && !Number.isFinite(Number(raw)))) {
        status(`Map [${id}]: that is not a number; type a B such as 50 (blur) or -30 (sharpen)`); bnum.focus(); return;
      }
      if (raw === "") { status(`Map [${id}]: type a B (0 for the map as read)`); bnum.focus(); return; }
      const want = Number(raw);
      const b = Math.min(bhi, Math.max(blo, want));
      blurDraft.delete(id);
      status(`Map [${id}]: applying B ${fmtB(b)} Å²…`);
      try {
        const r = await cmd("blur_map", { map_id: id, b });
        status(`Map [${id}] ${i.name}: B ${fmtB(r.b_blur)} Å²` +
          (r.b_blur !== want ? ` (asked ${fmtB(want)}; allowed ${fmtB(r.b_limits[0])} to ${fmtB(r.b_limits[1])})` : ""));
      } catch (e) { /* cmd shows the error */ }
    };
    bnum.addEventListener("input", () => blurDraft.set(id, bnum.value));
    bnum.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); doApply(); } });
    apply.onclick = doApply;
    (m.uis ||= []).push({ owner, range, num, scale });
    wrap.append(div, lvl, blur, scale);
    updateLevelUI(m);
    return wrap;
  }
}

// Levels as in shared pages: sliders on a log scale from 1σ (difference maps) or 0.3σ (density) to the map's largest
// value, so the usual 1-6σ get most of the travel and the strongest peaks are still in reach.
const levelStep = (m) => (m.info.kind === "diff" ? 0.5 : 0.25);
const blurOpen = new Set();     // maps whose blur / sharpen row is open
const blurDraft = new Map();    // map id -> B being typed (not applied yet)
const fmtB = (b) => (b > 0 ? "+" : b < 0 ? "−" : "") + Math.abs(b);
const fmt3 = (v) => { const a = Math.abs(v); return a && (a < 1e-3 || a >= 1e5) ? v.toExponential(2) : String(+v.toPrecision(3)); };
function levelRange(m) {
  const lo = m.info.kind === "diff" ? 1 : 0.3;
  return [lo, Math.max(lo * 4, m.info.max_sigma || lo * 20)];
}
function levelToPos(m, v) {
  const [lo, hi] = levelRange(m);
  return Math.round(1000 * Math.log(Math.min(hi, Math.max(lo, v)) / lo) / Math.log(hi / lo));
}
function posToLevel(m, p) {
  const [lo, hi] = levelRange(m);
  const v = lo * Math.pow(hi / lo, p / 1000);
  return v < 10 ? Math.round(v * 10) / 10 : Math.round(v);
}
const fmtLevel = (m) => `${m.info.kind === "diff" ? "±" : ""}${m.info.level_sigma.toFixed(m.info.level_sigma < 10 ? 2 : 1)}σ`;
function updateLevelUI(m, source = null) {
  const i = m.info;
  for (const u of m.uis || []) {
    if (u.range !== source) u.range.value = String(levelToPos(m, i.level_sigma));
    if (u.num !== source) u.num.value = i.level_sigma.toFixed(2);
    const diff = i.kind === "diff";
    u.scale.textContent = `map rms ${fmt3(i.rms)} · level ${diff ? "±" : ""}${fmt3(i.level_sigma * i.rms + (diff ? 0 : i.mean || 0))} (map units)` +
      (i.noise ? ` · ${fmt3(i.level_sigma * i.rms / i.noise)} noise SD` : "") +
      (i.dark_rms ? ` · ${fmt3(i.level_sigma * i.rms / i.dark_rms)} × dark rms` : "");
  }
}
// A level set on a series or run map is the Kinetic tab's level: sent (in its current scale) after the change settles,
// so every delay of the series shows it.
let kinLevelTimer = null;
function kinLevelFollow(m) {
  const st = KIN.st, i = m.info;
  if (!st || !(["series", "run", "morph", "combo"].includes(i.kin) || (i.kin === "refmap" && i.kind === "diff"))) return;
  const unit = st.scale === "rms" ? i.rms : st.scale === "dark" ? (i.dark_rms || i.noise) : (i.noise || i.rms);
  if (!(unit > 0)) return;
  clearTimeout(kinLevelTimer);
  kinLevelTimer = setTimeout(() => cmd("kinetic_options", { level: i.level_sigma * i.rms / unit }).catch(() => {}), 300);
}
function setLevel(m, v, source = null) {
  if (!(v > 0)) return;
  m.info.level_sigma = Math.max(0.1, +(+v).toFixed(2));
  m.lastLevel = null;
  m.levelTouched = performance.now();
  kinLevelFollow(m);
  updateLevelUI(m, source);
  status(`${m.info.name}: ${fmtLevel(m)} (${fmt3(m.info.level_sigma * m.info.rms)} map units)`);
  scheduleContour(); pushView(); redraw();
}

// ------------------------------------------------------------------- tours
function renderTour(t) {
  const box = $("#tour");
  if (!t.stops || !t.stops.length) { box.classList.add("hidden"); return; }
  box.classList.remove("hidden");
  const i = Math.max(0, t.index);
  $("#tour-title").textContent = t.title || "Tour";
  $("#tour-pos").textContent = `${t.index + 1}/${t.stops.length}`;
  $("#tour-name").textContent = t.stops[i]?.name ?? "";
  $("#tour-text").innerHTML = marked.parse(t.stops[i]?.text ?? "");
  $("#tour-prev").disabled = t.index <= 0;
  $("#tour-next").disabled = t.index >= t.stops.length - 1;
}
$("#tour-prev").onclick = () => cmd("tour_goto", { step: -1 });
$("#tour-next").onclick = () => cmd("tour_goto", { step: 1 });

function addLog(t) {
  const lg = $("#log");
  lg.textContent += t + "\n";
  lg.scrollTop = lg.scrollHeight;
  status(t.replace(/^\S+ /, ""));
}
function status(t) { $("#status").textContent = t; }

document.querySelectorAll("#tabs button").forEach((b) => b.addEventListener("click", () => showSideTab(b.dataset.tab)));

// peaks
$("#btn-peaks").onclick = async () => {
  const id = +$("#peak-map").value;
  const list = await cmd("peaks", { map_id: id, sigma: +$("#peak-sigma").value, max_peaks: 60 });
  const box = $("#peak-list");
  box.innerHTML = list.length ? "" : "<div class='hint'>no peaks</div>";
  for (const p of list) {
    const d = document.createElement("div");
    d.className = "peak";
    d.innerHTML = `<span class="${p.height_sigma > 0 ? "pos" : "neg"}">${p.height_sigma > 0 ? "+" : ""}${p.height_sigma.toFixed(1)}σ</span>` +
      `<span>${p.nearest}</span><span>${p.distance.toFixed(1)} Å</span>`;
    d.onclick = () => moveTo(new THREE.Vector3(...p.xyz));
    box.appendChild(d);
  }
};
$("#btn-find-waters").onclick = async () => {
  const sites = await cmd("find_waters", { sigma: +$("#peak-sigma").value });
  const box = $("#peak-list");
  box.innerHTML = `<div class="row"><b>${sites.length} water sites</b><button id="add-all-w">Add all</button></div>`;
  for (const s of sites) {
    const d = document.createElement("div");
    d.className = "peak";
    d.innerHTML = `<span class="pos">+${s.height_sigma.toFixed(1)}σ</span><span>${s.dist_polar.toFixed(2)} Å to N/O</span><button>add</button>`;
    d.querySelector("button").onclick = (e) => { e.stopPropagation(); cmd("add_water", { x: s.xyz[0], y: s.xyz[1], z: s.xyz[2] }); d.remove(); };
    d.onclick = () => moveTo(new THREE.Vector3(...s.xyz));
    box.appendChild(d);
  }
  $("#add-all-w").onclick = () => cmd("find_waters", { sigma: +$("#peak-sigma").value, add: true });
};

// --------------------------------------------------------------------- chat
let streamDiv = null;
function chatAdd(m) {
  const log = $("#chat-log");
  if (m.role === "assistant") {
    if (m.streamed && streamDiv) { streamDiv.innerHTML = marked.parse(m.text); streamDiv = null; return; }
    streamDiv = null;
  }
  const d = document.createElement("div");
  d.className = "msg " + m.role;
  if (m.role === "assistant") d.innerHTML = marked.parse(m.text);
  else if (m.role === "tool") d.textContent = `⚙ ${m.text} ${m.input && m.input !== "{}" ? m.input : ""}`;
  else d.textContent = m.text;
  log.appendChild(d);
  log.scrollTop = log.scrollHeight;
}
function chatStreamStart() { streamDiv = null; }
function chatStreamDelta(t) {
  const log = $("#chat-log");
  if (!streamDiv) {
    streamDiv = document.createElement("div");
    streamDiv.className = "msg assistant";
    streamDiv._raw = "";
    log.appendChild(streamDiv);
  }
  streamDiv._raw += t;
  streamDiv.innerHTML = marked.parse(streamDiv._raw);
  log.scrollTop = log.scrollHeight;
}
function chatBusy(b) {
  $("#chat-send").classList.toggle("hidden", b);
  $("#chat-stop").classList.toggle("hidden", !b);
  if (b) $("#chat-status").textContent = "Claude is working…";
}
function chatSend() {
  const t = $("#chat-input").value.trim();
  if (!t) return;
  send({ type: "chat", text: t });
  $("#chat-input").value = "";
}
$("#chat-send").onclick = chatSend;
$("#chat-stop").onclick = () => send({ type: "chat_stop" });
$("#chat-new").onclick = () => send({ type: "chat_new" });
$("#chat-bash").onchange = (e) => send({ type: "chat_settings", settings: { allow_bash: e.target.checked } });
$("#chat-input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); chatSend(); } });

// debugging / automation hook
window.moorlight = {
  S, cmd, pick,
  screenPos(molId, idx, useRSR = true) {
    updateCamera(); scene.updateMatrixWorld();
    const x = useRSR && S.rsr && S.rsr.mol === molId ? S.rsr.full : S.mols.get(molId).xyz;
    const v = new THREE.Vector3(x[3*idx], x[3*idx+1], x[3*idx+2]).applyMatrix4(world.matrixWorld).project(camera);
    const r = el.getBoundingClientRect();
    return [r.left + (v.x + 1) / 2 * r.width, r.top + (1 - v.y) / 2 * r.height];
  },
};

// ------------------------------------------------------------------- figures
// Publication figures of the current view, rendered off screen at journal size: orthographic, smoother atoms with
// a little shine, maps as nested transparent surfaces (weaker levels more transparent), distances as dashed sticks,
// labels returned as text positions (the server writes them into an SVG) and drawn into one PNG.
const FIG = { sphere: new THREE.SphereGeometry(1, 32, 24), cyl: new THREE.CylinderGeometry(1, 1, 1, 28, 1, true),
  mat: new THREE.MeshPhongMaterial({ color: 0xffffff, shininess: 45, specular: 0x2a2a2a }) };

async function fetchFigureSurfaces(id, carved) {
  const buf = await (await fetch(`/api/figure/surfaces?map=${id}&carved=${carved ? 1 : 0}`)).arrayBuffer();
  const hlen = new DataView(buf).getUint32(0, true);
  const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  let off = 4 + hlen;
  return h.surfaces.map((sf) => {
    const v = new Float32Array(buf, off, sf.nverts * 3); off += sf.nverts * 12;
    const n = new Float32Array(buf, off, sf.nverts * 3); off += sf.nverts * 12;
    const f = new Uint32Array(buf, off, sf.nfaces * 3); off += sf.nfaces * 12;
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(v.slice(), 3));
    g.setAttribute("normal", new THREE.BufferAttribute(n.slice(), 3));
    g.setIndex(new THREE.BufferAttribute(f.slice(), 1));
    return { sign: sf.sign, level: sf.level, geom: g };
  });
}
// surfaces of all figure maps; inner (strong) levels first and solid enough to hide what is behind, outer ones fainter
async function buildFigureMaps(o, carved) {
  const grp = new THREE.Group();
  for (const fm of o.maps) {
    const surfs = await fetchFigureSurfaces(fm.id, carved);
    const order = [...fm.levels].sort((a, b) => a - b);
    for (const sf of surfs) {
      const k = order.indexOf(sf.level), nk = order.length;
      const opacity = fm.opacity[Math.min(fm.opacity.length - 1, Math.round(k * (fm.opacity.length - 1) / Math.max(1, nk - 1)))];
      const color = fm.kind === "diff" ? (sf.sign > 0 ? fm.colors[0] : fm.colors[1]) : fm.colors[0];
      const mat = new THREE.MeshPhongMaterial({ color, transparent: true, opacity, side: THREE.DoubleSide, shininess: 30,
        specular: 0x202020, depthWrite: k === nk - 1, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      const mesh = new THREE.Mesh(sf.geom, mat);
      mesh.renderOrder = 10 + (nk - 1 - k);       // innermost first
      grp.add(mesh);
    }
  }
  return grp;
}
function disposeGroup(g) {
  g.traverse((o) => { if (o.geometry) o.geometry.dispose(); if (o.material) o.material.dispose(); });
  g.parent?.remove(g);
}
// dashed sticks for distances and H-bonds (screen lines are one pixel wide, too thin at print resolution)
function figureDistances(bg) {
  const grp = new THREE.Group(), dark = bg !== "black";
  const pts = { distance: [], hbond: [] };
  for (const d of S.distances) {
    const A = S.mols.get(d.a.mol), B = S.mols.get(d.b.mol);
    if (A && B) pts[d.style === "hbond" ? "hbond" : "distance"].push(P3(A, d.a.idx), P3(B, d.b.idx));
  }
  if (pts.distance.length) grp.add(dashedSticks(pts.distance, dark ? 0x333333 : 0xbfefff, 0.045, 0.18, 0.14));
  if (pts.hbond.length) grp.add(dashedSticks(pts.hbond, dark ? 0x3f6fbf : 0x8fbfff, 0.035, 0.12, 0.12));
  overlay.add(grp);
  return grp;
}
const AA3 = new Set(["ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO",
  "SER", "THR", "TRP", "TYR", "VAL", "KCX", "MSE", "SEP", "TPO", "PTR", "CSO", "LLP", "MLY", "HYP"]);
const title = (t) => t.charAt(0) + t.slice(1).toLowerCase();
// label text as in papers: Glu204, KCX201 (modified residues keep their code), Zn, W721, RBD; the atom name only when
// several labels sit in one residue
function paperLabel(mid, i, many) {
  const a = S.mols.get(mid).data.atoms[i], el = S.mols.get(mid).data.element[i];
  let t;
  if (METALS.has((el || "").toUpperCase()) && a[3] === a[4]) t = title(el.toUpperCase());
  else if (["HOH", "WAT", "DOD"].includes(a[3])) t = `W${a[1]}`;
  else if (AA3.has(a[3])) t = `${["KCX", "MSE", "SEP", "TPO", "PTR", "CSO", "LLP", "MLY", "HYP"].includes(a[3]) ? a[3] : title(a[3])}${a[1]}${a[2] || ""}`;
  else t = a[3];
  return many ? `${t} ${a[4]}` : t;
}
// Place labels next to their atoms where they cover the least: try 12 directions at three distances, avoid the image
// edge, other labels and the drawn atoms; the most crowded labels go first. A label placed far out gets a leader line.
function figureLabels(cam, W, H, fontPx, half_w) {
  const v = new THREE.Vector3(), pxA = W / (2 * half_w);
  const toPx = (p) => { v.copy(p).applyMatrix4(world.matrixWorld).project(cam); return [(v.x + 1) / 2 * W, (1 - v.y) / 2 * H, v.z]; };
  // occupancy of drawn atoms on a grid
  const cell = Math.max(4, fontPx / 3), gw = Math.ceil(W / cell), gh = Math.ceil(H / cell), occ = new Uint8Array(gw * gh);
  const mark = (x, y, r) => {
    for (let gy = Math.max(0, Math.floor((y - r) / cell)); gy <= Math.min(gh - 1, Math.floor((y + r) / cell)); gy++)
      for (let gx = Math.max(0, Math.floor((x - r) / cell)); gx <= Math.min(gw - 1, Math.floor((x + r) / cell)); gx++) occ[gy * gw + gx] = 1;
  };
  for (const mol of S.mols.values()) {
    if (!mol.group.visible) continue;
    for (let i = 0; i < mol.data.atoms.length; i++) {
      if (mol.zone && !mol.zone.has(i)) continue;
      if (mol.hideH && mol.data.element[i] === "H") continue;
      const [x, y, z] = toPx(P3(mol, i));
      if (z < -1 || z > 1 || x < 0 || y < 0 || x > W || y > H) continue;
      mark(x, y, 0.45 * pxA);
    }
  }
  const occFrac = (bx, by, bw, bh) => {
    let n = 0, t = 0;
    for (let gy = Math.max(0, Math.floor(by / cell)); gy <= Math.min(gh - 1, Math.floor((by + bh) / cell)); gy++)
      for (let gx = Math.max(0, Math.floor(bx / cell)); gx <= Math.min(gw - 1, Math.floor((bx + bw) / cell)); gx++) { t++; n += occ[gy * gw + gx]; }
    return t ? n / t : 0;
  };
  const meas = document.createElement("canvas").getContext("2d");
  meas.font = `${fontPx}px Helvetica, Arial, sans-serif`;
  const items = [];
  const perRes = new Map();
  for (const k of S.labels.keys()) {
    const [mid, idx] = k.split(":").map(Number), a = S.mols.get(mid)?.data.atoms[idx];
    if (a) perRes.set(`${mid}:${a[0]}/${a[1]}${a[2]}`, (perRes.get(`${mid}:${a[0]}/${a[1]}${a[2]}`) || 0) + 1);
  }
  for (const k of S.labels.keys()) {
    const [mid, idx] = k.split(":").map(Number), mol = S.mols.get(mid);
    if (!mol) continue;
    const [x, y, z] = toPx(P3(mol, idx));
    if (z < -1 || z > 1 || x < 0 || y < 0 || x > W || y > H) continue;
    const a = mol.data.atoms[idx];
    items.push({ kind: "label", text: paperLabel(mid, idx, perRes.get(`${mid}:${a[0]}/${a[1]}${a[2]}`) > 1), ax: x, ay: y });
  }
  for (const d of S.distances) {
    if (!d.label) continue;
    const A = S.mols.get(d.a.mol), B = S.mols.get(d.b.mol);
    if (!A || !B) continue;
    const pa = toPx(P3(A, d.a.idx)), pb = toPx(P3(B, d.b.idx));
    const nx = -(pb[1] - pa[1]), ny = pb[0] - pa[0], nl = Math.hypot(nx, ny) || 1;
    items.push({ kind: "distance", text: d.div.textContent, ax: (pa[0] + pb[0]) / 2, ay: (pa[1] + pb[1]) / 2, perp: [nx / nl, ny / nl] });
  }
  for (const it of items) { it.w = meas.measureText(it.text).width; it.h = fontPx * 1.05; it.crowd = occFrac(it.ax - 2 * fontPx, it.ay - 2 * fontPx, 4 * fontPx, 4 * fontPx); }
  items.sort((p, q) => q.crowd - p.crowd);
  const placed = [], result = [];
  const overlap = (b, c) => Math.max(0, Math.min(b[0] + b[2], c[0] + c[2]) - Math.max(b[0], c[0])) * Math.max(0, Math.min(b[1] + b[3], c[1] + c[3]) - Math.max(b[1], c[1]));
  const r0 = 0.5 * pxA + 0.25 * fontPx;
  for (const it of items) {
    let best = null;
    const dirs = it.kind === "distance" ? [it.perp, [-it.perp[0], -it.perp[1]]]
      : Array.from({ length: 12 }, (_, k) => [Math.cos(k * Math.PI / 6), -Math.sin(k * Math.PI / 6)]);
    [r0, r0 + 0.9 * fontPx, r0 + 2 * fontPx].forEach((r, ri) => {
      for (const [dx, dy] of dirs) {
        const cx = it.ax + dx * (r + it.w / 2 * Math.abs(dx)), cy = it.ay + dy * (r + it.h / 2 * Math.abs(dy));
        const box = [cx - it.w / 2, cy - it.h / 2, it.w, it.h];
        const outside = box[0] < 2 || box[1] < 2 || box[0] + box[2] > W - 2 || box[1] + box[3] > H - 2;
        let lab = 0;
        for (const p of placed) lab += overlap(box, p.box) / (it.w * it.h);
        const cost = (outside ? 1e3 : 0) + 40 * lab + 6 * occFrac(...box) + 0.8 * ri + (dx < -0.1 ? 0.15 : 0) + (dy > 0.1 ? 0.1 : 0);
        if (!best || cost < best.cost) best = { cost, box, r, dx, dy };
      }
    });
    const out = { kind: it.kind, text: it.text, x: best.box[0], y: best.box[1] + it.h / 2, w: it.w };
    if (best.r > r0 + 0.5 * fontPx && it.kind === "label") {       // leader line from the atom to the label's near edge
      const ex = Math.min(Math.max(it.ax, best.box[0]), best.box[0] + best.box[2]);
      const ey = Math.min(Math.max(it.ay, best.box[1]), best.box[1] + best.box[3]);
      const len = Math.hypot(ex - it.ax, ey - it.ay) || 1, s0 = 0.35 * pxA;
      out.leader = [it.ax + (ex - it.ax) * s0 / len, it.ay + (ey - it.ay) * s0 / len, ex, ey];
    }
    placed.push({ box: best.box });
    result.push(out);
  }
  return result;
}
function drawLabels(g, labels, fontPx, bg) {
  const col = bg === "black" ? "#f2f2f2" : "#111111";
  g.font = `${fontPx}px Helvetica, Arial, sans-serif`;
  g.textBaseline = "middle";
  g.textAlign = "left";
  g.strokeStyle = col; g.lineWidth = Math.max(1, fontPx / 14);
  for (const lb of labels) {
    if (lb.leader) { g.beginPath(); g.moveTo(lb.leader[0], lb.leader[1]); g.lineTo(lb.leader[2], lb.leader[3]); g.stroke(); }
    g.fillStyle = col;
    g.fillText(lb.text, lb.x, lb.y);
  }
}
async function renderFigure(o) {
  for (let t = 0; anim && t < 100; t++) await sleep(20);
  const W = o.width, H = o.height, bg = o.background;
  const maxDim = Math.min(renderer.capabilities.maxRenderbufferSize || 8192, 8192);
  const ss = Math.max(1, Math.min(2, Math.floor(maxDim / Math.max(W, H))));
  const RW = W * ss, RH = H * ss;
  const cam = new THREE.OrthographicCamera(-o.half_w, o.half_w, o.half_h, -o.half_h, Math.max(0.1, S.zoom - S.slab), S.zoom + S.slab);
  cam.position.set(0, 0, S.zoom);
  cam.updateProjectionMatrix();
  // ---- switch the scene to figure mode
  const restore = [];
  const swap = (obj, key, val) => { restore.push([obj, key, obj[key]]); obj[key] = val; };
  updateCamera(); scene.updateMatrixWorld();
  const bgColor = bg === "black" ? 0x000000 : 0xffffff;
  swap(scene, "background", bg === "transparent" ? null : new THREE.Color(bgColor));
  swap(scene.fog, "color", new THREE.Color(bgColor));
  swap(scene.fog, "near", S.zoom - S.slab * 0.2);
  swap(scene.fog, "far", S.zoom + S.slab * 1.6);
  swap(crossObj, "visible", false);
  for (const m of S.maps.values()) swap(m.obj, "visible", false);
  if (SLICE.mesh && o.style !== "slice") swap(SLICE.mesh, "visible", false);
  for (const d of S.distances) swap(d.line, "visible", false);
  if (PREVIEW.dist) swap(PREVIEW.dist, "visible", false);
  for (const mol of S.mols.values()) mol.group.traverse((x) => {
    if (x.isInstancedMesh) {
      if (x.geometry === sphereGeo) swap(x, "geometry", FIG.sphere);
      else if (x.geometry === cylGeo) swap(x, "geometry", FIG.cyl);
      if (x.material === solidMat) swap(x, "material", FIG.mat);
    }
  });
  const lineScale = RW / Math.max(1, renderer.domElement.clientWidth) * 0.6;
  for (const lm of lineMaterials) { swap(lm, "linewidth", lm.linewidth * lineScale); lm.resolution.set(RW, RH); }
  const distGrp = figureDistances(bg);
  const rt = new THREE.WebGLRenderTarget(RW, RH, { samples: 4 });
  const prevClear = renderer.getClearColor(new THREE.Color()), prevAlpha = renderer.getClearAlpha();
  const shoot = () => {
    if (o.style === "slice") updateSlice();
    renderer.setRenderTarget(rt);
    renderer.setClearColor(bgColor, bg === "transparent" ? 0 : 1);
    renderer.clear();
    renderer.render(scene, cam);
    const px = new Uint8Array(RW * RH * 4);
    renderer.readRenderTargetPixels(rt, 0, 0, RW, RH, px);
    renderer.setRenderTarget(null);
    const big = document.createElement("canvas");
    big.width = RW; big.height = RH;
    const img = new ImageData(RW, RH), row = RW * 4;
    for (let y = 0; y < RH; y++) img.data.set(px.subarray((RH - 1 - y) * row, (RH - y) * row), y * row);   // flip
    big.getContext("2d").putImageData(img, 0, 0);
    const out = document.createElement("canvas");
    out.width = W; out.height = H;
    const g = out.getContext("2d");
    g.imageSmoothingQuality = "high";
    g.drawImage(big, 0, 0, W, H);
    return out;
  };
  let figMaps = null, result;
  try {
    if (o.maps.length) { figMaps = await buildFigureMaps(o, true); world.add(figMaps); }
    const plain = shoot();
    const labels = figureLabels(cam, W, H, o.font_px, o.half_w);
    const lab = document.createElement("canvas");
    lab.width = W; lab.height = H;
    const g = lab.getContext("2d");
    g.drawImage(plain, 0, 0);
    drawLabels(g, labels, o.font_px, bg);
    result = { plain: plain.toDataURL("image/png"), png: lab.toDataURL("image/png"), labels, font_px: o.font_px,
      hbonds: S.distances.some((d) => d.style === "hbond"), coordination: [...S.mols.values()].some((m) => m.group.visible && m.hasCoord),
      carbon: Object.fromEntries([...S.mols.keys()].map((id) => [String(id), "#" + new THREE.Color(carbonColor(id)).getHexString()])) };
    if (o.uncarved) {
      disposeGroup(figMaps);
      figMaps = await buildFigureMaps(o, false);
      world.add(figMaps);
      const u = shoot();
      drawLabels(u.getContext("2d"), labels, o.font_px, bg);
      result.uncarved = u.toDataURL("image/png");
    }
  } finally {
    if (figMaps) disposeGroup(figMaps);
    disposeGroup(distGrp);
    rt.dispose();
    for (let k = restore.length - 1; k >= 0; k--) { const [obj, key, val] = restore[k]; obj[key] = val; }
    renderer.setClearColor(prevClear, prevAlpha);
    resize();
    redraw();
  }
  return result;
}

// ------------------------------------------------------------- figure preview
// The viewer as the figure will look: the figure look (cartoon, zone; applied on the server), white background,
// figure atoms, thick dashes, placed paper-style labels. Maps stay as mesh (they become surfaces in the figure).
const PREVIEW = { dist: null, radius: 5, timer: null, labelsEl: null };
function setPreview(on, radius) {
  if (radius) PREVIEW.radius = radius;
  const was = !!S.preview;
  S.preview = !!on;
  $("#btn-preview").setAttribute("aria-pressed", String(S.preview));
  $("#btn-preview").classList.toggle("active", S.preview);
  document.body.classList.toggle("preview", S.preview);
  const bg = S.preview ? 0xffffff : 0x000000;
  scene.background = new THREE.Color(bg);
  scene.fog.color = new THREE.Color(bg);
  if (was !== S.preview) for (const id of S.mols.keys()) rebuildMolGeometry(id);
  for (const d of S.distances) d.line.visible = !S.preview;
  previewDistances();
  if (!S.preview && PREVIEW.labelsEl) PREVIEW.labelsEl.innerHTML = "";
  status(S.preview ? "Figure preview: as the figure will look (maps become surfaces in the figure). Click atoms to label them; the shown residues follow." : "");
  redraw();
}
function previewDistances() {
  if (PREVIEW.dist) { disposeGroup(PREVIEW.dist); PREVIEW.dist = null; }
  for (const d of S.distances) d.line.visible = !S.preview;
  if (S.preview && S.distances.length) PREVIEW.dist = figureDistances("white");
}
function refreshPreviewSoon() {          // after the label click reached the server (pushView waits 150 ms)
  clearTimeout(PREVIEW.timer);
  PREVIEW.timer = setTimeout(() => cmd("figure_preview", { on: true, look_radius: PREVIEW.radius }).catch(() => {}), 450);
}
function updatePreviewLabels() {
  if (!PREVIEW.labelsEl) {
    PREVIEW.labelsEl = document.createElement("div");
    PREVIEW.labelsEl.id = "preview-labels";
    vp.appendChild(PREVIEW.labelsEl);
  }
  const W = renderer.domElement.clientWidth, H = renderer.domElement.clientHeight;
  if (!W || !H) return;
  const fontPx = 13, half_w = S.zoom * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.aspect;
  scene.updateMatrixWorld();
  const labels = figureLabels(camera, W, H, fontPx, half_w);
  let svg = `<svg width="${W}" height="${H}">`, html = "";
  for (const lb of labels) {
    if (lb.leader) svg += `<line x1="${lb.leader[0]}" y1="${lb.leader[1]}" x2="${lb.leader[2]}" y2="${lb.leader[3]}"/>`;
    html += `<span style="left:${lb.x}px;top:${lb.y}px"></span>`;
  }
  PREVIEW.labelsEl.innerHTML = svg + "</svg>" + html;
  PREVIEW.labelsEl.querySelectorAll("span").forEach((sp, k) => { sp.textContent = labels[k].text; });
}
$("#btn-preview").onclick = () => cmd("figure_preview", { on: !S.preview, look_radius: PREVIEW.radius });

// ------------------------------------------------------------------- map slices
// As in shared pages: the map drawn on a plane (green +, red -; the map colour for density maps; brighter towards
// 3 x level, contour lines at 1, 2, 4 ... x level). The plane faces the viewer through the centre and follows the view,
// or is fixed in the molecule (lock). The server sends the map values in sigma on a cube around the plane; the shader
// samples them (thickness: the strongest value within +/- thickness/2). State is kept on the server (`slice` command).
const SLICE = { style: "mesh", map: null, lock: null, depth: 0, thickness: 0, mesh: null, box: null, busy: false,
  fresh: false, failed: false };
const SLICE_VS = `
uniform mat4 uPlane;
varying vec3 vModel;
varying vec2 vXY;
void main() {
  vModel = (uPlane * vec4(position, 1.0)).xyz;
  vXY = position.xy;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}`;
const SLICE_FS = `
precision highp float;
precision highp sampler3D;
uniform sampler3D uMap;
uniform mat3 uGinv;
uniform vec3 uOrigin, uN, uPos, uNeg, uNormal;
uniform float uLevel, uThick;
uniform int uSigned, uWrap, uEmpty;
varying vec3 vModel;
varying vec2 vXY;
// a map stored on a block or box (not the periodic cell) has no values outside it
bool outside(vec3 idx) {
  return uWrap == 0 && (any(lessThan(idx, vec3(-0.5))) || any(greaterThan(idx, uN - 0.5)));
}
float sampleAt(vec3 p) {
  vec3 idx = uGinv * (p - uOrigin);
  return outside(idx) ? 0.0 : texture(uMap, (idx.zyx + 0.5) / uN.zyx).r;
}
void main() {
  if (uEmpty == 1) { gl_FragColor = vec4(0.0, 0.0, 0.0, 0.45); return; }   // no map shown: the bare plane
  if (outside(uGinv * (vModel - uOrigin))) discard;
  // thin plane: the value on it; thick slice: the strongest value (sign kept) within +/- uThick / 2 of it
  float v = sampleAt(vModel);
  if (uThick > 0.01) {
    for (int s = 0; s < 13; s++) {
      float w = sampleAt(vModel + uNormal * uThick * (float(s) / 12.0 - 0.5));
      if (uSigned == 0 ? w > v : abs(w) > abs(v)) v = w;
    }
  }
  float a = (uSigned == 0 && v < 0.0) ? 0.0 : abs(v);
  vec3 hue = v >= 0.0 ? uPos : uNeg;
  float k = clamp(a / (3.0 * uLevel), 0.0, 1.0);
  vec3 col = hue * k;
  float alpha = 0.45 + 0.5 * k;
  float g = log2(max(a, 1e-6) / uLevel);
  float line = (1.0 - smoothstep(0.0, 1.5 * fwidth(g), abs(fract(g + 0.5) - 0.5))) * smoothstep(0.85, 0.95, a / uLevel);
  col = mix(col, min(hue * 1.2 + 0.3, vec3(1.0)), line);
  alpha = max(alpha, line);
  gl_FragColor = vec4(col * alpha, alpha);
}`;

function makePlaneMesh(outlineColor) {
  const mat = new THREE.ShaderMaterial({
    vertexShader: SLICE_VS, fragmentShader: SLICE_FS, side: THREE.DoubleSide, transparent: true,
    premultipliedAlpha: true, depthWrite: false,
    uniforms: {
      uMap: { value: null }, uPlane: { value: new THREE.Matrix4() }, uGinv: { value: new THREE.Matrix3() },
      uOrigin: { value: new THREE.Vector3() }, uN: { value: new THREE.Vector3(1, 1, 1) }, uPos: { value: new THREE.Color() },
      uNeg: { value: new THREE.Color() }, uLevel: { value: 1 }, uSigned: { value: 1 }, uWrap: { value: 0 }, uEmpty: { value: 1 },
      uNormal: { value: new THREE.Vector3(0, 0, 1) }, uThick: { value: 0 },
    },
  });
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
  mesh.matrixAutoUpdate = false;
  mesh.frustumCulled = false;
  mesh.renderOrder = 5;
  const frame = new LineSegmentsGeometry();
  frame.setPositions([-1, -1, 0, 1, -1, 0, 1, -1, 0, 1, 1, 0, 1, 1, 0, -1, 1, 0, -1, 1, 0, -1, -1, 0]);
  const outline = new LineSegments2(frame, lineMat(2, { color: outlineColor, vertexColors: false }));
  outline.frustumCulled = false;
  mesh.add(outline);
  world.add(mesh);
  return mesh;
}
renderer.debug.onShaderError = (gl, program, vs, fs) => {
  SLICE.failed = true;
  console.error("shader error", gl.getProgramInfoLog(program), gl.getShaderInfoLog(fs));
  status("The map slice is not available in this browser; back to mesh.");
  setTimeout(() => setSliceStyle("mesh"), 0);
};

const sliceMap = () => S.maps.get(SLICE.map) || [...S.maps.values()].find((m) => m.info.visible) || null;
const sl_M = new THREE.Matrix4(), sl_T = new THREE.Matrix4(), sl_Rt = new THREE.Matrix4(), sl_q = new THREE.Quaternion();
const sl_n = new THREE.Vector3(), sl_p0 = new THREE.Vector3(), sl_c = new THREE.Vector3();
function slicePlacement(r) {
  let c = S.center;
  if (SLICE.lock) { c = sl_c.set(...SLICE.lock.center); sl_Rt.makeRotationFromQuaternion(sl_q.set(...SLICE.lock.orient)).transpose(); }
  else sl_Rt.makeRotationFromQuaternion(rot.quaternion).transpose();     // columns: the view axes in model coordinates
  sl_M.makeTranslation(c.x, c.y, c.z).multiply(sl_Rt).multiply(sl_T.makeTranslation(0, 0, SLICE.depth)).multiply(sl_T.makeScale(r, r, 1));
  sl_n.setFromMatrixColumn(sl_Rt, 2);
  sl_p0.copy(c).addScaledVector(sl_n, SLICE.depth);
}
async function fetchBox(m, p0, r) {
  SLICE.busy = true;
  try {
    const resp = await fetch(`/api/map/${m.info.id}/box?x=${p0.x}&y=${p0.y}&z=${p0.z}&r=${r}`);
    if (!resp.ok) { status(`⚠ slice of map ${m.info.id}: ${(await resp.text()).slice(0, 200)}`); return; }
    const buf = await resp.arrayBuffer();
    const hlen = new DataView(buf).getUint32(0, true);
    const h = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
    const vals = new Float32Array(buf, 4 + hlen);
    const half = new Uint16Array(vals.length);
    for (let q = 0; q < vals.length; q++) half[q] = THREE.DataUtils.toHalfFloat(vals[q]);
    const [n0, n1, n2] = h.n;
    const tex = new THREE.Data3DTexture(half, n2, n1, n0);    // x = third index (fastest), z = first
    tex.format = THREE.RedFormat;
    tex.type = THREE.HalfFloatType;
    tex.minFilter = tex.magFilter = THREE.LinearFilter;
    tex.wrapS = tex.wrapT = tex.wrapR = THREE.ClampToEdgeWrapping;
    tex.unpackAlignment = 1;
    tex.needsUpdate = true;
    if (SLICE.box) SLICE.box.tex.dispose();
    SLICE.box = { map: m.info.id, center: p0.clone(), r, tex, origin: h.origin, step: h.step, n: h.n };
    if (h.max_sigma != null && m.info.max_sigma == null) { m.info.max_sigma = h.max_sigma; updateLevelUI(m); }
  } finally { SLICE.busy = false; redraw(); }
}
// per frame: place the plane; fetch the map around it when it moved out of the stored cube
function updateSlice() {
  if (SLICE.style !== "slice") { if (SLICE.mesh) SLICE.mesh.visible = false; SLICE.fresh = true; return; }
  if (!SLICE.mesh) SLICE.mesh = makePlaneMesh(0xe6c229);
  const m = sliceMap(), r = m ? m.info.radius : 10;
  slicePlacement(r);
  const mesh = SLICE.mesh, u = mesh.material.uniforms;
  mesh.matrix.copy(sl_M);
  mesh.matrixWorldNeedsUpdate = true;
  mesh.visible = true;
  u.uPlane.value.copy(sl_M);
  u.uNormal.value.copy(sl_n);
  u.uThick.value = SLICE.thickness;
  if (!m) { u.uEmpty.value = 1; SLICE.fresh = true; return; }
  const need = r * Math.SQRT2 + SLICE.thickness / 2 + 0.5, b = SLICE.box;
  SLICE.fresh = !!b && b.map === m.info.id && b.r >= need && b.center.distanceTo(sl_p0) <= b.r - need;
  if (!SLICE.fresh && !SLICE.busy) fetchBox(m, sl_p0.clone(), Math.min(40, need + 3));
  const have = b && b.map === m.info.id;
  u.uEmpty.value = have ? 0 : 1;
  if (have) {
    u.uMap.value = b.tex;
    u.uGinv.value.set(1 / b.step, 0, 0, 0, 1 / b.step, 0, 0, 0, 1 / b.step);
    u.uOrigin.value.set(...b.origin);
    u.uN.value.set(...b.n);
  }
  const diff = m.info.kind === "diff";
  u.uPos.value.set(diff ? "#00d000" : m.info.color);
  u.uNeg.value.set("#e00000");
  u.uSigned.value = diff ? 1 : 0;
  u.uLevel.value = m.info.level_sigma;
}
function sliceReady() { render1(); return SLICE.fresh && !SLICE.busy; }

function sendSlice() {
  send({ type: "slice", style: SLICE.style, map: SLICE.map, lock: SLICE.lock, depth: SLICE.depth, thickness: SLICE.thickness });
}
function renderSliceUI() {
  document.querySelectorAll("#style-row button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.style === SLICE.style)));
  $("#slice-box").classList.toggle("hidden", SLICE.style !== "slice");
  $("#slice-depth").value = String(SLICE.depth);
  $("#slice-depth-out").textContent = `${SLICE.depth >= 0 ? "+" : "−"}${Math.abs(SLICE.depth).toFixed(1)} Å`;
  $("#slice-thick").value = String(SLICE.thickness);
  $("#slice-thick-out").textContent = SLICE.thickness > 0.01 ? `${SLICE.thickness.toFixed(1)} Å` : "thin";
  const lk = $("#slice-lock");
  lk.setAttribute("aria-pressed", String(!!SLICE.lock));
  lk.textContent = SLICE.lock ? "Release" : "Fix plane";
}
function renderSliceMapUI() { redraw(); }
function applySlice(m) {        // from the server (command, restored view, or our own change echoed)
  const was = SLICE.style;
  for (const k of ["style", "map", "lock", "depth", "thickness"]) if (k in m) SLICE[k] = m[k];
  if (SLICE.style === "slice" && SLICE.failed) SLICE.style = "mesh";
  renderSliceUI();
  if (was !== SLICE.style) { applyMapVisibility(); for (const x of S.maps.values()) x.lastCenter = null; scheduleContour(true); }
  redraw();
}
function setSliceStyle(style) {
  applySlice({ style });
  sendSlice();
  if (style === "slice") status("Slice: the map on a plane through the centre. Fix plane locks it to the molecule.");
}
document.querySelectorAll("#style-row button").forEach((b) => b.addEventListener("click", () => setSliceStyle(b.dataset.style)));
$("#slice-depth").addEventListener("input", (e) => { applySlice({ depth: +e.target.value }); sendSlice(); });
$("#slice-thick").addEventListener("input", (e) => { applySlice({ thickness: +e.target.value }); sendSlice(); });
$("#slice-lock").addEventListener("click", () => {
  applySlice({ lock: SLICE.lock ? null : { center: S.center.toArray(), orient: rot.quaternion.toArray() } });
  sendSlice();
  if (SLICE.lock) status("Plane fixed in the molecule: rotate to see it from the side; Depth moves it along its normal.");
});
$("#slice-face").addEventListener("click", () => { applySlice({ lock: null, depth: 0 }); sendSlice(); });
$("#slice-atoms").addEventListener("click", async () => {
  const atoms = S.selection.map((p) => `${p.mol}#${atomLabel(p.mol, p.idx)}`);
  if (atoms.length < 2) { status("Click two or more atoms (they get labels) for a plane through them."); return; }
  try { await cmd("slice", { atoms }); } catch (err) { status(`⚠ ${err.message || err}`); }
});

// ------------------------------------------------------------------- kinetic
// The Kinetic tab: data sets along a delay axis (one is the reference), TorchRef difference maps of each against it
// (server: kinetic.py), the delay series of those maps (one shown at a time, one level in noise SD for all), and a
// site trace: the series maps' mean in a sphere at a clicked atom against delay, with a fit.
const KIN = { st: null, playing: false, logX: false, draft: new Map(), open: new Set(), folded: false, gfold: new Set() };
try { KIN.logX = localStorage.getItem("moorlight.kinLog") === "1"; } catch {}
function fmtDelay(ps) {
  if (ps == null || !Number.isFinite(ps)) return "–";
  const a = Math.abs(ps);
  for (const [u, f] of [["fs", 1e-3], ["ps", 1], ["ns", 1e3], ["µs", 1e6]]) if (a < 1000 * f) return `${+(ps / f).toPrecision(3)} ${u}`;
  return `${+(ps / 1e9).toPrecision(3)} ms`;
}
function showSideTab(name) {
  document.querySelectorAll("#tabs button").forEach((x) => x.classList.toggle("active", x.dataset.tab === name));
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("hidden", t.id !== "tab-" + name));
  if (name === "kinetic") { renderKinPlot(); renderRun(); }
  if (name === "svd") renderSvd();
  if (name === "ana") { $("#tabs [data-tab=ana]").classList.remove("pulse"); renderAnalysis(); }
}
function setKinetic(st) {
  const prev = KIN.st && KIN.st.index != null ? KIN.st.series[KIN.st.index]?.map : null;
  KIN.st = st;
  kinSelectionFollow(prev, st.index != null ? st.series[st.index]?.map : null);
  renderKinetic();
}
// Data sets: every row is its difference map. The tick shows or hides the map as in the Maps list (unticked to
// start); ▸ opens the map's controls (level, blur, close) and the data set's name, delay, whether it is in the series,
// traces and SVD, and removal. The whole list folds away from its heading.
function renderKinDatasets() {
  const st = KIN.st;
  if (!st) return;
  const box = $("#kin-ds");
  for (const m of S.maps.values()) m.uis = (m.uis || []).filter((u) => u.owner !== "kin");
  const ng = st.groups?.length || 0;
  $("#kin-ds-count").textContent = st.datasets.length ? `${st.datasets.length} in ${ng} group${ng === 1 ? "" : "s"}` : "";
  const focused = document.activeElement?.closest?.("#kin-ds") ? document.activeElement.dataset.key : null;
  box.innerHTML = st.datasets.length || ng ? "" : `<div class="hint">No data sets yet: Add data… (MTZs with F/SIGF, one per delay, and the dark).</div>`;
  // groups (as TorchRef's kinetic refinement: an experiment with its own dark): a heading that folds, a tick that
  // shows / hides all its maps, its name (click: the current group; double-click: rename), ×; under it its data sets
  for (const g of st.groups || []) {
    const gf = KIN.gfold.has(g.id);
    const head = document.createElement("div");
    head.className = "item kin-ghead" + (g.current ? " kin-gcur" : "");
    head.innerHTML = `<button type="button" class="kin-exp" aria-expanded="${!gf}" title="${gf ? "Unfold" : "Fold"} this group">${gf ? "▸" : "▾"}</button>` +
      `<input type="checkbox" title="show / hide all its difference maps">` +
      `<span class="name kin-gname"></span><span class="hint kin-gsum"></span>` +
      `<button type="button" title="Remove this group, its data sets and their difference maps">×</button>`;
    const [fold, rm] = head.querySelectorAll("button");
    const gname = head.querySelector(".kin-gname");
    gname.textContent = g.name;
    gname.title = (g.current ? "the current group: the delay series, slider, traces, decomposition and mixed model use it"
      : "click: make it the current group (the delay series, slider, traces, decomposition and mixed model)") + " · double-click: rename";
    const all = head.querySelector("input");
    // its maps' ticks in this browser (they may be ahead of the server)
    const gm = st.datasets.filter((x) => x.group === g.id && x.map != null).map((x) => S.maps.get(x.map)).filter(Boolean);
    const nShown = gm.filter((m) => m.info.visible).length;
    all.checked = gm.length > 0 && nShown === gm.length;
    all.indeterminate = nShown > 0 && nShown < gm.length;
    all.disabled = !gm.length;
    all.onchange = () => {
      for (const m of gm) { m.info.visible = all.checked; m.lastCenter = null; }
      applyMapVisibility(); scheduleContour(true); pushView(); redraw();
      mapPanelsChanged("kin");
      cmd("kinetic_group_set", { group: String(g.id), visible: all.checked }).catch(() => {});
    };
    head.querySelector(".kin-gsum").textContent = `${g.reference_name ? `ref ${g.reference_name}` : "no reference: ● on its dark"} · ` +
      `${g.maps} map${g.maps === 1 ? "" : "s"}`;
    fold.onclick = () => { if (KIN.gfold.has(g.id)) KIN.gfold.delete(g.id); else KIN.gfold.add(g.id); renderKinDatasets(); };
    gname.onclick = () => { if (!g.current) cmd("kinetic_group_set", { group: String(g.id), current: true }).catch(() => {}); };
    gname.ondblclick = () => {
      const inp = document.createElement("input");
      inp.value = g.name; inp.className = "kin-gname-edit"; inp.spellcheck = false;
      gname.replaceWith(inp); inp.focus(); inp.select();
      const done = (ok) => { if (ok && inp.value.trim() && inp.value.trim() !== g.name) cmd("kinetic_group_set", { group: String(g.id), name: inp.value.trim() }).catch(() => renderKinDatasets()); else renderKinDatasets(); };
      inp.onkeydown = (e) => { if (e.key === "Enter") done(true); if (e.key === "Escape") done(false); };
      inp.onblur = () => done(true);
    };
    rm.onclick = () => confirm(`Remove group ${g.name} with its ${g.datasets} data sets and their difference maps?`) &&
      cmd("kinetic_group_remove", { group: String(g.id) }).catch(() => {});
    box.appendChild(head);
    if (gf) continue;
  for (const d of st.datasets.filter((x) => x.group === g.id)) {
    const m = d.map != null ? S.maps.get(d.map) : null;
    const open = KIN.open.has(d.id);
    const row = document.createElement("div");
    const cur = st.index != null && st.series[st.index]?.map === d.map && d.map != null;
    row.className = "item kin-row" + (d.reference ? " kin-ref" : "") + (d.use ? "" : " kin-unused") + (cur ? " kin-current" : "");
    row.innerHTML = `<button type="button" class="kin-exp" aria-expanded="${open}" title="${open ? "Hide" : "Show"} this map's controls and the data set's details">${open ? "▾" : "▸"}</button>` +
      `<input type="checkbox" ${m?.info.visible ? "checked" : ""} ${m ? "" : "disabled"} title="${m ? "show its difference map" : d.reference ? "the reference has no difference map" : "no difference map yet: Compute difference maps"}">` +
      `<input type="radio" name="kin-ref-${g.id}" title="reference (dark) of ${escHtml(g.name)}: its difference maps are against it" ${d.reference ? "checked" : ""}>` +
      `<span class="name"></span><span class="kin-dl"></span>`;
    const [exp] = row.querySelectorAll("button");
    const [cb, radio] = row.querySelectorAll("input");
    row.querySelector(".name").textContent = d.name + (d.reference ? "  (reference)" : d.use ? "" : "  (not in series)");
    row.querySelector(".name").title = `${d.file} (${d.columns})`;
    row.querySelector(".kin-dl").textContent = d.delay_text;
    exp.onclick = () => { if (KIN.open.has(d.id)) KIN.open.delete(d.id); else KIN.open.add(d.id); renderKinDatasets(); };
    if (m) cb.onchange = () => {
      m.info.visible = cb.checked; applyMapVisibility(); m.lastCenter = null; scheduleContour(true); pushView(); redraw();
      seriesFollow(d.map, cb.checked);
      mapPanelsChanged("kin");
    };
    radio.onchange = () => cmd("kinetic_set_data", { dataset: String(d.id), reference: true });
    box.appendChild(row);
    if (!open) continue;
    const det = document.createElement("div");
    det.className = "kin-detail";
    if (m) det.appendChild(mapItem(d.map, m, "kin"));
    const f = document.createElement("div");
    f.className = "row";
    f.innerHTML = `<input class="kin-name" spellcheck="false" data-key="n${d.id}" title="name">` +
      `<input class="kin-delay" spellcheck="false" placeholder="delay" title="delay: 3.5 ps, 500 fs, 2 ns or a number in ps" data-key="d${d.id}">` +
      `<label title="in the delay series, the traces and the SVD"><input type="checkbox" ${d.use ? "checked" : ""} ${d.reference ? "disabled" : ""}> in series</label>` +
      `<select class="kin-grp" title="its group: moved, its map is made again against the new group's reference"></select>` +
      `<button title="Remove this data set and its difference map">Remove</button>` +
      `<span class="hint kin-kap">${d.kappa2 != null ? `κ² ${d.kappa2.toFixed(2)} (${d.kappa2_source === "set" ? "given" : "half-sets"})`
        : d.kappa2_source?.startsWith("failed") ? `κ² not measured: ${escHtml(d.kappa2_source)}` : "no half-sets: sigmas as given"} · ${escHtml(d.file)}</span>`;
    const [name, delay, use] = f.querySelectorAll("input");
    name.value = KIN.draft.get(`n${d.id}`) ?? d.name;
    delay.value = KIN.draft.get(`d${d.id}`) ?? d.delay_text;
    use.onchange = () => cmd("kinetic_set_data", { dataset: String(d.id), use: use.checked });
    const commit = (inp, key, arg) => {
      inp.addEventListener("input", () => KIN.draft.set(key, inp.value));
      const go = () => {
        if (!KIN.draft.has(key)) return;
        const v = KIN.draft.get(key);
        KIN.draft.delete(key);
        cmd("kinetic_set_data", { dataset: String(d.id), [arg]: v }).catch(() => renderKinDatasets());
      };
      inp.addEventListener("change", go);
      inp.addEventListener("keydown", (e) => { if (e.key === "Enter") inp.blur(); if (e.key === "Escape") { KIN.draft.delete(key); renderKinDatasets(); } });
    };
    commit(name, `n${d.id}`, "name");
    commit(delay, `d${d.id}`, "delay");
    const gs = f.querySelector(".kin-grp");
    gs.innerHTML = (st.groups || []).map((x) => `<option value="${x.id}">${escHtml(x.name)}</option>`).join("") +
      `<option value="new">new group</option>`;
    gs.value = String(d.group);
    gs.onchange = () => cmd("kinetic_set_data", { dataset: String(d.id),
      group: gs.value === "new" ? `group ${(st.groups || []).length + 1}` : gs.value }).catch(() => renderKinDatasets());
    f.querySelector("button").onclick = () => cmd("kinetic_remove_data", { datasets: [String(d.id)] });
    det.appendChild(f);
    box.appendChild(det);
  }
  }
  if (focused) box.querySelector(`[data-key="${focused}"]`)?.focus();
}
// A series map was ticked or unticked in a list: the series pointer (slider, current delay, trace highlight) follows
// it; unticking the current one moves the pointer to the nearest series map still shown. Visibility is not touched.
function seriesFollow(mapId, visible) {
  const st = KIN.st;
  if (!st?.series.length) return;
  const i = st.series.findIndex((x) => x.map === mapId);
  if (i < 0) return;
  let to = null;
  if (visible) to = i;
  else if (i === st.index) {
    const shown = st.series.map((x, j) => (S.maps.get(x.map)?.info.visible ? j : null)).filter((j) => j != null);
    if (shown.length) to = shown.reduce((a, b) => (Math.abs(b - i) < Math.abs(a - i) ? b : a));
  }
  // the tick reaches the server first (the view update that carries it is delayed), then the pointer moves
  cmd("set_map", { map_id: mapId, visible }).then(() => {
    if (to != null && to !== st.index) return cmd("kinetic_series", { index: to, show: false });
  }).catch(() => {});
}
// a map was shown, hidden or its ● changed in one panel: redraw every panel that lists it (the same map can have
// controls in two places of one panel, e.g. a data set's row and its open details)
function mapPanelsChanged() {
  renderMapList();
  renderSvd();
  renderKinDatasets();
  renderRun();
}
function renderKinetic() {
  const st = KIN.st;
  if (!st) return;
  renderKinDatasets();
  // options
  const ms = $("#kin-model");
  ms.innerHTML = [...S.mols.values()].map((m) => `<option value="${m.data.id}">${m.data.id}: ${escHtml(m.data.name)}</option>`).join("") ||
    `<option value="">(load a model)</option>`;
  const pm = st.phase_model ?? S.activeMol;
  if (pm != null) ms.value = String(pm);
  $("#kin-weight").value = st.weight;
  if (document.activeElement !== $("#kin-dmin")) $("#kin-dmin").value = st.d_min ?? "";
  $("#kin-solvent").checked = !!st.solvent;
  $("#kin-kappa").checked = !!st.kappa;
  if (document.activeElement !== $("#kin-level")) $("#kin-level").value = +(+st.level).toPrecision(3);
  $("#kin-scale").value = st.scale || "noise";
  if (document.activeElement !== $("#kin-radius")) $("#kin-radius").value = st.radius;
  $("#kin-fit").value = st.fit;
  $("#kin-log").checked = KIN.logX;
  // job
  const j = st.job;
  const running = !!(j && j.running);
  $("#kin-compute").disabled = running;
  $("#btn-kin-compute").disabled = running;
  $("#kin-cancel").classList.toggle("hidden", !running);
  $("#kin-job").textContent = !j ? "" : running
    ? `computing ${j.done + 1} of ${j.total}: ${j.current || ""}${j.cached ? ` (${j.cached} from the cache)` : ""}`
    : j.message;
  // series
  const n = st.series.length, sl = $("#kin-slider");
  sl.max = String(Math.max(0, n - 1));
  sl.disabled = !n;
  if (st.index != null && !KIN.scrubbing) sl.value = String(st.index);
  for (const id of ["#kin-prev", "#kin-next", "#kin-play", "#btn-kin-prev", "#btn-kin-next", "#btn-kin-play"]) $(id).disabled = !n;
  const cur = st.index != null ? st.series[st.index] : null;
  kinCurrentText();
  renderKinPlot();
  renderRun();
  renderSvd();
  renderMixture();
  renderRefine();
  renderMapList();
}
// The mixed model: dark + light molecules with a light fraction α (server: mixture.py)
function renderMixture() {
  const st = KIN.st;
  if (!st) return;
  const mix = st.mix;            // the current group's mixed model and the group's use of it
  const g = (st.groups || []).find((x) => x.current);
  $("#kin-series-group").textContent = g ? `${g.name}${st.groups.length > 1 ? ` (of ${st.groups.length} groups)` : ""}` : "";
  const gs = $("#kin-series-grp");
  if (document.activeElement !== gs) {
    gs.innerHTML = (st.groups || []).map((x) => `<option value="${x.id}">${escHtml(x.name)} · ${x.maps} map${x.maps === 1 ? "" : "s"}` +
      `${x.reference_name ? ` against ${escHtml(x.reference_name)}` : " (no reference)"}</option>`).join("") || `<option value="">(no groups yet)</option>`;
    gs.value = g ? String(g.id) : "";
  }
  gs.disabled = !(st.groups || []).length;
  const mf = $("#kin-mix-for");
  if (document.activeElement !== mf) {
    const cur = curMix();
    mf.innerHTML = `<option value="0">the current mixed model${cur ? ` (M${cur.id}: ${escHtml(cur.name)})` : " (none)"}</option>` +
      (S.mixtures || []).map((x) => `<option value="${x.id}">M${x.id}: ${escHtml(x.name)}</option>`).join("");
    mf.value = String(g?.mixture ?? 0);
  }
  mf.disabled = !g;
  renderKinMixModels();
  $("#kin-mix-new").textContent = mix ? "New light copy" : "New mixed model";
  $("#kin-mix-phases").disabled = !mix;
  $("#kin-mix-dark-phases").disabled = !mix?.phases;
  $("#kin-mix-off").disabled = !mix;
  const view = mix?.view || "observed";
  $("#kin-mix-sum").textContent = mix ? `M${mix.id} · ${(mix.lights || []).length} light${(mix.lights || []).length > 1 ? "s" : ""}, ` +
    `α ${(mix.lights || []).map((c) => +(100 * c.alpha).toFixed(3)).join(" + ")} % · phases: ` +
    (mix.phases ? `mixed model${mix.updated ? ` (${mix.updated})` : ""}` : "phase model") + (view !== "observed" ? ` · ${view}` : "") : "";
  $("#kin-mix-note").textContent = mix?.note || "";
}
// Refine: a mixed model against a group's data (its reference and one of its data sets); group, data set and mixed
// model are chosen here (defaults: the current group, the data set at its pointer, the group's mixed model). The
// Observed / Calc / Residual views and the Fcalc map act on the same group and data set.
const REF = { space: "reciprocal", group: "", ds: "" };
try { Object.assign(REF, JSON.parse(localStorage.getItem("moorlight.kinRefine") || "{}")); } catch {}
function saveRef() { try { localStorage.setItem("moorlight.kinRefine", JSON.stringify(REF)); } catch {} }
function refGroup() {
  const gs = KIN.st?.groups || [];
  return gs.find((x) => String(x.id) === String(REF.group)) || gs.find((x) => x.current) || null;
}
function refArgs() {
  const g = refGroup();
  return { ...(g ? { group: String(g.id) } : {}), ...(REF.ds ? { dataset: String(REF.ds) } : {}) };
}
function renderRefine() {
  const st = KIN.st;
  if (!st) return;
  const r = st.refine, gs = st.groups || [];
  const g = refGroup();
  const gsel = $("#kin-ref-group");
  if (document.activeElement !== gsel) {
    const cur = gs.find((x) => x.current);
    gsel.innerHTML = `<option value="">the current group${cur ? ` (${escHtml(cur.name)})` : ""}</option>` +
      gs.map((x) => `<option value="${x.id}">${escHtml(x.name)}</option>`).join("");
    gsel.value = gs.some((x) => String(x.id) === String(REF.group)) ? String(REF.group) : "";
  }
  const dss = g ? st.datasets.filter((d) => d.group === g.id && !d.reference && d.map != null) : [];
  const dsel = $("#kin-ref-ds");
  if (document.activeElement !== dsel) {
    dsel.innerHTML = `<option value="">at the group's pointer</option>` +
      dss.map((d) => `<option value="${d.id}">${escHtml(d.name)}${d.delay_text ? ` · ${escHtml(d.delay_text)}` : ""}</option>`).join("");
    dsel.value = dss.some((d) => String(d.id) === String(REF.ds)) ? String(REF.ds) : "";
  }
  const cm = curMix();
  const eff = (g && (S.mixtures || []).find((x) => x.id === g.mixture)) || cm;      // the group's mixed model
  const msel = $("#kin-ref-mix");
  if (document.activeElement !== msel) {
    msel.innerHTML = `<option value="0">the current mixed model${cm ? ` (M${cm.id}: ${escHtml(cm.name)})` : " (none)"}</option>` +
      (S.mixtures || []).map((x) => `<option value="${x.id}">M${x.id}: ${escHtml(x.name)}</option>`).join("");
    msel.value = String(g?.mixture ?? 0);
  }
  msel.disabled = !g;
  const dsName = dss.find((d) => String(d.id) === String(REF.ds))?.name;
  const ptr = g?.current && st.index != null ? st.series[st.index]?.name : null;
  const refined = eff ? [eff.frozen?.dark ? null : "dark"].concat((eff.lights || []).map((c, i) => (c.frozen ? null : `light ${i + 1}`))).filter(Boolean) : [];
  $("#kin-ref-data").textContent = !eff ? "needs a mixed model"
    : !g?.reference_name || !dss.length ? `needs the difference maps of ${g ? g.name : "a group"}`
    : `${eff.name} against ${g.name}: ${g.reference_name} (dark) · ${dsName || ptr || "the data set at its pointer"} (light) · ` +
      `${refined.join(" + ") || "nothing"} refined (❄ freezes)`;
  document.querySelectorAll("#kin-ref-space button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.space === REF.space)));
  const real = REF.space === "real";
  for (const id of ["#kin-ref-b", "#kin-ref-occ", "#kin-ref-alpha"]) $(id).disabled = real;
  const running = !!r?.running, pending = !!r?.pending;
  $("#kin-ref-run").disabled = running || pending || !eff || !dss.length;
  $("#kin-ref-accept").disabled = !pending || running;
  $("#kin-ref-reject").disabled = !pending || running;
  $("#kin-ref-stop").disabled = !running;
  const subOn = $("#kin-ref-sub-on").checked;
  $("#kin-ref-subset").disabled = !subOn;
  $("#kin-ref-radius").disabled = !subOn || $("#kin-ref-subset").value !== "near";
  $("#kin-rm-obs").disabled = !dss.length;
  for (const id of ["#kin-rm-dcalc", "#kin-rm-res", "#kin-rm-fcalc"]) $(id).disabled = !eff || !dss.length;
  const el = $("#kin-ext-light");
  if (document.activeElement !== el) {
    const prev = el.value;
    el.innerHTML = (eff?.lights || []).map((c, i) => `<option value="${c.mol}">light ${i + 1}: ${escHtml(c.name ?? "?")} · α ${+(100 * c.alpha).toFixed(3)} %</option>`).join("");
    if ([...el.options].some((o) => o.value === prev)) el.value = prev;
  }
  el.disabled = (eff?.lights || []).length < 2;
  $("#kin-extrap").disabled = !eff || !dss.length || !!st.extrap?.running;
  $("#kin-ext-msg").textContent = st.extrap?.message || "";
  $("#kin-ref-sum").textContent = r ? (running ? `running ${r.block || 0}/${r.blocks || "?"}` : pending ? "to accept or reject" : "") : "";
  $("#kin-ref-msg").textContent = r?.message || "";
  renderRefineMaps();
}
// the target data set of Refine: the one chosen, else the group's at its pointer (a group not current: its first)
function refDataset() {
  const st = KIN.st, g = refGroup();
  if (!st || !g) return null;
  const dss = st.datasets.filter((d) => d.group === g.id && !d.reference && d.map != null);
  return dss.find((d) => String(d.id) === String(REF.ds))
    || (g.current && st.index != null ? dss.find((d) => d.map === st.series[st.index]?.map) : null) || dss[0] || null;
}
// Refine's maps as map rows (Maps list controls): the data set's Δobs and its Δcalc, residual, Fcalc and extrapolated maps
function renderRefineMaps() {
  const box = $("#kin-ref-maps");
  if (!box) return;
  for (const m of S.maps.values()) m.uis = (m.uis || []).filter((u) => u.owner !== "ref");
  box.innerHTML = "";
  const d = refDataset();
  if (!d) return;
  const order = { series: 0, dcalc: 1, residual: 2, fcalc: 3, extrap: 4 };
  const rows = [...S.maps.entries()].filter(([id, m]) => id === d.map || m.info.target_ds === d.id)
    .sort((a, b) => (order[a[1].info.refmap || a[1].info.kin] ?? 9) - (order[b[1].info.refmap || b[1].info.kin] ?? 9));
  for (const [id, m] of rows) box.appendChild(mapItem(id, m, "ref"));
}
async function mixCmd(name, args, busy) {
  if (busy) status(busy);
  try {
    const r = await cmd(name, args);
    if (r?.message) status(r.message);
    return r;
  } catch (e) { /* cmd shows the error */ }
}
function kinCurrentText() {
  const st = KIN.st;
  if (!st) return;
  const n = st.series.length, cur = st.index != null ? st.series[st.index] : null;
  const curShown = cur && S.maps.get(cur.map)?.info.visible;
  // while morphing the morph map (its row is just above; its name says how it is made) stands for the current map
  const sm = MORPH.on && morphMapShown() ? " · shown as the morph map" : "";
  $("#kin-current").textContent = cur ? `${cur.label} · ${cur.name}  (${st.index + 1}/${n})${sm || (curShown ? "" : " · hidden: ◀ ▶ or the slider shows it")}`
    : n ? "" : "no difference maps yet";
}
async function kinGo(args) {
  // the pointer moves here at once: the next step (Play) must not start from the delay before, which it would if the
  // server's note about the new delay arrived after the step began
  if (KIN.st && args.index != null) KIN.st.index = args.index;
  try { await cmd("kinetic_series", args); } catch (e) { /* shown */ }
}
// The map selection follows the series: when the current delay changes, the ● (the map the scroll wheel and ± set) and
// an open row of the data set list move from the previous delay's map to the new one.
function kinSelectionFollow(prevMap, newMap) {
  if (prevMap == null || newMap == null || prevMap === newMap) return;
  const st = KIN.st;
  if (S.scrollMap === prevMap || !S.maps.get(S.scrollMap)?.info.visible) { S.scrollMap = newMap; pushView(); }
  const ds = (id) => st.datasets.find((d) => d.map === id)?.id;
  const a = ds(prevMap), b = ds(newMap);
  if (a != null && b != null && KIN.open.has(a)) { KIN.open.delete(a); KIN.open.add(b); }
}

// Morphing: between two delays of the series the view shows the density blended from one map to the next,
// (1 - t)·map_i + t·map_j, as the morph map (see frameAt), at the series level.
try { MORPH.on = localStorage.getItem("moorlight.kinMorph") === "1"; } catch {}
// Morph settings: linear blends the two neighbouring delays; a kernel (tophat, triangle, Gaussian, Hann) averages the
// whole series with weights K(distance / width) on the chosen axis (steps, ps or decades of delay), so the frames are a
// smoothed series, also on the delays themselves. Remembered per browser.
const SMOOTH = { kernel: "linear", width: 1, axis: "steps" };
try { Object.assign(SMOOTH, JSON.parse(localStorage.getItem("moorlight.kinSmooth") || "{}")); } catch {}
const smoothOn = () => MORPH.on && SMOOTH.kernel !== "linear";
function kernelW(u) {
  const a = Math.abs(u);
  switch (SMOOTH.kernel) {
    case "tophat": return a <= 1 ? 1 : 0;
    case "triangle": return Math.max(0, 1 - a);
    case "gaussian": return a <= 4 ? Math.exp(-0.5 * u * u) : 0;
    case "hann": return a <= 1 ? 0.5 * (1 + Math.cos(Math.PI * a)) : 0;
    default: return 0;
  }
}
function seriesAxis() {
  const ser = KIN.st?.series || [];
  if (SMOOTH.axis === "steps") return ser.map((x, j) => j);
  if (SMOOTH.axis === "ps") return ser.map((x) => x.delay ?? 0);
  const pos = ser.map((x) => x.delay).filter((d) => d > 0);
  const floor = pos.length ? Math.min(...pos) / 2 : 1e-3;
  return ser.map((x) => Math.log10(Math.max(x.delay ?? floor, floor)));
}
// the maps and weights of the frame at a position along the series (an index; between delays it is fractional)
function frameWeights(pos) {
  const ser = KIN.st?.series || [], n = ser.length;
  if (!n) return [];
  pos = Math.min(Math.max(pos, 0), n - 1);
  const i = Math.floor(pos), t = pos - i;
  if (!smoothOn()) {
    if (t < 1e-3 || i + 1 >= n) return [{ map: ser[Math.round(pos)].map, w: 1 }];
    return [{ map: ser[i].map, w: 1 - t }, { map: ser[i + 1].map, w: t }];
  }
  const ax = seriesAxis(), at = i + 1 < n ? ax[i] * (1 - t) + ax[i + 1] * t : ax[i];
  const width = Math.max(1e-6, +SMOOTH.width || 1);
  let ws = ser.map((x, j) => ({ map: x.map, w: kernelW((ax[j] - at) / width) }));
  const sum = ws.reduce((a, b) => a + b.w, 0);
  if (!(sum > 0)) return [{ map: ser[Math.round(pos)].map, w: 1 }];      // narrower than the gap: the nearest delay
  ws = ws.map((x) => ({ map: x.map, w: x.w / sum })).filter((x) => x.w > 1e-3);
  const s2 = ws.reduce((a, b) => a + b.w, 0);
  return ws.map((x) => ({ map: x.map, w: x.w / s2 }));
}
// The morph map: one map of its own (server: kinetic_morph) that is the series averaged with the frame's weights. It
// has every control of a map (level, blur, close) and is contoured like any map; a frame only changes its values.
function morphLabel(pos, ws) {
  const ser = KIN.st?.series || [], i = Math.round(Math.min(Math.max(pos, 0), ser.length - 1));
  const at = Math.abs(pos - i) < 1e-3 ? ser[i]?.label : `${ser[Math.floor(pos)]?.label} → ${ser[Math.ceil(pos)]?.label}`;
  const unitW = { steps: " steps", ps: " ps", log: " decades" }[SMOOTH.axis];
  const how = smoothOn() ? `${SMOOTH.kernel} ${SMOOTH.kernel === "gaussian" ? "σ" : "±"}${SMOOTH.width}${unitW}, ${ws.length} maps` : (ws.length > 1 ? "blend" : "");
  return `morph · ${at}${how ? ` (${how})` : ""}`;
}
async function frameAt(pos) {
  const ws = frameWeights(pos);
  if (!ws.length) return false;
  const key = JSON.stringify(ws.map((x) => [x.map, +x.w.toFixed(4)]));
  if (MORPH.shown && MORPH.key === key && S.maps.get(MORPH.mapId)?.info.visible) return true;   // already shown
  const r = await cmd("kinetic_morph", { weights: Object.fromEntries(ws.map((x) => [x.map, x.w])), label: morphLabel(pos, ws) });
  Object.assign(MORPH, { shown: true, mapId: r.map, key, pos, nmaps: ws.length });
  if (S.scrollMap !== r.map) { S.scrollMap = r.map; pushView(); }      // scroll and +/- set the morph map's level
  await waitContoured(r.map, 1500, r.version);
  return true;
}
// a morph map on screen (also one made before this page was loaded)
const morphMapShown = () => [...S.maps.values()].some((m) => m.info.kin === "morph" && m.info.visible);
function morphEnd() {
  MORPH.shown = false;
  MORPH.key = null;
  return cmd("kinetic_morph_off").catch(() => {});
}
function morphTo(pos) {           // latest wins: while one frame is made, only the newest request waits
  MORPH.want = [pos];
  if (MORPH.busy) return;
  (async () => {
    MORPH.busy = true;
    while (MORPH.want) { const w = MORPH.want; MORPH.want = null; try { await frameAt(...w); } catch {} }
    MORPH.busy = false;
  })();
}
function waitContoured(id, ms, version = null) {   // until that map's contour (of this version) for the current view is drawn
  return new Promise((res) => {
    const t0 = performance.now();
    const tick = () => {
      const m = S.maps.get(id);
      const done = m && m.lastLevel === m.info.level_sigma && m.lastCenter && m.lastCenter.distanceTo(S.center) < 0.5 &&
        (version == null || (m.contouredVersion ?? -1) >= version);
      if (!m || done || performance.now() - t0 > ms) res(); else setTimeout(tick, 25);
    };
    tick();
  });
}
const MORPH_FRAMES = 8, STEP_MS = 900;
async function morphStep(d) {
  const st = KIN.st, n = st.series.length;
  const i = st.index ?? 0, j = (i + d + n) % n;
  const shown = MORPH.shown || morphMapShown();
  if (!shown || (d > 0 && j < i) || (d < 0 && j > i)) {    // nothing shown yet, or a wrap: jump
    const to = shown ? j : i;
    await kinGo({ index: to, show: false });
    await frameAt(to);
    return;
  }
  const t0 = performance.now(), dt = STEP_MS / MORPH_FRAMES;
  for (let k = 1; k <= MORPH_FRAMES; k++) {
    await frameAt(i + d * k / MORPH_FRAMES);
    const wait = t0 + k * dt - performance.now();
    if (wait > 0) await sleep(wait);                   // a steady clock; a slow frame is shown when it is ready
  }
  await kinGo({ index: j, show: false });
}
async function kinStep(d) {
  const st = KIN.st;
  if (!st?.series.length) return;
  if (MORPH.on) {
    if (MORPH.stepping) return;
    MORPH.stepping = true;
    try { await morphStep(d); } finally { MORPH.stepping = false; }
    return;
  }
  const shown = st.series.some((x) => S.maps.get(x.map)?.info.visible);
  const n = st.series.length, i = shown ? ((st.index ?? 0) + d + n) % n : (st.index ?? 0);   // from nothing shown: the current delay
  await kinGo({ index: i });
}
async function kinPlay(on) {
  KIN.playing = on ?? !KIN.playing;
  for (const b of [$("#kin-play"), $("#btn-kin-play")]) { b.setAttribute("aria-pressed", String(KIN.playing)); b.textContent = KIN.playing ? "Pause" : "Play"; }
  while (KIN.playing) {
    if (MORPH.on) await kinStep(1);       // a morph step takes its own time
    else { await kinStep(1); await sleep(STEP_MS); }
  }
}
let lastTrace = null;
async function kinTrace(args) {
  lastTrace = args;
  showSideTab("kinetic");
  status(`tracing ${args.atom || "point"} over ${KIN.st?.series.length || 0} maps…`);
  try {
    const r = await cmd("kinetic_trace", args);
    status(`trace ${r.label}: ${r.points.length} delays` + (r.fit ? `, ${r.fit.model} χ²/dof ${r.fit.chi2_per_dof.toFixed(2)}` : ""));
  } catch (e) { /* shown */ }
}
const PARAM_NAMES = { t0: "onset t0", width: "width w", tau: "τ", amplitude: "A", plateau: "C", t1: "t1" };
const SPECIES_COLORS = ["#4fd0ff", "#eb6834", "#1baf7a", "#c08bff", "#e6c229"];
// A small SVG plot against delay: layers of points (with error bars, hollow or highlighted) and lines; points with a
// key are clickable (pick(key)). Linear or log delay axis (log leaves out delays <= 0).
function svgPlot(box, o) {
  const W = Math.max(240, box.clientWidth || 320), H = o.height || 210, L = 44, R = 10, T = 12, B = 30;
  const logX = o.xlog ?? KIN.logX, xfmt = o.xfmt || fmtDelay;
  const keep = (x) => !logX || x > 0;
  const layers = o.layers.map((l) => ({ ...l, data: l.data.filter((d) => keep(d.x)) }));
  const xs = layers.flatMap((l) => l.data.map((d) => d.x));
  if (!xs.length) { box.innerHTML = `<div class="hint">nothing to plot${logX ? " on a log axis" : ""}</div>`; return; }
  const fx = logX ? (v) => Math.log10(v) : (v) => v;
  let x0 = Math.min(...xs.map(fx)), x1 = Math.max(...xs.map(fx));
  if (x0 === x1) { x0 -= 1; x1 += 1; }
  const pad = (x1 - x0) * 0.04; x0 -= pad; x1 += pad;
  const ys = layers.flatMap((l) => l.data.flatMap((d) => d.e ? [d.y - d.e, d.y + d.e] : [d.y])).concat(o.yInclude || []);
  let y0 = Math.min(...ys), y1 = Math.max(...ys);
  const yp = (y1 - y0) * 0.08 || 1; y0 -= yp; y1 += yp;
  const X = (v) => L + (fx(v) - x0) / (x1 - x0) * (W - L - R);
  const Y = (v) => T + (y1 - v) / (y1 - y0) * (H - T - B);
  const nice = (lo, hi, n) => {
    const step0 = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const step = [1, 2, 5, 10].map((m) => m * mag).find((st) => st >= step0);
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toPrecision(12));
    return out;
  };
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${escHtml(o.label || "plot")}">`;
  for (const v of nice(y0, y1, 4)) svg += `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="kp-grid"/><text x="${L - 4}" y="${Y(v) + 3}" class="kp-tick" text-anchor="end">${v}</text>`;
  const xt = logX ? nice(x0, x1, 4).filter((v) => Number.isInteger(v)).map((v) => Math.pow(10, v))
    : nice(x0, x1, 4).filter((v) => !o.xInt || Number.isInteger(v));
  for (const v of xt) {        // the outermost labels are anchored inside the plot so they are not cut off
    const x = X(v), anchor = x > W - R - 22 ? "end" : x < L + 22 ? "start" : "middle";
    svg += `<line x1="${x}" x2="${x}" y1="${H - B}" y2="${H - B + 4}" class="kp-axis"/><text x="${x}" y="${H - B + 15}" class="kp-tick" text-anchor="${anchor}">${xfmt(v)}</text>`;
  }
  if (y0 < 0 && y1 > 0) svg += `<line x1="${L}" x2="${W - R}" y1="${Y(0)}" y2="${Y(0)}" class="kp-zero"/>`;
  svg += `<line x1="${L}" x2="${L}" y1="${T}" y2="${H - B}" class="kp-axis"/><line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" class="kp-axis"/>`;
  svg += `<text x="${(L + W - R) / 2}" y="${H - 3}" class="kp-label" text-anchor="middle">${escHtml(o.xlabel || "delay")}${logX ? " (log)" : ""}</text>`;
  svg += `<text x="11" y="${(T + H - B) / 2}" class="kp-label" text-anchor="middle" transform="rotate(-90 11 ${(T + H - B) / 2})">${escHtml(o.ylabel || "")}</text>`;
  for (const l of layers) {
    if (l.kind === "line") {
      if (l.data.length > 1) svg += `<polyline fill="none" stroke="${l.color}" stroke-width="${l.width || 1.6}"${l.dash ? ` stroke-dasharray="${l.dash}"` : ""} points="${l.data.map((d) => `${X(d.x).toFixed(1)},${Y(d.y).toFixed(1)}`).join(" ")}"/>`;
      continue;
    }
    for (const d of l.data) {
      const x = X(d.x), r = d.on ? 4.5 : l.r || 3;
      svg += `<g class="kp-pt${d.on ? " on" : ""}"${d.key != null ? ` data-key="${d.key}"` : ""}><title>${escHtml(d.title || "")}</title>` +
        (d.e ? `<line x1="${x}" x2="${x}" y1="${Y(d.y - d.e)}" y2="${Y(d.y + d.e)}" stroke="${l.color}"/>` : "") +
        (l.square ? `<rect x="${x - r * 0.8}" y="${Y(d.y) - r * 0.8}" width="${r * 1.6}" height="${r * 1.6}" fill="${l.color}"/>`
          : `<circle cx="${x}" cy="${Y(d.y)}" r="${r}" fill="${d.hollow ? "none" : l.color}" stroke="${l.color}" stroke-width="1.4"/>`) + `</g>`;
    }
  }
  svg += `</svg>`;
  box.innerHTML = svg;
  if (o.pick) box.querySelectorAll(".kp-pt[data-key]").forEach((g) => g.addEventListener("click", () => o.pick(g.dataset.key)));
}
function renderKinPlot() {
  const box = $("#kin-plot"), res = $("#kin-fitres");
  const tr = KIN.st?.trace;
  if (!tr) { box.innerHTML = ""; res.textContent = ""; return; }
  if ($("#tab-kinetic").classList.contains("hidden")) return;
  const run = tr.source === "run";
  const curMap = KIN.st.index != null ? KIN.st.series[KIN.st.index]?.map : null;
  const cur = run ? KIN.st.run?.index : curMap;
  const layers = [{ kind: "points", color: "#4fd0ff", data: tr.points.map((p) => ({
    x: p.delay, y: p.value, e: p.error, hollow: run && !p.fitted, key: run ? p.run_index : p.map,
    on: run ? p.run_index === cur : p.map === cur,
    title: `${p.name} · ${fmtDelay(p.delay)}: ${p.value.toFixed(2)} ± ${p.error.toFixed(2)} SD` + (run ? ` · model ${p.model.toFixed(2)}${p.fitted ? "" : " (not in the fit)"}` : "") })) }];
  if (run) {
    const byExp = {};
    for (const p of tr.points) (byExp[p.experiment] ||= []).push(p);
    for (const ps of Object.values(byExp)) {
      ps.sort((a, b) => a.delay - b.delay);
      layers.push({ kind: "line", color: "#eb6834", width: 1.4, data: ps.map((p) => ({ x: p.delay, y: p.model })) });
      layers.push({ kind: "points", color: "#eb6834", square: true, r: 2.4, data: ps.map((p) => ({ x: p.delay, y: p.model, title: `model ${p.name}: ${p.model.toFixed(2)} SD` })) });
    }
  }
  if (tr.fit) layers.push({ kind: "line", color: "#e6c229", data: tr.fit.curve.t.map((t, i) => ({ x: t, y: tr.fit.curve.y[i] })) });
  svgPlot(box, { label: `Trace of ${tr.label} against delay`, ylabel: "noise SD", yInclude: [0], layers,
    pick: (key) => run ? cmd("kinetic_run_show", { index: +key }).catch(() => {})
      : (() => { const i = KIN.st.series.findIndex((s) => s.map === +key); if (i >= 0) kinGo({ index: i }); })() });
  const shown = tr.points.filter((p) => !KIN.logX || p.delay > 0).length;
  let txt = `${tr.label}, sphere r ${tr.radius} Å: ${tr.points.length} delays` + (run ? ` of run ${tr.run} (blue observed, orange model)` : "") +
    (shown < tr.points.length ? ` (${tr.points.length - shown} at delay ≤ 0 not on the log axis)` : "");
  if (tr.fit) {
    const f = tr.fit;
    const ps = Object.entries(f.params).filter(([, v]) => !v.fixed).map(([k, v]) => {
      const time = ["t0", "width", "tau"].includes(k);
      const fv = (x) => time ? fmtDelay(x) : x.toFixed(2);
      return `${PARAM_NAMES[k] || k} ${fv(v.value)} (${fv(v.low)} to ${fv(v.high)})${v.at_grid_edge ? " at the edge of the search" : ""}`;
    });
    txt += `\nfit ${f.formula}${run ? ` to the ${tr.fit_experiment} points (hollow: not fitted)` : ""}, ranges ≈1σ:\n${ps.join("\n")}\nχ²/dof ${f.chi2_per_dof.toFixed(2)} (${f.n} points)`;
  } else if (tr.fit_error) txt += `\nno fit: ${tr.fit_error}`;
  res.textContent = txt;
}
function renderRun() {
  const st = KIN.st, run = st?.run;
  $("#kin-run").classList.toggle("hidden", !run);
  $("#kin-run-close").classList.toggle("hidden", !run);
  $("#kin-src-row").classList.toggle("hidden", !(run && st.series.length));
  $("#kin-src").value = st?.trace_source || "series";
  $("#kin-run-name").textContent = run ? run.name : "";
  for (const m of S.maps.values()) m.uis = (m.uis || []).filter((u) => u.owner !== "run");
  const rm = $("#kin-run-map");
  rm.innerHTML = "";
  if (!run) { $("#kin-pop").innerHTML = ""; return; }
  const runMap = run.map != null ? S.maps.get(run.map) : null;     // the run's map, with the Maps list's controls
  if (runMap) rm.appendChild(mapItem(run.map, runMap, "run"));
  const pct = (v) => `${(100 * v).toFixed(1)} %`;
  $("#kin-run-sum").textContent = `${run.scheme || run.species.join(", ")} · ` +
    Object.entries(run.tau_ps).map(([k, v]) => `τ ${k} ${fmtDelay(v)}`).join(", ") +
    ` · activation ${Object.entries(run.activation).map(([k, v]) => `${k} ${pct(v)}`).join(", ")}` + (run.round ? ` · ${run.round}` : "") +
    ` · maps ${run.weight === "none" ? "unweighted" : "W_InVa"}`;
  const sel = $("#kin-run-key");
  sel.innerHTML = run.keys.map((q, i) => `<option value="${i}">${escHtml(q.label)} · ${escHtml(q.key)}</option>`).join("");
  sel.value = String(run.index);
  document.querySelectorAll("#kin-run-view button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === run.view)));
  const q = run.keys[run.index];
  if (q) {
    const names = ["dark", ...run.species];
    const ex = (v) => v == null ? "–" : v.toFixed(2);
    $("#kin-run-cur").textContent = `${q.key} (${q.experiment}), ${q.label}: ` + q.fractions.map((v, i) => `${names[i] || i} ${pct(v)}`).join(" · ") +
      `\nexplained: ${ex(q.explained.work)} work, ${ex(q.explained.free)} free (χ² drop by the model over the signal above noise)`;
  }
  // populations of every species against delay
  const layers = [];
  run.species.forEach((sp, j) => {
    const color = SPECIES_COLORS[j % SPECIES_COLORS.length];
    const byExp = {};
    run.keys.forEach((q, i) => { if (q.delay != null) (byExp[q.experiment] ||= []).push({ q, i }); });
    for (const ps of Object.values(byExp)) {
      ps.sort((a, b) => a.q.delay - b.q.delay);
      layers.push({ kind: "line", color, width: 1.2, data: ps.map(({ q }) => ({ x: q.delay, y: 100 * q.fractions[j + 1] })) });
      layers.push({ kind: "points", color, data: ps.map(({ q, i }) => ({ x: q.delay, y: 100 * q.fractions[j + 1], key: i, on: i === run.index,
        title: `${sp} at ${q.label} (${q.key}): ${pct(q.fractions[j + 1])}` })) });
    }
  });
  if ($("#tab-kinetic").classList.contains("hidden")) return;
  svgPlot($("#kin-pop"), { label: "Populations of the run's species against delay", ylabel: "% of cells", height: 150, yInclude: [0], layers,
    pick: (key) => cmd("kinetic_run_show", { index: +key }).catch(() => {}) });
  const legend = run.species.map((sp, j) => `<span style="color:${SPECIES_COLORS[j % SPECIES_COLORS.length]}">● ${escHtml(sp)}</span>`).join(" ");
  $("#kin-pop").insertAdjacentHTML("beforeend", `<div class="hint">${legend} · click a point to show that data set</div>`);
}
// SVD tab: settings, singular values against the noise reference, time courses and component maps
function renderSvd() {
  const st = KIN.st;
  if (!st) return;
  const run = st.run, src = $("#svd-source");
  for (const o of src.options) o.disabled = o.value !== "series" && !run;
  if (src.selectedOptions[0]?.disabled) src.value = "series";
  const runSrc = src.value !== "series";
  $("#svd-exp-row").classList.toggle("hidden", !runSrc);
  if (run) {
    const exps = [...new Set(run.keys.map((q) => q.experiment))];
    const sel = $("#svd-exp"), prev = sel.value;
    sel.innerHTML = `<option value="">all</option>` + exps.map((e) => `<option value="${escHtml(e)}">${escHtml(e)}</option>`).join("");
    sel.value = prev && (prev === "" || exps.includes(prev)) ? prev : (exps.includes("scan") ? "scan" : "");
  }
  const sv = st.svd;
  document.querySelectorAll("#tab-svd .svd-out").forEach((h) => h.classList.toggle("hidden", !sv));
  if (!sv) { for (const id of ["#svd-sum", "#svd-scree", "#svd-courses", "#svd-comps"]) $(id).innerHTML = ""; return; }
  const where = sv.region ? `${sv.region.points} grid points within ${sv.region.radius} Å of ${sv.region.atoms.join(", ")}` : `whole cell, ${sv.n_points} reflections`;
  $("#svd-sum").textContent = `${sv.label}: ${sv.n_maps} maps, ${where}.\n${sv.above} component${sv.above === 1 ? "" : "s"} above the noise. ` +
    `Noise reference: the same SVD of simulated errors from the maps' sigmas (shared dark included), scaled by ${sv.noise_scale.toFixed(2)} ` +
    `so that its trailing half matches the data (sigmas ${sv.noise_scale > 1.05 ? "too small" : sv.noise_scale < 0.95 ? "too large" : "about right"}); ` +
    `a component counts when it exceeds that reference by more than the noise-like tail does (×${sv.threshold.toFixed(2)}).`;
  if ($("#tab-svd").classList.contains("hidden")) return;
  const idx = sv.s.map((v, i) => i + 1);
  svgPlot($("#svd-scree"), { label: "Singular values against component", xlog: false, xfmt: (v) => String(v), xInt: true, xlabel: "component",
    ylabel: "singular value", height: 170, yInclude: [0], layers: [
      { kind: "line", color: "#8a909b", dash: "4 3", width: 1.2, data: sv.noise_s.map((v, i) => ({ x: i + 1, y: v * sv.noise_scale })) },
      { kind: "line", color: "#8a909b", dash: "1 3", width: 1.2, data: sv.noise_s.map((v, i) => ({ x: i + 1, y: v })) },
      { kind: "points", color: "#4fd0ff", data: sv.s.map((v, i) => ({ x: i + 1, y: v, hollow: i >= sv.above, key: i + 1,
        title: `C${i + 1}: ${v.toFixed(0)} (noise ${(sv.noise_s[i] * sv.noise_scale).toFixed(0)}), ${(100 * sv.share[i]).toFixed(1)} % of the power` })) }],
    pick: (k) => cmd("kinetic_svd_map", { component: +k }).catch(() => {}) });
  $("#svd-scree").insertAdjacentHTML("beforeend", `<div class="hint">● above the noise · dashed: noise reference (scaled) · dotted: from the sigmas as given · click a point for its map</div>`);
  const n = Math.min(sv.courses.length, Math.max(2, Math.min(4, sv.above + 1)));
  const pts = sv.delays.map((d, j) => ({ d, j })).filter(({ d }) => d != null).sort((a, b) => a.d - b.d);
  const layers = [];
  for (let k = 0; k < n; k++) {
    const color = SPECIES_COLORS[k % SPECIES_COLORS.length];
    layers.push({ kind: "line", color, width: 1.2, data: pts.map(({ d, j }) => ({ x: d, y: sv.courses[k][j] })) });
    layers.push({ kind: "points", color, r: 2.6, data: pts.map(({ d, j }) => ({ x: d, y: sv.courses[k][j], title: `C${k + 1} · ${sv.names[j]} (${fmtDelay(d)}): ${sv.courses[k][j].toFixed(0)}` })) });
  }
  svgPlot($("#svd-courses"), { label: "Time courses of the SVD components", ylabel: "projection", height: 190, yInclude: [0], layers });
  $("#svd-courses").insertAdjacentHTML("beforeend", `<div class="hint">${Array.from({ length: n }, (_, k) => `<span style="color:${SPECIES_COLORS[k % SPECIES_COLORS.length]}">● C${k + 1}</span>`).join(" ")} · log axis: Kinetic tab</div>`);
  const comps = $("#svd-comps");
  comps.innerHTML = "";
  for (const m of S.maps.values()) m.uis = (m.uis || []).filter((u) => u.owner !== "svd");
  for (let k = 0; k < Math.min(sv.s.length, Math.max(sv.above + 2, 4)); k++) {
    const head = document.createElement("div");
    head.className = "hint svd-comp";
    head.innerHTML = `<b style="color:${SPECIES_COLORS[k % SPECIES_COLORS.length]}">C${k + 1}</b> · ${sv.s[k].toFixed(0)} ` +
      `(${(sv.s[k] / (sv.noise_s[k] * sv.noise_scale)).toFixed(2)}× noise) · ${(100 * sv.share[k]).toFixed(1)} % of the power${k < sv.above ? "" : " · at the noise level"}`;
    comps.appendChild(head);
    const id = sv.maps?.[String(k + 1)], m = id != null ? S.maps.get(id) : null;
    if (m) { comps.appendChild(mapItem(id, m, "svd")); continue; }
    const row = document.createElement("div");      // no map yet: ticking it makes it
    row.className = "item";
    row.innerHTML = `<input type="checkbox" title="make and show this component's map"><span class="name hint">map not made yet: tick to make it (the maps combined with this component's weights, in noise SD)</span>`;
    row.querySelector("input").onchange = () => cmd("kinetic_svd_map", { component: k + 1 }).catch(() => {});
    comps.appendChild(row);
  }
}
$("#svd-source").onchange = renderSvd;
$("#svd-run").onclick = async () => {
  const args = { source: $("#svd-source").value };
  if (args.source !== "series" && $("#svd-exp").value) args.experiment = $("#svd-exp").value;
  if ($("#svd-tmin").value.trim()) args.t_min = $("#svd-tmin").value.trim();
  if ($("#svd-tmax").value.trim()) args.t_max = $("#svd-tmax").value.trim();
  if ($("#svd-region").checked) {
    const atoms = selSpecs();
    if (!atoms.length) { $("#svd-msg").textContent = "label atoms first (click them in the view)"; return; }
    args.atoms = atoms; args.radius = +$("#svd-radius").value || 2;
  }
  $("#svd-msg").textContent = "computing…";
  try { await cmd("kinetic_svd", args); $("#svd-msg").textContent = ""; } catch (e) { $("#svd-msg").textContent = e.message; }
};
$("#btn-kin-svd").onclick = () => showSideTab("svd");

// ------------------------------------------------------------------- analysis
// The Analysis tab (as Fiji's ROI Manager, Set Measurements, Multi Measure, Results and Macro Recorder): sites,
// measurements over the delays, an index of results with versions, and the recorder. Server: analysis.py.
const ANA = { st: null, lastCount: 0 };
const ANA_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#c03ea8", "#e0a21a", "#6b5bd6", "#d6402a", "#1a9fb0", "#7a8a2a", "#8a8985"];
const ANA_Q = { mean: "mean", integral: "integral", min: "min", max: "max", pos: "+ integral", neg: "− integral" };
function setAnalysis(st) {
  const n = st.results.length;
  if (ANA.st && n > ANA.lastCount && $("#tab-ana").classList.contains("hidden")) $("#tabs [data-tab=ana]").classList.add("pulse");
  ANA.lastCount = n;
  ANA.st = st;
  renderAnalysis();
}
function renderAnalysis() {
  const st = ANA.st;
  if (!st) return;
  // sites
  const sb = $("#ana-sites");
  sb.innerHTML = st.sites.length ? "" : `<div class="hint">No sites: label atoms in the view, then Add selection (or Add each atom).</div>`;
  for (const site of st.sites) {
    const row = document.createElement("div");
    row.className = "item";
    row.innerHTML = `<input type="checkbox" ${site.use !== false ? "checked" : ""} title="measured"><input class="ana-site-name" spellcheck="false" style="flex:1">` +
      `<span class="hint">${site.atoms.length ? `${site.atoms.length} atom${site.atoms.length > 1 ? "s" : ""}` : "point"}, r</span>` +
      `<input type="number" step="0.1" min="0.1" style="width:46px" title="radius (Å)">` +
      `<button title="Centre on it and label its atoms">show</button><button title="Remove">×</button>`;
    const [use, nm, rad] = row.querySelectorAll("input");
    const [show, del] = row.querySelectorAll("button");
    nm.value = site.name; rad.value = site.radius;
    nm.title = site.atoms.join(", ") || JSON.stringify(site.xyz);
    use.onchange = () => cmd("analysis_site_set", { site: String(site.id), use: use.checked });
    nm.onchange = () => cmd("analysis_site_set", { site: String(site.id), name: nm.value });
    rad.onchange = () => +rad.value > 0 && cmd("analysis_site_set", { site: String(site.id), radius: +rad.value });
    show.onclick = () => cmd("analysis_site_show", { site: String(site.id) });
    del.onclick = () => cmd("analysis_site_remove", { sites: [String(site.id)] });
    sb.appendChild(row);
  }
  if (document.activeElement !== $("#ana-radius")) $("#ana-radius").value = KIN.st?.radius ?? 0.6;
  // measure settings
  const qb = $("#ana-q");
  qb.innerHTML = Object.entries(ANA_Q).map(([k, t]) => `<label><input type="checkbox" data-q="${k}" ${st.quantities.includes(k) ? "checked" : ""}> ${t}</label>`).join("");
  qb.querySelectorAll("input").forEach((i) => (i.onchange = () => cmd("analysis_options", { quantities: [...qb.querySelectorAll("input:checked")].map((x) => x.dataset.q) })));
  $("#ana-src").value = st.source; $("#ana-fit").value = st.fit;
  $("#ana-src").querySelector("option[value=run]").disabled = !KIN.st?.run;
  // results index
  const rb = $("#ana-results");
  rb.innerHTML = st.results.length ? "" : `<div class="hint">No results yet: Measure, the Decomp tab or Claude make them.</div>`;
  for (const r of st.results) {
    const row = document.createElement("div");
    row.className = "item ana-res" + (st.open?.id === r.id ? " ana-cur" : "");
    row.innerHTML = `<span class="ana-starmark">${r.star ? "★" : ""}</span><span class="name"></span>` +
      `<span class="hint">${r.kind} · v${r.current}${r.versions > 1 ? `/${r.versions}` : ""} · ${r.rows}×${r.columns} · ${escHtml(r.by || "")}</span>`;
    row.querySelector(".name").textContent = `${r.id}: ${r.name}`;
    row.title = `made ${r.created || ""} by ${r.by || ""}`;
    row.onclick = () => cmd("analysis_set", { result: String(r.id), open: true });
    rb.appendChild(row);
  }
  // recorder
  $("#ana-rec").innerHTML = st.recorder.slice(-40).reverse().map((e) => `<div class="ana-rec-row"><span class="hint">${escHtml(e.time.slice(11))} ${escHtml(e.by)}</span> <code>${escHtml(e.command)}</code> <span class="hint">${escHtml(JSON.stringify(Object.fromEntries(Object.entries(e.args || {}).filter(([, v]) => v != null))).slice(0, 160))}</span></div>`).join("")
    || `<div class="hint">Nothing recorded yet.</div>`;
  renderAnaOpen();
}
function anaSeries(ver) {
  const cols = ver.columns, p = ver.plot || {}, xi = cols.indexOf(p.x || cols[0]);
  return (p.y || []).filter((c) => cols.includes(c)).map((c, k) => {
    const yi = cols.indexOf(c), ec = (p.err || {})[c], ei = ec ? cols.indexOf(ec) : -1;
    const pts = ver.rows.map((r) => ({ x: r[xi], y: r[yi], e: ei >= 0 ? r[ei] : null, name: r[1] }))
      .filter((q) => typeof q.x === "number" && typeof q.y === "number" && Number.isFinite(q.x) && Number.isFinite(q.y));
    return { label: c, color: ANA_COLORS[k % ANA_COLORS.length], pts, curve: (p.curves || {})[c], model: c.endsWith(":model") };
  });
}
function renderAnaOpen() {
  const r = ANA.st?.open, box = $("#ana-open");
  box.classList.toggle("hidden", !r);
  if (!r) return;
  const ver = r.version, p = ver.plot || {}, o = p.options || {};
  if (document.activeElement !== $("#ana-name")) $("#ana-name").value = r.name;
  $("#ana-ver").innerHTML = r.version_list.map((v) => `<option value="${v.v}">v${v.v} · ${escHtml(v.by || "")} · ${escHtml((v.created || "").slice(5, 16))}</option>`).join("");
  $("#ana-ver").value = String(ver.v);
  $("#ana-star").textContent = r.star ? "★" : "☆";
  const args = Object.entries((ver.command || {}).args || {}).filter(([, v]) => v != null).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ");
  $("#ana-meta").textContent = `${r.kind} · v${ver.v} made ${ver.created || ""} by ${ver.by || ""}` + (ver.command ? ` · ${ver.command.name}(${args})` : "");
  if (document.activeElement !== $("#ana-note")) $("#ana-note").value = ver.note || "";
  const xs = $("#ana-x");
  xs.innerHTML = ver.columns.map((c) => `<option>${escHtml(c)}</option>`).join("");
  xs.value = p.x || ver.columns[0];
  const logX = o.xlog ?? KIN.logX;
  $("#ana-log").checked = !!logX; $("#ana-norm").checked = !!o.normalize; $("#ana-err").checked = o.errors !== false; $("#ana-fits").checked = o.fits !== false;
  // y columns: the numeric ones (error columns are shown as error bars of theirs)
  const numeric = ver.columns.filter((c, i) => c !== xs.value && ver.rows.some((row) => typeof row[i] === "number") && !c.endsWith(":mean_err"));
  $("#ana-ycols").innerHTML = numeric.map((c) => `<label title="${escHtml((ver.units || {})[c] || "")}"><input type="checkbox" data-c="${escHtml(c)}" ${(p.y || []).includes(c) ? "checked" : ""}> ${escHtml(c)}</label>`).join("");
  $("#ana-ycols").querySelectorAll("input").forEach((i) => (i.onchange = () => {
    const y = [...$("#ana-ycols").querySelectorAll("input:checked")].map((x) => x.dataset.c);
    const err = Object.fromEntries(y.filter((c) => c.endsWith(":mean") && ver.columns.includes(c + "_err")).map((c) => [c, c + "_err"]));
    cmd("analysis_set", { result: String(r.id), y, err });
  }));
  $("#ana-summary").textContent = (ver.summary || {}).text || "";
  // the plot
  if (!$("#tab-ana").classList.contains("hidden")) {
    const layers = [];
    for (const s of anaSeries(ver)) {
      const src = s.curve ? s.curve.y : s.pts.map((q) => q.y);
      const f = o.normalize ? (Math.max(0, ...src.filter(Number.isFinite).map(Math.abs)) || 1) : 1;
      const data = s.pts.map((q) => ({ x: q.x, y: q.y / f, e: o.errors !== false && q.e ? q.e / f : 0, title: `${s.label} · ${p.delay_axis ? fmtDelay(q.x) : q.x}${q.name ? ` (${q.name})` : ""}: ${(q.y / f).toFixed(3)}` }));
      if (s.model) layers.push({ kind: "line", color: s.color, dash: "4 3", width: 1.3, data });
      else layers.push({ kind: "points", color: s.color, r: 2.6, data });
      if (s.curve && o.fits !== false) layers.push({ kind: "line", color: s.color, width: 1.3, data: s.curve.x.map((x, i) => ({ x, y: s.curve.y[i] / f })) });
    }
    if (layers.length) svgPlot($("#ana-plot"), { label: r.name, xlog: logX, xfmt: p.delay_axis ? fmtDelay : (v) => String(+v.toPrecision(4)),
      xlabel: p.delay_axis ? "delay" : xs.value, ylabel: (o.normalize ? "normalised " : "") + (p.ylabel || ""), height: 250, yInclude: [0], layers });
    else $("#ana-plot").innerHTML = `<div class="hint">Tick columns below to plot them.</div>`;
    $("#ana-legend").innerHTML = anaSeries(ver).map((s) => `<span style="color:${s.color}">${s.model ? "- -" : "●"} ${escHtml(s.label)}</span>`).join("  ");
  }
  // the table (first 200 rows)
  const fmt = (v) => typeof v === "number" ? (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(3) : +v.toPrecision(5)) : (v ?? "");
  $("#ana-table").innerHTML = `<table><thead><tr>${ver.columns.map((c) => `<th title="${escHtml((ver.units || {})[c] || "")}">${escHtml(c)}</th>`).join("")}</tr></thead><tbody>` +
    ver.rows.slice(0, 200).map((row) => `<tr>${row.map((v) => `<td>${escHtml(fmt(v))}</td>`).join("")}</tr>`).join("") + `</tbody></table>` +
    (ver.rows.length > 200 ? `<div class="hint">${ver.rows.length - 200} more rows: Copy CSV</div>` : "");
}
const anaOpen = () => ANA.st?.open;
$("#ana-site-add").onclick = () => cmd("analysis_site_add", { radius: +$("#ana-radius").value || null }).catch(() => {});
$("#ana-site-each").onclick = () => cmd("analysis_site_add", { radius: +$("#ana-radius").value || null, each: true }).catch(() => {});
$("#ana-site-clear").onclick = () => ANA.st?.sites.length && confirm(`Remove all ${ANA.st.sites.length} sites?`) && cmd("analysis_site_remove", { sites: "all" });
$("#ana-src").onchange = (e) => cmd("analysis_options", { source: e.target.value });
$("#ana-fit").onchange = (e) => cmd("analysis_options", { fit: e.target.value });
$("#ana-measure").onclick = async () => {
  $("#ana-msg").textContent = "measuring…";
  try { const r = await cmd("analysis_measure"); $("#ana-msg").textContent = `result ${r.result}: ${r.rows} delays`; }
  catch (e) { $("#ana-msg").textContent = e.message; }
};
$("#ana-name").onchange = (e) => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), name: e.target.value });
$("#ana-name").addEventListener("keydown", (e) => { if (e.key === "Enter") e.target.blur(); });
$("#ana-ver").onchange = (e) => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), version: +e.target.value });
$("#ana-star").onclick = () => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), star: !anaOpen().star });
$("#ana-x").onchange = (e) => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), x: e.target.value });
for (const [id, key] of [["#ana-log", "xlog"], ["#ana-norm", "normalize"], ["#ana-err", "errors"], ["#ana-fits", "fits"]]) {
  $(id).onchange = (e) => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), [key]: e.target.checked });
}
$("#ana-note").onchange = (e) => anaOpen() && cmd("analysis_set", { result: String(anaOpen().id), note: e.target.value });
$("#ana-rerun").onclick = () => anaOpen() && cmd("analysis_rerun", { result: String(anaOpen().id), version: anaOpen().version.v }).catch(() => {});
$("#ana-rerun-edit").onclick = () => {
  const r = anaOpen();
  if (!r) return;
  const a = (r.version.command || {}).args || {};
  const keys = r.version.command?.name === "kinetic_svd" ? ["source", "t_min", "t_max", "radius", "experiment"] : ["fit", "t_min", "t_max", "quantities", "source", "scale"];
  promptPopup(`Rerun ${escHtml(r.name)} with`, keys.map((k) => ({ key: k, label: k, value: Array.isArray(a[k]) ? a[k].join(",") : (a[k] ?? "") })), (v) => {
    const args = {};
    for (const k of keys) {
      const was = Array.isArray(a[k]) ? a[k].join(",") : String(a[k] ?? "");
      if (v[k] !== was) args[k] = k === "quantities" ? v[k].split(",").map((x) => x.trim()).filter(Boolean) : k === "radius" ? +v[k] : (v[k] || null);
    }
    return cmd("analysis_rerun", { result: String(r.id), version: r.version.v, args });
  });
};
$("#ana-figure").onclick = async () => {
  const r = anaOpen();
  if (!r) return;
  try { const f = await cmd("analysis_figure", { result: String(r.id), version: r.version.v, xlog: r.version.plot?.options?.xlog ?? KIN.logX }); status(`figure saved: ${f.png} (+ .svg, .csv)`); }
  catch (e) { /* shown */ }
};
$("#ana-csv").onclick = async () => {
  const r = anaOpen();
  if (!r) return;
  const q = (v) => typeof v === "string" && /[",\n]/.test(v) ? `"${v.replace(/"/g, '""')}"` : (v ?? "");
  const lines = [r.version.columns.map(q).join(","), ...r.version.rows.map((row) => row.map(q).join(","))];
  try { await navigator.clipboard.writeText(lines.join("\n")); status(`copied ${r.version.rows.length} rows of ${r.name}`); } catch { status("could not copy to the clipboard"); }
};
$("#ana-del").onclick = () => {
  const r = anaOpen();
  if (!r) return;
  const what = r.versions > 1 ? `version ${r.version.v} of "${r.name}"` : `the result "${r.name}"`;
  if (confirm(`Delete ${what}?`)) cmd("analysis_remove", { result: String(r.id), version: r.versions > 1 ? r.version.v : null });
};
$("#ana-rec-copy").onclick = async () => {
  try { const t = await cmd("analysis_recorder", { script: true }); await navigator.clipboard.writeText(t); status("recorder copied as a script"); } catch { status("could not copy"); }
};
$("#kin-site-add").onclick = () => {
  const tr = KIN.st?.trace;
  if (!tr) { status("trace a site first"); return; }
  if (tr.source === "run" || !tr.label.includes("#")) cmd("analysis_site_add", { x: tr.xyz[0], y: tr.xyz[1], z: tr.xyz[2], radius: tr.radius, name: tr.label });
  else cmd("analysis_site_add", { atoms: [tr.label], radius: tr.radius });
};
document.querySelectorAll("#tab-ana details.decomp").forEach((det) => {
  const key = `moorlight.ana.${det.dataset.key}`;
  try { const v = localStorage.getItem(key); if (v) det.open = v === "open"; } catch {}
  det.addEventListener("toggle", () => { try { localStorage.setItem(key, det.open ? "open" : "closed"); } catch {} });
});
new ResizeObserver(() => renderAnaOpen()).observe($("#ana-plot"));
// Decomp tab: one expandable section per method; which ones are open is remembered per browser
document.querySelectorAll("#tab-svd details.decomp").forEach((det) => {
  const key = `moorlight.decomp.${det.dataset.key}`;
  try { const v = localStorage.getItem(key); if (v) det.open = v === "open"; } catch {}
  det.addEventListener("toggle", () => {
    try { localStorage.setItem(key, det.open ? "open" : "closed"); } catch {}
    if (det.open && det.dataset.key === "svd") renderSvd();
  });
});
new ResizeObserver(() => { renderKinPlot(); renderRun(); }).observe($("#kin-plot"));
new ResizeObserver(() => renderSvd()).observe($("#svd-scree"));
$("#kin-run-open").onclick = () => openDialog("run");
$("#btn-kin-run").onclick = () => openDialog("run");
$("#kin-run-close").onclick = () => cmd("kinetic_close_run");
$("#kin-run-key").onchange = (e) => cmd("kinetic_run_show", { index: +e.target.value }).catch(() => {});
$("#kin-run-prev").onclick = () => cmd("kinetic_run_show", { step: -1 }).catch(() => {});
$("#kin-run-next").onclick = () => cmd("kinetic_run_show", { step: 1 }).catch(() => {});
document.querySelectorAll("#kin-run-view button").forEach((b) => b.addEventListener("click", () => cmd("kinetic_run_show", { view: b.dataset.view }).catch(() => {})));
$("#kin-mix-new").onclick = () => curMix() ? mixCmd("mixture_set", { new_light: true }) : mixCmd("mixture_new", {});
$("#btn-mix-new").onclick = () => mixCmd("mixture_new", {});
$("#kin-mix-for").onchange = (e) => mixCmd("kinetic_group_set", { mixture: e.target.value });
document.querySelectorAll("#kin-ref-space button").forEach((b) => b.addEventListener("click", () => { REF.space = b.dataset.space; saveRef(); renderRefine(); }));
$("#kin-ref-subset").onchange = () => renderRefine();
$("#kin-ref-sub-on").onchange = () => renderRefine();
$("#kin-extrap").onclick = () => mixCmd("kinetic_extrapolate", { ...refDsArgs(), ...($("#kin-ext-light").value ? { light: +$("#kin-ext-light").value } : {}) },
  "Extrapolating (TorchRef: scaling the dark and light data and models)…");
$("#kin-ref-group").onchange = (e) => { REF.group = e.target.value; REF.ds = ""; saveRef(); renderRefine(); };
$("#kin-ref-ds").onchange = (e) => { REF.ds = e.target.value; saveRef(); renderRefine(); };
$("#kin-ref-mix").onchange = (e) => { const g = refGroup(); if (g) mixCmd("kinetic_group_set", { group: String(g.id), mixture: e.target.value }); };
$("#kin-ref-run").onclick = () => {
  const params = [["xyz", "#kin-ref-xyz"], ["b", "#kin-ref-b"], ["occupancy", "#kin-ref-occ"]].filter(([, id]) => $(id).checked && !$(id).disabled).map(([p]) => p);
  if (!params.length && !$("#kin-ref-alpha").checked) { status("Refine: tick xyz, B, occupancy or α"); return; }
  mixCmd("kinetic_refine", { space: REF.space, params: params.length ? params : ["xyz"], alpha: $("#kin-ref-alpha").checked && REF.space !== "real",
    subset: $("#kin-ref-sub-on").checked ? $("#kin-ref-subset").value : "all", radius: +$("#kin-ref-radius").value || 5, ...refArgs() },
    "Setting up the difference refinement…");
};
$("#kin-ref-accept").onclick = () => mixCmd("kinetic_refine_accept", {});
$("#kin-ref-reject").onclick = () => mixCmd("kinetic_refine_reject", {});
$("#kin-ref-stop").onclick = () => mixCmd("kinetic_refine_cancel", {});
$("#kin-group-new").onclick = () => mixCmd("kinetic_group_new", { name: `group ${(KIN.st?.groups || []).length + 1}` });
$("#kin-mix-phases").onclick = () => mixCmd("kinetic_update_phases", { source: "mixture" }, "Re-phasing the difference maps with the mixed model…");
$("#kin-mix-dark-phases").onclick = () => mixCmd("kinetic_update_phases", { source: "dark" });
$("#kin-mix-off").onclick = () => mixCmd("kinetic_mixture_off", {});
const refDsArgs = () => { const d = refDataset(); return { ...refArgs(), ...(d ? { dataset: String(d.id) } : {}) }; };
$("#kin-rm-obs").onclick = () => mixCmd("kinetic_view_show", { view: "observed", ...refDsArgs() });
$("#kin-rm-dcalc").onclick = () => mixCmd("kinetic_target_maps", { kinds: ["dcalc"], ...refDsArgs() }, "Δcalc of the mixed model…");
$("#kin-rm-res").onclick = () => mixCmd("kinetic_target_maps", { kinds: ["residual"], ...refDsArgs() }, "Residual of the mixed model…");
$("#kin-rm-fcalc").onclick = () => mixCmd("kinetic_target_maps", { kinds: ["fcalc"], ...refDsArgs() }, "Fcalc of the mixed model…");
$("#kin-src").onchange = async (e) => { await cmd("kinetic_options", { trace_source: e.target.value }); if (lastTrace) kinTrace(lastTrace); };
$("#kin-model").onchange = (e) => e.target.value && cmd("kinetic_options", { phase_model: +e.target.value });
$("#kin-weight").onchange = (e) => cmd("kinetic_options", { weight: e.target.value });
$("#kin-dmin").onchange = (e) => cmd("kinetic_options", { d_min: +e.target.value || 0 });
$("#kin-solvent").onchange = (e) => cmd("kinetic_options", { solvent: e.target.checked });
$("#kin-kappa").onchange = (e) => cmd("kinetic_options", { kappa: e.target.checked });
$("#kin-level").onchange = (e) => +e.target.value > 0 && cmd("kinetic_options", { level: +e.target.value });
$("#kin-scale").onchange = (e) => cmd("kinetic_options", { scale: e.target.value });
$("#kin-radius").onchange = (e) => +e.target.value > 0 && cmd("kinetic_options", { radius: +e.target.value });
$("#kin-fit").onchange = async (e) => { await cmd("kinetic_options", { fit: e.target.value }); if (lastTrace) kinTrace(lastTrace); };
$("#kin-log").onchange = (e) => { KIN.logX = e.target.checked; try { localStorage.setItem("moorlight.kinLog", KIN.logX ? "1" : "0"); } catch {} renderKinPlot(); renderRun(); };
$("#kin-retrace").onclick = () => lastTrace ? kinTrace(lastTrace) : status("trace a site first: Trace clicked atom, then click an atom");
$("#kin-csv").onclick = async () => {
  const tr = KIN.st?.trace;
  if (!tr) return;
  const lines = ["name,delay_ps,value_noise_sd,error_noise_sd", ...tr.points.map((p) => `${p.name},${p.delay},${p.value},${p.error}`)];
  try { await navigator.clipboard.writeText(lines.join("\n")); status(`copied ${tr.points.length} rows`); }
  catch { status("could not copy to the clipboard"); }
};
const kinCompute = () => cmd("kinetic_difference_maps").then(() => showSideTab("kinetic")).catch(() => {});
$("#kin-compute").onclick = kinCompute;
$("#btn-kin-compute").onclick = kinCompute;
$("#kin-cancel").onclick = () => cmd("kinetic_cancel");
$("#kin-clear").onclick = () => KIN.st?.datasets.length && confirm(`Remove all ${KIN.st.datasets.length} data sets and their difference maps?`) &&
  cmd("kinetic_remove_data", { datasets: "all" });
$("#kin-slider").addEventListener("input", (e) => {
  const v = +e.target.value, st = KIN.st;
  if (!MORPH.on || !st?.series.length) { kinGo({ index: Math.round(v) }); return; }
  KIN.scrubbing = true;
  morphTo(v);
});
$("#kin-slider").addEventListener("change", async (e) => {
  if (!MORPH.on) return;
  const j = Math.round(+e.target.value), st = KIN.st;
  e.target.value = String(j);
  KIN.scrubbing = false;
  await kinGo({ index: j, show: false });
  morphTo(j);                                        // the morph map stays, at the delay let go on
});
$("#kin-morph").checked = MORPH.on;
function smoothUI() {
  $("#kin-smooth-row").classList.toggle("hidden", !MORPH.on);
  $("#kin-kernel").value = SMOOTH.kernel;
  $("#kin-kw").value = SMOOTH.width;
  $("#kin-kaxis").value = SMOOTH.axis;
  const k = SMOOTH.kernel !== "linear";
  $("#kin-kw-label").classList.toggle("hidden", !k);
  $("#kin-kaxis").classList.toggle("hidden", !k);
  $("#kin-kw-label").firstChild.textContent = SMOOTH.kernel === "gaussian" ? "σ " : "half-width ";
}
function smoothChanged() {
  try { localStorage.setItem("moorlight.kinSmooth", JSON.stringify(SMOOTH)); } catch {}
  smoothUI();
  if (MORPH.on) { if (KIN.st?.index != null && KIN.st.series.length) morphTo(KIN.st.index); }
  else if (MORPH.shown) morphEnd();
  kinCurrentText();
}
$("#kin-morph").onchange = (e) => {
  MORPH.on = e.target.checked;
  try { localStorage.setItem("moorlight.kinMorph", MORPH.on ? "1" : "0"); } catch {}
  $("#kin-slider").step = MORPH.on ? "0.02" : "1";
  smoothChanged();
};
$("#kin-kernel").onchange = (e) => { SMOOTH.kernel = e.target.value; smoothChanged(); };
$("#kin-kw").onchange = (e) => { if (+e.target.value > 0) { SMOOTH.width = +e.target.value; smoothChanged(); } };
$("#kin-kaxis").onchange = (e) => { SMOOTH.axis = e.target.value; smoothChanged(); };
smoothUI();
$("#kin-slider").step = MORPH.on ? "0.02" : "1";
for (const [a, b] of [["#kin-prev", -1], ["#btn-kin-prev", -1], ["#kin-next", 1], ["#btn-kin-next", 1]]) $(a).onclick = () => kinStep(b);
$("#kin-play").onclick = () => kinPlay();
$("#btn-kin-play").onclick = () => kinPlay();
$("#btn-kin-panel").onclick = () => showSideTab("kinetic");
document.querySelectorAll(".btn-clear-labels").forEach((b) => b.addEventListener("click", clearAllLabels));
labelCountUI();
$("#btn-maps-hide").onclick = () => cmd("hide_maps").then(() => status("all maps hidden")).catch(() => {});
$("#kin-trace").onclick = () => setTool("trace");
$("#kin-add").onclick = () => openDialog("data");
// Kinetic tab: every section is a block that folds (its summary); which ones are open is remembered per browser
document.querySelectorAll("#tab-kinetic details.kin-block").forEach((det) => {
  const key = `moorlight.kin.${det.dataset.key}`;
  try { const v = localStorage.getItem(key); if (v) det.open = v === "open"; } catch {}
  det.addEventListener("toggle", () => {
    try { localStorage.setItem(key, det.open ? "open" : "closed"); } catch {}
    if (det.open && det.dataset.key === "trace") renderKinPlot();
    if (det.open && det.dataset.key === "run") renderRun();
  });
});
$("#kin-series-grp").onchange = (e) => cmd("kinetic_group_set", { group: e.target.value, current: true }).catch(() => {});
$("#btn-kin-add").onclick = () => openDialog("data");

// ------------------------------------------------------------------- start
async function init() {
  resize();
  const st = await fetch("/api/state").then((r) => r.json());
  for (const m of st.molecules) setMolecule(m);
  S.activeMol = st.active_mol;
  setMaps(st.maps, st.refinement_map);
  if (st.view?.center) S.center.set(...st.view.center);
  for (const l of st.log) { $("#log").textContent += l + "\n"; }
  for (const c of st.chat) chatAdd(c);
  $("#chat-bash").checked = !!st.chat_settings?.allow_bash;
  if (st.mixtures) S.mixtures = st.mixtures.mixtures || [];
  if (st.rsr_settings) setRsrSettings(st.rsr_settings);
  if (st.rsr) startRSR({ mol: st.rsr.mol, idx: st.rsr.idx });
  if (st.tour) renderTour(st.tour);
  if (st.slice) applySlice(st.slice);
  if (st.figure_preview) setPreview(true);
  S.figureDir = st.figure_dir || "";
  setQuickTools(st.ui?.quick_tools);
  applyRibbon(st.ui);
  renderMolList();
  if (st.kinetic) setKinetic(st.kinetic);
  if (st.analysis) setAnalysis(st.analysis);
  connect();
  setTimeout(pushView, 500);   // the server learns this tab's zoom, slab and rotation
  scheduleContour(true);
  render();
  new ResizeObserver(() => { resize(); redraw(); }).observe(vp);
}

// Panel toggle (last toolbar button, key \): the panel is always a column on the right of the view; only whether it is
// shown changes. It starts shown in landscape windows (wider than tall) and hidden in portrait ones; a choice made with
// the button is remembered per browser, separately for landscape and portrait.
const sidePortrait = matchMedia("(orientation: portrait)");
const sideKey = () => "moorlight.sidePanel." + (sidePortrait.matches ? "portrait" : "landscape");
function sidePanelShown() {
  let c = null;
  try { c = localStorage.getItem(sideKey()); } catch {}
  return c ? c === "shown" : !sidePortrait.matches;
}
function applySidePanel() {
  const shown = sidePanelShown(), btn = $("#side-toggle");
  document.body.classList.toggle("side-hidden", !shown);
  btn.innerHTML = shown ? "&raquo;" : "&laquo;";
  btn.title = shown ? "Hide the panel (\\)" : "Show the panel (\\)";
  btn.setAttribute("aria-expanded", String(shown));
}
function toggleSidePanel() {
  const show = !sidePanelShown();
  try { localStorage.setItem(sideKey(), show ? "shown" : "hidden"); } catch {}
  applySidePanel();
}
$("#side-toggle").onclick = toggleSidePanel;
sidePortrait.addEventListener("change", applySidePanel);
applySidePanel();

// Drag the splitter to resize the side panel; width is remembered per browser.
(function sidePanelSplitter() {
  const side = $("#side"), split = $("#splitter"), KEY = "moorlight.sideWidth";
  const setW = (w) => {
    w = Math.max(260, Math.min(w, window.innerWidth - 200));
    side.style.width = w + "px";
    return w;
  };
  try { const w = +localStorage.getItem(KEY); if (w) setW(w); } catch {}
  split.addEventListener("pointerdown", (e) => {
    e.preventDefault();
    split.setPointerCapture(e.pointerId);
    split.classList.add("dragging"); document.body.classList.add("col-resizing");
    const x0 = e.clientX, w0 = side.getBoundingClientRect().width;
    const move = (ev) => setW(w0 + x0 - ev.clientX);
    const up = () => {
      split.removeEventListener("pointermove", move);
      split.classList.remove("dragging"); document.body.classList.remove("col-resizing");
      try { localStorage.setItem(KEY, Math.round(side.getBoundingClientRect().width)); } catch {}
    };
    split.addEventListener("pointermove", move);
    split.addEventListener("pointerup", up, { once: true });
    split.addEventListener("pointercancel", up, { once: true });
  });
  split.addEventListener("dblclick", () => {
    side.style.width = "";
    try { localStorage.removeItem(KEY); } catch {}
  });
})();
init();
