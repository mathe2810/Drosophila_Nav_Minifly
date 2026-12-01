// Fly Brain Live: 3D view of the spiking connectome streamed by brainviz.py
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const $ = (id) => document.getElementById(id);
const L = await (await fetch("/layout.json")).json();
$("name").textContent = L.name;
const N = L.n;

// ------------------------------------------------------------------ renderer / scene
const canvas = $("scene");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x05070b);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 100);
camera.position.set(1.8, 1.2, 7.4);
const controls = new OrbitControls(camera, canvas);
controls.target.set(0, -0.45, 0);
controls.enableDamping = true;
controls.autoRotate = true;
controls.autoRotateSpeed = 0.6;
const composer = new EffectComposer(renderer);
composer.addPass(new RenderPass(scene, camera));
const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.35, 0.4, 0.45);
composer.addPass(bloom);
composer.addPass(new OutputPass());
let glow = true;

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  composer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener("resize", resize);
resize();

// ------------------------------------------------------------------ anatomy shells
function shell(center, radii, color, opacity, wire = false) {
  const geo = new THREE.SphereGeometry(1, 40, 20);
  const mat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false, wireframe: wire,
    blending: THREE.AdditiveBlending, side: THREE.DoubleSide });
  const m = new THREE.Mesh(geo, mat);
  m.position.set(...center);
  m.scale.set(...radii);
  scene.add(m);
  return m;
}
const C = L.central;
shell(C.center, C.radii, 0x2a4a6a, 0.025);
shell(C.center, C.radii, 0x4cc9f0, 0.012, true);
for (const sx of [-1, 1]) {
  shell([1.95 * sx, 0.05, 0], [0.78, 1.02, 0.68], 0x2a4a6a, 0.022);
  shell([1.95 * sx, 0.05, 0], [0.78, 1.02, 0.68], 0x4cc9f0, 0.01, true);
}
shell([0, -2.35, -0.45], [0.55, 0.95, 0.4], 0x6a2a4a, 0.025);
shell([0, -2.35, -0.45], [0.55, 0.95, 0.4], 0xff8fb8, 0.01, true);
{ // neck connective
  const g = new THREE.CylinderGeometry(0.16, 0.2, 0.75, 20, 1, true);
  const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ color: 0xff8fb8, transparent: true, opacity: 0.05, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide }));
  m.position.set(0, -1.15, -0.2);
  m.rotation.x = 0.45;
  scene.add(m);
}
const regionMeshes = L.regions.map((r) => {
  const m = shell(r.center, r.radii, new THREE.Color(r.color), 0.03);
  return { ...r, mesh: m, rate: 0, members: [] };
});

// ------------------------------------------------------------------ neurons
const pos = new Float32Array(L.pos);
const ROLE_RGB = [[0.78, 0.8, 0.84], [0.3, 0.79, 0.94], [0.22, 1.0, 0.53]];
const col = new Float32Array(N * 3), big = new Float32Array(N), act = new Float32Array(N);
const typeName = (i) => L.types[L.type[i]];
for (let i = 0; i < N; i++) {
  let c = ROLE_RGB[L.role[i]];
  if (typeName(i) === "DNp01") c = [1.0, 0.3, 0.55];
  col.set(c, i * 3);
  big[i] = L.role[i] === 2 ? 2.0 : 1.0;
}
const nGeo = new THREE.BufferGeometry();
nGeo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
nGeo.setAttribute("col", new THREE.BufferAttribute(col, 3));
nGeo.setAttribute("big", new THREE.BufferAttribute(big, 1));
const actAttr = new THREE.BufferAttribute(act, 1);
actAttr.setUsage(THREE.DynamicDrawUsage);
nGeo.setAttribute("act", actAttr);
const nMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  uniforms: { scale: { value: 1 }, gain: { value: 0.45 } },
  vertexShader: `
    attribute vec3 col; attribute float big; attribute float act;
    varying vec3 vCol; varying float vAct;
    uniform float scale;
    void main() {
      vCol = col; vAct = act;
      vec4 mv = modelViewMatrix * vec4(position, 1.0);
      gl_PointSize = (4.5 + 12.0 * act) * big * scale * (6.0 / -mv.z);
      gl_Position = projectionMatrix * mv;
    }`,
  fragmentShader: `
    varying vec3 vCol; varying float vAct;
    uniform float gain;
    void main() {
      vec2 d = gl_PointCoord - 0.5;
      float r = length(d);
      if (r > 0.5) discard;
      float core = smoothstep(0.5, 0.0, r);
      float a = core * (0.22 + 0.78 * vAct);
      gl_FragColor = vec4(vCol * (0.3 + 1.4 * vAct) * gain, a * min(1.0, 0.4 + gain));
    }`,
});
const points = new THREE.Points(nGeo, nMat);
scene.add(points);

// ------------------------------------------------------------------ synapses
const E = L.pre.length;
const ePos = new Float32Array(E * 6), eCol = new Float32Array(E * 6), eBase = new Float32Array(E * 3), eW = new Float32Array(E);
for (let e = 0; e < E; e++) {
  const a = L.pre[e], b = L.post[e];
  ePos.set(pos.subarray(a * 3, a * 3 + 3), e * 6);
  ePos.set(pos.subarray(b * 3, b * 3 + 3), e * 6 + 3);
  const exc = L.w[e] > 0;
  eBase.set(exc ? [0.22, 1.0, 0.53] : [1.0, 0.3, 0.55], e * 3);
  eW[e] = Math.min(1, Math.abs(L.w[e]) / 12);
}
const eGeo = new THREE.BufferGeometry();
eGeo.setAttribute("position", new THREE.BufferAttribute(ePos, 3));
const eColAttr = new THREE.BufferAttribute(eCol, 3);
eColAttr.setUsage(THREE.DynamicDrawUsage);
eGeo.setAttribute("color", eColAttr);
const edges = new THREE.LineSegments(eGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
scene.add(edges);

// descending-neuron axons: soma -> neck -> VNC
const dnIdx = [];
for (let i = 0; i < N; i++) if (L.dn_types.includes(typeName(i))) dnIdx.push(i);
const aPos = new Float32Array(dnIdx.length * 12), aCol = new Float32Array(dnIdx.length * 12);
dnIdx.forEach((i, k) => {
  const x = pos[i * 3], y = pos[i * 3 + 1], z = pos[i * 3 + 2];
  const neck = [x * 0.35, -1.25, -0.25], end = [x * 0.6, -2.3 - 0.4 * Math.abs(Math.sin(i)), -0.45];
  aPos.set([x, y, z, ...neck, ...neck, ...end], k * 12);
});
const aGeo = new THREE.BufferGeometry();
aGeo.setAttribute("position", new THREE.BufferAttribute(aPos, 3));
const aColAttr = new THREE.BufferAttribute(aCol, 3);
aColAttr.setUsage(THREE.DynamicDrawUsage);
aGeo.setAttribute("color", aColAttr);
scene.add(new THREE.LineSegments(aGeo, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending })));

// region membership (for region activity)
const regKey = (i) => L.region_names[L.region[i]] + "|" + (["L", "R", ""][L.side[i]]);
const regByKey = {};
for (const r of regionMeshes) regByKey[r.key + "|" + r.side] = r;
for (let i = 0; i < N; i++) {
  const r = regByKey[regKey(i)] || regByKey[L.region_names[L.region[i]] + "|"];
  if (r) r.members.push(i);
}

// ------------------------------------------------------------------ labels
const labelBox = $("labels");
const labels = regionMeshes.filter((r) => r.side !== "R").map((r) => {
  const d = document.createElement("div");
  d.className = "lab";
  d.textContent = r.side === "L" ? r.label.replace(/ L$/, "") : r.label;
  labelBox.appendChild(d);
  return { r, d };
});
for (const [txt, p] of [["GAUCHE", [-2.0, 1.35, 0]], ["DROITE", [2.0, 1.35, 0]]]) {
  const d = document.createElement("div");
  d.className = "lab"; d.style.color = "rgba(138,152,168,.8)"; d.textContent = txt;
  labelBox.appendChild(d);
  labels.push({ r: { center: p }, d });
}
let showLabels = true;
const v3 = new THREE.Vector3();
function placeLabels() {
  for (const { r, d } of labels) {
    v3.set(...r.center);
    if (r.radii) v3.y += r.radii[1] + 0.12;
    v3.project(camera);
    const vis = showLabels && v3.z < 1;
    d.style.display = vis ? "block" : "none";
    if (vis) { d.style.left = ((v3.x + 1) / 2) * innerWidth + "px"; d.style.top = ((1 - v3.y) / 2) * innerHeight + "px"; }
  }
}

// ------------------------------------------------------------------ side panel
const dnBox = $("dns");
const dnRows = {};
for (const t of L.dn_types) {
  const row = document.createElement("div");
  row.className = "row";
  row.innerHTML = `<span>${t}</span><div class="bar"><span></span><em></em></div><div class="bar"><span></span><em></em></div>`;
  dnBox.appendChild(row);
  dnRows[t] = row.querySelectorAll(".bar");
}
const cmdBox = $("cmds");
const cmdRows = {};
for (const [k, lab] of [["throttle", "montée"], ["yaw", "lacet"], ["forward", "avant"], ["lateral", "latéral"]]) {
  const row = document.createElement("div");
  row.className = "cmd";
  row.innerHTML = `<span>${lab}</span><div class="cbar"><span></span></div>`;
  cmdBox.appendChild(row);
  cmdRows[k] = row.querySelector(".cbar span");
}
const regBox = $("regs");
const regRows = regionMeshes.map((r) => {
  const row = document.createElement("div");
  row.className = "reg";
  row.title = `${r.desc}\n${r.types.join(", ")}`;
  row.innerHTML = `<span class="n">${r.label}</span><div class="bar"><span></span><em></em></div>`;
  regBox.appendChild(row);
  return { r, row, bar: row.querySelector("span + div span") || row.querySelector(".bar span"), em: row.querySelector("em") };
});
function setBar(bars, hz, max = 120) {
  bars[0].style.width = Math.min(100, (hz / max) * 100) + "%";
  bars[1].textContent = hz.toFixed(0);
}

// ------------------------------------------------------------------ live stream
const spikeCount = new Uint16Array(N);
let lastFrame = 0, lastT = null, frameDt = 0.032, nFrames = 0;
// open the stream only once the page has finished loading (an open stream keeps the page "loading")
if (document.readyState === "complete") setTimeout(startStream, 300);
else addEventListener("load", () => setTimeout(startStream, 300), { once: true });
function startStream() {
const es = new EventSource("/events");
es.onopen = async () => {
  try { // reload if the simulation restarted with a different brain
    const fresh = await (await fetch("/layout.json")).json();
    if (fresh.n !== L.n || fresh.name !== L.name) location.reload();
  } catch (e) { /* server gone */ }
};
es.onmessage = (ev) => {
  const f = JSON.parse(ev.data);
  if (lastT !== null && f.t > lastT) frameDt = 0.8 * frameDt + 0.2 * Math.min(0.5, f.t - lastT);
  lastT = f.t; lastFrame = performance.now(); nFrames++;
  for (const i of f.spk) { act[i] = 1; spikeCount[i]++; }
  for (const t of L.dn_types) {
    const b = dnRows[t];
    setBar([b[0].children[0], b[0].children[1]], f.rates[t + "_L"] || 0);
    setBar([b[1].children[0], b[1].children[1]], f.rates[t + "_R"] || 0);
  }
  for (const [k, el] of Object.entries(cmdRows)) {
    const v = Math.max(-1, Math.min(1, (f.cmd || {})[k] || 0));
    el.style.left = (v < 0 ? 50 + v * 50 : 50) + "%";
    el.style.width = Math.abs(v) * 50 + "%";
    el.style.background = v < 0 ? "var(--amber)" : "var(--cyan)";
  }
  // region firing rates (EMA)
  for (const r of regionMeshes) {
    let c = 0;
    for (const i of r.members) { c += spikeCount[i]; }
    const hz = r.members.length ? c / r.members.length / frameDt : 0;
    r.rate = 0.75 * r.rate + 0.25 * hz;
  }
  spikeCount.fill(0);
  $("stat").textContent = `t = ${f.t.toFixed(1)} s · ${f.spk.length} neurones actifs · ${f.status || ""}`;
};
}

// ------------------------------------------------------------------ hover
const ray = new THREE.Raycaster();
ray.params.Points.threshold = 0.05;
const mouse = new THREE.Vector2();
const tip = $("tip");
canvas.addEventListener("pointermove", (e) => {
  mouse.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(points)[0];
  if (!hit) { tip.style.display = "none"; return; }
  const i = hit.index, t = typeName(i), side = ["gauche", "droite", "médian"][L.side[i]];
  const reg = L.regions.find((r) => r.region === L.region[i]);
  const role = ["interneurone", "entrée sensorielle", "neurone descendant (sortie)"][L.role[i]];
  let nin = 0, nout = 0;
  for (let e = 0; e < E; e++) { if (L.post[e] === i) nin++; if (L.pre[e] === i) nout++; }
  tip.innerHTML = `<b>${t}</b> · ${side}<br>${role}<br>${reg ? reg.label.replace(/ [LR]$/, "") : ""}<br>` +
    `${nin} connexions entrantes · ${nout} sortantes${L.notes[t] ? "<br><span style='color:#8a98a8'>" + L.notes[t] + "</span>" : ""}`;
  tip.style.display = "block";
  tip.style.left = e.clientX + 14 + "px";
  tip.style.top = e.clientY + 14 + "px";
});

// ------------------------------------------------------------------ buttons
let showSyn = true;
const toggle = (id, fn) => { const b = $(id); b.onclick = () => { b.classList.toggle("on"); fn(b.classList.contains("on")); }; };
toggle("bRot", (on) => (controls.autoRotate = on));
toggle("bSyn", (on) => { showSyn = on; edges.visible = on; });
toggle("bLab", (on) => (showLabels = on));
toggle("bGlow", (on) => (glow = on));

// brightness sliders (0..100), remembered in this browser
let neuGain = 0.45, synGain = 0.25, regGain = 0.4;
function slider(id, apply) {
  const el = $(id);
  try { const v = localStorage.getItem("flybrain." + id); if (v !== null) el.value = v; } catch (e) { /* no storage */ }
  const on = () => { apply(el.value / 100); try { localStorage.setItem("flybrain." + id, el.value); } catch (e) { /* ignore */ } };
  el.addEventListener("input", on);
  on();
}
slider("sNeu", (v) => (neuGain = 0.05 + v * 1.2));
slider("sSyn", (v) => (synGain = v * 2));
slider("sGlow", (v) => (bloom.strength = v * 1.5));
slider("sReg", (v) => (regGain = v));

// ------------------------------------------------------------------ animation
let prev = performance.now();
function frame(now) {
  const dt = Math.min(0.1, (now - prev) / 1000);
  prev = now;
  const decay = Math.exp(-dt / 0.14);
  for (let i = 0; i < N; i++) act[i] *= decay;
  actAttr.needsUpdate = true;
  if (showSyn) {
    for (let e = 0; e < E; e++) {
      const a = act[L.pre[e]], k = (0.012 + 0.6 * a * a) * (0.35 + 0.65 * eW[e]) * synGain;
      const r = eBase[e * 3] * k, g = eBase[e * 3 + 1] * k, b = eBase[e * 3 + 2] * k;
      eCol[e * 6] = r; eCol[e * 6 + 1] = g; eCol[e * 6 + 2] = b;
      eCol[e * 6 + 3] = r * 0.6; eCol[e * 6 + 4] = g * 0.6; eCol[e * 6 + 5] = b * 0.6;
    }
    eColAttr.needsUpdate = true;
  }
  dnIdx.forEach((i, k) => {
    const a = act[i], kk = (0.05 + 0.7 * a) * neuGain * 2;
    const c = typeName(i) === "DNp01" ? [1, 0.3, 0.55] : [0.22, 1, 0.53];
    for (let v = 0; v < 4; v++) aCol.set([c[0] * kk, c[1] * kk, c[2] * kk], k * 12 + v * 3);
  });
  aColAttr.needsUpdate = true;
  for (const r of regionMeshes) {
    const lvl = Math.min(1, r.rate / 45);
    r.mesh.material.opacity = (0.01 + 0.15 * lvl) * regGain * 2;
  }
  for (const { r, bar, em } of regRows) { bar.style.width = Math.min(100, (r.rate / 80) * 100) + "%"; em.textContent = r.rate.toFixed(0); }
  const live = performance.now() - lastFrame < 2000;
  $("dot").classList.toggle("on", live);
  if (!live && nFrames) $("stat").textContent = "simulation en pause ou arrêtée…";
  nMat.uniforms.scale.value = renderer.getPixelRatio();
  nMat.uniforms.gain.value = neuGain;
  controls.update();
  placeLabels();
  if (glow) composer.render(); else renderer.render(scene, camera);
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
