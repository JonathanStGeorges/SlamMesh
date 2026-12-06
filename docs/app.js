// SlamMesh web app: camera + gyro capture, on-device depth (Depth Anything V2), SLAM worker, 3D view, export.
import * as THREE from 'three';
import { OrbitControls } from './vendor/three/OrbitControls.js';
import { Camera, mat3 } from './slam-core.js';
import { makeZip } from './zip.js';

const $ = (id) => document.getElementById(id);
const params = new URLSearchParams(location.search);
const TEST = params.has('test');                     // end-to-end test mode (local stand-in model)
const MODEL_ID = 'onnx-community/depth-anything-v2-small';
// transformers.js is loaded from its pinned CDN build (a local copy is used only by the offline test rig)
const TRANSFORMERS_URL = TEST ? './vendor/transformers.min.js' : 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';
let AutoModel, Tensor, env;

const PRESETS = {
  fast:     { model: [196, 252], fusion: [96, 128],  voxel: 0.02 },
  balanced: { model: [252, 336], fusion: [120, 160], voxel: 0.01 },
  fine:     { model: [294, 392], fusion: [150, 200], voxel: 0.006 },
};
const settings = { detail: params.get('detail') || 'balanced', distance: +(params.get('dist') || 0.6), photos: true, fovScale: +(params.get('fov') || 1) };

// ------------------------------------------------------------------ state
const S = {
  model: null, backend: '', worker: null, workerBusy: false, running: false, scanning: false,
  stream: null, crop: null, fullCam: null, fusionCam: null,
  pose: { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], ok: false },
  fused: 0, tris: 0, photos: [], pendingPhotos: new Map(), lastPhotoPose: null, lastPhotoTime: 0,
  frameId: 0, fpsTimes: [], gyroOK: false, mode3d: false, look: 2, lastStatus: '', meshCenter: new THREE.Vector3(0, 0, -0.6),
};
window.__slam = S;   // for automated testing

// ------------------------------------------------------------------ UI helpers
function setChip(text, level) {
  $('chipText').textContent = text;
  $('dot').className = level || '';
}
let toastTimer = 0;
function toast(msg, ms = 2600) {
  const t = $('toast'); t.textContent = msg; t.classList.add('show');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('show'), ms);
}
function seg(id, onPick) {
  const el = $(id);
  el.addEventListener('click', (e) => {
    const b = e.target.closest('button'); if (!b) return;
    for (const x of el.children) x.classList.toggle('on', x === b);
    onPick(b.dataset.v);
  });
}
seg('segDetail', (v) => { settings.detail = v; });
seg('segPhotos', (v) => { settings.photos = v === '1'; });
$('dist').addEventListener('input', (e) => {
  settings.distance = e.target.value / 100;
  $('distLabel').textContent = `About ${e.target.value} cm (sets the scale)`;
});

// ------------------------------------------------------------------ gyro
const gyro = { R: mat3.identity(), G: mat3.identity(), last: 0, have: false, map: null, gain: 1, snaps: new Map(), poseG: null };
function onMotion(e) {
  const r = e.rotationRate;
  if (!r || r.alpha == null) return;
  const now = e.timeStamp || performance.now();
  if (gyro.last) {
    const dt = Math.min(0.1, Math.max(0, (now - gyro.last) / 1000));
    const k = Math.PI / 180 * dt;
    // device axes: x right, y up, z out of the screen; beta = x, gamma = y, alpha = z (deg/s)
    const dR = mat3.exp(r.beta * k, r.gamma * k, r.alpha * k);
    gyro.R = mat3.mul(gyro.R, dR);
    gyro.G = mat3.orthonormalize(mat3.mul(gyro.G, dR));   // cumulative, for display smoothing
    gyro.have = true;
  }
  gyro.last = now;
}
function takeGyro() {
  if (!gyro.have) return null;
  const w = mat3.log(gyro.R); gyro.R = mat3.identity();
  return w;
}
async function enableMotion() {
  try {
    if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {
      const p = await DeviceMotionEvent.requestPermission();
      if (p !== 'granted') { toast('Motion access denied: tracking will use the camera only.'); return; }
    }
    window.addEventListener('devicemotion', onMotion);
  } catch (err) { console.warn('motion', err); }
}

// ------------------------------------------------------------------ camera
async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: 'environment' }, width: { ideal: 1920 }, height: { ideal: 1440 }, frameRate: { ideal: 30 } },
  });
  S.stream = stream;
  const v = $('video');
  v.srcObject = stream;
  await v.play();
  await new Promise((res) => (v.videoWidth ? res() : v.addEventListener('loadedmetadata', res, { once: true })));
}

/** Centre 3:4 portrait crop of the video and its intrinsics. */
function computeCrop() {
  const v = $('video'), vw = v.videoWidth, vh = v.videoHeight;
  const portrait = vh >= vw;
  let cw, ch;
  if (vw / vh > 3 / 4) { ch = vh; cw = Math.round(vh * 3 / 4); } else { cw = vw; ch = Math.round(vw * 4 / 3); }
  const sx = Math.round((vw - cw) / 2), sy = Math.round((vh - ch) / 2);
  // iPhone main camera (26 mm equiv, 4:3 sensor): focal length ~ 0.75 x the long side of the full frame
  const f = 0.75 * Math.max(vw, vh) * settings.fovScale;
  S.crop = { sx, sy, cw, ch, vw, vh, portrait };
  S.fullCam = new Camera(f, f, (cw - 1) / 2, (ch - 1) / 2, cw, ch);
  const p = PRESETS[settings.detail];
  S.fusionCam = S.fullCam.scaled(p.fusion[0], p.fusion[1]);
}

const cvModel = document.createElement('canvas');
const cvRGB = document.createElement('canvas');
const cvPhoto = document.createElement('canvas');
const ctxModel = cvModel.getContext('2d', { willReadFrequently: true });
const ctxRGB = cvRGB.getContext('2d', { willReadFrequently: true });

function grabFrame() {
  const v = $('video'), c = S.crop, p = PRESETS[settings.detail];
  const [mw, mh] = p.model, [fw, fh] = p.fusion;
  if (cvModel.width !== mw) { cvModel.width = mw; cvModel.height = mh; }
  if (cvRGB.width !== fw) { cvRGB.width = fw; cvRGB.height = fh; }
  ctxModel.drawImage(v, c.sx, c.sy, c.cw, c.ch, 0, 0, mw, mh);
  ctxRGB.drawImage(v, c.sx, c.sy, c.cw, c.ch, 0, 0, fw, fh);
  const gyroW = takeGyro();
  // model input: CHW float, ImageNet normalisation
  const id = ctxModel.getImageData(0, 0, mw, mh).data, n = mw * mh;
  const input = new Float32Array(3 * n);
  const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
  for (let i = 0; i < n; i++) for (let ch = 0; ch < 3; ch++) input[ch * n + i] = (id[i * 4 + ch] / 255 - mean[ch]) / std[ch];
  const rd = ctxRGB.getImageData(0, 0, fw, fh).data, rgb = new Uint8Array(fw * fh * 3);
  for (let i = 0; i < fw * fh; i++) { rgb[i * 3] = rd[i * 4]; rgb[i * 3 + 1] = rd[i * 4 + 1]; rgb[i * 3 + 2] = rd[i * 4 + 2]; }
  return { input, mw, mh, rgb, gyroW };
}

// ------------------------------------------------------------------ depth model
function half2float(h) {
  const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + f / 1024);
}
function toFloat32(t) {
  const d = t.data;
  if (d instanceof Float32Array) return new Float32Array(d);
  if (d instanceof Uint16Array) { const o = new Float32Array(d.length); for (let i = 0; i < d.length; i++) o[i] = half2float(d[i]); return o; }
  return Float32Array.from(d, Number);
}

async function loadModel(onProgress) {
  ({ AutoModel, Tensor, env } = await import(TRANSFORMERS_URL));
  env.allowLocalModels = TEST;
  env.allowRemoteModels = !TEST;
  if (TEST) env.localModelPath = new URL('./test-model/', location.href).href;
  const ortBase = new URL('./vendor/ort/', location.href).href;
  const onnxEnv = env.backends.onnx;
  if (onnxEnv && onnxEnv.wasm) {
    const asyncify = !!navigator.gpu;
    onnxEnv.wasm.wasmPaths = {
      mjs: ortBase + (asyncify ? 'ort-wasm-simd-threaded.asyncify.mjs' : 'ort-wasm-simd-threaded.mjs'),
      wasm: ortBase + (asyncify ? 'ort-wasm-simd-threaded.asyncify.wasm' : 'ort-wasm-simd-threaded.wasm'),
    };
    if (!self.crossOriginIsolated) onnxEnv.wasm.numThreads = 1;
  }
  const files = {};
  const progress_callback = (p) => {
    if (p.status === 'progress' && p.file) { files[p.file] = [p.loaded || 0, p.total || 0]; }
    if (p.status === 'done' && p.file && files[p.file]) files[p.file][0] = files[p.file][1];
    let a = 0, b = 0; for (const [l, t] of Object.values(files)) { a += l; b += t; }
    if (b) onProgress(a / b, `Downloading depth model… ${(a / 1e6).toFixed(0)} / ${(b / 1e6).toFixed(0)} MB`);
  };
  const tries = [];
  if (navigator.gpu && !TEST) {
    let f16 = false;
    try { const ad = await navigator.gpu.requestAdapter(); f16 = !!ad && ad.features.has('shader-f16'); if (!ad) throw 0; tries.push(['webgpu', f16 ? 'fp16' : 'fp32']); } catch { /* no adapter */ }
  }
  tries.push(['wasm', TEST ? 'fp32' : 'q8']);
  let lastErr;
  for (const [device, dtype] of tries) {
    try {
      onProgress(0, `Loading depth model (${device === 'webgpu' ? 'GPU' : 'CPU'})…`);
      const model = await AutoModel.from_pretrained(MODEL_ID, { device, dtype, progress_callback });
      // warm-up run (compiles GPU shaders) and sanity check
      const [mw, mh] = PRESETS[settings.detail].model;
      const out = await model({ pixel_values: new Tensor('float32', new Float32Array(3 * mw * mh), [1, 3, mh, mw]) });
      if (!out.predicted_depth) throw new Error('model returned no depth');
      S.backend = device === 'webgpu' ? `GPU ${dtype}` : `CPU ${dtype}`;
      return model;
    } catch (err) { console.warn('depth backend failed', device, err); lastErr = err; }
  }
  throw lastErr || new Error('No backend could run the depth model');
}

async function runDepth(f) {
  const out = await S.model({ pixel_values: new Tensor('float32', f.input, [1, 3, f.mh, f.mw]) });
  const t = out.predicted_depth, dims = t.dims;
  const dh = dims[dims.length - 2], dw = dims[dims.length - 1];
  return { disp: toFloat32(t), dw, dh };
}

// ------------------------------------------------------------------ worker
function startWorker() {
  const w = new Worker(new URL('./slam-worker.js', import.meta.url), { type: 'module' });
  w.onmessage = (e) => onWorker(e.data);
  w.onerror = (e) => { console.error(e); setChip('Worker error: ' + (e.message || 'see console'), 'bad'); };
  S.worker = w;
  const p = PRESETS[settings.detail], c = S.fusionCam;
  w.postMessage({ type: 'init', cam: { fx: c.fx, fy: c.fy, cx: c.cx, cy: c.cy, w: c.w, h: c.h }, voxel: p.voxel,
    startDistance: settings.distance, maxDepth: Math.min(4, Math.max(1.2, settings.distance * 2.5)), meshInterval: 1200 });
}

function onWorker(m) {
  if (m.type === 'pose') {
    S.workerBusy = false;
    S.fused = m.fused;
    if (m.R) { S.pose = { R: m.R, t: m.t, ok: m.ok }; gyro.poseG = gyro.snaps.get(m.frameId) || null; }
    $('sFused').textContent = m.fused;
    if (m.ok) setChip(S.scanning ? 'Tracking — keep moving slowly' : 'Paused', S.scanning ? 'ok' : '');
    else if (m.status && m.status !== 'reset') setChip(m.status.startsWith('lost') ? 'Lost tracking — point back at the scanned area' : m.status, 'warn');
    S.lastStatus = m.status;
    const ph = S.pendingPhotos.get(m.frameId);
    if (ph) { S.pendingPhotos.delete(m.frameId); if (m.ok) keepPhoto(ph, m); }
    S.fpsTimes.push(performance.now()); while (S.fpsTimes.length > 8) S.fpsTimes.shift();
    if (S.fpsTimes.length > 2) $('sFps').textContent = ((S.fpsTimes.length - 1) / ((S.fpsTimes.at(-1) - S.fpsTimes[0]) / 1000)).toFixed(1);
  } else if (m.type === 'mesh') {
    updateMesh(m);
  } else if (m.type === 'gyro') {
    S.gyroOK = true; gyro.map = m.map; gyro.gain = m.gain; $('sGyroState').textContent = 'on'; toast('Gyro locked in: tracking is now steadier.');
  } else if (m.type === 'export') {
    buildExport(m);
  } else if (m.type === 'error') {
    console.error(m.message); setChip('Error: ' + m.message.split('\n')[0], 'bad'); S.workerBusy = false;
  }
}

// ------------------------------------------------------------------ main processing loop
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function pump() {
  while (S.running) {
    if (!S.scanning || document.hidden) { await sleep(120); continue; }
    if (!S.crop.portrait) { $('hold').style.display = 'grid'; await sleep(300); computeCrop(); continue; }
    $('hold').style.display = 'none';
    const frame = grabFrame();
    const id = ++S.frameId;
    gyro.snaps.set(id, Float64Array.from(gyro.G)); if (gyro.snaps.size > 50) gyro.snaps.delete(gyro.snaps.keys().next().value);
    const photo = maybeGrabPhoto(id);
    let depth;
    try { depth = await runDepth(frame); }
    catch (err) { console.error(err); setChip('Depth model error — see console', 'bad'); await sleep(500); continue; }
    while (S.workerBusy && S.running) await sleep(4);
    if (!S.scanning) { if (photo) S.pendingPhotos.delete(id); continue; }
    S.workerBusy = true;
    S.worker.postMessage({ type: 'frame', frameId: id, disp: depth.disp, dw: depth.dw, dh: depth.dh, rgb: frame.rgb, gyro: frame.gyroW },
      [depth.disp.buffer, frame.rgb.buffer]);
  }
}

// ------------------------------------------------------------------ photos for photogrammetry
function maybeGrabPhoto(frameId) {
  if (!settings.photos || S.photos.length >= 400) return false;
  const now = performance.now();
  if (now - S.lastPhotoTime < 350) return false;
  const P = S.pose, L = S.lastPhotoPose;
  if (L) {
    const dt = Math.hypot(P.t[0] - L.t[0], P.t[1] - L.t[1], P.t[2] - L.t[2]);
    const da = mat3.angleDeg(Float64Array.from(P.R), Float64Array.from(L.R));
    if (dt < 0.06 && da < 8) return false;
  }
  const c = S.crop, v = $('video');
  // full-resolution crop, capped at 2048 px on the long side
  const sc = Math.min(1, 2048 / c.ch);
  const pw = Math.round(c.cw * sc), ph = Math.round(c.ch * sc);
  cvPhoto.width = pw; cvPhoto.height = ph;
  cvPhoto.getContext('2d').drawImage(v, c.sx, c.sy, c.cw, c.ch, 0, 0, pw, ph);
  const cam = S.fullCam.scaled(pw, ph);
  const entry = { blob: null, w: pw, h: ph, cam };
  entry.ready = new Promise((res) => cvPhoto.toBlob((b) => { entry.blob = b; res(); }, 'image/jpeg', 0.92));
  S.pendingPhotos.set(frameId, entry);
  S.lastPhotoTime = now;
  return true;
}
function keepPhoto(entry, m) {
  entry.R = m.R; entry.t = m.t;
  S.photos.push(entry);
  S.lastPhotoPose = { R: m.R, t: m.t };
  $('sPhotos').textContent = S.photos.length;
}

// ------------------------------------------------------------------ rendering
const renderer = new THREE.WebGLRenderer({ canvas: $('gl'), antialias: true, alpha: true, preserveDrawingBuffer: TEST });
renderer.setPixelRatio(Math.min(2, devicePixelRatio));
const scene = new THREE.Scene();
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4); sun.position.set(0.5, 1, 0.8); scene.add(sun);
const arCam = new THREE.PerspectiveCamera(60, 3 / 4, 0.02, 50);
arCam.matrixAutoUpdate = false;
const orbitCam = new THREE.PerspectiveCamera(55, 3 / 4, 0.01, 100);
orbitCam.position.set(0.4, 0.4, 0.6);
const controls = new OrbitControls(orbitCam, $('gl'));
controls.enableDamping = true; controls.enabled = false;

const geom = new THREE.BufferGeometry();
const looks = [
  new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide }),
  new THREE.MeshNormalMaterial({ side: THREE.DoubleSide }),
  new THREE.MeshLambertMaterial({ color: 0x2ee6d6, side: THREE.DoubleSide, transparent: true, opacity: 0.55 }),
];
const lookNames = ['Colour', 'Shape', 'Scan overlay'];
const meshObj = new THREE.Mesh(geom, looks[2]);
meshObj.frustumCulled = false;
scene.add(meshObj);
// camera marker for the 3D view
const camMarker = new THREE.Group();
{
  const g = new THREE.BufferGeometry(), s = 0.05, z = -0.07;
  const p = [0, 0, 0, -s, s * 1.33, z, 0, 0, 0, s, s * 1.33, z, 0, 0, 0, -s, -s * 1.33, z, 0, 0, 0, s, -s * 1.33, z,
    -s, s * 1.33, z, s, s * 1.33, z, s, s * 1.33, z, s, -s * 1.33, z, s, -s * 1.33, z, -s, -s * 1.33, z, -s, -s * 1.33, z, -s, s * 1.33, z];
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  camMarker.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xffb547 })));
  camMarker.matrixAutoUpdate = false; camMarker.visible = false; scene.add(camMarker);
}

/** Pose rotation advanced by the gyro since that pose's frame was captured (smooth AR overlay). */
function displayR() {
  if (!gyro.map || !gyro.poseG) return S.pose.R;
  const w = mat3.log(mat3.mul(mat3.transpose(gyro.poseG), gyro.G));
  const M = gyro.map, g = gyro.gain;
  const v = [0, 1, 2].map((i) => (M[i * 3] * w[0] + M[i * 3 + 1] * w[1] + M[i * 3 + 2] * w[2]) * g);
  return mat3.mul(Float64Array.from(S.pose.R), mat3.exp(v[0], v[1], v[2]));
}
function poseMatrix(R, t) {
  const m = new THREE.Matrix4();
  m.set(R[0], R[1], R[2], t[0], R[3], R[4], R[5], t[1], R[6], R[7], R[8], t[2], 0, 0, 0, 1);
  return m;
}

function updateMesh(m) {
  geom.setAttribute('position', new THREE.BufferAttribute(m.pos, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(m.nrm, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(m.col, 3, true));
  geom.setIndex(new THREE.BufferAttribute(m.idx, 1));
  geom.computeBoundingSphere();
  S.tris = m.idx.length / 3;
  $('sTris').textContent = S.tris >= 1000 ? (S.tris / 1000).toFixed(S.tris >= 1e5 ? 0 : 1) + 'k' : S.tris;
  if (geom.boundingSphere && Number.isFinite(geom.boundingSphere.radius)) S.meshCenter.copy(geom.boundingSphere.center);
}

function resize() {
  const el = $('view'), w = el.clientWidth, h = el.clientHeight;
  renderer.setSize(w, h, false);
}
new ResizeObserver(resize).observe($('view'));

function render() {
  requestAnimationFrame(render);
  if (S.fullCam) {
    const c = S.fullCam;
    arCam.fov = 2 * Math.atan(c.h / 2 / c.fy) * 180 / Math.PI;
    arCam.updateProjectionMatrix();
  }
  const M = poseMatrix(displayR(), S.pose.t);
  if (S.mode3d) {
    camMarker.matrix.copy(M); camMarker.visible = true;
    controls.update();
    renderer.render(scene, orbitCam);
  } else {
    camMarker.visible = false;
    arCam.matrix.copy(M); arCam.matrixWorld.copy(M); arCam.matrixWorldInverse.copy(M).invert();
    renderer.render(scene, arCam);
  }
}
render();

// ------------------------------------------------------------------ export
function plyBlob(m) {
  const nv = m.pos.length / 3, nf = m.idx.length / 3;
  const header = `ply\nformat binary_little_endian 1.0\ncomment SlamMesh web export, units ~metres (scale from subject distance)\n` +
    `element vertex ${nv}\nproperty float x\nproperty float y\nproperty float z\nproperty float nx\nproperty float ny\nproperty float nz\n` +
    `property uchar red\nproperty uchar green\nproperty uchar blue\nelement face ${nf}\nproperty list uchar int vertex_indices\nend_header\n`;
  const buf = new ArrayBuffer(nv * 27 + nf * 13), dv = new DataView(buf);
  let o = 0;
  for (let i = 0; i < nv; i++) {
    for (let k = 0; k < 3; k++) { dv.setFloat32(o, m.pos[i * 3 + k], true); o += 4; }
    for (let k = 0; k < 3; k++) { dv.setFloat32(o, m.nrm[i * 3 + k], true); o += 4; }
    for (let k = 0; k < 3; k++) dv.setUint8(o++, m.col[i * 3 + k]);
  }
  for (let f = 0; f < nf; f++) { dv.setUint8(o++, 3); for (let k = 0; k < 3; k++) { dv.setInt32(o, m.idx[f * 3 + k], true); o += 4; } }
  return new Blob([header, buf], { type: 'application/octet-stream' });
}
function objText(m) {
  const nv = m.pos.length / 3, parts = ['# SlamMesh web export, units ~metres\n'];
  for (let i = 0; i < nv; i++) parts.push(`v ${m.pos[i * 3].toFixed(5)} ${m.pos[i * 3 + 1].toFixed(5)} ${m.pos[i * 3 + 2].toFixed(5)} ${(m.col[i * 3] / 255).toFixed(3)} ${(m.col[i * 3 + 1] / 255).toFixed(3)} ${(m.col[i * 3 + 2] / 255).toFixed(3)}\n`);
  for (let i = 0; i < nv; i++) parts.push(`vn ${m.nrm[i * 3].toFixed(4)} ${m.nrm[i * 3 + 1].toFixed(4)} ${m.nrm[i * 3 + 2].toFixed(4)}\n`);
  for (let f = 0; f < m.idx.length; f += 3) { const a = m.idx[f] + 1, b = m.idx[f + 1] + 1, c = m.idx[f + 2] + 1; parts.push(`f ${a}//${a} ${b}//${b} ${c}//${c}\n`); }
  return parts.join('');
}
function colmapFiles(photos) {
  let cams = '# CAMERA_ID, MODEL, WIDTH, HEIGHT, fx, fy, cx, cy\n', imgs = '# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n';
  photos.forEach((p, i) => {
    const id = i + 1, R = p.R, t = p.t;
    cams += `${id} PINHOLE ${p.w} ${p.h} ${p.cam.fx} ${p.cam.fy} ${p.cam.cx} ${p.cam.cy}\n`;
    // COLMAP camera: +y down, +z forward -> flip y,z of ours; store world-to-camera
    const Rwc = [R[0], -R[1], -R[2], R[3], -R[4], -R[5], R[6], -R[7], -R[8]];
    const Rcw = [Rwc[0], Rwc[3], Rwc[6], Rwc[1], Rwc[4], Rwc[7], Rwc[2], Rwc[5], Rwc[8]];
    const T = [0, 1, 2].map((r) => -(Rcw[r * 3] * t[0] + Rcw[r * 3 + 1] * t[1] + Rcw[r * 3 + 2] * t[2]));
    const q = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().set(Rcw[0], Rcw[1], Rcw[2], 0, Rcw[3], Rcw[4], Rcw[5], 0, Rcw[6], Rcw[7], Rcw[8], 0, 0, 0, 0, 1));
    imgs += `${id} ${q.w} ${q.x} ${q.y} ${q.z} ${T[0]} ${T[1]} ${T[2]} ${id} IMG_${String(i).padStart(4, '0')}.jpg\n\n`;
  });
  return { cams, imgs };
}

let exportFiles = null;
let exportT0 = 0;
async function buildExport(m) {
  const mesh = m.mesh, stamp = new Date();
  const name = `SlamMesh-${stamp.getFullYear()}${String(stamp.getMonth() + 1).padStart(2, '0')}${String(stamp.getDate()).padStart(2, '0')}-${String(stamp.getHours()).padStart(2, '0')}${String(stamp.getMinutes()).padStart(2, '0')}`;
  const T = [performance.now() - exportT0];
  const ply = plyBlob(mesh); T.push(performance.now() - exportT0);
  const obj = new Blob([objText(mesh)], { type: 'text/plain' }); T.push(performance.now() - exportT0);
  await Promise.all(S.photos.map((p) => p.ready)); T.push(performance.now() - exportT0);
  const photos = S.photos.filter((p) => p.blob);
  $('exportInfo').textContent = `${(mesh.idx.length / 3).toLocaleString()} triangles, ${photos.length} photos. Packing…`;
  const entries = [{ name: 'mesh.ply', data: ply }, { name: 'mesh.obj', data: obj }];
  const poses = photos.map((p, i) => ({
    file: `images/IMG_${String(i).padStart(4, '0')}.jpg`, width: p.w, height: p.h, fx: p.cam.fx, fy: p.cam.fy, cx: p.cam.cx, cy: p.cam.cy,
    cameraToWorld: [p.R[0], p.R[3], p.R[6], 0, p.R[1], p.R[4], p.R[7], 0, p.R[2], p.R[5], p.R[8], 0, p.t[0], p.t[1], p.t[2], 1],
  }));
  entries.push({ name: 'poses.json', data: JSON.stringify(poses, null, 1) });
  photos.forEach((p, i) => entries.push({ name: `images/IMG_${String(i).padStart(4, '0')}.jpg`, data: p.blob }));
  const cm = colmapFiles(photos);
  entries.push({ name: 'colmap/sparse/0/cameras.txt', data: cm.cams }, { name: 'colmap/sparse/0/images.txt', data: cm.imgs }, { name: 'colmap/sparse/0/points3D.txt', data: '' });
  entries.push({ name: 'README.txt', data: 'SlamMesh scan\n\nmesh.ply / mesh.obj  live fused mesh (vertex colours). Units are approximately metres: scale comes from the subject distance you set.\n' +
    'images/ + poses.json  sharp keyframes with camera poses (camera-to-world, column-major, +x right +y up looking down -z).\n' +
    'colmap/sparse/0/     the same poses as a COLMAP text model (PINHOLE), for COLMAP MVS, nerfstudio or Gaussian splatting.\n' +
    'For a full-detail textured model on a Mac: swift refine.swift <this folder> full  (see the SlamMesh repo, Mac/refine.swift).\n' });
  const blob = await makeZip(entries);
  T.push(performance.now() - exportT0); window.__exportMs = T.map(Math.round).join(',');
  exportFiles = {
    zip: new File([blob], name + '.zip', { type: 'application/zip' }),
    obj: new File([obj], name + '.obj', { type: 'text/plain' }),
    ply: new File([ply], name + '.ply', { type: 'application/octet-stream' }),
  };
  window.__exportFiles = exportFiles;
  $('exportInfo').textContent = `${(mesh.idx.length / 3).toLocaleString()} triangles, ${photos.length} photos, ${(blob.size / 1e6).toFixed(1)} MB. ` +
    'Tap a button to save to Files, AirDrop or share.';
  for (const id of ['btnZip', 'btnObj', 'btnPly']) $(id).disabled = false;
}
async function shareFile(f) {
  try {
    if (navigator.canShare && navigator.canShare({ files: [f] })) { await navigator.share({ files: [f], title: f.name }); return; }
  } catch (err) { if (err && err.name === 'AbortError') return; console.warn(err); }
  const a = document.createElement('a'); a.href = URL.createObjectURL(f); a.download = f.name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 60000);
}
$('btnZip').onclick = () => exportFiles && shareFile(exportFiles.zip);
$('btnObj').onclick = () => exportFiles && shareFile(exportFiles.obj);
$('btnPly').onclick = () => exportFiles && shareFile(exportFiles.ply);
$('btnCloseExport').onclick = () => $('exportSheet').classList.remove('open');

// ------------------------------------------------------------------ controls
function setScanning(on) {
  S.scanning = on;
  $('rec').classList.toggle('on', on);
  setChip(on ? 'Scanning — move slowly' : 'Paused — tap the button to continue', on ? 'ok' : '');
}
$('rec').onclick = () => setScanning(!S.scanning);
$('btnReset').onclick = () => {
  setScanning(false);
  S.worker.postMessage({ type: 'reset' });
  S.photos = []; S.pendingPhotos.clear(); S.lastPhotoPose = null; S.gyroOK = false; gyro.map = null; gyro.poseG = null;
  S.pose = { R: [1, 0, 0, 0, 1, 0, 0, 0, 1], t: [0, 0, 0], ok: false };
  $('sPhotos').textContent = 0; $('sGyroState').textContent = gyro.have ? 'calibrating' : 'off';
  toast('Scan cleared');
};
$('btnView').onclick = () => {
  S.mode3d = !S.mode3d;
  document.body.classList.toggle('mode3d', S.mode3d);
  $('btnView').classList.toggle('active', S.mode3d);
  controls.enabled = S.mode3d;
  if (S.mode3d) {
    controls.target.copy(S.meshCenter);
    const r = (geom.boundingSphere && geom.boundingSphere.radius) || 0.5;
    orbitCam.position.copy(S.meshCenter).add(new THREE.Vector3(r * 0.9, r * 0.7, r * 1.4));
    controls.update();
  }
};
$('btnLook').onclick = () => { S.look = (S.look + 1) % looks.length; meshObj.material = looks[S.look]; toast('Mesh look: ' + lookNames[S.look], 1200); };
$('btnExport').onclick = () => {
  setScanning(false);
  for (const id of ['btnZip', 'btnObj', 'btnPly']) $(id).disabled = true;
  $('exportInfo').textContent = 'Building mesh…';
  $('exportSheet').classList.add('open');
  exportT0 = performance.now();
  S.worker.postMessage({ type: 'export' });
};

$('btnStart').onclick = async () => {
  const btn = $('btnStart'); btn.disabled = true;
  await enableMotion();                         // must run inside the tap (iOS permission prompt)
  try {
    btn.textContent = 'Starting camera…';
    await startCamera();
  } catch (err) {
    btn.disabled = false; btn.textContent = 'Start camera';
    $('loadText').textContent = 'Camera unavailable: ' + (err.message || err.name) + '. Allow camera access for this site in Safari settings and try again.';
    return;
  }
  computeCrop();
  $('progress').style.display = 'block';
  try {
    S.model = await loadModel((f, msg) => { $('progress').firstElementChild.style.width = (f * 100).toFixed(0) + '%'; $('loadText').textContent = msg; });
  } catch (err) {
    console.error(err);
    btn.disabled = false; btn.textContent = 'Retry';
    $('loadText').textContent = 'Could not load the depth model: ' + (err.message || err) + '. Check your connection and retry.';
    return;
  }
  $('sBackend').textContent = S.backend;
  $('sGyroState').textContent = gyro.have ? 'calibrating' : 'off';
  startWorker();
  $('startSheet').classList.remove('open');
  for (const id of ['rec', 'btnReset', 'btnView', 'btnLook', 'btnExport']) $(id).disabled = false;
  S.running = true;
  setScanning(true);
  pump();
};
addEventListener('orientationchange', () => setTimeout(() => S.crop && computeCrop(), 400));
if (TEST && params.has('autostart')) addEventListener('load', () => $('btnStart').click());
