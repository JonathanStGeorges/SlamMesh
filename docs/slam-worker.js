// SLAM + fusion worker. Receives depth frames from the page, returns poses and meshes.
import { SlamSystem, Camera, resample, mat3 } from './slam-core.js';

let slam = null;
let cfg = null;
let lastMesh = 0;
let gyroMap = null;          // 3x3 mapping device gyro axes -> camera axes (auto-calibrated)
let gyroGain = 1;            // unit correction (some browsers report rad/s instead of deg/s)
const calib = [];            // pairs for gyro calibration: [visionAxisAngle, gyroAxisAngle]

// Candidate gyro-axis mappings: rotations about the optical axis by 0/90/180/270 deg, with and without sign flip.
const CANDIDATES = [];
for (const s of [1, -1]) for (let k = 0; k < 4; k++) {
  const c = Math.round(Math.cos(k * Math.PI / 2)), n = Math.round(Math.sin(k * Math.PI / 2));
  CANDIDATES.push([s * c, -s * n, 0, s * n, s * c, 0, 0, 0, s]);
}
const apply = (M, v) => [M[0] * v[0] + M[1] * v[1] + M[2] * v[2], M[3] * v[0] + M[4] * v[1] + M[5] * v[2], M[6] * v[0] + M[7] * v[1] + M[8] * v[2]];

function post(type, data, transfer = []) { self.postMessage({ type, ...data }, transfer); }

self.onmessage = (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      cfg = m;
      const cam = new Camera(m.cam.fx, m.cam.fy, m.cam.cx, m.cam.cy, m.cam.w, m.cam.h);
      slam = new SlamSystem({ cam, voxel: m.voxel, startDistance: m.startDistance, maxDepth: m.maxDepth });
      gyroMap = null; calib.length = 0; lastMesh = 0;
      post('ready', {});
    } else if (m.type === 'frame') {
      onFrame(m);
    } else if (m.type === 'reset') {
      slam.reset(); gyroMap = null; gyroGain = 1; calib.length = 0;
      post('mesh', emptyMesh());
      post('pose', { ok: false, status: 'reset', fused: 0 });
    } else if (m.type === 'export') {
      const mesh = slam.vol.extractMesh();
      post('export', { mesh, trajectory: slam.trajectory.map(p => ({ R: Array.from(p.R), t: Array.from(p.t) })) },
        [mesh.pos.buffer, mesh.nrm.buffer, mesh.col.buffer, mesh.idx.buffer]);
    }
  } catch (err) {
    post('error', { message: String(err && err.stack || err) });
  }
};

function emptyMesh() {
  return { pos: new Float32Array(0), nrm: new Float32Array(0), col: new Uint8Array(0), idx: new Uint32Array(0) };
}

function onFrame(m) {
  const t0 = performance.now();
  const cam = slam.cam;
  const disp = resample(m.disp, m.dw, m.dh, cam.w, cam.h);

  // Gyro: raw device rotation vector since the previous frame -> camera-frame rotation
  let gyroDelta = null;
  if (m.gyro && gyroMap) gyroDelta = mat3.exp(...apply(gyroMap, m.gyro).map(x => x * gyroGain));

  const prevR = Float64Array.from(slam.R);
  const res = slam.process({ disp, rgb: m.rgb, gyroDelta });

  // Gyro auto-calibration: compare vision-only rotation increments with raw gyro over the first frames
  if (m.gyro && !gyroMap && res.ok && slam.fused > 1) {
    const vis = mat3.log(mat3.mul(mat3.transpose(prevR), slam.R));   // body-frame increment
    if (Math.hypot(...m.gyro) > 0.01) calib.push([vis, m.gyro]);
    if (calib.length >= 6) {
      let best = null, bestErr = Infinity, bestGain = 1;
      for (const M of CANDIDATES) {
        // least-squares gain for this mapping, then mean residual
        let num = 0, den = 0;
        for (const [v, g] of calib) { const p = apply(M, g); num += p[0] * v[0] + p[1] * v[1] + p[2] * v[2]; den += p[0] * p[0] + p[1] * p[1] + p[2] * p[2]; }
        const gain = num / den;
        if (!(gain > 0)) continue;
        let err = 0;
        for (const [v, g] of calib) { const p = apply(M, g).map(x => x * gain); err += Math.hypot(p[0] - v[0], p[1] - v[1], p[2] - v[2]); }
        if (err < bestErr) { bestErr = err; best = M; bestGain = gain; }
      }
      const meanErr = bestErr / calib.length * 180 / Math.PI;
      // accept unit gain (deg/s) or the rad/s mix-up (x 180/pi); anything else is noise
      const unitOk = (g) => (g > 0.75 && g < 1.33) || (g > 0.75 * 57.2958 && g < 1.33 * 57.2958);
      if (best && meanErr < 1.5 && unitOk(bestGain)) {
        gyroMap = best; gyroGain = bestGain > 10 ? 57.2958 : 1;
        post('gyro', { calibrated: true, meanErrDeg: meanErr, map: gyroMap, gain: gyroGain });
      }
      else { calib.shift(); }   // keep collecting
    }
  }

  const ms = performance.now() - t0;
  post('pose', {
    ok: res.ok, R: Array.from(slam.R), t: Array.from(slam.t), status: slam.status, fused: slam.fused,
    frameId: m.frameId, ms, rms: res.rms, ratio: res.ratio, gyro: !!gyroMap, blocks: slam.vol.blockCount,
  });

  const now = performance.now();
  if (res.ok && now - lastMesh > (cfg.meshInterval || 1200)) {
    lastMesh = now;
    const mesh = slam.vol.extractMesh();
    post('mesh', mesh, [mesh.pos.buffer, mesh.nrm.buffer, mesh.col.buffer, mesh.idx.buffer]);
  }
}
