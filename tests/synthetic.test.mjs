// Ground-truth test of the SLAM + fusion core on a synthetic tabletop scene.
import { SlamSystem, Camera, mat3 } from '../docs/slam-core.js';

const args = Object.fromEntries(process.argv.slice(2).map(a => a.split('=')));
const useGyro = args.gyro !== '0';
const SHIFT = +(args.shift ?? 1), BIAS = +(args.bias ?? 1), NOISE = +(args.noise ?? 1);
const N = +(args.frames || 70), STEP = +(args.step || 2);   // degrees per frame
let seed = 7; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
const gauss = () => { let u = 0, v = 0; while (!u) u = rnd(); v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

// scene SDF (world, metres): table plane, box, sphere, cylinder, back walls
const sdBox = (p, c, b) => { const q = [Math.abs(p[0]-c[0])-b[0], Math.abs(p[1]-c[1])-b[1], Math.abs(p[2]-c[2])-b[2]];
  return Math.hypot(Math.max(q[0],0), Math.max(q[1],0), Math.max(q[2],0)) + Math.min(Math.max(q[0], q[1], q[2]), 0); };
const scene = (p) => Math.min(
  p[1] + 0.30,                                                   // table top y=-0.3
  sdBox(p, [0.10, -0.22, -0.75], [0.08, 0.08, 0.06]),
  Math.hypot(p[0] + 0.12, p[1] + 0.18, p[2] + 0.70) - 0.12,      // sphere
  Math.max(Math.hypot(p[0] - 0.02, p[2] + 0.55) - 0.05, Math.abs(p[1] + 0.2) - 0.1), // cylinder
  -p[2] + 0 - (-1.5) < 0 ? 1e9 : (p[2] + 1.5),                   // back wall z=-1.5
);
const W = 120, H = 160, cam = new Camera(120, 120, 60, 80, W, H);
const target = [0, -0.2, -0.7];
function poseAt(deg) {
  const th = deg * Math.PI / 180, r = 0.62;
  const c = [target[0] + r * Math.sin(th), target[1] + 0.25 + 0.05 * Math.sin(th * 2), target[2] + r * Math.cos(th)];
  let z = [c[0]-target[0], c[1]-target[1], c[2]-target[2]]; let n = Math.hypot(...z); z = z.map(v => v/n);
  let x = [z[2], 0, -z[0]]; n = Math.hypot(...x); x = x.map(v => v/n);       // up x z
  const y = [z[1]*x[2]-z[2]*x[1], z[2]*x[0]-z[0]*x[2], z[0]*x[1]-z[1]*x[0]];
  return { R: Float64Array.from([x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]]), t: Float64Array.from(c) };
}
function render(P) {
  const z = new Float32Array(W * H), rgb = new Uint8Array(W * H * 3);
  for (let v = 0; v < H; v++) for (let u = 0; u < W; u++) {
    const rx = (u - cam.cx) / cam.fx, ry = -(v - cam.cy) / cam.fy;
    const d = [P.R[0]*rx + P.R[1]*ry - P.R[2], P.R[3]*rx + P.R[4]*ry - P.R[5], P.R[6]*rx + P.R[7]*ry - P.R[8]];
    let s = 0.05;
    for (let i = 0; i < 200 && s < 4; i++) {
      const p = [P.t[0] + d[0]*s, P.t[1] + d[1]*s, P.t[2] + d[2]*s], dist = scene(p);
      if (dist < 1e-4) { z[v*W+u] = s; const k=(v*W+u)*3; rgb[k]=(p[0]*500)&255; rgb[k+1]=(p[1]*500)&255; rgb[k+2]=(p[2]*500)&255; break; }
      s += dist;
    }
  }
  return { z, rgb };
}
// monocular-style disparity: unknown scale + shift per frame, smooth low-frequency bias, pixel noise
let shiftState = 0; const PH0 = 1.3;
function toDisparity(z, frame) {
  // scale jumps freely each frame; shift does a random walk (monocular nets are temporally smooth-ish)
  shiftState = frame === 0 ? 0 : shiftState + gauss() * 0.02 * SHIFT;
  const a = 0.5 + rnd(), b = shiftState, ph = PH0 + frame * 0.05;
  const d = new Float32Array(z.length);
  for (let i = 0; i < z.length; i++) {
    if (!z[i]) { d[i] = 0; continue; }   // no surface: invalid
    const u = i % W, v = (i / W) | 0;
    const bias = 1 + 0.015 * BIAS * Math.sin(u / 25 + ph) * Math.cos(v / 31);
    d[i] = Math.max(1e-3, ((1 / z[i]) * bias * (1 + 0.004 * NOISE * gauss()) - b) * a);
  }
  return d;
}

const P0 = poseAt(0), P0inv = { R: mat3.transpose(P0.R) };
const rel = (P) => { // pose relative to frame 0
  const R = mat3.mul(P0inv.R, P.R); const dt = [P.t[0]-P0.t[0], P.t[1]-P0.t[1], P.t[2]-P0.t[2]];
  const t = [0,1,2].map(i => P0inv.R[i*3]*dt[0] + P0inv.R[i*3+1]*dt[1] + P0inv.R[i*3+2]*dt[2]);
  return { R, t };
};
const f0 = render(P0);
// start distance consistent with how the system normalises disparity (true metric scale)
const inv = Array.from(f0.z).filter((x, i) => (i & 7) === 0 && x > 0).map(x => 1 / x).sort((a, b) => a - b);
const slam = new SlamSystem({ cam, voxel: 0.01, startDistance: 1 / inv[inv.length >> 1], maxDepth: 2.0, shiftLam: args.lam === 'inf' ? Infinity : +(args.lam ?? 1) });

let prev = P0, maxTe = 0, maxRe = 0, lost = 0, sumTe = 0, cnt = 0;
const t0 = Date.now();
for (let f = 0; f < N; f++) {
  const P = f === 0 ? P0 : poseAt(f * STEP);
  const { z, rgb } = f === 0 ? f0 : render(P);
  let gyro = null;
  if (useGyro && f > 0) {
    const dR = mat3.mul(mat3.transpose(prev.R), P.R);
    const nz = +(args.gn ?? 0.1) * Math.PI / 180;   // gyro noise per frame (deg)
    gyro = mat3.mul(dR, mat3.exp(gauss()*nz, gauss()*nz, gauss()*nz));
  }
  const r = slam.process({ disp: toDisparity(z, f), rgb, gyroDelta: gyro });
  prev = P;
  if (!r.ok) { lost++; continue; }
  const gt = rel(P);
  const te = Math.hypot(r.t[0]-gt.t[0], r.t[1]-gt.t[1], r.t[2]-gt.t[2]);
  const re = mat3.angleDeg(r.R, gt.R);
  if (args.v) console.log(f, (te*1000).toFixed(1), re.toFixed(2), slam.lastTrack ? JSON.stringify({rms: slam.lastTrack.rms?.toFixed(4), ratio: slam.lastTrack.ratio?.toFixed(2), se: slam.lastTrack.scaleErr?.toFixed(3), a: slam.a.toFixed(3), b: slam.b.toFixed(3)}) : '');
  maxTe = Math.max(maxTe, te); maxRe = Math.max(maxRe, re); sumTe += te; cnt++;
}
const ms = (Date.now() - t0) / N;
// mesh accuracy vs ground truth (mesh lives in frame-0 coordinates; map back to world)
const mesh = slam.vol.extractMesh();
if (args.col) { // print a voxel column along camera-frame z through a world point on the back wall
  const vs = slam.vol.voxel;
  for (let k = -12; k <= 4; k++) {
    const w = [0.0, 0.29, -1.5 + k * 0.01];
    // world -> frame0 coords
    const d = [w[0]-P0.t[0], w[1]-P0.t[1], w[2]-P0.t[2]];
    const p = [0,1,2].map(i => P0.R[i]*d[0] + P0.R[3+i]*d[1] + P0.R[6+i]*d[2]);
    const vx = Math.floor(p[0]/vs), vy = Math.floor(p[1]/vs), vz = Math.floor(p[2]/vs);
    const bx = Math.floor(vx/8), by = Math.floor(vy/8), bz = Math.floor(vz/8);
    const blk = slam.vol.blocks.get(((bx+1024)*2048+(by+1024))*2048+(bz+1024));
    const i = ((vz-bz*8)*8+(vy-by*8))*8+(vx-bx*8);
    console.log('wz', w[2].toFixed(2), blk ? `sdf ${blk.sdf[i].toFixed(2)} w ${blk.w[i].toFixed(2)}` : 'no block');
  }
}
const nv = mesh.pos.length / 3; let errs = [];
for (let i = 0; i < nv; i += 3) {
  const p = [mesh.pos[i*3], mesh.pos[i*3+1], mesh.pos[i*3+2]];
  const w = [0,1,2].map(k => P0.R[k*3]*p[0] + P0.R[k*3+1]*p[1] + P0.R[k*3+2]*p[2] + P0.t[k]);
  errs.push(Math.abs(scene(w)));
  if (args.bad && Math.abs(scene(w)) > 0.03 && Math.random() < 0.02) console.log('bad', w.map(x=>x.toFixed(3)).join(','), (scene(w)*1000).toFixed(0));
}
errs.sort((a, b) => a - b);
const pct = q => (errs[Math.floor(errs.length * q)] * 1000).toFixed(1);
const out = { gyro: useGyro, frames: N, arcDeg: (N-1)*STEP, lost, meanTransErrMm: +(sumTe/cnt*1000).toFixed(1),
  maxTransErrMm: +(maxTe*1000).toFixed(1), maxRotErrDeg: +maxRe.toFixed(2), tris: mesh.idx.length/3,
  meshErrMm: { median: pct(0.5), p90: pct(0.9) }, msPerFrame: Math.round(ms) };
console.log(JSON.stringify(out));
const pass = lost <= 2 && maxRe < 3 && +pct(0.5) < 10 && +pct(0.9) < 40;
console.log(pass ? 'PASS' : 'FAIL');
process.exit(pass ? 0 : 1);
