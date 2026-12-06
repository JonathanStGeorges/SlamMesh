// SlamMesh web core: dense monocular SLAM (frame-to-model ICP with per-frame depth-scale
// estimation + gyro prior), voxel-hashed colour TSDF fusion, ray casting, Surface Nets meshing.
// Pure JS, no DOM: runs in a Web Worker and in Node (for tests).
//
// Conventions
//   Camera: +x right, +y up, +z backwards (looks down -z). Pixel (u, v), v grows downwards.
//   Pose:   world = R * p_cam + t   (R row-major Float64Array(9), t Float64Array(3))
//   Depth model output is relative inverse depth ("disparity") d; metric depth z = 1 / (a*d + b),
//   with (a, b) estimated per frame together with the pose.

// ---------------------------------------------------------------- small linear algebra
export const mat3 = {
  identity: () => Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]),
  mul(A, B) {
    const C = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++)
      C[i * 3 + j] = A[i * 3] * B[j] + A[i * 3 + 1] * B[3 + j] + A[i * 3 + 2] * B[6 + j];
    return C;
  },
  transpose: (A) => Float64Array.from([A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]]),
  // Rodrigues: rotation matrix from axis-angle vector w
  exp(w0, w1, w2) {
    const th = Math.hypot(w0, w1, w2);
    if (th < 1e-12) return mat3.identity();
    const kx = w0 / th, ky = w1 / th, kz = w2 / th, c = Math.cos(th), s = Math.sin(th), v = 1 - c;
    return Float64Array.from([
      c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
      ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
      kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v]);
  },
  log(R) {
    const cos = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2));
    const th = Math.acos(cos);
    if (th < 1e-9) return [0, 0, 0];
    const k = th / (2 * Math.sin(th));
    return [(R[7] - R[5]) * k, (R[2] - R[6]) * k, (R[3] - R[1]) * k];
  },
  // re-orthonormalise (Gram-Schmidt on rows) to stop numerical drift
  orthonormalize(R) {
    const a = [R[0], R[1], R[2]], b = [R[3], R[4], R[5]];
    let n = Math.hypot(...a); a[0] /= n; a[1] /= n; a[2] /= n;
    const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    b[0] -= d * a[0]; b[1] -= d * a[1]; b[2] -= d * a[2];
    n = Math.hypot(...b); b[0] /= n; b[1] /= n; b[2] /= n;
    const c = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    return Float64Array.from([...a, ...b, ...c]);
  },
  angleDeg(A, B) { const w = mat3.log(mat3.mul(A, mat3.transpose(B))); return Math.hypot(...w) * 180 / Math.PI; },
};

// Solve symmetric positive-definite system H x = g (n x n, row-major) by Cholesky. Returns null if singular.
export function solveSPD(H, g, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = H[i * n + j];
      for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i === j) { if (s <= 1e-15) return null; L[i * n + i] = Math.sqrt(s); }
      else L[i * n + j] = s / L[j * n + j];
    }
  }
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = g[i]; for (let k = 0; k < i; k++) s -= L[i * n + k] * y[k]; y[i] = s / L[i * n + i]; }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = y[i]; for (let k = i + 1; k < n; k++) s -= L[k * n + i] * x[k]; x[i] = s / L[i * n + i]; }
  return x;
}

export function median(arr) {
  const a = Array.from(arr).filter(Number.isFinite).sort((x, y) => x - y);
  return a.length ? a[a.length >> 1] : NaN;
}

// ---------------------------------------------------------------- camera
export class Camera {
  constructor(fx, fy, cx, cy, w, h) { Object.assign(this, { fx, fy, cx, cy, w, h }); }
  scaled(w, h) {
    const sx = w / this.w, sy = h / this.h;
    // pixel-centre convention: continuous coord u maps to (u + 0.5) * s - 0.5
    return new Camera(this.fx * sx, this.fy * sy, (this.cx + 0.5) * sx - 0.5, (this.cy + 0.5) * sy - 0.5, w, h);
  }
}

// ---------------------------------------------------------------- TSDF volume
const B = 8, B3 = B * B * B;
const OFF = 1 << 20;   // block coordinate offset for key packing
const key3 = (x, y, z) => ((x + 1024) * 2048 + (y + 1024)) * 2048 + (z + 1024);
const unkey = (k) => { const z = k % 2048, r = (k - z) / 2048, y = r % 2048, x = (r - y) / 2048; return [x - 1024, y - 1024, z - 1024]; };

export class TSDF {
  constructor(voxel = 0.01, maxBlocks = 60000) {
    this.voxel = voxel;
    this.trunc = voxel * 4;
    this.bsize = voxel * B;
    this.maxBlocks = maxBlocks;
    this.blocks = new Map();     // key -> {sdf, w, r, g, b}
    this.dirty = new Set();
    this.meshCache = new Map();
    this.maxWeight = 50;
  }
  get blockCount() { return this.blocks.size; }
  newBlock() {
    return { sdf: new Float32Array(B3).fill(1), w: new Float32Array(B3), r: new Float32Array(B3), g: new Float32Array(B3), b: new Float32Array(B3) };
  }

  /** depth: Float32Array metric (0 = invalid), rgb: Uint8Array w*h*3, cam: Camera, R,t: pose */
  integrate(depth, rgb, cam, R, t, maxDepth = 3) {
    const { w, h, fx, fy, cx, cy } = cam, trunc = this.trunc, bs = this.bsize, vs = this.voxel;
    const touched = new Set();
    for (let v = 0; v < h; v += 2) for (let u = 0; u < w; u += 2) {
      const z = depth[v * w + u];
      if (!(z > 0 && z < maxDepth)) continue;
      const rx = (u - cx) / fx, ry = -(v - cy) / fy;
      for (const dz of [-trunc, 0, trunc]) {
        const zz = z + dz, px = rx * zz, py = ry * zz, pz = -zz;
        const X = R[0] * px + R[1] * py + R[2] * pz + t[0];
        const Y = R[3] * px + R[4] * py + R[5] * pz + t[1];
        const Z = R[6] * px + R[7] * py + R[8] * pz + t[2];
        touched.add(key3(Math.floor(X / bs), Math.floor(Y / bs), Math.floor(Z / bs)));
      }
    }
    // world -> camera: p = R^T (P - t)
    const Rt = mat3.transpose(R);
    let integrated = 0;
    for (const k of touched) {
      let blk = this.blocks.get(k);
      if (!blk) { if (this.blocks.size >= this.maxBlocks) continue; blk = this.newBlock(); this.blocks.set(k, blk); }
      const [bx, by, bz] = unkey(k);
      const ox = bx * bs, oy = by * bs, oz = bz * bs;
      let changed = false;
      for (let iz = 0; iz < B; iz++) for (let iy = 0; iy < B; iy++) for (let ix = 0; ix < B; ix++) {
        const X = ox + (ix + 0.5) * vs - t[0], Y = oy + (iy + 0.5) * vs - t[1], Z = oz + (iz + 0.5) * vs - t[2];
        const px = Rt[0] * X + Rt[1] * Y + Rt[2] * Z, py = Rt[3] * X + Rt[4] * Y + Rt[5] * Z, pz = Rt[6] * X + Rt[7] * Y + Rt[8] * Z;
        const zc = -pz;
        if (zc < 0.02) continue;
        const uf = fx * px / zc + cx, vf = -fy * py / zc + cy;
        if (uf < 0 || vf < 0 || uf > w - 1 || vf > h - 1) continue;
        const u0 = Math.min(w - 2, Math.floor(uf)), v0 = Math.min(h - 2, Math.floor(vf)), tu = uf - u0, tv = vf - v0;
        const k0 = v0 * w + u0, z00 = depth[k0], z10 = depth[k0 + 1], z01 = depth[k0 + w], z11 = depth[k0 + w + 1];
        const idx = Math.round(vf) * w + Math.round(uf);
        let zm;
        if (z00 > 0 && z10 > 0 && z01 > 0 && z11 > 0 &&
            Math.max(z00, z10, z01, z11) < Math.min(z00, z10, z01, z11) * 1.05) {
          zm = (z00 * (1 - tu) + z10 * tu) * (1 - tv) + (z01 * (1 - tu) + z11 * tu) * tv;
        } else zm = depth[idx];
        if (!(zm > 0 && zm < maxDepth)) continue;
        const diff = zm - zc;
        if (diff < -trunc) continue;
        const sdf = Math.min(1, diff / trunc);
        const i = (iz * B + iy) * B + ix;
        const ow = blk.w[i], obs = Math.max(0.2, 1 - zm / (maxDepth * 1.5)), nw = ow + obs;
        blk.sdf[i] = (blk.sdf[i] * ow + sdf * obs) / nw;
        if (diff < trunc) {
          blk.r[i] = (blk.r[i] * ow + rgb[idx * 3] * obs) / nw;
          blk.g[i] = (blk.g[i] * ow + rgb[idx * 3 + 1] * obs) / nw;
          blk.b[i] = (blk.b[i] * ow + rgb[idx * 3 + 2] * obs) / nw;
        }
        blk.w[i] = Math.min(nw, this.maxWeight);
        changed = true;
      }
      if (changed) {
        integrated++;
        for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++)
          this.dirty.add(key3(bx + dx, by + dy, bz + dz));
      }
    }
    return integrated;
  }

  /** Trilinear SDF (metres) at world point, NaN if any corner unobserved. */
  sample(X, Y, Z, minW = 0.3) {
    const vs = this.voxel;
    const fx = X / vs - 0.5, fy = Y / vs - 0.5, fz = Z / vs - 0.5;
    const x0 = Math.floor(fx), y0 = Math.floor(fy), z0 = Math.floor(fz);
    const tx = fx - x0, ty = fy - y0, tz = fz - z0;
    let acc = 0;
    for (let c = 0; c < 8; c++) {
      const vx = x0 + (c & 1), vy = y0 + ((c >> 1) & 1), vz = z0 + ((c >> 2) & 1);
      const bx = Math.floor(vx / B), by = Math.floor(vy / B), bz = Math.floor(vz / B);
      const blk = this.blocks.get(key3(bx, by, bz));
      if (!blk) return NaN;
      const i = ((vz - bz * B) * B + (vy - by * B)) * B + (vx - bx * B);
      if (blk.w[i] < minW) return NaN;
      acc += blk.sdf[i] * ((c & 1) ? tx : 1 - tx) * (((c >> 1) & 1) ? ty : 1 - ty) * (((c >> 2) & 1) ? tz : 1 - tz);
    }
    return acc * this.trunc;
  }

  /** Ray-cast the model from a pose: returns world points + normals (NaN where no hit). */
  raycast(cam, R, t, maxDepth = 3) {
    const { w, h, fx, fy, cx, cy } = cam, n = w * h;
    const pts = new Float32Array(n * 3).fill(NaN), nrm = new Float32Array(n * 3).fill(NaN);
    const trunc = this.trunc, vs = this.voxel, minStep = vs * 0.5;
    for (let v = 0; v < h; v++) for (let u = 0; u < w; u++) {
      const rx = (u - cx) / fx, ry = -(v - cy) / fy;
      let dx = R[0] * rx + R[1] * ry - R[2], dy = R[3] * rx + R[4] * ry - R[5], dz = R[6] * rx + R[7] * ry - R[8];
      const dl = Math.hypot(dx, dy, dz); dx /= dl; dy /= dl; dz /= dl;
      let s = 0.1, prev = NaN, prevS = 0;
      while (s < maxDepth * 1.2) {
        const X = t[0] + dx * s, Y = t[1] + dy * s, Z = t[2] + dz * s;
        const d = this.sample(X, Y, Z);
        if (Number.isNaN(d)) {
          // skip unallocated space quickly
          const blk = this.blocks.get(key3(Math.floor(X / this.bsize), Math.floor(Y / this.bsize), Math.floor(Z / this.bsize)));
          prev = NaN; s += blk ? minStep : this.bsize * 0.5; continue;
        }
        if (prev > 0 && d <= 0) {
          const sh = prevS + (s - prevS) * prev / (prev - d);
          const HX = t[0] + dx * sh, HY = t[1] + dy * sh, HZ = t[2] + dz * sh;
          const e = vs;
          const gx = this.sample(HX + e, HY, HZ) - this.sample(HX - e, HY, HZ);
          const gy = this.sample(HX, HY + e, HZ) - this.sample(HX, HY - e, HZ);
          const gz = this.sample(HX, HY, HZ + e) - this.sample(HX, HY, HZ - e);
          const gl = Math.hypot(gx, gy, gz);
          if (gl > 0 && Number.isFinite(gl)) {
            const o = (v * w + u) * 3;
            pts[o] = HX; pts[o + 1] = HY; pts[o + 2] = HZ;
            nrm[o] = gx / gl; nrm[o + 1] = gy / gl; nrm[o + 2] = gz / gl;
          }
          break;
        }
        if (prev < 0 && d > 0) break;   // exited the back of a surface
        prev = d; prevS = s;
        s += Math.max(minStep, Math.min(Math.abs(d), trunc) * 0.8);
      }
    }
    return { pts, nrm };
  }

  // ---- Surface Nets meshing (incremental per block)
  extractMesh(minW = 1.5) {
    for (const k of this.dirty) {
      if (!this.blocks.has(k)) { this.meshCache.delete(k); continue; }
      const m = this.meshBlock(k, minW);
      if (m.idx.length) this.meshCache.set(k, m); else this.meshCache.delete(k);
    }
    this.dirty.clear();
    let nv = 0, ni = 0;
    for (const m of this.meshCache.values()) { nv += m.pos.length / 3; ni += m.idx.length; }
    const pos = new Float32Array(nv * 3), nrm = new Float32Array(nv * 3), col = new Uint8Array(nv * 3), idx = new Uint32Array(ni);
    let vo = 0, io = 0;
    for (const m of this.meshCache.values()) {
      pos.set(m.pos, vo * 3); nrm.set(m.nrm, vo * 3); col.set(m.col, vo * 3);
      for (let i = 0; i < m.idx.length; i++) idx[io + i] = m.idx[i] + vo;
      vo += m.pos.length / 3; io += m.idx.length;
    }
    return { pos, nrm, col, idx };
  }

  meshBlock(k, minW) {
    const [bx, by, bz] = unkey(k);
    const N = B + 2, sdf = new Float32Array(N * N * N).fill(1), ok = new Uint8Array(N * N * N);
    const cr = new Float32Array(N * N * N * 3);
    const nb = [];
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++)
      nb.push(this.blocks.get(key3(bx + dx, by + dy, bz + dz)));
    const gi = (x, y, z) => ((z + 1) * N + (y + 1)) * N + (x + 1);
    for (let z = -1; z <= B; z++) for (let y = -1; y <= B; y++) for (let x = -1; x <= B; x++) {
      const ix = x < 0 ? 0 : x >= B ? 2 : 1, iy = y < 0 ? 0 : y >= B ? 2 : 1, iz = z < 0 ? 0 : z >= B ? 2 : 1;
      const blk = nb[iz * 9 + iy * 3 + ix];
      if (!blk) continue;
      const i = (((z + B) % B) * B + ((y + B) % B)) * B + ((x + B) % B);
      if (blk.w[i] < minW) continue;
      const g = gi(x, y, z);
      sdf[g] = blk.sdf[i]; ok[g] = 1;
      cr[g * 3] = blk.r[i]; cr[g * 3 + 1] = blk.g[i]; cr[g * 3 + 2] = blk.b[i];
    }
    const C = B + 1, cell = new Int32Array(C * C * C).fill(-1);
    const ci = (x, y, z) => ((z + 1) * C + (y + 1)) * C + (x + 1);
    const pos = [], nrm = [], col = [], idx = [];
    const vs = this.voxel, ox = bx * this.bsize, oy = by * this.bsize, oz = bz * this.bsize;
    const c = new Float32Array(8), g8 = new Int32Array(8);
    for (let z = -1; z < B; z++) for (let y = -1; y < B; y++) for (let x = -1; x < B; x++) {
      let valid = true, neg = false, posv = false;
      for (let q = 0; q < 8; q++) {
        const g = gi(x + (q & 1), y + ((q >> 1) & 1), z + ((q >> 2) & 1));
        if (!ok[g]) { valid = false; break; }
        g8[q] = g; c[q] = sdf[g]; if (c[q] < 0) neg = true; else posv = true;
      }
      if (!valid || !neg || !posv) continue;
      let ax = 0, ay = 0, az = 0, r = 0, gg = 0, bb = 0, n = 0;
      for (const [a, b] of EDGES) {
        if ((c[a] < 0) === (c[b] < 0)) continue;
        const tt = c[a] / (c[a] - c[b]);
        ax += (a & 1) + (((b & 1) - (a & 1)) * tt);
        ay += ((a >> 1) & 1) + ((((b >> 1) & 1) - ((a >> 1) & 1)) * tt);
        az += ((a >> 2) & 1) + ((((b >> 2) & 1) - ((a >> 2) & 1)) * tt);
        r += cr[g8[a] * 3] + (cr[g8[b] * 3] - cr[g8[a] * 3]) * tt;
        gg += cr[g8[a] * 3 + 1] + (cr[g8[b] * 3 + 1] - cr[g8[a] * 3 + 1]) * tt;
        bb += cr[g8[a] * 3 + 2] + (cr[g8[b] * 3 + 2] - cr[g8[a] * 3 + 2]) * tt;
        n++;
      }
      cell[ci(x, y, z)] = pos.length / 3;
      pos.push(ox + (ax / n + x + 0.5) * vs, oy + (ay / n + y + 0.5) * vs, oz + (az / n + z + 0.5) * vs);
      let nx = (c[1] + c[3] + c[5] + c[7]) - (c[0] + c[2] + c[4] + c[6]);
      let ny = (c[2] + c[3] + c[6] + c[7]) - (c[0] + c[1] + c[4] + c[5]);
      let nz = (c[4] + c[5] + c[6] + c[7]) - (c[0] + c[1] + c[2] + c[3]);
      const nl = Math.hypot(nx, ny, nz) || 1;
      nrm.push(nx / nl, ny / nl, nz / nl);
      col.push(Math.round(r / n), Math.round(gg / n), Math.round(bb / n));
    }
    for (let z = 0; z < B; z++) for (let y = 0; y < B; y++) for (let x = 0; x < B; x++) {
      const g0 = gi(x, y, z);
      if (!ok[g0]) continue;
      const s0 = sdf[g0] < 0;
      for (let axis = 0; axis < 3; axis++) {
        const g1 = axis === 0 ? gi(x + 1, y, z) : axis === 1 ? gi(x, y + 1, z) : gi(x, y, z + 1);
        if (!ok[g1] || (sdf[g1] < 0) === s0) continue;
        const cs = axis === 0 ? [[x, y - 1, z - 1], [x, y, z - 1], [x, y, z], [x, y - 1, z]]
          : axis === 1 ? [[x - 1, y, z - 1], [x - 1, y, z], [x, y, z], [x, y, z - 1]]
            : [[x - 1, y - 1, z], [x, y - 1, z], [x, y, z], [x - 1, y, z]];
        const q = cs.map(([a, b, cz]) => cell[ci(a, b, cz)]);
        if (q[0] < 0 || q[1] < 0 || q[2] < 0 || q[3] < 0) continue;
        if (s0) idx.push(q[0], q[1], q[2], q[0], q[2], q[3]);
        else idx.push(q[0], q[2], q[1], q[0], q[3], q[2]);
      }
    }
    return { pos: new Float32Array(pos), nrm: new Float32Array(nrm), col: new Uint8Array(col), idx: new Uint32Array(idx) };
  }
}
const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];

// ---------------------------------------------------------------- tracker
/**
 * Fit the per-frame depth mapping 1/z = a*d + b by projecting the existing model (world points
 * ray-cast from the last keyframe) into the current camera at pose (R, t) and comparing the model's
 * depth with the frame's disparity there. Robust (iteratively trimmed) weighted least squares.
 */
export function fitScale(disp, cam, model, R, t, maxDepth = 3, bPrior = 0, bLam = 0) {
  const { w, h, fx, fy, cx, cy } = cam, Rt = mat3.transpose(R);
  const xs = [], ys = [];
  const P = model.pts, n = P.length / 3;
  for (let i = 0; i < n; i++) {
    const X = P[i * 3] - t[0];
    if (Number.isNaN(X)) continue;
    const Y = P[i * 3 + 1] - t[1], Z = P[i * 3 + 2] - t[2];
    const qx = Rt[0] * X + Rt[1] * Y + Rt[2] * Z, qy = Rt[3] * X + Rt[4] * Y + Rt[5] * Z, qz = Rt[6] * X + Rt[7] * Y + Rt[8] * Z;
    const z = -qz;
    if (z < 0.08 || z > maxDepth) continue;
    const u = fx * qx / z + cx, v = -fy * qy / z + cy;
    if (u < 1 || v < 1 || u >= w - 2 || v >= h - 2) continue;
    const u0 = Math.floor(u), v0 = Math.floor(v), tu = u - u0, tv = v - v0, k = v0 * w + u0;
    const d = (disp[k] * (1 - tu) + disp[k + 1] * tu) * (1 - tv) + (disp[k + w] * (1 - tu) + disp[k + w + 1] * tu) * tv;
    // reject samples on depth discontinuities of the disparity map
    const dmin = Math.min(disp[k], disp[k + 1], disp[k + w], disp[k + w + 1]), dmax = Math.max(disp[k], disp[k + 1], disp[k + w], disp[k + w + 1]);
    if (dmax > dmin * 1.04) continue;
    xs.push(d); ys.push(1 / z);
  }
  if (xs.length < 200) return null;
  let keep = xs.map(() => true), a = 1, b = 0;
  for (let it = 0; it < 5; it++) {
    let sw = 0, sx = 0, sy = 0, sxx = 0, sxy = 0;
    for (let i = 0; i < xs.length; i++) if (keep[i]) {
      const wgt = 1;                                       // errors in inverse depth: the network's native space; far points count less
      sw += wgt; sx += wgt * xs[i]; sy += wgt * ys[i]; sxx += wgt * xs[i] * xs[i]; sxy += wgt * xs[i] * ys[i];
    }
    // minimise sum w (a x + b - y)^2 + lam*sw*(b - bPrior)^2   (lam = Infinity -> b fixed)
    if (!Number.isFinite(bLam)) { b = bPrior; a = (sxy - b * sx) / sxx; }
    else {
      const L = bLam * sw, den = sxx * (sw + L) - sx * sx;
      if (!(Math.abs(den) > 1e-12)) return null;
      a = ((sw + L) * sxy - sx * (sy + L * bPrior)) / den;
      b = (sy + L * bPrior - a * sx) / (sw + L);
    }
    const rel = xs.map((x, i) => Math.abs((a * x + b) / ys[i] - 1));
    const med = median(rel.filter((_, i) => keep[i]));
    const thr = Math.max(3 * med, 0.01);
    keep = rel.map(r => r <= thr);
  }
  const rel = xs.map((x, i) => Math.abs((a * x + b) / ys[i] - 1)).filter((_, i) => keep[i]);
  return a > 0 ? { a, b, err: median(rel), n: rel.length } : null;
}

/**
 * 6-DoF pose by point-to-plane ICP (Gauss-Newton, Huber, projective association against the
 * ray-cast model of the last keyframe), with fixed depth mapping (a, b) and optional gyro prior.
 */
export function icp({ disp, cam, model, refCam, refR, refT, R0, t0, a, b, gyroR = null, gyroTrust = 1, iters = 8, gate0 = 0.1, maxDepth = 3 }) {
  const { w, h, fx, fy, cx, cy } = cam;
  let R = Float64Array.from(R0), t = Float64Array.from(t0);
  const refRt = mat3.transpose(refR), rf = refCam;
  // metric camera-frame points of this frame
  const pc = new Float32Array(w * h * 3).fill(NaN);
  for (let v = 1; v < h - 1; v++) for (let u = 1; u < w - 1; u++) {
    const den = a * disp[v * w + u] + b;
    if (!(den > 1 / maxDepth)) continue;
    const z = 1 / den; if (z < 0.08) continue;
    const o = (v * w + u) * 3;
    pc[o] = (u - cx) / fx * z; pc[o + 1] = -(v - cy) / fy * z; pc[o + 2] = -z;
  }
  let stats = { inliers: 0, used: 0, rms: Infinity };
  for (let it = 0; it < iters; it++) {
    const H = new Float64Array(36), g = new Float64Array(6);
    let sw = 0, swr2 = 0, inl = 0, used = 0;
    const gate = Math.max(0.025, gate0 * Math.pow(0.65, it));
    for (let i = 0; i < w * h; i++) {
      const px = pc[i * 3];
      if (Number.isNaN(px)) continue;
      const py = pc[i * 3 + 1], pz = pc[i * 3 + 2];
      const RPx = R[0] * px + R[1] * py + R[2] * pz, RPy = R[3] * px + R[4] * py + R[5] * pz, RPz = R[6] * px + R[7] * py + R[8] * pz;
      const Px = RPx + t[0], Py = RPy + t[1], Pz = RPz + t[2];
      const X = Px - refT[0], Y = Py - refT[1], Z = Pz - refT[2];
      const qx = refRt[0] * X + refRt[1] * Y + refRt[2] * Z, qy = refRt[3] * X + refRt[4] * Y + refRt[5] * Z, qz = refRt[6] * X + refRt[7] * Y + refRt[8] * Z;
      const zr = -qz;
      if (zr < 0.05) continue;
      const ur = Math.round(rf.fx * qx / zr + rf.cx), vr = Math.round(-rf.fy * qy / zr + rf.cy);
      if (ur < 0 || vr < 0 || ur >= rf.w || vr >= rf.h) continue;
      const o = (vr * rf.w + ur) * 3, mx = model.pts[o];
      if (Number.isNaN(mx)) continue;
      used++;
      const ex = Px - mx, ey = Py - model.pts[o + 1], ez = Pz - model.pts[o + 2];
      if (ex * ex + ey * ey + ez * ez > gate * gate) continue;
      const nx = model.nrm[o], ny = model.nrm[o + 1], nz = model.nrm[o + 2];
      const r = nx * ex + ny * ey + nz * ez;
      inl++;
      const J0 = RPy * nz - RPz * ny, J1 = RPz * nx - RPx * nz, J2 = RPx * ny - RPy * nx;
      const J = [J0, J1, J2, nx, ny, nz];
      const k = 0.008, ar = Math.abs(r);
      const wgt = (ar <= k ? 1 : k / ar) / ((0.2 - pz) * (0.2 - pz));   // monocular depth error grows ~z^2
      for (let p = 0; p < 6; p++) { g[p] -= wgt * J[p] * r; for (let q = 0; q <= p; q++) H[p * 6 + q] += wgt * J[p] * J[q]; }
      sw += wgt; swr2 += wgt * r * r;
    }
    stats = { inliers: inl, used, rms: Math.sqrt(swr2 / Math.max(sw, 1e-9)) };
    if (inl < 150) return { ok: false, R, t, ...stats, reason: 'too few matches' };
    for (let p = 0; p < 6; p++) for (let q = p + 1; q < 6; q++) H[p * 6 + q] = H[q * 6 + p];
    if (gyroR) {
      const lam = gyroTrust * sw * 2;
      const e = mat3.log(mat3.mul(R, mat3.transpose(gyroR)));
      for (let p = 0; p < 3; p++) { H[p * 6 + p] += lam; g[p] -= lam * e[p]; }
    }
    for (let p = 0; p < 6; p++) H[p * 6 + p] *= 1.0001;
    const x = solveSPD(H, g, 6);
    if (!x) return { ok: false, R, t, ...stats, reason: 'degenerate view' };
    R = mat3.orthonormalize(mat3.mul(mat3.exp(x[0], x[1], x[2]), R));
    t[0] += x[3]; t[1] += x[4]; t[2] += x[5];
    if (Math.hypot(x[0], x[1], x[2]) < 2e-5 && Math.hypot(x[3], x[4], x[5]) < 2e-5) break;
  }
  const ratio = stats.inliers / Math.max(1, stats.used);
  return { ok: true, R, t, ...stats, ratio };
}

/** Alternate scale fit and ICP. */
export function track({ disp, cam, model, refCam, refR, refT, R0, t0, a0, b0, gyroR = null, maxDepth = 3, rounds = 3, bLam = 0 }) {
  let R = R0, t = t0, a = a0, b = b0, res = null, sc = null;
  for (let k = 0; k < rounds; k++) {
    sc = fitScale(disp, cam, model, R, t, maxDepth, b0, bLam);
    if (!sc) return { ok: false, R, t, a, b, reason: 'not enough overlap with the model' };
    a = sc.a; b = sc.b;
    res = icp({ disp, cam, model, refCam, refR, refT, R0: R, t0: t, a, b, gyroR, gate0: k === 0 ? 0.12 : 0.05, maxDepth });
    if (!res.ok) return { ...res, a, b };
    R = res.R; t = res.t;
  }
  sc = fitScale(disp, cam, model, R, t, maxDepth, b0, bLam) || sc;
  a = sc.a; b = sc.b;
  // Sanity: a real frame can't move far or change its depth mapping wildly between keyframes
  const jump = Math.hypot(t[0] - t0[0], t[1] - t0[1], t[2] - t0[2]);
  const mapJump = Math.abs(a / a0 - 1) > 0.35 || Math.abs(b - b0) > 0.25 * a0;
  const ok = res.inliers >= 300 && res.ratio > 0.4 && res.rms < 0.015 && sc.err < 0.06 && jump < 0.15 && !mapJump;
  return { ok, R, t, a, b, rms: res.rms, ratio: res.ratio, inliers: res.inliers, scaleErr: sc.err,
    reason: ok ? '' : jump >= 0.15 || mapJump ? 'implausible jump' : `weak alignment (match ${Math.round(res.ratio * 100)}%, depth fit ${(sc.err * 100).toFixed(1)}%)` };
}

// ---------------------------------------------------------------- helpers
/** disparity -> metric depth with edge cleanup */
export function dispToDepth(disp, w, h, a, b, maxDepth = 3, edgeRel = 0.05) {
  const z = new Float32Array(w * h);
  for (let i = 0; i < w * h; i++) { const den = a * disp[i] + b; const zz = den > 0 ? 1 / den : 0; z[i] = zz > 0.08 && zz < maxDepth ? zz : 0; }
  const out = new Float32Array(w * h);
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x, c = z[i];
    if (!c) continue;
    const lim = c * edgeRel;
    if (Math.abs(z[i - 1] - c) > lim || Math.abs(z[i + 1] - c) > lim || Math.abs(z[i - w] - c) > lim || Math.abs(z[i + w] - c) > lim) continue;
    out[i] = c;
  }
  return out;
}

/** Bilinear resample of a float map */
export function resample(src, sw, sh, dw, dh) {
  const out = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const fy = Math.min(sh - 1.001, Math.max(0, (y + 0.5) * sh / dh - 0.5)), y0 = Math.floor(fy), ty = fy - y0;
    for (let x = 0; x < dw; x++) {
      const fx = Math.min(sw - 1.001, Math.max(0, (x + 0.5) * sw / dw - 0.5)), x0 = Math.floor(fx), tx = fx - x0;
      const i = y0 * sw + x0;
      out[y * dw + x] = (src[i] * (1 - tx) + src[i + 1] * tx) * (1 - ty) + (src[i + sw] * (1 - tx) + src[i + sw + 1] * tx) * ty;
    }
  }
  return out;
}

export { B as BLOCK, key3, unkey };

// ---------------------------------------------------------------- full pipeline
/**
 * SlamSystem: feed it frames { disp (Float32 at cam res), rgb (Uint8 w*h*3), gyroDelta (3x3 body-frame
 * rotation since previous frame, or null) }. It tracks, fuses, and exposes pose + mesh.
 */
export class SlamSystem {
  constructor({ cam, voxel = 0.01, startDistance = 0.6, maxDepth = 2.5, trackScale = 0.5, shiftLam = 4 }) {
    this.shiftLam = shiftLam;
    this.cam = cam;                                   // fusion camera (e.g. 120x160)
    this.tcam = cam.scaled(Math.round(cam.w * trackScale), Math.round(cam.h * trackScale));   // tracking/raycast camera
    this.vol = new TSDF(voxel);
    this.startDistance = startDistance;
    this.maxDepth = maxDepth;
    this.R = mat3.identity(); this.t = new Float64Array(3);
    this.vel = new Float64Array(3);
    this.a = 1; this.b = 0;
    this.frames = 0; this.fused = 0; this.lost = 0;
    this.lastKeyR = null; this.lastKeyT = null;
    this.model = null;
    this.status = 'waiting for first frame';
    this.trajectory = [];
  }

  /** Normalise disparity so its median is 1 (keeps a,b well scaled across frames). */
  static normalize(disp) {
    const m = median(disp.filter((x, i) => (i & 7) === 0 && x > 0));
    const out = new Float32Array(disp.length);
    for (let i = 0; i < disp.length; i++) out[i] = disp[i] / m;
    return out;
  }

  process({ disp, rgb, gyroDelta = null }) {
    const cam = this.cam, tc = this.tcam;
    const dn = SlamSystem.normalize(disp);
    this.frames++;

    if (this.fused === 0) {
      // Bootstrap: assume the scene's median depth is startDistance, no shift.
      this.a = 1 / this.startDistance; this.b = 0;
      const z = dispToDepth(dn, cam.w, cam.h, this.a, this.b, this.maxDepth);
      this.vol.integrate(z, rgb, cam, this.R, this.t, this.maxDepth);
      this.fused = 1;
      this.afterFuse();
      this.status = 'tracking';
      return { ok: true, R: this.R, t: this.t, fused: true };
    }

    const R0 = gyroDelta ? mat3.orthonormalize(mat3.mul(this.R, gyroDelta)) : this.R;
    const t0 = Float64Array.from([this.t[0] + this.vel[0], this.t[1] + this.vel[1], this.t[2] + this.vel[2]]);
    const dsmall = resample(dn, cam.w, cam.h, tc.w, tc.h);
    let res = track({ disp: dsmall, cam: tc, model: this.model, refCam: tc, refR: this.lastKeyR, refT: this.lastKeyT,
      R0, t0, a0: this.a, b0: this.b, gyroR: gyroDelta ? R0 : null, maxDepth: this.maxDepth, bLam: gyroDelta ? 0 : this.shiftLam });
    if (!res.ok && this.lost > 0) {
      // recovery attempt: start from the last good pose with zero velocity
      res = track({ disp: dsmall, cam: tc, model: this.model, refCam: tc, refR: this.lastKeyR, refT: this.lastKeyT,
        R0: this.lastKeyR, t0: this.lastKeyT, a0: this.a, b0: this.b, gyroR: null, maxDepth: this.maxDepth, bLam: this.shiftLam });
    }
    this.lastTrack = res;
    if (!res.ok) {
      this.lost++;
      if (gyroDelta) this.R = R0;                      // keep orientation alive from the gyro
      this.vel.fill(0);
      this.status = 'lost: ' + res.reason;
      return { ok: false, R: this.R, t: this.t, reason: res.reason };
    }
    this.lost = 0;
    for (let i = 0; i < 3; i++) this.vel[i] = 0.5 * (res.t[i] - this.t[i]);   // damped constant velocity
    this.R = res.R; this.t = res.t; this.a = res.a; this.b = res.b;
    this.trajectory.push({ R: Float64Array.from(this.R), t: Float64Array.from(this.t) });
    const z = dispToDepth(dn, cam.w, cam.h, this.a, this.b, this.maxDepth);
    this.vol.integrate(z, rgb, cam, this.R, this.t, this.maxDepth);
    this.fused++;
    this.afterFuse();
    this.status = 'tracking';
    return { ok: true, R: this.R, t: this.t, fused: true, rms: res.rms, ratio: res.ratio };
  }

  afterFuse() {
    this.model = this.vol.raycast(this.tcam, this.R, this.t, this.maxDepth);
    this.lastKeyR = Float64Array.from(this.R); this.lastKeyT = Float64Array.from(this.t);
  }

  reset() {
    this.vol = new TSDF(this.vol.voxel);
    this.R = mat3.identity(); this.t = new Float64Array(3); this.vel = new Float64Array(3);
    this.fused = 0; this.frames = 0; this.lost = 0; this.model = null; this.trajectory = [];
  }
}
