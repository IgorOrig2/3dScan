/**
 * SenseForge — ICP for aligning scan fragments / frames.
 *
 * Point-to-plane metric (the same family KinectFusion uses): each source point
 * is paired with the nearest target point and pushed along that target's
 * normal until it lies on the local tangent plane. It converges in far fewer
 * iterations than point-to-point and is insensitive to target sample spacing,
 * which matters when aligning a dense depth frame to a sparse fused mesh.
 * Falls back to a trimmed point-to-point (Umeyama) fit when the target has no
 * normals and `pointToPlane` is disabled.
 *
 * Linearised per iteration: p' = M·p, residual r = (p' − q)·n, solve for a
 * small rotation vector w and translation t with  (w × p' + t)·n = −r, then
 * compose M ← T(t)·R(w)·M. Robustness: worst correspondences are trimmed and
 * the 6×6 normal equations get a little Levenberg damping.
 */

import type { PointCloud } from './mesh';
import { bounds } from './mesh';
import { SpatialHashLite, estimateNormals, rigidAlign } from './processing';

export interface ICPOptions {
  iterations?: number;
  /** correspondences further than this (metres) are rejected */
  maxDistance?: number;
  /** keep only this fraction of the best correspondences (0.6 = trimmed ICP) */
  trim?: number;
  /** stop when the RMS improvement drops below this */
  epsilon?: number;
  /** use the point-to-plane metric (default true); needs/derives target normals */
  pointToPlane?: boolean;
  /** initial source -> target transform (e.g. the previous frame's motion) */
  initial?: Float64Array;
  withScale?: boolean;
  onProgress?: (fraction: number, rms: number) => void;
}

export interface ICPResult {
  /** 4x4 row-major matrix mapping source -> target */
  matrix: Float64Array;
  /** RMS residual of the accepted correspondences (along the normal when point-to-plane) */
  rms: number;
  iterations: number;
  correspondences: number;
  converged: boolean;
  metric: 'point-to-plane' | 'point-to-point';
}

export function icpRegister(source: PointCloud, target: PointCloud, opts: ICPOptions = {}): ICPResult {
  const iterations = opts.iterations ?? 24;
  const maxDistance = opts.maxDistance ?? 0.05;
  const trim = opts.trim ?? 0.7;
  const epsilon = opts.epsilon ?? 1e-6;

  const sp = new Float32Array(source.positions);
  const tp = target.positions;
  const sn = sp.length / 3;
  const tn = tp.length / 3;
  const identity = () => ({
    matrix: identity4(), rms: 0, iterations: 0, correspondences: 0, converged: false,
    metric: 'point-to-plane' as const,
  });
  if (sn < 4 || tn < 4) return identity();

  const bb = bounds(tp, tn);
  const grid = new SpatialHashLite(tp, Math.max(bb.diagonal / 180, maxDistance / 2, 1e-6));

  // Target normals: use the ones shipped with the cloud, else estimate them
  // from the k-nearest neighbours (sign is irrelevant for the metric).
  const usePlane = opts.pointToPlane !== false;
  let tn3: Float32Array | undefined;
  if (usePlane) {
    if (target.normals && target.normals.length === tn * 3) tn3 = target.normals;
    else tn3 = estimateNormals(target, 16, [bb.center[0], bb.center[1], bb.center[2] + bb.diagonal]);
  }

  // Subsample the source so each iteration stays interactive.
  const stride = Math.max(1, Math.floor(sn / 6000));
  const probe: number[] = [];
  for (let i = 0; i < sn; i += stride) probe.push(i);

  type Pair = { i: number; j: number; d: number; r: number };
  const pairs: Pair[] = [];

  let M = opts.initial ? Float64Array.from(opts.initial) : identity4();
  let prevRms = Infinity;
  let lastRms = Infinity;
  let corr = 0;
  let converged = false;
  let used = 0;

  for (let it = 0; it < iterations; it++) {
    used = it + 1;
    pairs.length = 0;
    for (const i of probe) {
      const x = sp[i * 3], y = sp[i * 3 + 1], z = sp[i * 3 + 2];
      const px = M[0] * x + M[1] * y + M[2] * z + M[3];
      const py = M[4] * x + M[5] * y + M[6] * z + M[7];
      const pz = M[8] * x + M[9] * y + M[10] * z + M[11];
      const j = nearestInGrid(grid, tp, px, py, pz, maxDistance);
      if (j < 0) continue;
      const dx = tp[j * 3] - px, dy = tp[j * 3 + 1] - py, dz = tp[j * 3 + 2] - pz;
      const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
      if (d > maxDistance) continue;
      const r = tn3 ? dx * tn3[j * 3] + dy * tn3[j * 3 + 1] + dz * tn3[j * 3 + 2] : d;
      pairs.push({ i, j, d, r: Math.abs(r) });
    }
    if (pairs.length < 6) break;
    corr = pairs.length;

    // trimmed ICP: drop the worst correspondences before fitting
    pairs.sort((a, b) => a.r - b.r);
    const keep = Math.max(6, Math.floor(pairs.length * trim));

    // RMS of what we are about to keep
    let acc = 0;
    for (let t = 0; t < keep; t++) acc += pairs[t].r * pairs[t].r;
    lastRms = Math.sqrt(acc / keep);

    if (tn3) {
      // ---- point-to-plane linearised step ------------------------------
      // unknown x = [w, t]; row = [p' × n, n], rhs = −(p' − q)·n
      const A = new Float64Array(36), b = new Float64Array(6);
      for (let t = 0; t < keep; t++) {
        const { i, j } = pairs[t];
        const x = sp[i * 3], y = sp[i * 3 + 1], z = sp[i * 3 + 2];
        const px = M[0] * x + M[1] * y + M[2] * z + M[3];
        const py = M[4] * x + M[5] * y + M[6] * z + M[7];
        const pz = M[8] * x + M[9] * y + M[10] * z + M[11];
        const nx = tn3[j * 3], ny = tn3[j * 3 + 1], nz = tn3[j * 3 + 2];
        const nl = Math.hypot(nx, ny, nz) || 1;
        const ux = nx / nl, uy = ny / nl, uz = nz / nl;
        const row = [
          py * uz - pz * uy, pz * ux - px * uz, px * uy - py * ux, // p' × n
          ux, uy, uz,
        ];
        const rhs = -((px - tp[j * 3]) * ux + (py - tp[j * 3 + 1]) * uy + (pz - tp[j * 3 + 2]) * uz);
        for (let a = 0; a < 6; a++) {
          b[a] += row[a] * rhs;
          for (let c = 0; c <= a; c++) A[a * 6 + c] += row[a] * row[c];
        }
      }
      for (let a = 0; a < 6; a++) for (let c = a + 1; c < 6; c++) A[a * 6 + c] = A[c * 6 + a];
      // Levenberg damping keeps degenerate geometry (a flat wall) from blowing up
      let tr = 0;
      for (let a = 0; a < 6; a++) tr += A[a * 6 + a];
      const damp = tr * 1e-6 + 1e-12;
      for (let a = 0; a < 6; a++) A[a * 6 + a] += damp;
      const sol = solve6(A, b);
      if (!sol) { converged = true; break; }
      M = mul4(expandSmallTransform(sol[0], sol[1], sol[2], sol[3], sol[4], sol[5]), M);
    } else {
      // ---- point-to-point trimmed Umeyama fit ---------------------------
      const s2 = new Float32Array(keep * 3);
      const d2 = new Float32Array(keep * 3);
      for (let t = 0; t < keep; t++) {
        const si = pairs[t].i * 3, tj = pairs[t].j * 3;
        s2[t * 3] = sp[si]; s2[t * 3 + 1] = sp[si + 1]; s2[t * 3 + 2] = sp[si + 2];
        d2[t * 3] = tp[tj]; d2[t * 3 + 1] = tp[tj + 1]; d2[t * 3 + 2] = tp[tj + 2];
      }
      M = rigidAlign(s2, d2, keep, opts.withScale ?? false).matrix;
    }

    opts.onProgress?.((it + 1) / iterations, lastRms);
    if (Math.abs(prevRms - lastRms) < epsilon) { converged = true; break; }
    prevRms = lastRms;
  }

  return {
    matrix: M, rms: lastRms, iterations: used, correspondences: corr, converged,
    metric: tn3 ? 'point-to-plane' : 'point-to-point',
  };
}

/** Rotation-vector + translation (world frame) → 4x4 row-major matrix. */
function expandSmallTransform(
  wx: number, wy: number, wz: number, tx: number, ty: number, tz: number,
): Float64Array {
  const angle = Math.hypot(wx, wy, wz);
  const M = identity4();
  if (angle < 1e-12) {
    M[3] = tx; M[7] = ty; M[11] = tz;
    return M;
  }
  const kx = wx / angle, ky = wy / angle, kz = wz / angle;
  const c = Math.cos(angle), s = Math.sin(angle), C = 1 - c;
  M[0] = c + kx * kx * C;       M[1] = kx * ky * C - kz * s;  M[2] = kx * kz * C + ky * s;
  M[4] = ky * kx * C + kz * s;  M[5] = c + ky * ky * C;       M[6] = ky * kz * C - kx * s;
  M[8] = kz * kx * C - ky * s;  M[9] = kz * ky * C + kx * s;  M[10] = c + kz * kz * C;
  M[3] = tx; M[7] = ty; M[11] = tz;
  return M;
}

function mul4(a: Float64Array, b: Float64Array): Float64Array {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
    }
  }
  return o;
}

/** Symmetric 6×6 Gaussian elimination with partial pivoting; null if singular. */
function solve6(A: Float64Array, b: Float64Array): Float64Array | null {
  const n = 6;
  const a = new Float64Array(n * (n + 1));
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) a[r * (n + 1) + c] = A[r * n + c];
    a[r * (n + 1) + n] = b[r];
  }
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(a[r * (n + 1) + col]) > Math.abs(a[piv * (n + 1) + col])) piv = r;
    if (Math.abs(a[piv * (n + 1) + col]) < 1e-18) return null;
    if (piv !== col) {
      for (let c = 0; c <= n; c++) {
        const t = a[col * (n + 1) + c]; a[col * (n + 1) + c] = a[piv * (n + 1) + c]; a[piv * (n + 1) + c] = t;
      }
    }
    const d = a[col * (n + 1) + col];
    for (let r = col + 1; r < n; r++) {
      const f = a[r * (n + 1) + col] / d;
      if (f === 0) continue;
      for (let c = col; c <= n; c++) a[r * (n + 1) + c] -= f * a[col * (n + 1) + c];
    }
  }
  const x = new Float64Array(n);
  for (let r = n - 1; r >= 0; r--) {
    let s = a[r * (n + 1) + n];
    for (let c = r + 1; c < n; c++) s -= a[r * (n + 1) + c] * x[c];
    x[r] = s / a[r * (n + 1) + r];
  }
  return x;
}

function nearestInGrid(grid: SpatialHashLite, pts: Float32Array, x: number, y: number, z: number, maxRadius: number): number {
  let radius = grid.searchRadius();
  for (let attempt = 0; attempt < 8 && radius <= maxRadius * 4; attempt++) {
    const candidates = grid.withinPoint(x, y, z, radius);
    if (candidates.length > 0) {
      let best = -1, bd = Infinity;
      for (const j of candidates) {
        const dx = pts[j * 3] - x, dy = pts[j * 3 + 1] - y, dz = pts[j * 3 + 2] - z;
        const d = dx * dx + dy * dy + dz * dz;
        if (d < bd) { bd = d; best = j; }
      }
      return best;
    }
    radius *= 2;
  }
  return -1;
}

function identity4(): Float64Array {
  const m = new Float64Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}
