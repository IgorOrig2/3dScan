/**
 * SenseForge — mesh & point-cloud processing pipeline.
 *
 * Pure functions over flat typed arrays. No three.js, no DOM: everything here is
 * unit-testable and reused by the scan fusion path, the editor and the exporter.
 */

import {
  type Mesh, type PointCloud, type AABB,
  bounds, compactMesh, vertexCount, computeVertexNormals, faceNormal,
} from './mesh';

/* ------------------------------------------------------------------ */
/* Small linear algebra helpers                                        */
/* ------------------------------------------------------------------ */

/** Cyclic Jacobi eigen-decomposition of a symmetric 3x3 matrix (row-major). */
export function jacobiEigen(input: ArrayLike<number>): { values: Float64Array; vectors: Float64Array } {
  const m = new Float64Array(9);
  for (let i = 0; i < 9; i++) m[i] = input[i];
  const v = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

  for (let sweep = 0; sweep < 24; sweep++) {
    const off = Math.abs(m[1]) + Math.abs(m[2]) + Math.abs(m[5]);
    if (off < 1e-14) break;
    for (let p = 0; p < 2; p++) {
      for (let q = p + 1; q < 3; q++) {
        const apq = m[p * 3 + q];
        if (Math.abs(apq) < 1e-16) continue;
        const app = m[p * 3 + p];
        const aqq = m[q * 3 + q];
        const theta = (aqq - app) / (2 * apq);
        const t = (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < 3; k++) {
          const mkp = m[k * 3 + p], mkq = m[k * 3 + q];
          m[k * 3 + p] = c * mkp - s * mkq;
          m[k * 3 + q] = s * mkp + c * mkq;
        }
        for (let k = 0; k < 3; k++) {
          const mpk = m[p * 3 + k], mqk = m[q * 3 + k];
          m[p * 3 + k] = c * mpk - s * mqk;
          m[q * 3 + k] = s * mpk + c * mqk;
        }
        for (let k = 0; k < 3; k++) {
          const vkp = v[k * 3 + p], vkq = v[k * 3 + q];
          v[k * 3 + p] = c * vkp - s * vkq;
          v[k * 3 + q] = s * vkp + c * vkq;
        }
      }
    }
  }
  return { values: new Float64Array([m[0], m[4], m[8]]), vectors: v };
}

/** Umeyama / Kabsch: best-fit rigid (+optional uniform scale) transform src -> dst. */
export function rigidAlign(
  src: Float32Array, dst: Float32Array, count: number, withScale = false,
): { matrix: Float64Array; rms: number } {
  const ma = new Float64Array(3), mb = new Float64Array(3);
  for (let i = 0; i < count; i++) {
    ma[0] += src[i * 3]; ma[1] += src[i * 3 + 1]; ma[2] += src[i * 3 + 2];
    mb[0] += dst[i * 3]; mb[1] += dst[i * 3 + 1]; mb[2] += dst[i * 3 + 2];
  }
  for (let k = 0; k < 3; k++) { ma[k] /= count; mb[k] /= count; }

  // covariance H = sum (a-ma)(b-mb)^T
  const H = new Float64Array(9);
  let varSrc = 0;
  for (let i = 0; i < count; i++) {
    const ax = src[i * 3] - ma[0], ay = src[i * 3 + 1] - ma[1], az = src[i * 3 + 2] - ma[2];
    const bx = dst[i * 3] - mb[0], by = dst[i * 3 + 1] - mb[1], bz = dst[i * 3 + 2] - mb[2];
    varSrc += ax * ax + ay * ay + az * az;
    H[0] += ax * bx; H[1] += ax * by; H[2] += ax * bz;
    H[3] += ay * bx; H[4] += ay * by; H[5] += ay * bz;
    H[6] += az * bx; H[7] += az * by; H[8] += az * bz;
  }

  // SVD of 3x3 via eigen of H^T H and H H^T
  const HtH = new Float64Array(9);
  const HHt = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let a = 0, b = 0;
      for (let k = 0; k < 3; k++) {
        a += H[k * 3 + i] * H[k * 3 + j];
        b += H[i * 3 + k] * H[j * 3 + k];
      }
      HtH[i * 3 + j] = a; HHt[i * 3 + j] = b;
    }
  }
  const eV = jacobiEigen(HtH);   // columns of V
  const eU = jacobiEigen(HHt);   // columns of U (fallback only)

  // sort V by descending singular value
  const order = [0, 1, 2].sort((x, y) => eV.values[y] - eV.values[x]);
  const V = new Float64Array(9);
  const sig = new Float64Array(3);
  for (let c = 0; c < 3; c++) {
    sig[c] = Math.sqrt(Math.max(0, eV.values[order[c]]));
    for (let r = 0; r < 3; r++) V[r * 3 + c] = eV.vectors[r * 3 + order[c]];
  }

  // u_k = H v_k / sigma_k. Deriving U from V (rather than from an independent
  // eigen-decomposition of H H^T) is what keeps the singular-vector signs paired.
  const U = new Float64Array(9);
  let degenerate = false;
  for (let c = 0; c < 3; c++) {
    if (sig[c] < 1e-12) { degenerate = true; break; }
    for (let r = 0; r < 3; r++) {
      U[r * 3 + c] = (H[r * 3] * V[c] + H[r * 3 + 1] * V[3 + c] + H[r * 3 + 2] * V[6 + c]) / sig[c];
    }
  }
  if (degenerate) {
    const orderU = [0, 1, 2].sort((x, y) => eU.values[y] - eU.values[x]);
    for (let c = 0; c < 3; c++) for (let r = 0; r < 3; r++) U[r * 3 + c] = eU.vectors[r * 3 + orderU[c]];
  }

  // Kabsch: R = V * diag(1,1,det(V U^T)) * U^T
  const detVU = det3(mul3(V, transpose3(U)));
  const D = new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, detVU < 0 ? -1 : 1]);
  const R = mul3(mul3(V, D), transpose3(U));

  let s = 1;
  if (withScale) {
    s = (sig[0] * D[0] + sig[1] * D[4] + sig[2] * D[8]) / Math.max(varSrc, 1e-12);
  }

  const M = new Float64Array(16);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) M[r * 4 + c] = R[r * 3 + c] * s;
    M[r * 4 + 3] = mb[r] - (R[r * 3] * s * ma[0] + R[r * 3 + 1] * s * ma[1] + R[r * 3 + 2] * s * ma[2]);
  }
  M[15] = 1;

  let err = 0;
  for (let i = 0; i < count; i++) {
    const x = src[i * 3], y = src[i * 3 + 1], z = src[i * 3 + 2];
    const px = M[0] * x + M[1] * y + M[2] * z + M[3];
    const py = M[4] * x + M[5] * y + M[6] * z + M[7];
    const pz = M[8] * x + M[9] * y + M[10] * z + M[11];
    const dx = px - dst[i * 3], dy = py - dst[i * 3 + 1], dz = pz - dst[i * 3 + 2];
    err += dx * dx + dy * dy + dz * dz;
  }
  return { matrix: M, rms: Math.sqrt(err / Math.max(count, 1)) };
}

function mul3(a: Float64Array, b: Float64Array): Float64Array {
  const o = new Float64Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    let s = 0;
    for (let k = 0; k < 3; k++) s += a[i * 3 + k] * b[k * 3 + j];
    o[i * 3 + j] = s;
  }
  return o;
}
function transpose3(a: Float64Array): Float64Array {
  return new Float64Array([a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]]);
}
function det3(a: Float64Array): number {
  return a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
}

/* ------------------------------------------------------------------ */
/* Point-cloud filters                                                 */
/* ------------------------------------------------------------------ */

/** Average every point that falls into the same voxel. The workhorse decimator. */
export function voxelDownsample(cloud: PointCloud, voxelSize: number): PointCloud {
  const n = cloud.positions.length / 3;
  if (n === 0 || voxelSize <= 0) return cloud;
  const inv = 1 / voxelSize;
  const acc = new Map<number, number[]>(); // key -> [sx,sy,sz,count, r,g,b(,c)]
  const hasC = !!cloud.colors;
  const p = cloud.positions;
  for (let i = 0; i < n; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    const key = hashCell(Math.floor(x * inv), Math.floor(y * inv), Math.floor(z * inv));
    let slot = acc.get(key);
    if (!slot) { slot = [0, 0, 0, 0, 0, 0, 0]; acc.set(key, slot); }
    slot[0] += x; slot[1] += y; slot[2] += z; slot[3]++;
    if (hasC) {
      slot[4] += cloud.colors![i * 3];
      slot[5] += cloud.colors![i * 3 + 1];
      slot[6] += cloud.colors![i * 3 + 2];
    }
  }
  const m = acc.size;
  const out = new Float32Array(m * 3);
  const col = hasC ? new Float32Array(m * 3) : undefined;
  let k = 0;
  for (const slot of acc.values()) {
    const c = slot[3];
    out[k * 3] = slot[0] / c;
    out[k * 3 + 1] = slot[1] / c;
    out[k * 3 + 2] = slot[2] / c;
    if (col) {
      col[k * 3] = slot[4] / c;
      col[k * 3 + 1] = slot[5] / c;
      col[k * 3 + 2] = slot[6] / c;
    }
    k++;
  }
  return { positions: out, colors: col, normals: undefined };
}

function hashCell(x: number, y: number, z: number): number {
  let h = (x * 374761393 + y * 668265263 + z * 2147483647) | 0;
  h = (h ^ (h >>> 13)) * 1274126177;
  return (h ^ (h >>> 16)) >>> 0;
}

/** Mean-distance outlier rejection: drop points whose mean kNN distance is > mean + ratio*std. */
export function statisticalOutliers(cloud: PointCloud, k: number, ratio: number): Uint8Array {
  const n = cloud.positions.length / 3;
  const keep = new Uint8Array(n).fill(1);
  if (n < k + 1) return keep;
  const p = cloud.positions;
  const bb = bounds(p, n);
  const cell = Math.max(bb.diagonal / 128, 1e-6);
  const grid = new SpatialHashLite(p, cell);

  const meanDist = new Float64Array(n);
  const buf: number[] = [];
  for (let i = 0; i < n; i++) {
    const nb = grid.knn(i, k, buf);
    let s = 0;
    for (const j of nb) {
      const dx = p[j * 3] - p[i * 3], dy = p[j * 3 + 1] - p[i * 3 + 1], dz = p[j * 3 + 2] - p[i * 3 + 2];
      s += Math.sqrt(dx * dx + dy * dy + dz * dz);
    }
    meanDist[i] = nb.length ? s / nb.length : 0;
  }
  let mean = 0;
  for (let i = 0; i < n; i++) mean += meanDist[i];
  mean /= n;
  let sd = 0;
  for (let i = 0; i < n; i++) { const d = meanDist[i] - mean; sd += d * d; }
  sd = Math.sqrt(sd / n);
  const limit = mean + ratio * sd;
  for (let i = 0; i < n; i++) if (meanDist[i] > limit) keep[i] = 0;
  return keep;
}

export function filterCloud(cloud: PointCloud, keep: Uint8Array): PointCloud {
  let m = 0;
  for (let i = 0; i < keep.length; i++) if (keep[i]) m++;
  const pos = new Float32Array(m * 3);
  const col = cloud.colors ? new Float32Array(m * 3) : undefined;
  const nor = cloud.normals ? new Float32Array(m * 3) : undefined;
  let k = 0;
  for (let i = 0; i < keep.length; i++) {
    if (!keep[i]) continue;
    pos[k * 3] = cloud.positions[i * 3];
    pos[k * 3 + 1] = cloud.positions[i * 3 + 1];
    pos[k * 3 + 2] = cloud.positions[i * 3 + 2];
    if (col && cloud.colors) {
      col[k * 3] = cloud.colors[i * 3];
      col[k * 3 + 1] = cloud.colors[i * 3 + 1];
      col[k * 3 + 2] = cloud.colors[i * 3 + 2];
    }
    if (nor && cloud.normals) {
      nor[k * 3] = cloud.normals[i * 3];
      nor[k * 3 + 1] = cloud.normals[i * 3 + 1];
      nor[k * 3 + 2] = cloud.normals[i * 3 + 2];
    }
    k++;
  }
  return { positions: pos, colors: col, normals: nor };
}

/** Crop a cloud to an axis-aligned box (in inclusive min/max). */
export function cropCloud(cloud: PointCloud, min: [number, number, number], max: [number, number, number]): PointCloud {
  const p = cloud.positions;
  const n = p.length / 3;
  const keep = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    keep[i] = x >= min[0] && x <= max[0] && y >= min[1] && y <= max[1] && z >= min[2] && z <= max[2] ? 1 : 0;
  }
  return filterCloud(cloud, keep);
}

/**
 * PCA normals. `viewpoint` orients each normal towards the sensor, which is the
 * single most important trick for making scan normals point outwards.
 */
export function estimateNormals(cloud: PointCloud, k = 18, viewpoint: [number, number, number] = [0, 0, 0]): Float32Array {
  const p = cloud.positions;
  const n = p.length / 3;
  const normals = new Float32Array(n * 3);
  if (n === 0) return normals;
  const bb = bounds(p, n);
  const grid = new SpatialHashLite(p, Math.max(bb.diagonal / 160, 1e-7));
  const cov = new Float64Array(9);
  const buf: number[] = [];

  for (let i = 0; i < n; i++) {
    const nb = grid.knn(i, k, buf);
    if (nb.length < 3) { normals[i * 3 + 2] = 1; continue; }
    let cx = 0, cy = 0, cz = 0;
    for (const j of nb) { cx += p[j * 3]; cy += p[j * 3 + 1]; cz += p[j * 3 + 2]; }
    const inv = 1 / nb.length;
    cx *= inv; cy *= inv; cz *= inv;

    cov.fill(0);
    for (const j of nb) {
      const dx = p[j * 3] - cx, dy = p[j * 3 + 1] - cy, dz = p[j * 3 + 2] - cz;
      cov[0] += dx * dx; cov[1] += dx * dy; cov[2] += dx * dz;
      cov[4] += dy * dy; cov[5] += dy * dz;
      cov[8] += dz * dz;
    }
    cov[3] = cov[1]; cov[6] = cov[2]; cov[7] = cov[5];

    const e = jacobiEigen(cov);
    let best = 0;
    if (e.values[1] < e.values[best]) best = 1;
    if (e.values[2] < e.values[best]) best = 2;
    let nx = e.vectors[best], ny = e.vectors[3 + best], nz = e.vectors[6 + best];
    // Orient towards the sensor: the outward normal of a scanned surface points
    // back at the camera, never away from it.
    const vx = viewpoint[0] - p[i * 3], vy = viewpoint[1] - p[i * 3 + 1], vz = viewpoint[2] - p[i * 3 + 2];
    if (nx * vx + ny * vy + nz * vz < 0) { nx = -nx; ny = -ny; nz = -nz; }
    const l = Math.hypot(nx, ny, nz) || 1;
    normals[i * 3] = nx / l;
    normals[i * 3 + 1] = ny / l;
    normals[i * 3 + 2] = nz / l;
  }
  return normals;
}

/** Lightweight spatial hash used by the point filters above. */
export class SpatialHashLite {
  private cell: number;
  private table = new Map<number, number[]>();
  readonly points: Float32Array;

  constructor(points: Float32Array, cell: number) {
    this.points = points;
    this.cell = Math.max(cell, 1e-12);
    const n = points.length / 3;
    const inv = 1 / this.cell;
    for (let i = 0; i < n; i++) {
      const key = hashCell(Math.floor(points[i * 3] * inv), Math.floor(points[i * 3 + 1] * inv), Math.floor(points[i * 3 + 2] * inv));
      const b = this.table.get(key);
      if (b) b.push(i); else this.table.set(key, [i]);
    }
  }

  knn(i: number, k: number, out: number[]): number[] {
    const p = this.points;
    let radius = this.cell * 1.5;
    let found: number[] = [];
    for (let attempt = 0; attempt < 10; attempt++) {
      found = this.within(i, radius);
      if (found.length >= k + 1 || radius > this.cell * 256) break;
      radius *= 2;
    }
    const px = p[i * 3], py = p[i * 3 + 1], pz = p[i * 3 + 2];
    const scored: [number, number][] = [];
    for (const j of found) {
      if (j === i) continue;
      const dx = p[j * 3] - px, dy = p[j * 3 + 1] - py, dz = p[j * 3 + 2] - pz;
      scored.push([j, dx * dx + dy * dy + dz * dz]);
    }
    scored.sort((a, b) => a[1] - b[1]);
    out.length = 0;
    const lim = Math.min(k, scored.length);
    for (let t = 0; t < lim; t++) out.push(scored[t][0]);
    return out;
  }

  /** Default neighbourhood radius used by ICP correspondences. */
  searchRadius(): number {
    return this.cell * 3;
  }

  /** Query by explicit coordinates rather than by an index into the cloud. */
  withinPoint(x: number, y: number, z: number, radius: number): number[] {
    const p = this.points;
    const inv = 1 / this.cell;
    const span = Math.max(1, Math.ceil(radius * inv));
    const r2 = radius * radius;
    const res: number[] = [];
    const cx = Math.floor(x * inv), cy = Math.floor(y * inv), cz = Math.floor(z * inv);
    for (let ox = -span; ox <= span; ox++) {
      for (let oy = -span; oy <= span; oy++) {
        for (let oz = -span; oz <= span; oz++) {
          const b = this.table.get(hashCell(cx + ox, cy + oy, cz + oz));
          if (!b) continue;
          for (const j of b) {
            const dx = p[j * 3] - x, dy = p[j * 3 + 1] - y, dz = p[j * 3 + 2] - z;
            if (dx * dx + dy * dy + dz * dz <= r2) res.push(j);
          }
        }
      }
    }
    return res;
  }

  within(i: number, radius: number): number[] {
    const p = this.points;
    const px = p[i * 3], py = p[i * 3 + 1], pz = p[i * 3 + 2];
    const inv = 1 / this.cell;
    const span = Math.max(1, Math.ceil(radius * inv));
    const r2 = radius * radius;
    const res: number[] = [];
    const cx = Math.floor(px * inv), cy = Math.floor(py * inv), cz = Math.floor(pz * inv);
    for (let ox = -span; ox <= span; ox++) {
      for (let oy = -span; oy <= span; oy++) {
        for (let oz = -span; oz <= span; oz++) {
          const b = this.table.get(hashCell(cx + ox, cy + oy, cz + oz));
          if (!b) continue;
          for (const j of b) {
            const dx = p[j * 3] - px, dy = p[j * 3 + 1] - py, dz = p[j * 3 + 2] - pz;
            if (dx * dx + dy * dy + dz * dz <= r2) res.push(j);
          }
        }
      }
    }
    return res;
  }
}

/* ------------------------------------------------------------------ */
/* Mesh smoothing / decimation                                         */
/* ------------------------------------------------------------------ */

export function buildAdjacency(m: Mesh): Int32Array[] {
  const n = vertexCount(m);
  const sets: Set<number>[] = new Array(n);
  for (let i = 0; i < n; i++) sets[i] = new Set<number>();
  const idx = m.indices;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    sets[a].add(b); sets[a].add(c);
    sets[b].add(a); sets[b].add(c);
    sets[c].add(a); sets[c].add(b);
  }
  return sets.map((s) => Int32Array.from(s));
}

/** Umbrella-operator Laplacian smoothing. Cheap, stable, great on scan noise. */
export function laplacianSmooth(m: Mesh, iterations = 3, factor = 0.5, lockBoundary = true): void {
  if (iterations <= 0) return;
  const adj = buildAdjacency(m);
  const n = vertexCount(m);
  const p = m.positions;
  const boundary = boundaryVertices(m);

  let src: Float32Array = p;
  let dst: Float32Array = new Float32Array(p.length);
  for (let it = 0; it < iterations; it++) {
    dst.set(src);
    for (let i = 0; i < n; i++) {
      const nb = adj[i];
      if (nb.length === 0) continue;
      if (lockBoundary && boundary[i]) continue;
      let sx = 0, sy = 0, sz = 0;
      for (let t = 0; t < nb.length; t++) {
        const j = nb[t];
        sx += src[j * 3]; sy += src[j * 3 + 1]; sz += src[j * 3 + 2];
      }
      const inv = 1 / nb.length;
      dst[i * 3] = src[i * 3] + (sx * inv - src[i * 3]) * factor;
      dst[i * 3 + 1] = src[i * 3 + 1] + (sy * inv - src[i * 3 + 1]) * factor;
      dst[i * 3 + 2] = src[i * 3 + 2] + (sz * inv - src[i * 3 + 2]) * factor;
    }
    const t = src; src = dst; dst = t as Float32Array;
  }
  p.set(src);
  if (m.normals) computeVertexNormals(m);
}

export function boundaryVertices(m: Mesh): Uint8Array {
  const n = vertexCount(m);
  const seen = new Map<number, number>();
  const idx = m.indices;
  for (let i = 0; i < idx.length; i += 3) {
    for (let e = 0; e < 3; e++) {
      const a = idx[i + e], b = idx[i + ((e + 1) % 3)];
      const key = a < b ? a * 4294967296 + b : b * 4294967296 + a;
      seen.set(key, (seen.get(key) ?? 0) + 1);
    }
  }
  const out = new Uint8Array(n);
  for (const [key, count] of seen) {
    if (count !== 1) continue;
    const a = Math.floor(key / 4294967296);
    const b = key - a * 4294967296;
    out[a] = 1; out[b] = 1;
  }
  return out;
}

/**
 * Quadric-error-metric vertex clustering. Not as good as a full Garland-Heckbert
 * edge collapse, but it runs in one linear pass, is deterministic, and preserves
 * sharp edges far better than naive clustering because each cluster's
 * representative point minimises the summed plane quadric.
 */
export function quadricDecimate(m: Mesh, targetTriangles: number): Mesh {
  const idx = m.indices;
  const n = vertexCount(m);
  const tris = idx.length / 3;
  if (tris <= targetTriangles || targetTriangles <= 0) return m;

  const bb = bounds(m.positions, n);
  const ratio = Math.min(1, targetTriangles / tris);
  // voxel edge length that roughly yields `ratio` of the triangles: area scales ~ s^-2
  const cell = Math.max(bb.diagonal * Math.sqrt(1 / ratio) / 96, bb.diagonal * 1e-5);

  const Q = new Float64Array(n * 10);
  const fn = new Float32Array(3);
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    faceNormal(m.positions, a, b, c, fn);
    const px = m.positions[a * 3], py = m.positions[a * 3 + 1], pz = m.positions[a * 3 + 2];
    const d = -(fn[0] * px + fn[1] * py + fn[2] * pz);
    const plane = [fn[0], fn[1], fn[2], d];
    for (const v of [a, b, c]) {
      const o = v * 10;
      Q[o] += plane[0] * plane[0]; Q[o + 1] += plane[0] * plane[1]; Q[o + 2] += plane[0] * plane[2]; Q[o + 3] += plane[0] * plane[3];
      Q[o + 4] += plane[1] * plane[1]; Q[o + 5] += plane[1] * plane[2]; Q[o + 6] += plane[1] * plane[3];
      Q[o + 7] += plane[2] * plane[2]; Q[o + 8] += plane[2] * plane[3];
      Q[o + 9] += 1;
    }
  }

  const inv = 1 / cell;
  const clusters = new Map<string, number[]>();
  const cid = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const key = `${Math.floor(m.positions[i * 3] * inv)},${Math.floor(m.positions[i * 3 + 1] * inv)},${Math.floor(m.positions[i * 3 + 2] * inv)}`;
    let arr = clusters.get(key);
    if (!arr) { arr = []; clusters.set(key, arr); }
    cid[i] = clusters.size - 1;
    arr.push(i);
  }

  const repCount = clusters.size;
  const repPos = new Float32Array(repCount * 3);
  let ci = 0;
  for (const members of clusters.values()) {
    // sum the quadrics
    const q = new Float64Array(10);
    for (const v of members) {
      const o = v * 10;
      for (let t = 0; t < 10; t++) q[t] += Q[o + t];
    }
    let best = members[0], bestErr = Infinity;
    // try the analytic optimum first
    const solved = solveQuadricPoint(q);
    const candidates = solved ? [...members, -1] : members;
    for (const v of candidates) {
      let x: number, y: number, z: number;
      if (v < 0) { x = solved![0]; y = solved![1]; z = solved![2]; }
      else { x = m.positions[v * 3]; y = m.positions[v * 3 + 1]; z = m.positions[v * 3 + 2]; }
      const err = quadricError(q, x, y, z);
      if (err < bestErr) { bestErr = err; best = v; if (v < 0) { repPos[ci * 3] = x; repPos[ci * 3 + 1] = y; repPos[ci * 3 + 2] = z; } }
    }
    if (best >= 0) {
      repPos[ci * 3] = m.positions[best * 3];
      repPos[ci * 3 + 1] = m.positions[best * 3 + 1];
      repPos[ci * 3 + 2] = m.positions[best * 3 + 2];
    }
    ci++;
  }

  const out: number[] = [];
  const seenFace = new Set<number>();
  for (let i = 0; i < idx.length; i += 3) {
    const a = cid[idx[i]], b = cid[idx[i + 1]], c = cid[idx[i + 2]];
    if (a === b || b === c || a === c) continue;
    const key = sortKey(a, b, c);
    if (seenFace.has(key)) continue;
    seenFace.add(key);
    out.push(a, b, c);
  }

  const mesh: Mesh = { positions: repPos, indices: Uint32Array.from(out) };
  if (m.colors) {
    // average colours per cluster
    const col = new Float32Array(repCount * 3);
    const cnt = new Float32Array(repCount);
    for (let i = 0; i < n; i++) {
      const c = cid[i];
      col[c * 3] += m.colors[i * 3];
      col[c * 3 + 1] += m.colors[i * 3 + 1];
      col[c * 3 + 2] += m.colors[i * 3 + 2];
      cnt[c]++;
    }
    for (let i = 0; i < repCount; i++) {
      if (cnt[i] > 0) { col[i * 3] /= cnt[i]; col[i * 3 + 1] /= cnt[i]; col[i * 3 + 2] /= cnt[i]; }
    }
    mesh.colors = col;
  }
  const cleaned = compactMesh(mesh);
  computeVertexNormals(cleaned);
  return cleaned;
}

function sortKey(a: number, b: number, c: number): number {
  let x = a, y = b, z = c;
  if (y < x) { const t = x; x = y; y = t; }
  if (z < y) { const t = y; y = z; z = t; }
  if (y < x) { const t = x; x = y; y = t; }
  return (x * 2097152 + y) * 2097152 + z;
}

function quadricError(q: Float64Array, x: number, y: number, z: number): number {
  return x * x * q[0] + 2 * x * y * q[1] + 2 * x * z * q[2] + 2 * x * q[3]
    + y * y * q[4] + 2 * y * z * q[5] + 2 * y * q[6]
    + z * z * q[7] + 2 * z * q[8] + q[9];
}

/** Minimiser of the quadric — solve the 3x3 normal equations, fall back on singularity. */
function solveQuadricPoint(q: Float64Array): [number, number, number] | null {
  const A = [
    q[0], q[1], q[2],
    q[1], q[4], q[5],
    q[2], q[5], q[7],
  ];
  const b = [-q[3], -q[6], -q[8]];
  const det =
    A[0] * (A[4] * A[8] - A[5] * A[7]) -
    A[1] * (A[3] * A[8] - A[5] * A[6]) +
    A[2] * (A[3] * A[7] - A[4] * A[6]);
  if (Math.abs(det) < 1e-12) return null;
  const inv = 1 / det;
  const x = inv * (b[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (b[1] * A[8] - A[5] * b[2]) + A[2] * (b[1] * A[7] - A[4] * b[2]));
  const y = inv * (A[0] * (b[1] * A[8] - A[5] * b[2]) - b[0] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * b[2] - b[1] * A[6]));
  const z = inv * (A[0] * (A[4] * b[2] - b[1] * A[7]) - A[1] * (A[3] * b[2] - b[1] * A[6]) + b[0] * (A[3] * A[7] - A[4] * A[6]));
  if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) return null;
  return [x, y, z];
}

/* ------------------------------------------------------------------ */
/* Hole filling                                                        */
/* ------------------------------------------------------------------ */

export interface BoundaryLoop { verts: number[]; }

export function findBoundaryLoops(m: Mesh): BoundaryLoop[] {
  const idx = m.indices;
  const pos = m.positions;
  const key = (a: number, b: number) => (a < b ? a * 4294967296 + b : b * 4294967296 + a);
  const counts = new Map<number, number>();
  for (let i = 0; i < idx.length; i += 3) {
    for (let e = 0; e < 3; e++) {
      const k = key(idx[i + e], idx[i + ((e + 1) % 3)]);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
  }
  // outgoing boundary edges per vertex (a pinch vertex can have several: two
  // holes touching at a point, or a hole meeting a non-manifold edge)
  const out = new Map<number, number[]>();
  for (let i = 0; i < idx.length; i += 3) {
    for (let e = 0; e < 3; e++) {
      const a = idx[i + e], b = idx[i + ((e + 1) % 3)];
      if (counts.get(key(a, b)) === 1) {
        const list = out.get(a);
        if (list) list.push(b); else out.set(a, [b]);
      }
    }
  }
  const loops: BoundaryLoop[] = [];
  const usedEdge = new Set<number>();
  for (const start of out.keys()) {
    while ((out.get(start)?.length ?? 0) > 0) {
      const loop: number[] = [];
      let prev = -1;
      let cur = start;
      let guard = 0;
      while (guard++ < 1e6) {
        const cands = out.get(cur);
        if (!cands || cands.length === 0) break;
        // continue along the edge that turns sharpest relative to the incoming
        // direction -- that keeps touching loops from merging into one another
        let pick = 0;
        if (cands.length > 1 && prev >= 0) {
          let best = -Infinity;
          for (let c = 0; c < cands.length; c++) {
            const n = cands[c];
            const ax = pos[cur * 3] - pos[prev * 3], ay = pos[cur * 3 + 1] - pos[prev * 3 + 1], az = pos[cur * 3 + 2] - pos[prev * 3 + 2];
            const bx = pos[n * 3] - pos[cur * 3], by = pos[n * 3 + 1] - pos[cur * 3 + 1], bz = pos[n * 3 + 2] - pos[cur * 3 + 2];
            const dot = (ax * bx + ay * by + az * bz) / ((Math.hypot(ax, ay, az) * Math.hypot(bx, by, bz)) || 1);
            // prefer unused edges, then the sharpest turn (smallest cosine)
            const score = (usedEdge.has(key(cur, n)) ? -10 : 0) - dot;
            if (score > best) { best = score; pick = c; }
          }
        }
        const next = cands.splice(pick, 1)[0];
        usedEdge.add(key(cur, next));
        loop.push(cur);
        prev = cur;
        cur = next;
        if (cur === start) break;
      }
      if (loop.length >= 3) loops.push({ verts: loop });
    }
  }
  return loops;
}

/**
 * Close boundary loops with a centroid fan. Only loops up to `maxLoop` edges are
 * filled (large openings are left to the plane cut). Runs repeatedly: a loop
 * that could not be walked closed around a pinch vertex leaves two fresh
 * boundary edges behind, which the next pass picks up.
 */
export function fillHoles(m: Mesh, maxLoop = 60, plane?: { n: [number, number, number]; d: number }): Mesh {
  let mesh = m;
  for (let pass = 0; pass < 8; pass++) {
    const loops = findBoundaryLoops(mesh).filter((l) => l.verts.length <= maxLoop);
    if (loops.length === 0) break;
    const next = fillHolesOnce(mesh, loops, plane);
    if (next === mesh) break;
    mesh = next;
  }
  return mesh;
}

function fillHolesOnce(m: Mesh, loops: BoundaryLoop[], plane?: { n: [number, number, number]; d: number }): Mesh {
  const p = m.positions;
  const newPos: number[] = [];
  const newIdx: number[] = [];
  const base = vertexCount(m);

  // A loop that passes through a pinch vertex twice is a figure-eight: split it
  // into simple cycles so each gets its own fan (one shared fan centroid would
  // put four triangles on the same edge).
  const simple: BoundaryLoop[] = [];
  for (const loop of loops) {
    const seen = new Map<number, number>();
    let cycle: number[] = [];
    for (const v of loop.verts) {
      const at = seen.get(v);
      if (at !== undefined) {
        simple.push({ verts: cycle.slice(at) });
        cycle = cycle.slice(0, at);
        for (let i = at; i < cycle.length; i++) seen.delete(cycle[i]);
        for (let i = 0; i < cycle.length; i++) seen.set(cycle[i], i);
        // the repeated vertex starts the next stretch
        cycle.push(v); seen.set(v, cycle.length - 1);
        continue;
      }
      seen.set(v, cycle.length);
      cycle.push(v);
    }
    if (cycle.length >= 3) simple.push({ verts: cycle });
  }

  for (const loop of simple) {
    if (plane) {
      const len = Math.hypot(...plane.n) || 1;
      const nx = plane.n[0] / len, ny = plane.n[1] / len, nz = plane.n[2] / len;
      const tol = 1e-3 * (bounds(p, base).diagonal || 1);
      let ok = true;
      for (const v of loop.verts) {
        const dist = nx * p[v * 3] + ny * p[v * 3 + 1] + nz * p[v * 3 + 2] - plane.d;
        if (Math.abs(dist) > tol) { ok = false; break; }
      }
      if (!ok) continue;
    }
    let cx = 0, cy = 0, cz = 0;
    for (const v of loop.verts) { cx += p[v * 3]; cy += p[v * 3 + 1]; cz += p[v * 3 + 2]; }
    const inv = 1 / loop.verts.length;
    const centerIdx = base + newPos.length / 3;
    newPos.push(cx * inv, cy * inv, cz * inv);
    for (let t = 0; t < loop.verts.length; t++) {
      const a = loop.verts[t], b = loop.verts[(t + 1) % loop.verts.length];
      // (a, P, b) keeps the winding consistent with the surrounding surface
      newIdx.push(a, centerIdx, b);
    }
  }

  if (newPos.length === 0) return m;
  const positions = new Float32Array(p.length + newPos.length);
  positions.set(p);
  positions.set(newPos, p.length);
  const indices = new Uint32Array(m.indices.length + newIdx.length);
  indices.set(m.indices);
  indices.set(newIdx, m.indices.length);
  const out: Mesh = { positions, indices };
  if (m.normals) {
    const nr = new Float32Array(positions.length);
    nr.set(m.normals);
    computeVertexNormals({ ...out, normals: nr });
    out.normals = nr;
  }
  if (m.colors) {
    const col = new Float32Array(positions.length);
    col.set(m.colors);
    out.colors = col;
  }
  return out;
}

/* ------------------------------------------------------------------ */
/* Plane cut                                                           */
/* ------------------------------------------------------------------ */

export function planeCut(
  m: Mesh,
  normal: [number, number, number],
  d: number,
  keepPositive = true,
  cap = true,
): Mesh {
  const len = Math.hypot(...normal) || 1;
  const nx = normal[0] / len, ny = normal[1] / len, nz = normal[2] / len;
  const p = m.positions;
  const idx = m.indices;
  const eps = 1e-7 * (bounds(p, vertexCount(m)).diagonal || 1);

  const pos: number[] = [];
  const tri: number[] = [];
  const original = new Map<number, number>(); // old vertex -> new index
  const cache = new Map<string, number>();

  const mapVertex = (v: number): number => {
    const hit = original.get(v);
    if (hit !== undefined) return hit;
    const ni = pos.length / 3;
    pos.push(p[v * 3], p[v * 3 + 1], p[v * 3 + 2]);
    original.set(v, ni);
    return ni;
  };

  const side = (i: number): number => {
    const s = nx * p[i * 3] + ny * p[i * 3 + 1] + nz * p[i * 3 + 2] - d;
    return s > eps ? 1 : s < -eps ? -1 : 0;
  };

  const intersect = (a: number, b: number): number => {
    const key = a < b ? a + ':' + b : b + ':' + a;
    const hit = cache.get(key);
    if (hit !== undefined) return hit;
    const sa = nx * p[a * 3] + ny * p[a * 3 + 1] + nz * p[a * 3 + 2] - d;
    const sb = nx * p[b * 3] + ny * p[b * 3 + 1] + nz * p[b * 3 + 2] - d;
    const t = sa / (sa - sb);
    const ni = pos.length / 3;
    pos.push(
      p[a * 3] + (p[b * 3] - p[a * 3]) * t,
      p[a * 3 + 1] + (p[b * 3 + 1] - p[a * 3 + 1]) * t,
      p[a * 3 + 2] + (p[b * 3 + 2] - p[a * 3 + 2]) * t,
    );
    cache.set(key, ni);
    return ni;
  };

  const keepSide = (s: number): boolean => (keepPositive ? s >= 0 : s <= 0);

  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    const sa = side(a), sb = side(b), sc = side(c);
    if (keepSide(sa) && keepSide(sb) && keepSide(sc)) {
      tri.push(mapVertex(a), mapVertex(b), mapVertex(c));
      continue;
    }
    if (!keepSide(sa) && !keepSide(sb) && !keepSide(sc)) continue;

    const poly: number[] = [];
    const vs = [a, b, c];
    const ss = [sa, sb, sc];
    for (let e = 0; e < 3; e++) {
      const cur = vs[e], nxt = vs[(e + 1) % 3];
      const scur = ss[e], snxt = ss[(e + 1) % 3];
      if (keepSide(scur)) poly.push(mapVertex(cur));
      if ((scur > eps && snxt < -eps) || (scur < -eps && snxt > eps)) poly.push(intersect(cur, nxt));
    }
    for (let t = 1; t + 1 < poly.length; t++) tri.push(poly[0], poly[t], poly[t + 1]);
  }

  let out: Mesh = { positions: Float32Array.from(pos), indices: Uint32Array.from(tri) };
  if (m.colors) {
    // nearest original colour lookup is overkill; drop colours on cut meshes
  }
  if (cap) out = fillHoles(out, 1e9, { n: [nx, ny, nz], d });
  computeVertexNormals(out);
  return compactMesh(out);
}

/* ------------------------------------------------------------------ */
/* Sampling / coverage                                                 */
/* ------------------------------------------------------------------ */

/** Uniform random surface sampling weighted by triangle area. */
export function sampleMeshPoints(m: Mesh, count: number): PointCloud {
  const idx = m.indices;
  const p = m.positions;
  const tris = idx.length / 3;
  if (tris === 0) return { positions: new Float32Array(0) };
  const areas = new Float64Array(tris);
  let total = 0;
  for (let i = 0; i < tris; i++) {
    const a = idx[i * 3] * 3, b = idx[i * 3 + 1] * 3, c = idx[i * 3 + 2] * 3;
    const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
    const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
    const ar = Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx) / 2;
    areas[i] = ar; total += ar;
  }
  for (let i = 1; i < tris; i++) areas[i] += areas[i - 1];

  const out = new Float32Array(count * 3);
  let seed = 0x9e3779b9;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };

  let t = 0;
  for (let s = 0; s < count; s++) {
    const r = rnd() * total;
    let lo = 0, hi = tris - 1;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (areas[mid] < r) lo = mid + 1; else hi = mid; }
    const a = idx[lo * 3] * 3, b = idx[lo * 3 + 1] * 3, c = idx[lo * 3 + 2] * 3;
    let u = rnd(), v = rnd();
    if (u + v > 1) { u = 1 - u; v = 1 - v; }
    const w = 1 - u - v;
    out[t++] = p[a] * w + p[b] * u + p[c] * v;
    out[t++] = p[a + 1] * w + p[b + 1] * u + p[c + 1] * v;
    out[t++] = p[a + 2] * w + p[b + 2] * u + p[c + 2] * v;
  }
  return { positions: out };
}

/**
 * Coverage map: how much of the viewing sphere around the object has actually
 * been observed. Rendered as the little globe in the scan HUD, and used to tell
 * the user "you still have not captured the back".
 */
export function coverageMap(
  points: Float32Array, center: [number, number, number], rings = 18, sectors = 36,
): { cells: Uint8Array; rings: number; sectors: number; percent: number } {
  const cells = new Uint8Array(rings * sectors);
  const n = points.length / 3;
  if (n === 0) return { cells, rings, sectors, percent: 0 };
  for (let i = 0; i < n; i++) {
    const dx = points[i * 3] - center[0];
    const dy = points[i * 3 + 1] - center[1];
    const dz = points[i * 3 + 2] - center[2];
    const l = Math.hypot(dx, dy, dz);
    if (l < 1e-9) continue;
    const theta = Math.acos(Math.max(-1, Math.min(1, dz / l)));      // 0..PI
    const phi = Math.atan2(dy, dx) + Math.PI;                        // 0..2PI
    const r = Math.min(rings - 1, Math.floor((theta / Math.PI) * rings));
    const s = Math.min(sectors - 1, Math.floor((phi / (Math.PI * 2)) * sectors));
    cells[r * sectors + s] = 1;
  }
  let filled = 0;
  for (let i = 0; i < cells.length; i++) filled += cells[i];
  return { cells, rings, sectors, percent: (filled / cells.length) * 100 };
}

export function meshToCloud(m: Mesh, useNormals = true): PointCloud {
  const out: PointCloud = { positions: new Float32Array(m.positions) };
  if (useNormals) {
    if (!m.normals) computeVertexNormals(m);
    out.normals = new Float32Array(m.normals!);
  }
  if (m.colors) out.colors = new Float32Array(m.colors);
  return out;
}

export function aabbOf(m: Mesh): AABB {
  return bounds(m.positions, vertexCount(m));
}
