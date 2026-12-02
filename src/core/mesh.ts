/**
 * SenseForge — core mesh data model and topology utilities.
 *
 * Everything is stored in flat typed arrays so that a 500k-triangle scan never
 * triggers GC pressure in the render loop.
 */

export interface Mesh {
  /** xyz triples, one per vertex */
  positions: Float32Array;
  /** triangle indices, 3 per face */
  indices: Uint32Array;
  /** xyz triples, parallel to positions (optional) */
  normals?: Float32Array;
  /** rgb triples in 0..1, parallel to positions (optional) */
  colors?: Float32Array;
}

export interface AABB {
  min: [number, number, number];
  max: [number, number, number];
  center: [number, number, number];
  size: [number, number, number];
  diagonal: number;
}

export interface PointCloud {
  positions: Float32Array;
  normals?: Float32Array;
  colors?: Float32Array;
}

export function createMesh(positions: Float32Array, indices: Uint32Array, extra?: Partial<Mesh>): Mesh {
  return { positions, indices, normals: extra?.normals, colors: extra?.colors };
}

export function cloneMesh(m: Mesh): Mesh {
  return {
    positions: new Float32Array(m.positions),
    indices: new Uint32Array(m.indices),
    normals: m.normals ? new Float32Array(m.normals) : undefined,
    colors: m.colors ? new Float32Array(m.colors) : undefined,
  };
}

export const emptyMesh = (): Mesh => createMesh(new Float32Array(0), new Uint32Array(0));

export function vertexCount(m: Mesh): number {
  return m.positions.length / 3;
}

export function triangleCount(m: Mesh): number {
  return m.indices.length / 3;
}

export function pointCount(p: PointCloud): number {
  return p.positions.length / 3;
}

/* ------------------------------------------------------------------ */
/* Bounds                                                              */
/* ------------------------------------------------------------------ */

export function bounds(positions: Float32Array, count = positions.length / 3): AABB {
  let minx = Infinity, miny = Infinity, minz = Infinity;
  let maxx = -Infinity, maxy = -Infinity, maxz = -Infinity;
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3], y = positions[i * 3 + 1], z = positions[i * 3 + 2];
    if (x < minx) minx = x; if (x > maxx) maxx = x;
    if (y < miny) miny = y; if (y > maxy) maxy = y;
    if (z < minz) minz = z; if (z > maxz) maxz = z;
  }
  if (!Number.isFinite(minx)) {
    return { min: [0, 0, 0], max: [0, 0, 0], center: [0, 0, 0], size: [0, 0, 0], diagonal: 0 };
  }
  const size: [number, number, number] = [maxx - minx, maxy - miny, maxz - minz];
  return {
    min: [minx, miny, minz],
    max: [maxx, maxy, maxz],
    center: [(minx + maxx) / 2, (miny + maxy) / 2, (minz + maxz) / 2],
    size,
    diagonal: Math.hypot(size[0], size[1], size[2]),
  };
}

export function meshBounds(m: Mesh): AABB {
  return bounds(m.positions, vertexCount(m));
}

export function translateMesh(m: Mesh, dx: number, dy: number, dz: number): void {
  const p = m.positions;
  for (let i = 0; i < p.length; i += 3) { p[i] += dx; p[i + 1] += dy; p[i + 2] += dz; }
}

export function scaleMesh(m: Mesh, s: number): void {
  const p = m.positions;
  for (let i = 0; i < p.length; i++) p[i] *= s;
}

/** Apply a 4x4 column-major (OpenGL-style) matrix to positions and rotate normals. */
export function transformMesh(m: Mesh, mat: Float32Array | number[]): void {
  const p = m.positions;
  const n = m.normals;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    p[i] = mat[0] * x + mat[4] * y + mat[8] * z + mat[12];
    p[i + 1] = mat[1] * x + mat[5] * y + mat[9] * z + mat[13];
    p[i + 2] = mat[2] * x + mat[6] * y + mat[10] * z + mat[14];
  }
  if (n) {
    for (let i = 0; i < n.length; i += 3) {
      const x = n[i], y = n[i + 1], z = n[i + 2];
      n[i] = mat[0] * x + mat[4] * y + mat[8] * z;
      n[i + 1] = mat[1] * x + mat[5] * y + mat[9] * z;
      n[i + 2] = mat[2] * x + mat[6] * y + mat[10] * z;
    }
  }
}

export function flipWinding(m: Mesh): void {
  const idx = m.indices;
  for (let i = 0; i < idx.length; i += 3) {
    const t = idx[i + 1];
    idx[i + 1] = idx[i + 2];
    idx[i + 2] = t;
  }
  if (m.normals) {
    const n = m.normals;
    for (let i = 0; i < n.length; i++) n[i] = -n[i];
  }
}

/* ------------------------------------------------------------------ */
/* Normals                                                             */
/* ------------------------------------------------------------------ */

export function computeVertexNormals(m: Mesh): Float32Array {
  const vcount = vertexCount(m);
  const normals = new Float32Array(vcount * 3);
  const p = m.positions, idx = m.indices;

  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    const ax = p[a], ay = p[a + 1], az = p[a + 2];
    const bx = p[b], by = p[b + 1], bz = p[b + 2];
    const cx = p[c], cy = p[c + 1], cz = p[c + 2];
    // area-weighted face normal
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy;
    const ny = uz * vx - ux * vz;
    const nz = ux * vy - uy * vx;
    normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz;
    normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz;
    normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz;
  }
  for (let i = 0; i < normals.length; i += 3) {
    const l = Math.hypot(normals[i], normals[i + 1], normals[i + 2]);
    if (l > 1e-20) { normals[i] /= l; normals[i + 1] /= l; normals[i + 2] /= l; }
    else { normals[i + 2] = 1; }
  }
  m.normals = normals;
  return normals;
}

export function faceNormal(p: Float32Array, a: number, b: number, c: number, out: Float32Array): Float32Array {
  const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
  const bx = p[b * 3], by = p[b * 3 + 1], bz = p[b * 3 + 2];
  const cx = p[c * 3], cy = p[c * 3 + 1], cz = p[c * 3 + 2];
  const ux = bx - ax, uy = by - ay, uz = bz - az;
  const vx = cx - ax, vy = cy - ay, vz = cz - az;
  out[0] = uy * vz - uz * vy;
  out[1] = uz * vx - ux * vz;
  out[2] = ux * vy - uy * vx;
  const l = Math.hypot(out[0], out[1], out[2]);
  if (l > 1e-20) { out[0] /= l; out[1] /= l; out[2] /= l; }
  return out;
}

/* ------------------------------------------------------------------ */
/* Vertex merging / cleanup                                            */
/* ------------------------------------------------------------------ */

/**
 * Weld vertices closer than `tol` and drop the degenerate triangles that the
 * weld creates. Scanners emit per-triangle vertex soup, so this is the first
 * step of almost every pipeline.
 */
export function mergeVertices(m: Mesh, tol = 1e-6): Mesh {
  const p = m.positions;
  const n = vertexCount(m);
  const inv = 1 / Math.max(tol, 1e-12);
  const table = new Map<number, number>();
  const remap = new Int32Array(n);
  const newPos: number[] = [];
  const newNor: number[] = [];
  const newCol: number[] = [];
  const hasN = !!m.normals, hasC = !!m.colors;

  // Quantise into a hashed lattice; collisions are resolved by an exact distance check.
  const buckets = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
    const qx = Math.round(x * inv), qy = Math.round(y * inv), qz = Math.round(z * inv);
    let found = -1;
    for (let ox = -1; ox <= 1 && found < 0; ox++) {
      for (let oy = -1; oy <= 1 && found < 0; oy++) {
        for (let oz = -1; oz <= 1 && found < 0; oz++) {
          const key = hash3(qx + ox, qy + oy, qz + oz);
          const bucket = buckets.get(key);
          if (!bucket) continue;
          for (const j of bucket) {
            const dx = newPos[j * 3] - x, dy = newPos[j * 3 + 1] - y, dz = newPos[j * 3 + 2] - z;
            if (dx * dx + dy * dy + dz * dz <= tol * tol) { found = j; break; }
          }
        }
      }
    }
    if (found < 0) {
      found = newPos.length / 3;
      newPos.push(x, y, z);
      if (hasN) newNor.push(m.normals![i * 3], m.normals![i * 3 + 1], m.normals![i * 3 + 2]);
      if (hasC) newCol.push(m.colors![i * 3], m.colors![i * 3 + 1], m.colors![i * 3 + 2]);
      const key = hash3(qx, qy, qz);
      const bucket = buckets.get(key);
      if (bucket) bucket.push(found); else buckets.set(key, [found]);
    }
    remap[i] = found;
  }

  const idx = m.indices;
  const out: number[] = [];
  for (let i = 0; i < idx.length; i += 3) {
    const a = remap[idx[i]], b = remap[idx[i + 1]], c = remap[idx[i + 2]];
    if (a === b || b === c || a === c) continue;
    out.push(a, b, c);
  }
  void table;
  return {
    positions: Float32Array.from(newPos),
    indices: Uint32Array.from(out),
    normals: hasN ? Float32Array.from(newNor) : undefined,
    colors: hasC ? Float32Array.from(newCol) : undefined,
  };
}

function hash3(x: number, y: number, z: number): number {
  let h = (x * 73856093) ^ (y * 19349663) ^ (z * 83492791);
  h = (h ^ (h >>> 13)) * 1274126177;
  return (h ^ (h >>> 16)) >>> 0;
}

/** Remove unreferenced vertices and rebuild index buffer. */
export function compactMesh(m: Mesh): Mesh {
  const idx = m.indices;
  const n = vertexCount(m);
  const remap = new Int32Array(n).fill(-1);
  let next = 0;
  for (let i = 0; i < idx.length; i++) if (remap[idx[i]] < 0) remap[idx[i]] = next++;
  const positions = new Float32Array(next * 3);
  const hasN = !!m.normals, hasC = !!m.colors;
  const normals = hasN ? new Float32Array(next * 3) : undefined;
  const colors = hasC ? new Float32Array(next * 3) : undefined;
  for (let i = 0; i < n; i++) {
    const r = remap[i];
    if (r < 0) continue;
    positions[r * 3] = m.positions[i * 3];
    positions[r * 3 + 1] = m.positions[i * 3 + 1];
    positions[r * 3 + 2] = m.positions[i * 3 + 2];
    if (normals && m.normals) {
      normals[r * 3] = m.normals[i * 3];
      normals[r * 3 + 1] = m.normals[i * 3 + 1];
      normals[r * 3 + 2] = m.normals[i * 3 + 2];
    }
    if (colors && m.colors) {
      colors[r * 3] = m.colors[i * 3];
      colors[r * 3 + 1] = m.colors[i * 3 + 1];
      colors[r * 3 + 2] = m.colors[i * 3 + 2];
    }
  }
  const indices = new Uint32Array(idx.length);
  for (let i = 0; i < idx.length; i++) indices[i] = remap[idx[i]];
  return { positions, indices, normals, colors };
}

/** Drop zero-area and duplicate-index triangles. */
export function removeDegenerateFaces(m: Mesh): Mesh {
  const idx = m.indices;
  const p = m.positions;
  const out: number[] = [];
  const tmp = new Float32Array(3);
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    if (a === b || b === c || a === c) continue;
    faceNormal(p, a, b, c, tmp);
    // area of the triangle (un-normalised cross product / 2)
    const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
    const bx = p[b * 3], by = p[b * 3 + 1], bz = p[b * 3 + 2];
    const cx = p[c * 3], cy = p[c * 3 + 1], cz = p[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const area2 = Math.hypot(nx, ny, nz);
    if (area2 < 1e-14) continue;
    out.push(a, b, c);
  }
  return { ...m, indices: Uint32Array.from(out) };
}

/** Remove duplicated triangles (same vertex set, any winding). */
export function removeDuplicateFaces(m: Mesh): Mesh {
  const idx = m.indices;
  const seen = new Set<string>();
  const out: number[] = [];
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    const lo = Math.min(a, b, c), hi = Math.max(a, b, c);
    const mid = a + b + c - lo - hi;
    const key = lo + ':' + mid + ':' + hi;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(a, b, c);
  }
  return { ...m, indices: Uint32Array.from(out) };
}

export function mergeMeshes(meshes: Mesh[]): Mesh {
  let vtotal = 0, itotal = 0;
  const hasN = meshes.every((x) => !!x.normals);
  const hasC = meshes.every((x) => !!x.colors);
  for (const m of meshes) { vtotal += vertexCount(m); itotal += m.indices.length; }
  const positions = new Float32Array(vtotal * 3);
  const normals = hasN ? new Float32Array(vtotal * 3) : undefined;
  const colors = hasC ? new Float32Array(vtotal * 3) : undefined;
  const indices = new Uint32Array(itotal);
  let vo = 0, io = 0;
  for (const m of meshes) {
    positions.set(m.positions, vo * 3);
    if (normals && m.normals) normals.set(m.normals, vo * 3);
    if (colors && m.colors) colors.set(m.colors, vo * 3);
    for (let i = 0; i < m.indices.length; i++) indices[io + i] = m.indices[i] + vo;
    vo += vertexCount(m);
    io += m.indices.length;
  }
  return { positions, indices, normals, colors };
}

/* ------------------------------------------------------------------ */
/* Topology analysis                                                   */
/* ------------------------------------------------------------------ */

export interface MeshStats {
  vertices: number;
  triangles: number;
  boundaryEdges: number;
  nonManifoldEdges: number;
  components: number;
  surfaceArea: number;
  volume: number;
  isWatertight: boolean;
  bounds: AABB;
}

export function analyzeMesh(m: Mesh): MeshStats {
  const idx = m.indices;
  const n = vertexCount(m);
  const edgeCount = new Map<number, number>();
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x: number): number => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };

  const p = m.positions;
  let area = 0, volume = 0;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i], b = idx[i + 1], c = idx[i + 2];
    const eab = a < b ? a * 4294967296 + b : b * 4294967296 + a;
    const ebc = b < c ? b * 4294967296 + c : c * 4294967296 + b;
    const eca = c < a ? c * 4294967296 + a : a * 4294967296 + c;
    edgeCount.set(eab, (edgeCount.get(eab) ?? 0) + 1);
    edgeCount.set(ebc, (edgeCount.get(ebc) ?? 0) + 1);
    edgeCount.set(eca, (edgeCount.get(eca) ?? 0) + 1);

    let ra = find(a), rb = find(b);
    if (ra !== rb) parent[ra] = rb;
    ra = find(a); rb = find(c);
    if (ra !== rb) parent[ra] = rb;

    const ax = p[a * 3], ay = p[a * 3 + 1], az = p[a * 3 + 2];
    const bx = p[b * 3], by = p[b * 3 + 1], bz = p[b * 3 + 2];
    const cx = p[c * 3], cy = p[c * 3 + 1], cz = p[c * 3 + 2];
    const ux = bx - ax, uy = by - ay, uz = bz - az;
    const vx = cx - ax, vy = cy - ay, vz = cz - az;
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    area += Math.hypot(nx, ny, nz) / 2;
    // signed volume via divergence theorem
    volume += (ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx)) / 6;
  }

  let boundary = 0, nonManifold = 0;
  for (const c of edgeCount.values()) {
    if (c === 1) boundary++;
    else if (c > 2) nonManifold++;
  }
  const roots = new Set<number>();
  for (let i = 0; i < n; i++) roots.add(find(i));

  return {
    vertices: n,
    triangles: idx.length / 3,
    boundaryEdges: boundary,
    nonManifoldEdges: nonManifold,
    components: roots.size,
    surfaceArea: area,
    volume: Math.abs(volume),
    isWatertight: boundary === 0 && nonManifold === 0,
    bounds: bounds(p, n),
  };
}

/** Keep only the largest connected component (removes floating scanning debris). */
export function keepLargestComponent(m: Mesh): Mesh {
  const idx = m.indices;
  const n = vertexCount(m);
  const parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (x: number): number => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  for (let i = 0; i < idx.length; i += 3) {
    const a = find(idx[i]), b = find(idx[i + 1]), c = find(idx[i + 2]);
    if (a !== b) parent[a] = b;
    if (find(a) !== c) parent[find(a)] = c;
  }
  const size = new Map<number, number>();
  for (let i = 0; i < n; i++) { const r = find(i); size.set(r, (size.get(r) ?? 0) + 1); }
  let best = -1, bestSize = -1;
  for (const [r, s] of size) if (s > bestSize) { bestSize = s; best = r; }
  if (best < 0) return m;
  const out: number[] = [];
  for (let i = 0; i < idx.length; i += 3) {
    if (find(idx[i]) === best) out.push(idx[i], idx[i + 1], idx[i + 2]);
  }
  return compactMesh({ ...m, indices: Uint32Array.from(out) });
}

/* ------------------------------------------------------------------ */
/* Spatial hash for neighbour queries                                  */
/* ------------------------------------------------------------------ */

export class SpatialHash {
  private cellSize: number;
  private table = new Map<number, number[]>();
  readonly points: Float32Array;

  constructor(points: Float32Array, cellSize: number) {
    this.points = points;
    this.cellSize = Math.max(cellSize, 1e-9);
    const n = points.length / 3;
    const inv = 1 / this.cellSize;
    for (let i = 0; i < n; i++) {
      const key = hash3(
        Math.floor(points[i * 3] * inv),
        Math.floor(points[i * 3 + 1] * inv),
        Math.floor(points[i * 3 + 2] * inv),
      );
      const bucket = this.table.get(key);
      if (bucket) bucket.push(i); else this.table.set(key, [i]);
    }
  }

  /** All indices whose position lies within `radius` of point `i`. Includes `i`. */
  within(i: number, radius: number, out: number[] = []): number[] {
    out.length = 0;
    const p = this.points;
    const px = p[i * 3], py = p[i * 3 + 1], pz = p[i * 3 + 2];
    const inv = 1 / this.cellSize;
    const span = Math.ceil(radius * inv);
    const r2 = radius * radius;
    const cx = Math.floor(px * inv), cy = Math.floor(py * inv), cz = Math.floor(pz * inv);
    for (let ox = -span; ox <= span; ox++) {
      for (let oy = -span; oy <= span; oy++) {
        for (let oz = -span; oz <= span; oz++) {
          const bucket = this.table.get(hash3(cx + ox, cy + oy, cz + oz));
          if (!bucket) continue;
          for (const j of bucket) {
            const dx = p[j * 3] - px, dy = p[j * 3 + 1] - py, dz = p[j * 3 + 2] - pz;
            if (dx * dx + dy * dy + dz * dz <= r2) out.push(j);
          }
        }
      }
    }
    return out;
  }

  /** The `k` nearest neighbours of point `i` (excluding i itself), sorted by distance. */
  knn(i: number, k: number, out: number[] = []): number[] {
    const p = this.points;
    let radius = this.cellSize;
    let found: number[] = [];
    for (let attempt = 0; attempt < 8; attempt++) {
      found = this.within(i, radius, []);
      // drop self
      let selfIdx = -1;
      for (let t = 0; t < found.length; t++) if (found[t] === i) { selfIdx = t; break; }
      if (selfIdx >= 0) found.splice(selfIdx, 1);
      if (found.length >= k || radius > this.cellSize * 64) break;
      radius *= 2;
    }
    if (found.length > k) {
      const px = p[i * 3], py = p[i * 3 + 1], pz = p[i * 3 + 2];
      const d = new Float64Array(found.length);
      for (let t = 0; t < found.length; t++) {
        const j = found[t];
        const dx = p[j * 3] - px, dy = p[j * 3 + 1] - py, dz = p[j * 3 + 2] - pz;
        d[t] = dx * dx + dy * dy + dz * dz;
      }
      const order = Array.from(found.keys()).sort((a, b) => d[a] - d[b]);
      found = order.slice(0, k).map((t) => found[t]);
    }
    out.length = 0;
    for (const f of found) out.push(f);
    return out;
  }
}
