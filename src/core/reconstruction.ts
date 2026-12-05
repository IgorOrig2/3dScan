/**
 * SenseForge — depth-frame reconstruction.
 *
 * Two paths live here:
 *   1. `organizedMeshFromDepth` — instant per-frame mesh from the depth grid
 *      (what the live view shows while you scan).
 *   2. `TSDFVolume` — truncated signed distance fusion across many frames plus a
 *      table-free marching-tetrahedra extractor, producing a watertight result.
 *
 * Conventions: OpenNI / Sense camera space — X right, Y down, Z forward into
 * the scene. Distances are metres internally.
 */

import type { Mesh, PointCloud } from './mesh';
import { computeVertexNormals } from './mesh';

export interface Intrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface DepthFrame {
  width: number;
  height: number;
  /** metres, 0 or non-finite = invalid */
  depth: Float32Array;
  /** RGB, 3 bytes per pixel, optional */
  color?: Uint8ClampedArray;
  intrinsics: Intrinsics;
  /** nanoseconds or ms — monotonic within a session */
  timestamp: number;
  frameId: number;
  /**
   * Camera-to-world transform, identity when not tracked. Layout is documented
   * on TSDFVolume.integrate (camera basis vectors stored column-wise).
   */
  pose?: Float64Array;
}

/** Nominal Sense 2 depth intrinsics at 320x240 (QVGA depth mode). */
export const SENSE2_INTRINSICS_QVGA: Intrinsics = {
  fx: 289.5, fy: 289.5, cx: 159.5, cy: 119.5, width: 320, height: 240,
};

/** Nominal Sense 2 depth intrinsics at 640x480 (VGA depth mode). */
export const SENSE2_INTRINSICS_VGA: Intrinsics = {
  fx: 579.0, fy: 579.0, cx: 319.5, cy: 239.5, width: 640, height: 480,
};

export const SENSE2_SPECS = {
  name: '3D Systems Sense 2',
  depthRangeMin: 0.35,
  depthRangeMax: 3.0,
  optimalRange: [0.4, 1.2] as [number, number],
  fieldOfView: 87,
  frameRate: 30,
  depthResolution: '320×240 / 640×480',
  colourResolution: '1920×1080',
  interface: 'USB 3.0',
  vendor: 'Occipital (PrimeSense lineage) / 3D Systems',
} as const;

/* ------------------------------------------------------------------ */
/* Per-frame geometry                                                  */
/* ------------------------------------------------------------------ */

export function depthFrameToCloud(frame: DepthFrame, stride = 1, maxDepth = 3): PointCloud {
  const { width, height, depth, intrinsics: K } = frame;
  const count = Math.ceil(width / stride) * Math.ceil(height / stride);
  const positions = new Float32Array(count * 3);
  const colors = frame.color ? new Float32Array(count * 3) : undefined;
  let t = 0;
  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const i = y * width + x;
      const z = depth[i];
      if (!(z > 0) || z > maxDepth) continue;
      positions[t * 3] = ((x - K.cx) / K.fx) * z;
      positions[t * 3 + 1] = ((y - K.cy) / K.fy) * z;
      positions[t * 3 + 2] = z;
      if (colors && frame.color) {
        colors[t * 3] = frame.color[i * 3] / 255;
        colors[t * 3 + 1] = frame.color[i * 3 + 1] / 255;
        colors[t * 3 + 2] = frame.color[i * 3 + 2] / 255;
      }
      t++;
    }
  }
  return {
    positions: positions.slice(0, t * 3),
    colors: colors ? colors.slice(0, t * 3) : undefined,
  };
}

/**
 * Triangulate a depth image as a height field in camera space. Neighbouring
 * pixels are connected only when their depth difference is small, so silhouette
 * edges stay open instead of producing the classic "flying carpet" artifact.
 */
export function organizedMeshFromDepth(frame: DepthFrame, maxDelta = 0.03): Mesh {
  const { width, height, depth, intrinsics: K } = frame;
  const n = width * height;
  const valid = new Uint8Array(n);
  const px = new Float32Array(n), py = new Float32Array(n), pz = new Float32Array(n);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const z = depth[i];
    if (!(z > 0)) continue;
    const x = i % width, y = (i / width) | 0;
    valid[i] = 1;
    px[i] = ((x - K.cx) / K.fx) * z;
    py[i] = ((y - K.cy) / K.fy) * z;
    pz[i] = z;
    count++;
  }
  if (count === 0) return { positions: new Float32Array(0), indices: new Uint32Array(0) };

  const remap = new Int32Array(n).fill(-1);
  const positions = new Float32Array(count * 3);
  const colors = frame.color ? new Float32Array(count * 3) : undefined;
  let v = 0;
  for (let i = 0; i < n; i++) {
    if (!valid[i]) continue;
    remap[i] = v;
    positions[v * 3] = px[i];
    positions[v * 3 + 1] = py[i];
    positions[v * 3 + 2] = pz[i];
    if (colors && frame.color) {
      colors[v * 3] = frame.color[i * 3] / 255;
      colors[v * 3 + 1] = frame.color[i * 3 + 1] / 255;
      colors[v * 3 + 2] = frame.color[i * 3 + 2] / 255;
    }
    v++;
  }

  const idx: number[] = [];
  const ok = (a: number, b: number): boolean => valid[a] === 1 && valid[b] === 1 && Math.abs(pz[a] - pz[b]) < maxDelta;
  for (let y = 0; y < height - 1; y++) {
    for (let x = 0; x < width - 1; x++) {
      const i00 = y * width + x;
      const i10 = i00 + 1;
      const i01 = i00 + width;
      const i11 = i01 + 1;
      if (ok(i00, i10) && ok(i00, i01) && ok(i00, i11)) idx.push(remap[i00], remap[i01], remap[i10]);
      if (ok(i10, i11) && ok(i01, i11) && ok(i00, i11)) idx.push(remap[i10], remap[i01], remap[i11]);
    }
  }
  const mesh: Mesh = { positions, indices: Uint32Array.from(idx), colors };
  computeVertexNormals(mesh);
  return mesh;
}

/* ------------------------------------------------------------------ */
/* TSDF fusion                                                         */
/* ------------------------------------------------------------------ */

export interface TSDFOptions {
  resolution?: number;
  /** physical edge length in metres, centred on the origin */
  size?: number;
  truncation?: number;
}

/**
 * Per-pixel confidence of a depth frame, from the local surface tilt:
 * `cos²θ` of the angle between the viewing ray and the surface normal, and 0
 * for grazing pixels (θ > ~81°) and for pixels without a usable neighbourhood.
 *
 * Structured-light sensors return noisy or no depth at grazing angles, and a
 * projective TSDF sampled there is heavily distorted, so fusing those pixels
 * with full weight biases the zero crossing. The normal comes from unprojected
 * depth neighbours; a depth jump larger than `jump` marks an occlusion edge and
 * the difference falls back to the other side.
 */
export function pixelConfidence(frame: DepthFrame, minCos = 0.15): Float32Array {
  const { fx, fy, cx, cy, width: w, height: h } = frame.intrinsics;
  const d = frame.depth;
  const out = new Float32Array(w * h);
  const X = (u: number, z: number) => ((u - cx) / fx) * z;
  const Y = (v: number, z: number) => ((v - cy) / fy) * z;
  for (let v = 0; v < h; v++) {
    for (let u = 0; u < w; u++) {
      const i = v * w + u;
      const z = d[i];
      if (!(z > 0)) continue;
      // a neighbour counts only if it is valid and on the same surface
      const jump = Math.max(0.02, 0.06 * z);
      const ok = (j: number) => d[j] > 0 && Math.abs(d[j] - z) < jump;
      const hasL = u > 0 && ok(i - 1), hasR = u < w - 1 && ok(i + 1);
      const hasU = v > 0 && ok(i - w), hasD = v < h - 1 && ok(i + w);
      if (!(hasL || hasR) || !(hasU || hasD)) continue;

      // tangential step along +u and +v (one-sided when the other side is unusable)
      let rx: number, ry: number, rz: number;
      if (hasL && hasR) {
        rx = X(u + 1, d[i + 1]) - X(u - 1, d[i - 1]); ry = Y(v, d[i + 1]) - Y(v, d[i - 1]); rz = d[i + 1] - d[i - 1];
      } else if (hasR) {
        rx = X(u + 1, d[i + 1]) - X(u, z); ry = Y(v, d[i + 1]) - Y(v, z); rz = d[i + 1] - z;
      } else {
        rx = X(u, z) - X(u - 1, d[i - 1]); ry = Y(v, z) - Y(v, d[i - 1]); rz = z - d[i - 1];
      }
      let dx: number, dy: number, dz: number;
      if (hasU && hasD) {
        dx = X(u, d[i + w]) - X(u, d[i - w]); dy = Y(v + 1, d[i + w]) - Y(v - 1, d[i - w]); dz = d[i + w] - d[i - w];
      } else if (hasD) {
        dx = X(u, d[i + w]) - X(u, z); dy = Y(v + 1, d[i + w]) - Y(v, z); dz = d[i + w] - z;
      } else {
        dx = X(u, z) - X(u, d[i - w]); dy = Y(v, z) - Y(v - 1, d[i - w]); dz = z - d[i - w];
      }
      let nx = ry * dz - rz * dy, ny = rz * dx - rx * dz, nz = rx * dy - ry * dx;
      const nl = Math.hypot(nx, ny, nz);
      if (nl < 1e-12) continue;
      nx /= nl; ny /= nl; nz /= nl;
      // viewing ray through this pixel
      const rx0 = (u - cx) / fx, ry0 = (v - cy) / fy;
      const rl = Math.hypot(rx0, ry0, 1);
      const cosT = -(nx * rx0 + ny * ry0 + nz) / rl;
      const c = Math.abs(cosT);
      if (c < minCos) continue;
      out[i] = c * c;
    }
  }
  return out;
}

export class TSDFVolume {
  readonly res: number;
  readonly size: number;
  readonly trunc: number;
  readonly voxel: number;
  readonly sdf: Float32Array;
  readonly weight: Float32Array;
  readonly color: Float32Array;
  /** 1 = this voxel has a usable value (measured, or filled by `fillInterior`); 0 = never observed */
  readonly known: Uint8Array;
  /** world-space centre of the cubic volume */
  center: [number, number, number] = [0, 0, 0];
  frames = 0;

  constructor(opts: TSDFOptions = {}) {
    this.res = opts.resolution ?? 128;
    this.size = opts.size ?? 1.2;
    this.trunc = opts.truncation ?? 0.02;
    this.voxel = this.size / this.res;
    const n = this.res ** 3;
    this.sdf = new Float32Array(n).fill(1);
    this.weight = new Float32Array(n);
    this.color = new Float32Array(n * 3);
    this.known = new Uint8Array(n);
  }

  recenter(c: [number, number, number]): void {
    this.center = [c[0], c[1], c[2]];
  }

  /**
   * Integrate one depth frame.
   *
   * `pose` maps camera space to world space. Index layout (4x4, 16 slots):
   *   P[0], P[4], P[8]   camera +X axis ("right")   in world coordinates
   *   P[1], P[5], P[9]   camera +Y axis ("down")    in world coordinates
   *   P[2], P[6], P[10]  camera +Z axis ("forward") in world coordinates
   *   P[3], P[7], P[11]  camera position            in world coordinates
   * i.e. the camera basis vectors are stored column-wise. Identity when omitted.
   */
  integrate(frame: DepthFrame, pose?: Float64Array): void {
    const P = pose ?? frame.pose ?? IDENTITY4;
    // world -> camera is the transpose of the basis block, minus the position
    const r00 = P[0], r01 = P[4], r02 = P[8];
    const r10 = P[1], r11 = P[5], r12 = P[9];
    const r20 = P[2], r21 = P[6], r22 = P[10];
    const tx = P[3], ty = P[7], tz = P[11];

    const { fx, fy, cx, cy, width, height } = frame.intrinsics;
    const depth = frame.depth;
    const col = frame.color;
    const pixW = pixelConfidence(frame);
    const res = this.res;
    const half = this.size / 2;
    const v = this.voxel;
    const trunc = this.trunc;
    const ox = this.center[0] - half, oy = this.center[1] - half, oz = this.center[2] - half;

    for (let k = 0; k < res; k++) {
      const wz = oz + (k + 0.5) * v;
      for (let j = 0; j < res; j++) {
        const wy = oy + (j + 0.5) * v;
        for (let i = 0; i < res; i++) {
          const wx = ox + (i + 0.5) * v;
          // camera space (world->camera is the transpose of the rotation)
          const rx = wx - tx, ry = wy - ty, rz = wz - tz;
          const cz = r20 * rx + r21 * ry + r22 * rz;
          if (cz <= 0.05 || cz > 3.5) continue;
          const cxx = r00 * rx + r01 * ry + r02 * rz;
          const cyy = r10 * rx + r11 * ry + r12 * rz;
          const u = (cxx / cz) * fx + cx;
          const vv = (cyy / cz) * fy + cy;
          const ui = u | 0, vi = vv | 0;
          if (ui < 0 || vi < 0 || ui >= width || vi >= height) continue;
          // Bilinear depth lookup at the exact projected position. Nearest-pixel
          // sampling is off by up to one pixel, which at oblique incidence is
          // several millimetres and biases the fused surface by ~0.5 voxel.
          const u0 = Math.floor(u), v0 = Math.floor(vv);
          if (u0 < 0 || v0 < 0 || u0 >= width || v0 >= height) continue;
          const tu = u - u0, tv = vv - v0;
          const i00 = v0 * width + u0;
          const i10 = u0 + 1 < width ? i00 + 1 : i00;
          const i01 = v0 + 1 < height ? i00 + width : i00;
          const i11 = v0 + 1 < height ? i10 + width : i10;
          const z00 = depth[i00], z10 = depth[i10], z01 = depth[i01], z11 = depth[i11];
          if (!(z00 > 0 || z10 > 0 || z01 > 0 || z11 > 0)) continue;
          // Never blend across a depth discontinuity (object edge against the
          // background): fall back to the nearest pixel there.
          let zmin = Infinity, zmax = -Infinity;
          if (z00 > 0) { zmin = Math.min(zmin, z00); zmax = Math.max(zmax, z00); }
          if (z10 > 0) { zmin = Math.min(zmin, z10); zmax = Math.max(zmax, z10); }
          if (z01 > 0) { zmin = Math.min(zmin, z01); zmax = Math.max(zmax, z01); }
          if (z11 > 0) { zmin = Math.min(zmin, z11); zmax = Math.max(zmax, z11); }
          let z: number, pw: number;
          if (zmax - zmin > Math.max(0.02, 0.06 * zmin)) {
            const pi = v0 * width + u0 + (tu >= 0.5 ? (u0 + 1 < width ? 1 : 0) : 0) + (tv >= 0.5 && v0 + 1 < height ? width : 0);
            z = depth[pi]; pw = pixW[pi];
            if (!(z > 0) || pw <= 0) continue;
          } else {
            let sw = 0, sz = 0;
            if (z00 > 0) { const c = pixW[i00] * (1 - tu) * (1 - tv); sw += c; sz += z00 * c; }
            if (z10 > 0) { const c = pixW[i10] * tu * (1 - tv); sw += c; sz += z10 * c; }
            if (z01 > 0) { const c = pixW[i01] * (1 - tu) * tv; sw += c; sz += z01 * c; }
            if (z11 > 0) { const c = pixW[i11] * tu * tv; sw += c; sz += z11 * c; }
            if (sw <= 0) continue; // grazing / silhouette: not trustworthy
            z = sz / sw; pw = sw;
          }
          const diff = z - cz;
          if (diff < -trunc) continue; // behind the observed surface: unseen from here
          const idx = i + j * res + k * res * res;
          const tsdf = Math.min(1, diff / trunc);
          const w0 = this.weight[idx];
          const w1 = w0 + pw;
          this.sdf[idx] = (this.sdf[idx] * w0 + tsdf * pw) / w1;
          this.weight[idx] = w1;
          this.known[idx] = 1;
          if (col) {
            const ci = (v0 * width + u0) * 3;
            const inv = 1 / w1;
            this.color[idx * 3] = (this.color[idx * 3] * w0 + (col[ci] / 255) * pw) * inv;
            this.color[idx * 3 + 1] = (this.color[idx * 3 + 1] * w0 + (col[ci + 1] / 255) * pw) * inv;
            this.color[idx * 3 + 2] = (this.color[idx * 3 + 2] * w0 + (col[ci + 2] / 255) * pw) * inv;
          }
        }
      }
    }
    this.frames++;
  }

  /**
   * Voxels that were never observed default to +1 ("empty"), which is wrong for
   * everything enclosed by the observed surface: the interior would read as
   * empty and the extractor would emit a second, inner wall.
   *
   * Flood-fill the unknown region inwards from the volume boundary. Whatever is
   * still unknown afterwards cannot be reached from outside, so it is inside the
   * object and is marked solid (-1). Safe to call repeatedly: `integrate`
   * ignores the previous value for voxels with zero weight.
   */
  fillInterior(sdf = this.sdf, known = this.known): void {
    const res = this.res;
    const n = res * res * res;
    const rr = res * res;
    // 0 = observed, 1 = unknown, 2 = unknown and reachable from outside
    const state = new Uint8Array(n);
    let unknownCount = 0;
    for (let i = 0; i < n; i++) if (this.weight[i] === 0) { state[i] = 1; unknownCount++; }
    if (unknownCount === 0) return;

    const queue = new Int32Array(unknownCount);
    let head = 0, tail = 0;
    const seed = (i: number): void => {
      if (state[i] === 1) { state[i] = 2; queue[tail++] = i; }
    };
    for (let b = 0; b < res; b++) {
      for (let a = 0; a < res; a++) {
        seed(a + b * res);                       // k = 0
        seed(a + b * res + (res - 1) * rr);      // k = res-1
        seed(a + (res - 1) * res + b * rr);      // j = res-1
        seed(a + b * rr);                        // j = 0
        seed((res - 1) + a * res + b * rr);      // i = res-1
        seed(a * res + b * rr);                  // i = 0
      }
    }
    while (head < tail) {
      const i = queue[head++];
      const x = i % res;
      const y = ((i / res) | 0) % res;
      const z = (i / rr) | 0;
      if (x > 0) seed(i - 1);
      if (x < res - 1) seed(i + 1);
      if (y > 0) seed(i - res);
      if (y < res - 1) seed(i + res);
      if (z > 0) seed(i - rr);
      if (z < res - 1) seed(i + rr);
    }
    for (let i = 0; i < n; i++) {
      if (state[i] === 1) { sdf[i] = -1; known[i] = 1; }
    }
  }

  /**
   * Extract the zero level set with marching tetrahedra. Returns a welded mesh.
   * Only measured (or interior-filled) voxels take part; the surface ends where
   * the data ends, so unobserved regions come out as open holes.
   */
  extractMesh(): Mesh {
    // Interior filling is temporary: previews must not alter future fusion.
    const f = this.sdf.slice(), extractionKnown = this.known.slice();
    this.fillInterior(f, extractionKnown);
    const res = this.res;
    const n = res ** 3;
    const half = this.size / 2;
    const v = this.voxel;

    const CORNER: ReadonlyArray<readonly [number, number, number]> = [
      [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
      [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ];
    const TETS: ReadonlyArray<readonly [number, number, number, number]> = [
      [0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6],
      [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6],
    ];
    const TET_EDGES: ReadonlyArray<readonly [number, number]> = [
      [0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3],
    ];

    const pos: number[] = [];
    const idx: number[] = [];
    const col: number[] = [];
    const vcache = new Map<number, number>();
    const ccache = new Map<number, number>();
    const gv = new Int32Array(8);
    const ox = this.center[0] - half, oy = this.center[1] - half, oz = this.center[2] - half;

    const interp = (a: number, b: number, fa: number, fb: number): [number, number, number, number, number, number] => {
      const t = fa / (fa - fb);
      const ax = (a % res), ay = ((a / res) | 0) % res, az = (a / (res * res)) | 0;
      const bx = (b % res), by = ((b / res) | 0) % res, bz = (b / (res * res)) | 0;
      return [
        ox + (ax + 0.5 + (bx - ax) * t) * v,
        oy + (ay + 0.5 + (by - ay) * t) * v,
        oz + (az + 0.5 + (bz - az) * t) * v,
        this.color[a * 3] + (this.color[b * 3] - this.color[a * 3]) * t,
        this.color[a * 3 + 1] + (this.color[b * 3 + 1] - this.color[a * 3 + 1]) * t,
        this.color[a * 3 + 2] + (this.color[b * 3 + 2] - this.color[a * 3 + 2]) * t,
      ];
    };

    // Iso-vertices closer than SNAP of a voxel to a grid corner are snapped to
    // one shared vertex *at that corner*. Otherwise the corners of a cell whose
    // value happens to be ~0 produce several vertices microns apart on different
    // edges; welding them later collapses slivers and leaves pinholes/pinches.
    const SNAP = 0.005;
    const cornerVertex = (c: number): number => {
      const hit = ccache.get(c);
      if (hit !== undefined) return hit;
      const id = pos.length / 3;
      pos.push(
        ox + ((c % res) + 0.5) * v,
        oy + ((((c / res) | 0) % res) + 0.5) * v,
        oz + (((c / (res * res)) | 0) + 0.5) * v,
      );
      col.push(this.color[c * 3], this.color[c * 3 + 1], this.color[c * 3 + 2]);
      ccache.set(c, id);
      return id;
    };
    const vertexOnEdge = (a: number, b: number): number => {
      const lo = a < b ? a : b, hi = a < b ? b : a;
      const key = lo * n + hi;
      const hit = vcache.get(key);
      if (hit !== undefined) return hit;
      const t = f[lo] / (f[lo] - f[hi]);
      if (t < SNAP) { const id = cornerVertex(lo); vcache.set(key, id); return id; }
      if (t > 1 - SNAP) { const id = cornerVertex(hi); vcache.set(key, id); return id; }
      const p = interp(lo, hi, f[lo], f[hi]);
      const id = pos.length / 3;
      pos.push(p[0], p[1], p[2]);
      col.push(p[3], p[4], p[5]);
      vcache.set(key, id);
      return id;
    };

    for (let k = 0; k < res - 1; k++) {
      for (let j = 0; j < res - 1; j++) {
        for (let i = 0; i < res - 1; i++) {
          let allPos = true, allNeg = true, known = true;
          for (let c = 0; c < 8; c++) {
            const o = CORNER[c];
            const g = (i + o[0]) + (j + o[1]) * res + (k + o[2]) * res * res;
            gv[c] = g;
            if (f[g] < 0) allPos = false; else allNeg = false;
            if (extractionKnown[g] === 0) known = false;
          }
          // A cell touching an unobserved voxel carries no information: leaving
          // it out keeps holes open (to be closed deliberately later) instead of
          // inventing a wall between "unknown" and the measured surface.
          if (!known || allPos || allNeg) continue;

          for (const tet of TETS) {
            const a = gv[tet[0]], b = gv[tet[1]], c2 = gv[tet[2]], d = gv[tet[3]];
            const va = f[a], vb = f[b], vc = f[c2], vd = f[d];
            const corners = [a, b, c2, d];
            const values = [va, vb, vc, vd];

            let posSum = 0;
            for (let t = 0; t < 4; t++) if (values[t] >= 0) posSum++;
            if (posSum === 0 || posSum === 4) continue;

            // One iso-vertex per crossing edge, remembering the edge so the
            // polygon can be ordered topologically (see below).
            const pts: number[] = [];
            const edgeCorners: [number, number][] = [];
            for (const e of TET_EDGES) {
              const p = corners[e[0]], q = corners[e[1]];
              const fp = values[e[0]], fq = values[e[1]];
              if ((fp >= 0) === (fq >= 0)) continue;
              pts.push(vertexOnEdge(p, q));
              edgeCorners.push([p, q]);
            }
            if (pts.length < 3) continue;
            // snapping can make two of them the same vertex -> degenerate polygon
            let dup = false;
            for (let q = 0; q < pts.length && !dup; q++) for (let r = q + 1; r < pts.length; r++) if (pts[q] === pts[r]) { dup = true; break; }
            if (dup) continue;

            let ordered: number[];
            if (pts.length === 3) ordered = pts;
            else ordered = orderTetPolygon(pts, edgeCorners);
            // Orient: normal must point towards the positive (outside) region.
            const px = pos[ordered[0] * 3], py = pos[ordered[0] * 3 + 1], pz = pos[ordered[0] * 3 + 2];
            const qx = pos[ordered[1] * 3], qy = pos[ordered[1] * 3 + 1], qz = pos[ordered[1] * 3 + 2];
            const rx = pos[ordered[2] * 3], ry = pos[ordered[2] * 3 + 1], rz = pos[ordered[2] * 3 + 2];
            const ux = qx - px, uy = qy - py, uz = qz - pz;
            const wx = rx - px, wy = ry - py, wz = rz - pz;
            const nx = uy * wz - uz * wy, ny = uz * wx - ux * wz, nz = ux * wy - uy * wx;
              // Gradient proxy: centroid of the positive corners minus centroid of
              // the negative corners. (It must be a difference of centroids: a
              // plain signed sum is dominated by the voxels' absolute position in
              // the grid whenever the two sides have different counts.)
              let gxd = 0, gyd = 0, gzd = 0, npos = 0, nneg = 0;
              let nxd = 0, nyd = 0, nzd = 0;
              for (let t = 0; t < 4; t++) {
                const g = corners[t];
                const gx = g % res, gy = ((g / res) | 0) % res, gz = (g / (res * res)) | 0;
                if (values[t] >= 0) { gxd += gx; gyd += gy; gzd += gz; npos++; }
                else { nxd += gx; nyd += gy; nzd += gz; nneg++; }
              }
              gxd = gxd / npos - nxd / nneg;
              gyd = gyd / npos - nyd / nneg;
              gzd = gzd / npos - nzd / nneg;
              if (nx * gxd + ny * gyd + nz * gzd < 0) {
                // reverse the polygon (keep the fan origin): swapping only two
                // vertices would turn a quad into a bow-tie and give its two fan
                // triangles opposite windings
                ordered = [ordered[0], ...ordered.slice(1).reverse()];
              }

            for (let t = 1; t + 1 < ordered.length; t++) idx.push(ordered[0], ordered[t], ordered[t + 1]);
          }
        }
      }
    }

    const mesh: Mesh = {
      positions: Float32Array.from(pos),
      indices: Uint32Array.from(idx),
      colors: col.length === pos.length ? Float32Array.from(col) : undefined,
    };
    computeVertexNormals(mesh);
    return mesh;
  }
}

/**
 * Cyclic order of a tetrahedron's iso-polygon vertices. Two polygon vertices
 * are adjacent iff their tet edges share a tet face (i.e. the four corner
 * indices contain exactly three distinct corners). Ordering by geometry (angle
 * around a best-fit plane) can disagree with this for skewed quads, and then
 * the triangle fan's diagonal lands on the segment shared with the neighbouring
 * cell -- a non-manifold edge. Walking the face-adjacency graph is exact.
 */
function orderTetPolygon(pts: number[], edges: [number, number][]): number[] {
  const n = pts.length;
  if (n <= 3) return pts.slice();
  const shareFace = (a: [number, number], b: [number, number]): boolean =>
    new Set([a[0], a[1], b[0], b[1]]).size === 3;
  const used = new Array<boolean>(n).fill(false);
  const order: number[] = [0];
  used[0] = true;
  for (let step = 1; step < n; step++) {
    const last = edges[order[order.length - 1]];
    let pick = -1;
    for (let c = 0; c < n; c++) {
      if (used[c]) continue;
      if (!shareFace(last, edges[c])) continue;
      // the final slot must also close the cycle
      if (step === n - 1 && !shareFace(edges[c], edges[0])) continue;
      pick = c; break;
    }
    if (pick < 0) { // degenerate configuration: fall back to the input order
      for (let c = 0; c < n; c++) if (!used[c]) order.push(c);
      return order.map((i) => pts[i]);
    }
    used[pick] = true;
    order.push(pick);
  }
  return order.map((i) => pts[i]);
}

export const IDENTITY4 = new Float64Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

/**
 * Camera pose (camera -> world) for a turntable scan: the camera is fixed, the
 * object spins about the vertical axis through camera-space (axisX, axisZ) at
 * the origin's height; `theta` is the accumulated rotation in radians. The
 * world frame is the camera frame of the theta = 0 view, so the fused model
 * comes out in the object's rest frame. Layout as in TSDFVolume.integrate().
 *
 * Used by the simulator (which rotates its model by exactly this convention)
 * and by the app for a real sensor on a turntable with a known speed.
 */
export function turntablePose(theta: number, axisX = 0, axisZ = 0): Float64Array {
  const c = Math.cos(theta), s = Math.sin(theta);
  return new Float64Array([
    c, 0, s, axisX * (1 - c) - axisZ * s,
    0, 1, 0, 0,
    -s, 0, c, axisZ * (1 - c) + axisX * s,
    0, 0, 0, 1,
  ]);
}

/* ------------------------------------------------------------------ */
/* Frame statistics                                                    */
/* ------------------------------------------------------------------ */

export interface FrameStats {
  validPixels: number;
  totalPixels: number;
  minDepth: number;
  maxDepth: number;
  meanDepth: number;
}

export function depthStats(frame: DepthFrame): FrameStats {
  let valid = 0, min = Infinity, max = -Infinity, sum = 0;
  const d = frame.depth;
  for (let i = 0; i < d.length; i++) {
    const z = d[i];
    if (!(z > 0)) continue;
    valid++;
    if (z < min) min = z;
    if (z > max) max = z;
    sum += z;
  }
  return {
    validPixels: valid,
    totalPixels: d.length,
    minDepth: valid ? min : 0,
    maxDepth: valid ? max : 0,
    meanDepth: valid ? sum / valid : 0,
  };
}

/** Convert camera-space (X right, Y down, Z forward) into Y-up world space. */
export function cameraToYUp(m: Mesh): void {
  const p = m.positions;
  for (let i = 0; i < p.length; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    p[i] = x; p[i + 1] = -y; p[i + 2] = -z;
  }
  if (m.normals) {
    const n = m.normals;
    for (let i = 0; i < n.length; i += 3) {
      const x = n[i], y = n[i + 1], z = n[i + 2];
      n[i] = x; n[i + 1] = -y; n[i + 2] = -z;
    }
  }
}
