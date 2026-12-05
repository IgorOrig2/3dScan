import { describe, it, expect } from 'vitest';
import {
  TSDFVolume, organizedMeshFromDepth, depthFrameToCloud, depthStats, cameraToYUp,
  SENSE2_INTRINSICS_QVGA, type DepthFrame, type Intrinsics,
} from '@core/reconstruction';
import { analyzeMesh, bounds, keepLargestComponent, vertexCount } from '@core/mesh';
import { sampleMeshPoints, meshToCloud } from '@core/processing';
import { icpRegister } from '@core/icp';
import type { PointCloud } from '@core/mesh';

function makeIntrinsics(w: number, h: number): Intrinsics {
  return { fx: w * 0.9, fy: h * 0.9, cx: (w - 1) / 2, cy: (h - 1) / 2, width: w, height: h };
}

/** Depth frame of a flat plane at distance `z` filling the whole image. */
function planeFrame(w: number, h: number, z: number): DepthFrame {
  const K = makeIntrinsics(w, h);
  return { width: w, height: h, depth: new Float32Array(w * h).fill(z), intrinsics: K, timestamp: 0, frameId: 0 };
}

/** Depth frame of a sphere of radius r centred at (0, 0, z) — i.e. straight ahead. */
function sphereFrame(w: number, h: number, z: number, r: number): DepthFrame {
  const K = makeIntrinsics(w, h);
  const depth = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (x - K.cx) / K.fx, dy = (y - K.cy) / K.fy, dz = 1;
      const len = Math.hypot(dx, dy, dz);
      const ux = dx / len, uy = dy / len, uz = dz / len;
      // ray from origin, sphere centre at (0,0,z)
      const b = -z * uz;
      const c = z * z - r * r;
      const disc = b * b - c;
      if (disc < 0) continue;
      const t = -b - Math.sqrt(disc);
      // z-depth, not ray length (sensor convention)
      if (t > 0) depth[y * w + x] = t * uz;
    }
  }
  return { width: w, height: h, depth, intrinsics: K, timestamp: 0, frameId: 0 };
}

describe('per-frame reconstruction', () => {
  it('triangulates a full depth image as a grid', () => {
    const f = planeFrame(8, 6, 0.5);
    const m = organizedMeshFromDepth(f);
    expect(vertexCount(m)).toBe(48);
    expect(m.indices.length / 3).toBe(2 * 7 * 5);
    const b = bounds(m.positions);
    expect(b.min[2]).toBeCloseTo(0.5, 5);
    expect(b.max[2]).toBeCloseTo(0.5, 5);
  });

  it('breaks the mesh across a depth discontinuity', () => {
    const f = planeFrame(8, 6, 0.5);
    for (let y = 0; y < 6; y++) for (let x = 4; x < 8; x++) f.depth[y * 8 + x] = 1.5;
    const m = organizedMeshFromDepth(f, 0.03);
    expect(m.indices.length / 3).toBeLessThan(2 * 7 * 5);
    expect(m.indices.length / 3).toBeGreaterThan(0);
  });

  it('unprojects the centre pixel onto the optical axis', () => {
    const f = planeFrame(65, 65, 0.7);
    const cloud = depthFrameToCloud(f, 1);
    const n = cloud.positions.length / 3;
    const mid = cloud.positions.subarray(Math.floor(n / 2) * 3, Math.floor(n / 2) * 3 + 3);
    expect(mid[0]).toBeCloseTo(0, 5);
    expect(mid[1]).toBeCloseTo(0, 5);
    expect(mid[2]).toBeCloseTo(0.7, 5);
  });

  it('reports depth statistics', () => {
    const f = sphereFrame(64, 48, 0.5, 0.1);
    const s = depthStats(f);
    expect(s.totalPixels).toBe(64 * 48);
    expect(s.validPixels).toBeGreaterThan(100);
    expect(s.minDepth).toBeCloseTo(0.4, 2);
    expect(s.maxDepth).toBeLessThan(0.55);
  });

  it('converts camera space (Y down, Z forward) into Y-up world space', () => {
    const m = organizedMeshFromDepth(planeFrame(4, 4, 1));
    const before = bounds(m.positions);
    cameraToYUp(m);
    const after = bounds(m.positions);
    expect(after.min[1]).toBeCloseTo(-before.max[1], 5);
    expect(after.max[2]).toBeCloseTo(-before.min[2], 5);
  });
});

describe('TSDF fusion', () => {
  it('reconstructs a frontal plane at the right distance', () => {
    const tsdf = new TSDFVolume({ resolution: 64, size: 0.4, truncation: 0.01 });
    tsdf.recenter([0, 0, 0.3]);
    tsdf.integrate(planeFrame(96, 96, 0.3));
    const mesh = tsdf.extractMesh();
    expect(mesh.indices.length).toBeGreaterThan(100);
    const b = bounds(mesh.positions);
    expect(b.min[2]).toBeGreaterThan(0.28);
    expect(b.max[2]).toBeLessThan(0.32);
  });

  it('does not change volume state when extracting a preview mesh', () => {
    const tsdf = new TSDFVolume({ resolution: 32, size: .4, truncation: .02 });
    tsdf.recenter([0, 0, .3]);
    tsdf.integrate(planeFrame(96, 96, .3));
    // Force an enclosed unknown voxel, which interior filling would mark solid.
    const interior = 16 + 16*32 + 16*32*32;
    tsdf.weight.fill(1); tsdf.known.fill(1); tsdf.weight[interior] = 0; tsdf.known[interior] = 0; tsdf.sdf[interior] = 1;
    const sdf = tsdf.sdf.slice(), known = tsdf.known.slice(), weight = tsdf.weight.slice();
    tsdf.extractMesh();
    expect(tsdf.sdf).toEqual(sdf); expect(tsdf.known).toEqual(known); expect(tsdf.weight).toEqual(weight);
  });

  it('fuses an orbit of sphere frames into a closed spherical shell', () => {
    const R = 0.1;
    const Z = 0.3;
    const tsdf = new TSDFVolume({ resolution: 96, size: 0.4, truncation: 0.012 });
    tsdf.recenter([0, 0, Z]);
    const frame = sphereFrame(96, 96, Z, R);

    const views = 16;
    for (let v = 0; v < views; v++) {
      const th = (v / views) * Math.PI * 2;
      const cos = Math.cos(th), sin = Math.sin(th);
      const px = -Z * sin, pz = Z - Z * cos;
      // columns are the camera axes: right=(cos,0,-sin), down=(0,1,0), forward=(sin,0,cos)
      const pose = new Float64Array([
        cos, 0, sin, px,
        0, 1, 0, 0,
        -sin, 0, cos, pz,
        0, 0, 0, 1,
      ]);
      tsdf.integrate(frame, pose);
    }

    const mesh = tsdf.extractMesh();
    expect(mesh.indices.length / 3).toBeGreaterThan(800);

    // the surface must sit on the sphere: sub-voxel median, p95 well inside a
    // voxel (only the rim of the unobserved polar caps is allowed to be rough)
    const voxel = 0.4 / 96;
    const errs: number[] = [];
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const d = Math.hypot(mesh.positions[i], mesh.positions[i + 1], mesh.positions[i + 2] - Z);
      errs.push(Math.abs(d - R));
    }
    errs.sort((a, b) => a - b);
    expect(errs[Math.floor(errs.length / 2)]).toBeLessThan(voxel * 0.25);
    expect(errs[Math.floor(errs.length * 0.95)]).toBeLessThan(voxel);
    expect(errs[errs.length - 1]).toBeLessThan(voxel * 2);

    // normals must point away from the centre
    let outward = 0;
    const n = mesh.normals!;
    for (let i = 0; i < mesh.positions.length; i += 3) {
      const dx = mesh.positions[i], dy = mesh.positions[i + 1], dz = mesh.positions[i + 2] - Z;
      if (n[i] * dx + n[i + 1] * dy + n[i + 2] * dz > 0) outward++;
    }
    expect(outward / (mesh.positions.length / 3)).toBeGreaterThan(0.97);

    // the camera orbit stays in one plane, so the poles are genuinely unobserved:
    // the shell comes out as ONE open piece with two holes, never with phantom
    // inner walls or floating fragments
    const s = analyzeMesh(mesh);
    expect(s.components).toBe(1);
    expect(s.isWatertight).toBe(false);
  });

  it('keeps the shell as one connected piece (unobserved voxels never become walls)', () => {
    const tsdf = new TSDFVolume({ resolution: 72, size: 0.4, truncation: 0.012 });
    tsdf.recenter([0, 0, 0.3]);
    const frame = sphereFrame(80, 80, 0.3, 0.1);
    for (let v = 0; v < 12; v++) {
      const th = (v / 12) * Math.PI * 2;
      const cos = Math.cos(th), sin = Math.sin(th);
      tsdf.integrate(frame, new Float64Array([cos, 0, sin, -0.3 * sin, 0, 1, 0, 0, -sin, 0, cos, 0.3 - 0.3 * cos, 0, 0, 0, 1]));
    }
    const mesh = tsdf.extractMesh();
    const s = analyzeMesh(mesh);
    expect(s.components).toBe(1);
    // 12 views around the equator: the only boundary loops are the two polar holes
    expect(s.boundaryEdges).toBeGreaterThan(0);
    expect(s.isWatertight).toBe(false);
  });
});

describe('ICP', () => {
  it('recovers a known rigid transform', () => {
    // Build a bumpy surface, sample it, rotate/translate a copy, then align back.
    const w = 40, h = 40;
    const p: number[] = [];
    const idx: number[] = [];
    for (let y = 0; y <= h; y++) {
      for (let x = 0; x <= w; x++) {
        const u = x / w, v = y / h;
        p.push(u, v, 0.10 * Math.sin(u * 2.5) * Math.cos(v * 2));
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const a = y * (w + 1) + x, b = a + 1, c = a + (w + 1), d = c + 1;
        idx.push(a, c, b, b, c, d);
      }
    }
    const mesh = { positions: Float32Array.from(p), indices: Uint32Array.from(idx) };
    const target = sampleMeshPoints(mesh, 4000);
    const src = new Float32Array(target.positions);
    const a = 0.05, ca = Math.cos(a), sa = Math.sin(a);
    for (let i = 0; i < src.length; i += 3) {
      const x = src[i], y = src[i + 1], z = src[i + 2];
      src[i] = ca * x - sa * y + 0.012;
      src[i + 1] = sa * x + ca * y - 0.008;
      src[i + 2] = z + 0.006;
    }
    const res = icpRegister({ positions: src }, target, { iterations: 30, maxDistance: 0.05, trim: 0.8 });
    expect(res.correspondences).toBeGreaterThan(1000);
    expect(res.rms).toBeLessThan(0.006);
    expect(res.metric).toBe('point-to-plane');

    // Ground truth: src[j] was built from target[j], so the recovered matrix
    // must send every source point back onto its own target point (sub-mm).
    const m = res.matrix;
    let gt = 0;
    for (let i = 0; i < src.length; i += 3) {
      const x = src[i], y = src[i + 1], z = src[i + 2];
      const dx = m[0] * x + m[1] * y + m[2] * z + m[3] - target.positions[i];
      const dy = m[4] * x + m[5] * y + m[6] * z + m[7] - target.positions[i + 1];
      const dz = m[8] * x + m[9] * y + m[10] * z + m[11] - target.positions[i + 2];
      gt += dx * dx + dy * dy + dz * dz;
    }
    expect(Math.sqrt(gt / (src.length / 3))).toBeLessThan(0.003);
  });

  it('falls back to point-to-point without target normals', () => {
    const target: PointCloud = { positions: new Float32Array(600 * 3) };
    for (let i = 0; i < 600; i++) {
      const u = i / 600;
      target.positions[i * 3] = u;
      target.positions[i * 3 + 1] = Math.sin(u * 6) * 0.3;
      target.positions[i * 3 + 2] = Math.cos(u * 4) * 0.3;
    }
    const src = new Float32Array(target.positions);
    for (let i = 0; i < src.length; i += 3) src[i] += 0.01;
    const res = icpRegister({ positions: src }, target, { iterations: 10, maxDistance: 0.05, pointToPlane: false });
    expect(res.metric).toBe('point-to-point');
    expect(Math.abs(res.matrix[3] + 0.01)).toBeLessThan(0.003);
  });

  it('returns identity for degenerate input', () => {
    const res = icpRegister({ positions: new Float32Array(0) }, { positions: new Float32Array(0) });
    expect(res.correspondences).toBe(0);
    expect(res.matrix[0]).toBe(1);
  });
});

describe('Sense 2 constants', () => {
  it('exposes a plausible QVGA intrinsic set', () => {
    expect(SENSE2_INTRINSICS_QVGA.width).toBe(320);
    expect(SENSE2_INTRINSICS_QVGA.fx).toBeGreaterThan(250);
    expect(SENSE2_INTRINSICS_QVGA.fx).toBeLessThan(320);
    expect(SENSE2_INTRINSICS_QVGA.cx).toBeCloseTo(159.5, 5);
  });

  it('meshToCloud round-trips vertex counts', () => {
    const tsdf = new TSDFVolume({ resolution: 48, size: 0.4, truncation: 0.01 });
    tsdf.recenter([0, 0, 0.3]);
    tsdf.integrate(planeFrame(64, 64, 0.3));
    const mesh = tsdf.extractMesh();
    const cloud = meshToCloud(mesh, false);
    expect(cloud.positions.length / 3).toBe(vertexCount(mesh));
  });
});
