/**
 * End-to-end: simulator -> TSDF fusion -> marching tetrahedra -> cleanup -> export.
 * This is the exact path the UI takes in demo mode, so it also guards against
 * regressions in the default scan settings.
 */
import { describe, it, expect } from 'vitest';
import { spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import path from 'node:path';
import { simulateFrame } from '@core/simulator';
import {
  TSDFVolume, cameraToYUp, depthFrameToCloud, depthStats,
  type DepthFrame, type Intrinsics,
} from '@core/reconstruction';
import {
  analyzeMesh, mergeVertices, removeDegenerateFaces, compactMesh, computeVertexNormals,
  keepLargestComponent, bounds, vertexCount,
} from '@core/mesh';
import { fillHoles, planeCut, quadricDecimate, laplacianSmooth, estimateNormals } from '@core/processing';
import { encodeMesh, decodeMesh } from '@core/io';
import { icpRegister } from '@core/icp';
import { decodeDaemonFrame, DAEMON_FRAME_MAGIC, DAEMON_HEADER_BYTES } from '@core/scanner';

const W = 200, H = 150;
const K: Intrinsics = {
  fx: (W / 2) / Math.tan((87 * Math.PI) / 360),
  fy: (H / 2) / Math.tan((87 * Math.PI * (H / W)) / 360),
  cx: (W - 1) / 2, cy: (H - 1) / 2, width: W, height: H,
};

function frames(count: number): DepthFrame[] {
  const out: DepthFrame[] = [];
  for (let s = 0; s < count; s++) {
    out.push(simulateFrame({ theta: (s / count) * Math.PI * 2, intrinsics: K, frameId: s, seed: 99 }));
  }
  return out;
}

describe('simulator', () => {
  it('produces a depth frame with the requested resolution', () => {
    const f = simulateFrame({ theta: 0, intrinsics: K, seed: 1 });
    expect(f.width).toBe(W);
    expect(f.height).toBe(H);
    expect(f.depth.length).toBe(W * H);
    expect(f.color?.length).toBe(W * H * 3);
  });

  it('keeps every valid depth inside the Sense 2 working range', () => {
    for (const th of [0, 1.1, 2.4, 4.9]) {
      const f = simulateFrame({ theta: th, intrinsics: K, seed: 5, frameId: 2 });
      const s = depthStats(f);
      expect(s.validPixels).toBeGreaterThan(W * H * 0.05);
      expect(s.minDepth).toBeGreaterThan(0.3);
      expect(s.maxDepth).toBeLessThan(1.2);
    }
  });

  it('changes the image as the turntable rotates', () => {
    const a = simulateFrame({ theta: 0, intrinsics: K, seed: 3, frameId: 0, noise: 0, dropout: false });
    const b = simulateFrame({ theta: Math.PI, intrinsics: K, seed: 3, frameId: 0, noise: 0, dropout: false });
    let diff = 0;
    for (let i = 0; i < a.depth.length; i++) if (Math.abs(a.depth[i] - b.depth[i]) > 1e-6) diff++;
    expect(diff).toBeGreaterThan(a.depth.length * 0.1);
  });
});

describe('camera tracking (real sensor without built-in tracking)', () => {
  it('frame-to-frame ICP recovers the relative pose between two turntable frames', () => {
    const a = simulateFrame({ theta: 0.3, intrinsics: K, frameId: 0, seed: 21 });
    const b = simulateFrame({ theta: 0.3 + (5 * Math.PI) / 180, intrinsics: K, frameId: 1, seed: 22 });
    expect(a.pose).toBeDefined();
    expect(b.pose).toBeDefined();
    // ground truth: a point in camera b maps into camera a as Pa^-1 * Pb * x
    const Pa = a.pose!, Pb = b.pose!;
    const inv = invert4(Pa);
    const truth = mul4(inv, Pb);

    const ca = depthFrameToCloud(a, 2);
    const cb = depthFrameToCloud(b, 2);
    const res = icpRegister(cb, ca, { iterations: 20, maxDistance: 0.08, trim: 0.8 });
    expect(res.correspondences).toBeGreaterThan(1000);
    expect(res.metric).toBe('point-to-plane');

    // apply the recovered and the true transform to a few points of frame b
    let worst = 0;
    for (let i = 0; i < cb.positions.length; i += 3 * 97) {
      const x = cb.positions[i], y = cb.positions[i + 1], z = cb.positions[i + 2];
      const m = res.matrix;
      const rx = m[0] * x + m[1] * y + m[2] * z + m[3];
      const ry = m[4] * x + m[5] * y + m[6] * z + m[7];
      const rz = m[8] * x + m[9] * y + m[10] * z + m[11];
      const tx = truth[0] * x + truth[1] * y + truth[2] * z + truth[3];
      const ty = truth[4] * x + truth[5] * y + truth[6] * z + truth[7];
      const tz = truth[8] * x + truth[9] * y + truth[10] * z + truth[11];
      worst = Math.max(worst, Math.hypot(rx - tx, ry - ty, rz - tz));
    }
    // sub-millimetre agreement on a 450 mm bust with sensor noise and dropouts
    expect(worst).toBeLessThan(0.001);
  });
});

function mul4(a: Float64Array, b: Float64Array): Float64Array {
  const o = new Float64Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) {
    o[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + a[r * 4 + 3] * b[12 + c];
  }
  return o;
}

function invert4(m: Float64Array): Float64Array {
  // rigid transform: R^T | -R^T t
  const o = new Float64Array(16);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 4 + c] = m[c * 4 + r];
  for (let r = 0; r < 3; r++) o[r * 4 + 3] = -(o[r * 4] * m[3] + o[r * 4 + 1] * m[7] + o[r * 4 + 2] * m[11]);
  o[15] = 1;
  return o;
}

describe('full pipeline', () => {
  it('fuses 24 frames into a printable mesh', () => {
    const fs = frames(24);
    const tsdf = new TSDFVolume({ resolution: 112, size: 0.6, truncation: 0.014 });
    const first = depthFrameToCloud(fs[0], 4);
    tsdf.recenter(bounds(first.positions, first.positions.length / 3).center);
    for (const f of fs) tsdf.integrate(f);

    let mesh = tsdf.extractMesh();
    expect(mesh.indices.length / 3).toBeGreaterThan(3000);
    expect(vertexCount(mesh)).toBeGreaterThan(1500);
    // the raw extraction is already a clean 2-manifold with open boundaries
    // (holes), never pinched or self-connected
    const raw = analyzeMesh(mesh);
    expect(raw.nonManifoldEdges).toBe(0);

    cameraToYUp(mesh);
    mesh = mergeVertices(mesh, 1e-5);
    mesh = removeDegenerateFaces(mesh);
    mesh = keepLargestComponent(mesh);
    // Same finishing steps the app offers before export: cut a flat base where
    // the underside was never visible (the plinth, in world Y-up just below
    // y = -0.15) and close the remaining open loops (dropout holes under the
    // chin, behind the ears) so the model is a printable solid
    mesh = planeCut(mesh, [0, 1, 0], -0.15, true, true);
    mesh = keepLargestComponent(mesh);
    mesh = fillHoles(mesh, 400);
    mesh = compactMesh(mesh);
    computeVertexNormals(mesh);

    const s = analyzeMesh(mesh);
    expect(s.components).toBe(1);
    expect(s.triangles).toBeGreaterThan(3000);
    expect(s.isWatertight).toBe(true);
    // The synthetic bust is ~300 mm wide and ~400 mm tall
    expect(s.bounds.size[0]).toBeGreaterThan(0.2);
    expect(s.bounds.size[1]).toBeGreaterThan(0.3);
    expect(s.bounds.size[1]).toBeLessThan(0.6);
    // closed solid: ~8 litres, comfortably more than a litre
    expect(s.volume).toBeGreaterThan(0.001);

    // The Y-up conversion must leave the model upright: shoulders wider than the head
    const widthAt = (lo: number, hi: number): number => {
      let mn = Infinity, mx = -Infinity;
      for (let i = 0; i < mesh.positions.length; i += 3) {
        const y = mesh.positions[i + 1];
        if (y < lo || y > hi) continue;
        mn = Math.min(mn, mesh.positions[i]); mx = Math.max(mx, mesh.positions[i]);
      }
      return mx - mn;
    };
    const head = widthAt(0.08, 0.14), shoulders = widthAt(-0.08, -0.04);
    expect(head).toBeGreaterThan(0.05);
    expect(shoulders).toBeGreaterThan(head * 1.5);
  }, 120_000);

  it('survives decimation, smoothing and every export format', () => {
    const fs = frames(12);
    const tsdf = new TSDFVolume({ resolution: 96, size: 0.6, truncation: 0.016 });
    const first = depthFrameToCloud(fs[0], 4);
    tsdf.recenter(bounds(first.positions, first.positions.length / 3).center);
    for (const f of fs) tsdf.integrate(f);
    let mesh = tsdf.extractMesh();
    cameraToYUp(mesh);
    mesh = mergeVertices(mesh, 1e-5);

    const before = mesh.indices.length / 3;
    mesh = quadricDecimate(mesh, Math.floor(before * 0.4));
    expect(mesh.indices.length / 3).toBeLessThan(before);
    expect(mesh.indices.length / 3).toBeGreaterThan(200);

    const b1 = bounds(mesh.positions);
    laplacianSmooth(mesh, 2, 0.4);
    const b2 = bounds(mesh.positions);
    expect(b2.diagonal).toBeGreaterThan(b1.diagonal * 0.8);

    for (const fmt of ['stl-binary', 'stl-ascii', 'obj', 'ply-binary', 'ply-ascii', '3mf'] as const) {
      const bytes = encodeMesh(mesh, fmt);
      expect(bytes.length).toBeGreaterThan(1000);
      if (fmt.startsWith('ply') || fmt === 'obj') {
        const back = decodeMesh(bytes, `x.${fmt === 'obj' ? 'obj' : 'ply'}`);
        expect(vertexCount(back)).toBeGreaterThan(100);
      }
    }
  }, 120_000);

  it('estimates usable normals on the fused cloud', () => {
    const fs = frames(8);
    const tsdf = new TSDFVolume({ resolution: 80, size: 0.6, truncation: 0.018 });
    const first = depthFrameToCloud(fs[0], 4);
    tsdf.recenter(bounds(first.positions, first.positions.length / 3).center);
    for (const f of fs) tsdf.integrate(f);
    const mesh = tsdf.extractMesh();
    const cloud = { positions: mesh.positions };
    const n = estimateNormals(cloud, 12, [0, 0, 0]);
    let unit = 0;
    for (let i = 0; i < n.length; i += 3) {
      if (Math.abs(Math.hypot(n[i], n[i + 1], n[i + 2]) - 1) < 1e-3) unit++;
    }
    expect(unit).toBe(n.length / 3);
  }, 120_000);
});

describe('daemon wire format', () => {
  it('decodes a frame packed by the real Python daemon (cross-language contract)', async () => {
    const py = spawnSync('python3', ['-c', 'import sys'], { encoding: 'utf8' });
    if (py.status !== 0 || !existsSync(path.resolve(__dirname, '../daemon/senseforge_daemon.py'))) return;
    // Pack one frame with the daemon's own HEADER struct + depth converter: a
    // 4x2 image, depth in metres, RGB attached, intrinsics set.
    const script = [
      "import sys, struct, os",
      "sys.path.insert(0, os.path.join(os.getcwd(), 'daemon'))",
      "import senseforge_daemon as d",
      "w, h = 4, 2",
      "depth = [0.5, 0.0, 1.0, 0.25, 0.75, 1.25, 2.0, 0.3]",
      "K = d.Intrinsics(288.0, 216.0, 159.5, 119.5)",
      "f = d.Frame(depth, bytes(range(w * h * 3)), K)",
      "f.timestamp = 1234567890123456789",
      "class B: pass",
      "b = B(); b.width, b.height = w, h",
      "c = d.Capture(); c.frames_total = 7",
      "sys.stdout.buffer.write(c.pack(b, f))",
    ].join('\n');
    const res = spawnSync('python3', ['-c', script], { cwd: path.resolve(__dirname, '..'), maxBuffer: 1 << 24 });
    expect(res.status).toBe(0);
    const buf = res.stdout;
    expect(buf.length).toBe(DAEMON_HEADER_BYTES + 4 * 2 * 2 + 4 * 2 * 3);
    const frame = decodeDaemonFrame(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
    expect(frame).not.toBeNull();
    expect(frame!.width).toBe(4);
    expect(frame!.height).toBe(2);
    expect(frame!.frameId).toBe(7);
    expect(frame!.timestamp).toBeCloseTo(1234567890123.457, 0); // ns -> ms
    expect(frame!.intrinsics).toMatchObject({ fx: 288, fy: 216, cx: 159.5, cy: 119.5 });
    const d = frame!.depth;
    expect(d[0]).toBeCloseTo(0.5, 5);
    expect(d[1]).toBe(0); // invalid
    expect(d[2]).toBeCloseTo(1.0, 5);
    expect(d[3]).toBeCloseTo(0.25, 5);
    expect(d[5]).toBeCloseTo(1.25, 5);
    expect(frame!.color?.length).toBe(24);
    expect(frame!.color![5]).toBe(5);
  });

  it('decodes a synthesised frame', () => {
    const w = 8, h = 6;
    const depthCount = w * h;
    const buf = new ArrayBuffer(DAEMON_HEADER_BYTES + depthCount * 2 + depthCount * 3);
    const dv = new DataView(buf);
    dv.setUint32(0, DAEMON_FRAME_MAGIC, true);
    dv.setUint32(4, 42, true);
    dv.setBigUint64(8, 1234567890n, true);
    dv.setUint16(16, w, true);
    dv.setUint16(18, h, true);
    dv.setUint16(20, 3, true); // colour + valid intrinsics
    dv.setFloat32(24, 289.5, true);
    dv.setFloat32(28, 289.5, true);
    dv.setFloat32(32, 159.5, true);
    dv.setFloat32(36, 119.5, true);
    for (let i = 0; i < depthCount; i++) dv.setUint16(DAEMON_HEADER_BYTES + i * 2, 2000 + i, true);
    const colourBase = DAEMON_HEADER_BYTES + depthCount * 2;
    for (let i = 0; i < depthCount * 3; i++) dv.setUint8(colourBase + i, i % 256);

    const frame = decodeDaemonFrame(buf);
    expect(frame).not.toBeNull();
    expect(frame!.width).toBe(w);
    expect(frame!.height).toBe(h);
    expect(frame!.frameId).toBe(42);
    expect(frame!.intrinsics.fx).toBeCloseTo(289.5, 4);
    expect(frame!.depth[0]).toBeCloseTo(2000 * 0.00025, 8); // 0.25 mm units -> metres
    expect(frame!.color![0]).toBe(0);
    expect(frame!.color![5]).toBe(5);
  });

  it('rejects truncated and malformed buffers', () => {
    expect(decodeDaemonFrame(new ArrayBuffer(10))).toBeNull();
    const bad = new ArrayBuffer(64);
    new DataView(bad).setUint32(0, 0xdeadbeef, true);
    expect(decodeDaemonFrame(bad)).toBeNull();
    const short = new ArrayBuffer(DAEMON_HEADER_BYTES);
    const dv = new DataView(short);
    dv.setUint32(0, DAEMON_FRAME_MAGIC, true);
    dv.setUint16(16, 64, true);
    dv.setUint16(18, 64, true);
    expect(decodeDaemonFrame(short)).toBeNull();
  });
});
