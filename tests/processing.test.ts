import { describe, it, expect } from 'vitest';
import {
  voxelDownsample, statisticalOutliers, filterCloud, estimateNormals, SpatialHashLite,
  laplacianSmooth, quadricDecimate, fillHoles, planeCut, coverageMap, meshToCloud,
  buildAdjacency, boundaryVertices, jacobiEigen,
} from '@core/processing';
import {
  createMesh, mergeVertices, analyzeMesh, bounds, computeVertexNormals, vertexCount,
  type Mesh, type PointCloud,
} from '@core/mesh';

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

/** A flat grid in the z=0 plane, `n` x `n` quads, as a shared-vertex mesh. */
function grid(n: number, noise = 0, seed = 7): Mesh {
  const r = rng(seed);
  const p: number[] = [];
  for (let y = 0; y <= n; y++) {
    for (let x = 0; x <= n; x++) {
      p.push(x / n - 0.5, y / n - 0.5, (r() - 0.5) * noise);
    }
  }
  const idx: number[] = [];
  for (let y = 0; y < n; y++) {
    for (let x = 0; x < n; x++) {
      const a = y * (n + 1) + x, b = a + 1, c = a + (n + 1), d = c + 1;
      idx.push(a, c, b, b, c, d);
    }
  }
  return createMesh(Float32Array.from(p), Uint32Array.from(idx));
}

function cube(size = 2): Mesh {
  const h = size / 2;
  const p: number[] = [];
  const idx: number[] = [];
  const faces: number[][][] = [
    [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],
    [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],
    [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],
    [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],
    [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],
    [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],
  ];
  for (const q of faces) {
    const base = p.length / 3;
    for (const v of q) p.push(...v);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return mergeVertices(createMesh(Float32Array.from(p), Uint32Array.from(idx)), 1e-6);
}

describe('jacobiEigen', () => {
  it('diagonalises a symmetric matrix', () => {
    const A = [4, 1, 0, 1, 3, 2, 0, 2, 5];
    const e = jacobiEigen(A);
    const sorted = Array.from(e.values).sort((a, b) => a - b);
    // trace and determinant are basis independent
    expect(sorted[0] + sorted[1] + sorted[2]).toBeCloseTo(12, 6);
    expect(sorted[0] * sorted[1] * sorted[2]).toBeCloseTo(39, 5);
    // A v = lambda v for every returned eigenpair
    for (let c = 0; c < 3; c++) {
      const lam = e.values[c];
      const v = [e.vectors[c], e.vectors[3 + c], e.vectors[6 + c]];
      for (let r = 0; r < 3; r++) {
        const av = A[r * 3] * v[0] + A[r * 3 + 1] * v[1] + A[r * 3 + 2] * v[2];
        expect(av / lam).toBeCloseTo(v[r], 5);
      }
      expect(Math.hypot(...v)).toBeCloseTo(1, 6);
    }
  });
});

describe('point-cloud filters', () => {
  it('averages points per voxel and never leaves the original bounds', () => {
    const r = rng(3);
    const pts = new Float32Array(3000 * 3);
    for (let i = 0; i < pts.length; i++) pts[i] = (r() - 0.5) * 0.1;
    const cloud: PointCloud = { positions: pts };
    const out = voxelDownsample(cloud, 0.01);
    expect(out.positions.length / 3).toBeLessThan(1000);
    expect(out.positions.length / 3).toBeGreaterThan(100);
    const b = bounds(out.positions);
    expect(b.min[0]).toBeGreaterThanOrEqual(-0.05);
    expect(b.max[2]).toBeLessThanOrEqual(0.05);
  });

  it('flags isolated points as statistical outliers', () => {
    const pts: number[] = [];
    const r = rng(11);
    for (let i = 0; i < 600; i++) pts.push(r() * 0.02, r() * 0.02, r() * 0.02);
    pts.push(5, 5, 5, -4, 3, 8, 6, -6, 1); // three far-away specks
    const cloud: PointCloud = { positions: Float32Array.from(pts) };
    const keep = statisticalOutliers(cloud, 12, 1.5);
    const kept = filterCloud(cloud, keep);
    expect(kept.positions.length / 3).toBeGreaterThanOrEqual(590);
    expect(kept.positions.length / 3).toBeLessThan(603);
  });

  it('orients PCA normals towards the viewpoint', () => {
    const pts: number[] = [];
    for (let y = -10; y <= 10; y++) {
      for (let x = -10; x <= 10; x++) pts.push(x * 0.01, y * 0.01, 0.5);
    }
    const cloud: PointCloud = { positions: Float32Array.from(pts) };
    const n = estimateNormals(cloud, 16, [0, 0, 0]);
    let ok = 0;
    for (let i = 0; i < n.length / 3; i++) {
      if (n[i * 3 + 2] < -0.95) ok++;
      expect(Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2])).toBeCloseTo(1, 4);
    }
    expect(ok).toBeGreaterThan((n.length / 3) * 0.95);
  });

  it('finds neighbours through the spatial hash', () => {
    const pts = new Float32Array(64 * 3);
    for (let i = 0; i < 64; i++) { pts[i * 3] = i; pts[i * 3 + 1] = 0; pts[i * 3 + 2] = 0; }
    const gridHash = new SpatialHashLite(pts, 1);
    const nb = gridHash.knn(10, 4, []);
    expect(nb).toContain(9);
    expect(nb).toContain(11);
    expect(nb.length).toBeLessThanOrEqual(4);
  });
});

describe('mesh filters', () => {
  it('laplacian smoothing flattens noise without shrinking the patch', () => {
    const noisy = grid(20, 0.02);
    const before = bounds(noisy.positions);
    laplacianSmooth(noisy, 6, 0.6, false);
    const after = bounds(noisy.positions);
    expect(after.size[2]).toBeLessThan(before.size[2] * 0.6);
    expect(after.size[0]).toBeGreaterThan(before.size[0] * 0.8);
  });

  it('quadric decimation reduces triangles and keeps the silhouette', () => {
    const dense = grid(60);
    const tris = dense.indices.length / 3;
    const out = quadricDecimate(dense, Math.floor(tris * 0.1));
    expect(out.indices.length / 3).toBeLessThan(tris * 0.35);
    expect(out.indices.length / 3).toBeGreaterThan(tris * 0.03);
    const b = bounds(out.positions);
    expect(b.size[0]).toBeCloseTo(1, 1);
    expect(b.size[1]).toBeCloseTo(1, 1);
  });

  it('closes a punched hole with a fan', () => {
    const c = cube();
    const idx = new Uint32Array(c.indices.length - 3);
    idx.set(c.indices.subarray(3));
    const holed: Mesh = { ...c, indices: idx };
    expect(analyzeMesh(holed).boundaryEdges).toBe(3);
    const filled = fillHoles(holed, 60);
    expect(analyzeMesh(filled).boundaryEdges).toBe(0);
  });

  it('caps a plane cut and halves the volume', () => {
    const c = cube();
    const half = planeCut(c, [1, 0, 0], 0, true, true);
    const s = analyzeMesh(half);
    expect(s.isWatertight).toBe(true);
    expect(s.volume).toBeCloseTo(4, 3);
  });

  it('builds adjacency and finds the boundary ring of an open grid', () => {
    const g = grid(4);
    const adj = buildAdjacency(g);
    expect(adj.length).toBe(vertexCount(g));
    expect(adj[0].length).toBe(2);         // corner
    expect(adj[2 * 5 + 2].length).toBe(6); // interior: two triangles per quad -> hexagonal
    const bnd = boundaryVertices(g);
    let n = 0;
    for (const v of bnd) n += v;
    expect(n).toBe(16); // 4x4 grid -> 5*4 boundary vertices
  });

  it('meshToCloud carries normals when asked', () => {
    const c = cube();
    computeVertexNormals(c);
    const cloud = meshToCloud(c, true);
    expect(cloud.normals!.length).toBe(c.positions.length);
  });
});

describe('coverage', () => {
  it('reports a full sphere as fully covered and a cap as roughly half', () => {
    const full: number[] = [];
    for (let i = 0; i < 4000; i++) {
      const u = Math.random() * 2 - 1, t = Math.random() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      full.push(s * Math.cos(t), s * Math.sin(t), u);
    }
    expect(coverageMap(Float32Array.from(full), [0, 0, 0], 18, 36).percent).toBeGreaterThan(90);

    const cap: number[] = [];
    for (let i = 0; i < 4000; i++) {
      const u = Math.random(), t = Math.random() * Math.PI * 2;
      const s = Math.sqrt(1 - u * u);
      cap.push(s * Math.cos(t), s * Math.sin(t), u);
    }
    const c = coverageMap(Float32Array.from(cap), [0, 0, 0], 18, 36);
    expect(c.percent).toBeGreaterThan(40);
    expect(c.percent).toBeLessThan(62);
  });
});
