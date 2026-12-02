import { describe, it, expect } from 'vitest';
import {
  createMesh, mergeVertices, compactMesh, analyzeMesh, keepLargestComponent,
  computeVertexNormals, removeDegenerateFaces, mergeMeshes, bounds, vertexCount,
  type Mesh,
} from '@core/mesh';

/** An axis-aligned cube, 2 metres on a side, as a triangle soup (24 verts / 12 tris). */
function cube(size = 2): Mesh {
  const h = size / 2;
  const p: number[] = [];
  const idx: number[] = [];
  const faces: number[][][] = [
    [[-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]],      // +Z
    [[h, -h, -h], [-h, -h, -h], [-h, h, -h], [h, h, -h]],  // -Z
    [[h, -h, h], [h, -h, -h], [h, h, -h], [h, h, h]],      // +X
    [[-h, -h, -h], [-h, -h, h], [-h, h, h], [-h, h, -h]],  // -X
    [[-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]],      // +Y
    [[-h, -h, -h], [h, -h, -h], [h, -h, h], [-h, -h, h]],  // -Y
  ];
  for (const q of faces) {
    const base = p.length / 3;
    for (const v of q) p.push(...v);
    idx.push(base, base + 1, base + 2, base, base + 2, base + 3);
  }
  return createMesh(Float32Array.from(p), Uint32Array.from(idx));
}

describe('mesh topology', () => {
  it('welds a triangle soup into a shared-vertex cube', () => {
    const welded = mergeVertices(cube(), 1e-6);
    expect(vertexCount(welded)).toBe(8);
    expect(welded.indices.length / 3).toBe(12);
  });

  it('reports a closed cube as watertight with volume 8', () => {
    const welded = mergeVertices(cube(), 1e-6);
    const s = analyzeMesh(welded);
    expect(s.isWatertight).toBe(true);
    expect(s.boundaryEdges).toBe(0);
    expect(s.components).toBe(1);
    expect(s.volume).toBeCloseTo(8, 4);
    expect(s.surfaceArea).toBeCloseTo(24, 4);
  });

  it('detects a hole punched in the cube', () => {
    const welded = mergeVertices(cube(), 1e-6);
    const idx = new Uint32Array(welded.indices.length - 3);
    idx.set(welded.indices.subarray(3));
    const s = analyzeMesh({ ...welded, indices: idx });
    expect(s.isWatertight).toBe(false);
    expect(s.boundaryEdges).toBe(3);
  });

  it('drops unreferenced vertices and remaps indices', () => {
    const welded = mergeVertices(cube(), 1e-6);
    const extra = Float32Array.from([...welded.positions, 99, 99, 99]);
    const packed = compactMesh({ ...welded, positions: extra });
    expect(vertexCount(packed)).toBe(8);
    expect(packed.indices.length).toBe(welded.indices.length);
    const b = bounds(packed.positions);
    expect(b.max[0]).toBeLessThan(50);
  });

  it('removes degenerate faces', () => {
    const m = createMesh(Float32Array.from([0, 0, 0, 1, 0, 0, 1, 0, 0]), Uint32Array.from([0, 1, 2]));
    const out = removeDegenerateFaces(m);
    expect(out.indices.length).toBe(0);
  });

  it('keeps only the largest of two disconnected islands', () => {
    const a = mergeVertices(cube(2), 1e-6);
    const tiny = mergeVertices(cube(0.1), 1e-6);
    for (let i = 0; i < tiny.positions.length; i += 3) tiny.positions[i] += 10; // move it away
    const merged = mergeMeshes([a, tiny]);
    const s = analyzeMesh(merged);
    expect(s.components).toBe(2);
    const biggest = keepLargestComponent(merged);
    expect(vertexCount(biggest)).toBe(8);
    expect(bounds(biggest.positions).diagonal).toBeCloseTo(Math.sqrt(12), 5);
  });

  it('computes outward unit normals on a flat quad', () => {
    const m = createMesh(
      Float32Array.from([-1, 0, -1, 1, 0, -1, 1, 0, 1, -1, 0, 1]),
      Uint32Array.from([0, 2, 1, 0, 3, 2]),
    );
    const n = computeVertexNormals(m);
    for (let i = 0; i < 4; i++) {
      expect(Math.hypot(n[i * 3], n[i * 3 + 1], n[i * 3 + 2])).toBeCloseTo(1, 5);
      expect(n[i * 3 + 1]).toBeCloseTo(1, 5);
    }
  });
});
