import { describe, expect, it } from 'vitest';
import { componentGroups, selectedComponents } from '@core/mesh-components';
import { encodeMesh, decodeMesh } from '@core/io';

const mesh = { positions: new Float32Array([0,0,0, 1,0,0, 0,1,0, 5,0,0, 6,0,0, 5,1,0]), indices: new Uint32Array([0,1,2,3,4,5]) };
describe('non-destructive mesh component selection', () => {
  it('keeps every triangle by default, filters only the export copy and can restore all', () => {
    const parts = componentGroups(mesh);
    expect(parts).toHaveLength(2);
    expect(selectedComponents(mesh, parts, [true,true]).indices.length).toBe(6);
    const selected = selectedComponents(mesh, parts, [false,true]);
    expect(selected.indices.length).toBe(3);
    expect(mesh.indices.length).toBe(6);
    const result = decodeMesh(encodeMesh(selected, 'stl-binary'), 'selected.stl');
    expect(result.indices.length).toBe(3);
    expect(selectedComponents(mesh, parts, [false,false]).indices.length).toBe(0);
    expect(selectedComponents(mesh, parts, [true,true]).indices.length).toBe(6);
  });
  it('groups excess small pieces without discarding triangles', () => {
    const positions = new Float32Array(30*9), indices = new Uint32Array(30*3);
    for (let i = 0; i < indices.length; i++) indices[i] = i;
    const pieces = componentGroups({ positions, indices }, 5);
    expect(pieces).toHaveLength(5);
    expect(pieces.reduce((n, p) => n + p.length, 0)).toBe(indices.length);
  });
});
