import { compactMesh, type Mesh } from './mesh';

/** Groups actual connected triangles, not semantic objects. Every triangle belongs to one group. */
export function componentGroups(mesh: Mesh, maxGroups = 20): Uint32Array[] {
  const n = mesh.positions.length / 3, parent = new Int32Array(n);
  for (let i = 0; i < n; i++) parent[i] = i;
  const find = (v: number): number => {
    while (parent[v] !== v) { parent[v] = parent[parent[v]]; v = parent[v]; }
    return v;
  };
  const idx = mesh.indices;
  for (let i = 0; i < idx.length; i += 3) {
    const a = find(idx[i]), b = find(idx[i+1]), c = find(idx[i+2]);
    if (a !== b) parent[a] = b;
    const root = find(b); if (root !== c) parent[root] = c;
  }
  const groups = new Map<number, number[]>();
  for (let i = 0; i < idx.length; i += 3) {
    const root = find(idx[i]); let group = groups.get(root);
    if (!group) { group = []; groups.set(root, group); }
    group.push(idx[i], idx[i+1], idx[i+2]);
  }
  const sorted = Array.from(groups.values()).sort((a, b) => b.length - a.length);
  const limit = Math.max(2, maxGroups);
  if (sorted.length > limit) {
    const tail: number[] = [];
    for (const group of sorted.splice(limit - 1)) for (const index of group) tail.push(index);
    sorted.push(tail);
  }
  return sorted.map(g => Uint32Array.from(g));
}

/** Non-destructive selection: preserve coordinates, normals and colours. */
export function selectedComponents(mesh: Mesh, groups: Uint32Array[], enabled: boolean[]): Mesh {
  const count = groups.reduce((n, g, i) => n + (enabled[i] ? g.length : 0), 0);
  const indices = new Uint32Array(count); let offset = 0;
  groups.forEach((g, i) => { if (enabled[i]) { indices.set(g, offset); offset += g.length; } });
  return compactMesh({ ...mesh, indices });
}
