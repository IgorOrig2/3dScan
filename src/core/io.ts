/**
 * SenseForge — import / export.
 *
 * Dependency-free readers and writers for STL, OBJ, PLY and 3MF. 3MF is written
 * as a real (store-method) ZIP container, so the output opens directly in
 * Bambu Studio, PrusaSlicer, Cura and Windows "3D Viewer".
 */

import type { Mesh } from './mesh';
import { computeVertexNormals, vertexCount } from './mesh';

export type ExportFormat = 'stl-binary' | 'stl-ascii' | 'obj' | 'ply-binary' | 'ply-ascii' | '3mf';

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

/* ------------------------------------------------------------------ */
/* STL                                                                 */
/* ------------------------------------------------------------------ */

export function encodeSTL(mesh: Mesh, binary = true, name = 'senseforge'): Uint8Array {
  const tris = mesh.indices.length / 3;
  if (!binary) {
    const parts: string[] = [`solid ${name}\n`];
    const p = mesh.positions, idx = mesh.indices;
    const n = new Float32Array(3);
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
      faceNormalInto(p, a, b, c, n);
      parts.push(`facet normal ${n[0]} ${n[1]} ${n[2]}\nouter loop\n`);
      parts.push(`vertex ${p[a]} ${p[a + 1]} ${p[a + 2]}\n`);
      parts.push(`vertex ${p[b]} ${p[b + 1]} ${p[b + 2]}\n`);
      parts.push(`vertex ${p[c]} ${p[c + 1]} ${p[c + 2]}\n`);
      parts.push('endloop\nendfacet\n');
    }
    parts.push(`endsolid ${name}\n`);
    return new TextEncoder().encode(parts.join(''));
  }
  const buf = new ArrayBuffer(84 + tris * 50);
  const dv = new DataView(buf);
  const header = 'SenseForge binary STL'.padEnd(80, '\0');
  for (let i = 0; i < 80; i++) dv.setUint8(i, header.charCodeAt(i));
  dv.setUint32(80, tris, true);
  const p = mesh.positions, idx = mesh.indices;
  const n = new Float32Array(3);
  let o = 84;
  for (let i = 0; i < idx.length; i += 3) {
    const a = idx[i] * 3, b = idx[i + 1] * 3, c = idx[i + 2] * 3;
    faceNormalInto(p, a, b, c, n);
    dv.setFloat32(o, n[0], true); dv.setFloat32(o + 4, n[1], true); dv.setFloat32(o + 8, n[2], true);
    dv.setFloat32(o + 12, p[a], true); dv.setFloat32(o + 16, p[a + 1], true); dv.setFloat32(o + 20, p[a + 2], true);
    dv.setFloat32(o + 24, p[b], true); dv.setFloat32(o + 28, p[b + 1], true); dv.setFloat32(o + 32, p[b + 2], true);
    dv.setFloat32(o + 36, p[c], true); dv.setFloat32(o + 40, p[c + 1], true); dv.setFloat32(o + 44, p[c + 2], true);
    dv.setUint16(o + 48, 0, true);
    o += 50;
  }
  return new Uint8Array(buf);
}

function faceNormalInto(p: Float32Array, a: number, b: number, c: number, out: Float32Array): void {
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2];
  const vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
  out[0] = uy * vz - uz * vy;
  out[1] = uz * vx - ux * vz;
  out[2] = ux * vy - uy * vx;
  const l = Math.hypot(out[0], out[1], out[2]);
  if (l > 1e-20) { out[0] /= l; out[1] /= l; out[2] /= l; } else out[2] = 1;
}

/** Binary STL is exactly 84 bytes plus 50 bytes per triangle — a strong signal. */
export function looksLikeBinarySTL(bytes: Uint8Array): boolean {
  if (bytes.length < 84) return false;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tris = dv.getUint32(80, true);
  return tris > 0 && bytes.length === 84 + tris * 50;
}

export function decodeSTL(bytes: Uint8Array): Mesh {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const isBinary = looksLikeBinarySTL(bytes);
  const head = String.fromCharCode(...bytes.subarray(0, Math.min(512, bytes.length)));
  const looksAscii = !isBinary && /^\s*solid/i.test(head) && /facet/i.test(new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, 4096))));
  if (looksAscii) {
    const text = new TextDecoder('latin1').decode(bytes);
    const pos: number[] = [];
    const idx: number[] = [];
    const vre = /vertex\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)/g;
    let m: RegExpExecArray | null;
    while ((m = vre.exec(text))) {
      pos.push(parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]));
      if (pos.length / 3 >= 3 && (pos.length / 3) % 3 === 0) idx.push(pos.length / 3 - 3, pos.length / 3 - 2, pos.length / 3 - 1);
    }
    return { positions: Float32Array.from(pos), indices: Uint32Array.from(idx) };
  }
  const tris = dv.getUint32(80, true);
  const positions = new Float32Array(tris * 9);
  const indices = new Uint32Array(tris * 3);
  for (let i = 0; i < tris; i++) {
    const o = 84 + i * 50 + 12;
    for (let v = 0; v < 3; v++) {
      positions[(i * 3 + v) * 3] = dv.getFloat32(o + v * 12, true);
      positions[(i * 3 + v) * 3 + 1] = dv.getFloat32(o + v * 12 + 4, true);
      positions[(i * 3 + v) * 3 + 2] = dv.getFloat32(o + v * 12 + 8, true);
      indices[i * 3 + v] = i * 3 + v;
    }
  }
  const mesh: Mesh = { positions, indices };
  computeVertexNormals(mesh);
  return mesh;
}

/* ------------------------------------------------------------------ */
/* OBJ                                                                 */
/* ------------------------------------------------------------------ */

export function encodeOBJ(mesh: Mesh, name = 'senseforge'): Uint8Array {
  const p = mesh.positions, idx = mesh.indices;
  const c = mesh.colors;
  const lines: string[] = [`# SenseForge export`, `# vertices: ${vertexCount(mesh)} triangles: ${idx.length / 3}`, `o ${name}`];
  for (let i = 0; i < p.length; i += 3) {
    let line = `v ${p[i]} ${p[i + 1]} ${p[i + 2]}`;
    if (c) line += ` ${c[i].toFixed(4)} ${c[i + 1].toFixed(4)} ${c[i + 2].toFixed(4)}`;
    lines.push(line);
  }
  if (mesh.normals) {
    const n = mesh.normals;
    for (let i = 0; i < n.length; i += 3) lines.push(`vn ${n[i]} ${n[i + 1]} ${n[i + 2]}`);
    for (let i = 0; i < idx.length; i += 3) {
      const a = idx[i] + 1, b = idx[i + 1] + 1, cc = idx[i + 2] + 1;
      lines.push(`f ${a}//${a} ${b}//${b} ${cc}//${cc}`);
    }
  } else {
    for (let i = 0; i < idx.length; i += 3) lines.push(`f ${idx[i] + 1} ${idx[i + 1] + 1} ${idx[i + 2] + 1}`);
  }
  return new TextEncoder().encode(lines.join('\n') + '\n');
}

export function decodeOBJ(bytes: Uint8Array): Mesh {
  const text = new TextDecoder('utf-8').decode(bytes);
  const pos: number[] = [];
  const col: number[] = [];
  const nor: number[] = [];
  const faces: number[] = [];
  let hasColor = false, hasNormals = false;
  for (const raw of text.split('\n')) {
    const line = raw.trim();
    if (line.startsWith('v ')) {
      const t = line.slice(2).trim().split(/\s+/).map(Number);
      pos.push(t[0], t[1], t[2]);
      if (t.length >= 6) { col.push(t[3], t[4], t[5]); hasColor = true; }
      else col.push(0.7, 0.7, 0.7);
    } else if (line.startsWith('vn ')) {
      const t = line.slice(3).trim().split(/\s+/).map(Number);
      nor.push(t[0], t[1], t[2]);
      hasNormals = true;
    } else if (line.startsWith('f ')) {
      const parts = line.slice(2).trim().split(/\s+/);
      const ids = parts.map((s) => {
        const v = parseInt(s.split('/')[0], 10);
        return v < 0 ? pos.length / 3 + v : v - 1;
      });
      for (let i = 1; i + 1 < ids.length; i++) faces.push(ids[0], ids[i], ids[i + 1]);
    }
  }
  const mesh: Mesh = { positions: Float32Array.from(pos), indices: Uint32Array.from(faces) };
  if (hasColor) mesh.colors = Float32Array.from(col);
  if (hasNormals && nor.length / 3 === pos.length / 3) mesh.normals = Float32Array.from(nor);
  else computeVertexNormals(mesh);
  return mesh;
}

/* ------------------------------------------------------------------ */
/* PLY                                                                 */
/* ------------------------------------------------------------------ */

export function encodePLY(mesh: Mesh, binary = true): Uint8Array {
  const n = vertexCount(mesh);
  const tris = mesh.indices.length / 3;
  const hasN = !!mesh.normals, hasC = !!mesh.colors;
  const header =
    'ply\n' +
    `format ${binary ? 'binary_little_endian' : 'ascii'} 1.0\n` +
    'comment SenseForge export\n' +
    `element vertex ${n}\n` +
    'property float x\nproperty float y\nproperty float z\n' +
    (hasN ? 'property float nx\nproperty float ny\nproperty float nz\n' : '') +
    (hasC ? 'property uchar red\nproperty uchar green\nproperty uchar blue\n' : '') +
    `element face ${tris}\n` +
    'property list uchar int vertex_indices\n' +
    'end_header\n';

  if (!binary) {
    const p = mesh.positions;
    const lines: string[] = [header];
    for (let i = 0; i < n; i++) {
      let l = `${p[i * 3]} ${p[i * 3 + 1]} ${p[i * 3 + 2]}`;
      if (hasN) l += ` ${mesh.normals![i * 3]} ${mesh.normals![i * 3 + 1]} ${mesh.normals![i * 3 + 2]}`;
      if (hasC) l += ` ${Math.round(mesh.colors![i * 3] * 255)} ${Math.round(mesh.colors![i * 3 + 1] * 255)} ${Math.round(mesh.colors![i * 3 + 2] * 255)}`;
      lines.push(l);
    }
    const idx = mesh.indices;
    for (let i = 0; i < idx.length; i += 3) lines.push(`3 ${idx[i]} ${idx[i + 1]} ${idx[i + 2]}`);
    return new TextEncoder().encode(lines.join('\n') + '\n');
  }

  const vsize = 12 + (hasN ? 12 : 0) + (hasC ? 3 : 0);
  const body = new ArrayBuffer(n * vsize + tris * 13);
  const dv = new DataView(body);
  const p = mesh.positions;
  let o = 0;
  for (let i = 0; i < n; i++) {
    dv.setFloat32(o, p[i * 3], true); dv.setFloat32(o + 4, p[i * 3 + 1], true); dv.setFloat32(o + 8, p[i * 3 + 2], true);
    o += 12;
    if (hasN) {
      dv.setFloat32(o, mesh.normals![i * 3], true);
      dv.setFloat32(o + 4, mesh.normals![i * 3 + 1], true);
      dv.setFloat32(o + 8, mesh.normals![i * 3 + 2], true);
      o += 12;
    }
    if (hasC) {
      dv.setUint8(o, Math.round(mesh.colors![i * 3] * 255));
      dv.setUint8(o + 1, Math.round(mesh.colors![i * 3 + 1] * 255));
      dv.setUint8(o + 2, Math.round(mesh.colors![i * 3 + 2] * 255));
      o += 3;
    }
  }
  const idx = mesh.indices;
  for (let i = 0; i < idx.length; i += 3) {
    dv.setUint8(o, 3);
    dv.setUint32(o + 1, idx[i], true);
    dv.setUint32(o + 5, idx[i + 1], true);
    dv.setUint32(o + 9, idx[i + 2], true);
    o += 13;
  }
  const head = new TextEncoder().encode(header);
  const out = new Uint8Array(head.length + body.byteLength);
  out.set(head);
  out.set(new Uint8Array(body), head.length);
  return out;
}

interface PlyProp { name: string; type: string; }

export function decodePLY(bytes: Uint8Array): Mesh {
  const text = new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, 8192)));
  const endHeader = text.indexOf('end_header');
  if (endHeader < 0) throw new Error('PLY: missing end_header');
  let headerEnd = endHeader + 'end_header'.length;
  while (headerEnd < bytes.length && (bytes[headerEnd] === 10 || bytes[headerEnd] === 13)) {
    headerEnd++;
    if (bytes[headerEnd - 1] === 10) break;
  }

  const lines = text.slice(0, endHeader).split(/\r?\n/);
  let format = 'ascii';
  let vertexCountN = 0, faceCount = 0;
  const vprops: PlyProp[] = [];
  const fprops: PlyProp[] = [];
  let section: 'none' | 'vertex' | 'face' = 'none';
  for (const raw of lines) {
    const l = raw.trim();
    if (l.startsWith('format ')) format = l.split(/\s+/)[1];
    else if (l.startsWith('element vertex')) { vertexCountN = parseInt(l.split(/\s+/)[2], 10); section = 'vertex'; }
    else if (l.startsWith('element face')) { faceCount = parseInt(l.split(/\s+/)[2], 10); section = 'face'; }
    else if (l.startsWith('element ')) section = 'none';
    else if (l.startsWith('property')) {
      const t = l.split(/\s+/);
      if (t[1] === 'list') (section === 'face' ? fprops : vprops).push({ name: t[4], type: `${t[2]}:${t[3]}` });
      else (section === 'face' ? fprops : vprops).push({ name: t[2], type: t[1] });
    }
  }

  const indexOf = (arr: PlyProp[], name: string): number => arr.findIndex((p) => p.name === name);
  const ix = indexOf(vprops, 'x'), iy = indexOf(vprops, 'y'), iz = indexOf(vprops, 'z');
  const inx = indexOf(vprops, 'nx'), iny = indexOf(vprops, 'ny'), inz = indexOf(vprops, 'nz');
  const ir = indexOf(vprops, 'red'), ig = indexOf(vprops, 'green'), ib = indexOf(vprops, 'blue');
  const hasColor = ir >= 0 && ig >= 0 && ib >= 0;
  const hasNormals = inx >= 0 && iny >= 0 && inz >= 0;

  const positions = new Float32Array(vertexCountN * 3);
  const normals = hasNormals ? new Float32Array(vertexCountN * 3) : undefined;
  const colors = hasColor ? new Float32Array(vertexCountN * 3) : undefined;

  if (format === 'ascii') {
    const all = new TextDecoder('latin1').decode(bytes).slice(headerEnd);
    const tokens = all.split(/\s+/).filter((s) => s.length > 0);
    let t = 0;
    for (let i = 0; i < vertexCountN; i++) {
      const row: number[] = new Array(vprops.length);
      for (let k = 0; k < vprops.length; k++) row[k] = parseFloat(tokens[t++]);
      positions[i * 3] = row[ix]; positions[i * 3 + 1] = row[iy]; positions[i * 3 + 2] = row[iz];
      if (normals) { normals[i * 3] = row[inx]; normals[i * 3 + 1] = row[iny]; normals[i * 3 + 2] = row[inz]; }
      if (colors) { colors[i * 3] = row[ir] / 255; colors[i * 3 + 1] = row[ig] / 255; colors[i * 3 + 2] = row[ib] / 255; }
    }
    const indices: number[] = [];
    for (let i = 0; i < faceCount; i++) {
      const cnt = parseInt(tokens[t++], 10);
      const ids: number[] = [];
      for (let k = 0; k < cnt; k++) ids.push(parseInt(tokens[t++], 10));
      for (let k = 1; k + 1 < ids.length; k++) indices.push(ids[0], ids[k], ids[k + 1]);
    }
    const mesh: Mesh = { positions, indices: Uint32Array.from(indices), normals, colors };
    if (!normals) computeVertexNormals(mesh);
    return mesh;
  }

  const little = format !== 'binary_big_endian';
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let o = headerEnd;
  const sizeOf = (type: string): number =>
    type === 'float' || type === 'float32' || type === 'int' || type === 'int32' || type === 'uint' || type === 'uint32' ? 4
      : type === 'double' || type === 'float64' ? 8
        : type === 'short' || type === 'int16' || type === 'ushort' || type === 'uint16' ? 2 : 1;

  const readScalar = (type: string): number => {
    let r = 0;
    if (type === 'float' || type === 'float32') r = dv.getFloat32(o, little);
    else if (type === 'double' || type === 'float64') r = dv.getFloat64(o, little);
    else if (type === 'char' || type === 'int8') r = dv.getInt8(o);
    else if (type === 'uchar' || type === 'uint8') r = dv.getUint8(o);
    else if (type === 'short' || type === 'int16') r = dv.getInt16(o, little);
    else if (type === 'ushort' || type === 'uint16') r = dv.getUint16(o, little);
    else if (type === 'uint' || type === 'uint32') r = dv.getUint32(o, little);
    else r = dv.getInt32(o, little);
    o += sizeOf(type);
    return r;
  };

  for (let i = 0; i < vertexCountN; i++) {
    const row: number[] = new Array(vprops.length);
    for (let k = 0; k < vprops.length; k++) row[k] = readScalar(vprops[k].type);
    positions[i * 3] = row[ix]; positions[i * 3 + 1] = row[iy]; positions[i * 3 + 2] = row[iz];
    if (normals) { normals[i * 3] = row[inx]; normals[i * 3 + 1] = row[iny]; normals[i * 3 + 2] = row[inz]; }
    if (colors) { colors[i * 3] = row[ir] / 255; colors[i * 3 + 1] = row[ig] / 255; colors[i * 3 + 2] = row[ib] / 255; }
  }
  const indices: number[] = [];
  const countIdx = fprops.length > 0 && fprops[0].type.includes(':') ? 0 : -1;
  for (let i = 0; i < faceCount; i++) {
    const ids: number[] = [];
    if (countIdx === 0) {
      const [ct, it] = fprops[0].type.split(':');
      const cnt = readScalar(ct);
      for (let k = 0; k < cnt; k++) ids.push(readScalar(it));
    } else {
      for (const p of fprops) ids.push(readScalar(p.type));
    }
    for (let k = 1; k + 1 < ids.length; k++) indices.push(ids[0], ids[k], ids[k + 1]);
  }
  const mesh: Mesh = { positions, indices: Uint32Array.from(indices), normals, colors };
  if (!normals) computeVertexNormals(mesh);
  return mesh;
}

/* ------------------------------------------------------------------ */
/* 3MF                                                                 */
/* ------------------------------------------------------------------ */

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

function crc32(bytes: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

interface ZipEntry { name: string; data: Uint8Array; }

function buildZip(entries: ZipEntry[]): Uint8Array {
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  const central: Uint8Array[] = [];
  let offset = 0;
  for (const e of entries) {
    const name = enc.encode(e.name);
    const crc = crc32(e.data);
    const local = new Uint8Array(30 + name.length);
    const dv = new DataView(local.buffer);
    dv.setUint32(0, 0x04034b50, true);
    dv.setUint16(4, 20, true);
    dv.setUint16(6, 0x0800, true); // UTF-8 flag
    dv.setUint16(8, 0, true);      // stored
    dv.setUint16(10, 0, true);
    dv.setUint16(12, 0x21, true);  // fixed date
    dv.setUint32(14, crc, true);
    dv.setUint32(18, e.data.length, true);
    dv.setUint32(22, e.data.length, true);
    dv.setUint16(26, name.length, true);
    dv.setUint16(28, 0, true);
    local.set(name, 30);
    parts.push(local, e.data);

    const cd = new Uint8Array(46 + name.length);
    const cv = new DataView(cd.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, 0, true);
    cv.setUint16(14, 0x21, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, e.data.length, true);
    cv.setUint32(24, e.data.length, true);
    cv.setUint16(28, name.length, true);
    cv.setUint16(30, 0, true);
    cv.setUint16(32, 0, true);
    cv.setUint16(34, 0, true);
    cv.setUint16(36, 0, true);
    cv.setUint32(38, 0, true);
    cv.setUint32(42, offset, true);
    cd.set(name, 46);
    central.push(cd);
    offset += local.length + e.data.length;
  }
  const cdSize = central.reduce((s, c) => s + c.length, 0);
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(4, 0, true);
  ev.setUint16(6, 0, true);
  ev.setUint16(8, entries.length, true);
  ev.setUint16(10, entries.length, true);
  ev.setUint32(12, cdSize, true);
  ev.setUint32(16, offset, true);
  ev.setUint16(20, 0, true);

  const total = parts.concat(central, [end]).reduce((s, p) => s + p.length, 0);
  const out = new Uint8Array(total);
  let p = 0;
  for (const chunk of [...parts, ...central, end]) { out.set(chunk, p); p += chunk.length; }
  return out;
}

export function encode3MF(mesh: Mesh, unit: 'millimeter' | 'meter' | 'centimeter' | 'inch' = 'millimeter'): Uint8Array {
  const enc = new TextEncoder();
  const p = mesh.positions, idx = mesh.indices;
  const vchunks: string[] = [];
  for (let i = 0; i < p.length; i += 3) {
    vchunks.push(`<vertex x="${p[i]}" y="${p[i + 1]}" z="${p[i + 2]}"/>`);
  }
  const tchunks: string[] = [];
  for (let i = 0; i < idx.length; i += 3) {
    tchunks.push(`<triangle v1="${idx[i]}" v2="${idx[i + 1]}" v3="${idx[i + 2]}"/>`);
  }
  const model =
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<model unit="${unit}" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n` +
    ` <metadata name="Application">SenseForge</metadata>\n` +
    ` <resources>\n  <object id="1" type="model">\n   <mesh>\n    <vertices>\n` +
    vchunks.join('') + `\n    </vertices>\n    <triangles>\n` + tchunks.join('') +
    `\n    </triangles>\n   </mesh>\n  </object>\n </resources>\n <build>\n  <item objectid="1"/>\n </build>\n</model>\n`;

  const contentTypes =
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n` +
    ` <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n` +
    ` <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n` +
    `</Types>\n`;
  const rels =
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n` +
    ` <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n` +
    `</Relationships>\n`;

  return buildZip([
    { name: '[Content_Types].xml', data: enc.encode(contentTypes) },
    { name: '_rels/.rels', data: enc.encode(rels) },
    { name: '3D/3dmodel.model', data: enc.encode(model) },
  ]);
}

/* ------------------------------------------------------------------ */
/* Dispatch                                                            */
/* ------------------------------------------------------------------ */

export function encodeMesh(mesh: Mesh, format: ExportFormat, unit: 'millimeter' | 'meter' | 'centimeter' | 'inch' = 'millimeter'): Uint8Array {
  switch (format) {
    case 'stl-binary': return encodeSTL(mesh, true);
    case 'stl-ascii': return encodeSTL(mesh, false);
    case 'obj': return encodeOBJ(mesh);
    case 'ply-binary': return encodePLY(mesh, true);
    case 'ply-ascii': return encodePLY(mesh, false);
    case '3mf': return encode3MF(mesh, unit);
  }
}

export const FORMAT_EXTENSION: Record<ExportFormat, string> = {
  'stl-binary': 'stl', 'stl-ascii': 'stl', obj: 'obj',
  'ply-binary': 'ply', 'ply-ascii': 'ply', '3mf': '3mf',
};

export function extensionFor(format: ExportFormat): string {
  return FORMAT_EXTENSION[format];
}

export function decodeMesh(bytes: Uint8Array, filename: string): Mesh {
  const name = filename.toLowerCase();
  if (name.endsWith('.stl')) return decodeSTL(bytes);
  if (name.endsWith('.obj')) return decodeOBJ(bytes);
  if (name.endsWith('.ply')) return decodePLY(bytes);
  // sniff by magic bytes
  const head = new TextDecoder('latin1').decode(bytes.subarray(0, 64)).toLowerCase();
  if (head.startsWith('ply')) return decodePLY(bytes);
  if (looksLikeBinarySTL(bytes)) return decodeSTL(bytes);
  if (/^\s*solid/i.test(head) && /facet/i.test(new TextDecoder('latin1').decode(bytes.subarray(0, Math.min(bytes.length, 4096))))) return decodeSTL(bytes);
  if (head.includes('#') || /^\s*v\s/m.test(new TextDecoder('utf-8').decode(bytes.subarray(0, Math.min(bytes.length, 4096))))) return decodeOBJ(bytes);
  throw new Error(`Unsupported file: ${filename}`);
}

export function downloadBytes(bytes: Uint8Array, filename: string): void {
  const blob = new Blob([bytes as unknown as BlobPart], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
