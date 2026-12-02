import { describe, it, expect } from 'vitest';
import {
  encodeSTL, decodeSTL, encodeOBJ, decodeOBJ, encodePLY, decodePLY, encode3MF,
  encodeMesh, decodeMesh, extensionFor, formatBytes, type ExportFormat,
} from '@core/io';
import { computeVertexNormals, vertexCount, type Mesh } from '@core/mesh';

function tetra(): Mesh {
  const m: Mesh = {
    positions: Float32Array.from([
      0, 0, 0,
      1, 0, 0,
      0, 1, 0,
      0, 0, 1,
    ]),
    indices: Uint32Array.from([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]),
    colors: Float32Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0]),
  };
  computeVertexNormals(m);
  return m;
}

describe('STL', () => {
  it('round-trips through the binary encoding', () => {
    const src = tetra();
    const bytes = encodeSTL(src, true);
    expect(bytes.length).toBe(84 + 4 * 50);
    expect(new TextDecoder('latin1').decode(bytes.subarray(0, 21))).toContain('SenseForge');
    const back = decodeSTL(bytes);
    expect(back.indices.length / 3).toBe(4);
    // STL is a triangle soup, so vertices are duplicated 3x
    expect(vertexCount(back)).toBe(12);
    const xs = Array.from(back.positions).filter((_, i) => i % 3 === 0);
    expect(Math.max(...xs)).toBeCloseTo(1, 5);
  });

  it('round-trips through the ASCII encoding', () => {
    const src = tetra();
    const text = new TextDecoder().decode(encodeSTL(src, false));
    expect(text).toMatch(/^solid /);
    expect(text).toContain('facet normal');
    expect(text.trimEnd().endsWith('endsolid senseforge')).toBe(true);
    const back = decodeSTL(encodeSTL(src, false));
    expect(back.indices.length / 3).toBe(4);
  });
});

describe('OBJ', () => {
  it('keeps vertex colours and normals', () => {
    const src = tetra();
    const back = decodeOBJ(encodeOBJ(src));
    expect(vertexCount(back)).toBe(4);
    expect(back.indices.length / 3).toBe(4);
    expect(back.colors).toBeDefined();
    expect(back.colors![0]).toBeCloseTo(1, 3);
    expect(back.normals).toBeDefined();
  });
});

describe('PLY', () => {
  for (const binary of [true, false]) {
    it(`round-trips in ${binary ? 'binary' : 'ascii'} form`, () => {
      const src = tetra();
      const bytes = encodePLY(src, binary);
      expect(new TextDecoder('latin1').decode(bytes.subarray(0, 3))).toBe('ply');
      const back = decodePLY(bytes);
      expect(vertexCount(back)).toBe(4);
      expect(back.indices.length / 3).toBe(4);
      expect(back.colors).toBeDefined();
      expect(back.normals).toBeDefined();
      for (let i = 0; i < 4; i++) {
        expect(back.positions[i * 3]).toBeCloseTo(src.positions[i * 3], 4);
        expect(back.colors![i * 3]).toBeCloseTo(src.colors![i * 3], 2);
      }
    });
  }
});

describe('3MF', () => {
  it('emits a valid ZIP container with the model part', () => {
    const bytes = encode3MF(tetra());
    expect(bytes[0]).toBe(0x50);
    expect(bytes[1]).toBe(0x4b);
    const text = new TextDecoder('latin1').decode(bytes);
    expect(text).toContain('[Content_Types].xml');
    expect(text).toContain('_rels/.rels');
    expect(text).toContain('3D/3dmodel.model');
    expect(text).toContain('unit="millimeter"');
    expect(text).toContain('<triangle v1="0"');
    // end-of-central-directory record present
    expect(bytes[bytes.length - 22]).toBe(0x50);
    expect(bytes[bytes.length - 21]).toBe(0x4b);
  });
});

describe('dispatch', () => {
  const formats: ExportFormat[] = ['stl-binary', 'stl-ascii', 'obj', 'ply-binary', 'ply-ascii', '3mf'];
  for (const f of formats) {
    it(`encodes ${f}`, () => {
      const bytes = encodeMesh(tetra(), f);
      expect(bytes.length).toBeGreaterThan(50);
      expect(extensionFor(f)).toMatch(/^(stl|obj|ply|3mf)$/);
    });
  }

  it('sniffs the format from the payload when the extension lies', () => {
    const ply = encodePLY(tetra(), true);
    expect(decodeMesh(ply, 'mystery.bin').positions.length).toBeGreaterThan(0);
    const stl = encodeSTL(tetra(), true);
    const back = decodeMesh(stl, 'mystery.bin');
    expect(back.indices.length / 3).toBe(4);
  });

  it('formats byte counts', () => {
    expect(formatBytes(512)).toBe('512 B');
    expect(formatBytes(2048)).toBe('2.0 KB');
    expect(formatBytes(5 * 1024 * 1024)).toBe('5.00 MB');
  });
});
