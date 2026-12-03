import { describe, expect, it } from 'vitest';
import { convertCoordinates } from '@core/units';
import { decodeMesh, encodeMesh } from '@core/io';

describe('explicit real-world units', () => {
  it('keeps a 100 mm edge at 100 mm through STL export and re-import', () => {
    const mesh = { positions: new Float32Array([0,0,0, .1,0,0, 0,.05,0]), indices: new Uint32Array([0,1,2]) };
    const copy = { positions: mesh.positions.slice(), indices: mesh.indices.slice() };
    convertCoordinates(copy.positions, 'meter', 'millimeter');
    expect(copy.positions[3]).toBeCloseTo(100, 5);
    expect(mesh.positions[3]).toBeCloseTo(.1, 6);
    const roundTrip = decodeMesh(encodeMesh(copy, 'stl-binary'), 'test.stl');
    expect(roundTrip.positions[3]).toBeCloseTo(100, 5);
    convertCoordinates(roundTrip.positions, 'millimeter', 'meter');
    expect(roundTrip.positions[3]).toBeCloseTo(.1, 6);
  });
  it('supports centimetres without guessing from bounding-box size', () => {
    const points = new Float32Array([0, 0, 0, 500, 0, 0]);
    convertCoordinates(points, 'centimeter', 'meter');
    expect(points[3]).toBe(5);
  });
});
