/** Mesh coordinates inside SenseForge are always metres; STL/OBJ/PLY have no reliable unit metadata. */
export type LengthUnit = 'millimeter' | 'centimeter' | 'meter';
export function metresPerUnit(unit: LengthUnit): number {
  switch (unit) {
    case 'millimeter': return .001;
    case 'centimeter': return .01;
    case 'meter': return 1;
    default: throw new Error('Неизвестная единица длины');
  }
}
/** In-place conversion; caller decides whether to clone first. */
export function convertCoordinates(positions: Float32Array, from: LengthUnit, to: LengthUnit): void {
  const factor = metresPerUnit(from) / metresPerUnit(to);
  if (factor !== 1) for (let i = 0; i < positions.length; i++) positions[i] *= factor;
}
