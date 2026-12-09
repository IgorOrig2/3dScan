import type { ICPResult } from './icp';
import { SpatialHashLite } from './processing';
import type { TSDFVolume } from './reconstruction';

/** Conservative admission only; a good residual cannot prove an unambiguous pose. */
export function plausibleTracking(result: ICPResult, points: number): boolean {
  const m = result.matrix;
  if (m.length !== 16 || !Array.from(m).every(Number.isFinite) || !Number.isFinite(result.rms)) return false;
  const sampled = Math.ceil(points / Math.max(1, Math.floor(points / 6000)));
  const angle = Math.acos(Math.max(-1, Math.min(1, (m[0] + m[5] + m[10] - 1) / 2)));
  return result.correspondences >= Math.max(120, sampled * 0.4) && result.rms < 0.008 &&
    Math.hypot(m[3], m[7], m[11]) < 0.08 && angle < Math.PI / 12;
}

/** Lost frames are never fused; recovery must repeatedly match the last accepted view. */
export class TrackingGate {
  lost = false;
  private successes = 0;
  accept(ok: boolean): boolean {
    if (!ok) { this.lost = true; this.successes = 0; return false; }
    if (!this.lost) return true;
    if (++this.successes < 3) return false;
    this.lost = false; this.successes = 0; return true;
  }
  reset(): void { this.lost = false; this.successes = 0; }
}

export interface VolumeSnapshot {
  sdf: Float32Array; weight: Float32Array; color: Float32Array; known: Uint8Array;
  center: [number, number, number]; frames: number;
}
export function snapshotVolume(v: TSDFVolume): VolumeSnapshot {
  return { sdf: v.sdf.slice(), weight: v.weight.slice(), color: v.color.slice(), known: v.known.slice(), center: [...v.center], frames: v.frames };
}
export function restoreVolume(v: TSDFVolume, s: VolumeSnapshot): void {
  if (v.sdf.length !== s.sdf.length) throw new Error('Несовместимая контрольная точка');
  v.sdf.set(s.sdf); v.weight.set(s.weight); v.color.set(s.color); v.known.set(s.known);
  v.center = [...s.center]; v.frames = s.frames;
}

/** Fraction of transformed source samples close to the last accepted surface.
 * This guards against point-to-plane matches with large tangential displacement;
 * it is not semantic object recognition or proof of correct alignment. */
export function neighbourOverlap(source: Float32Array, target: Float32Array, matrix: Float64Array, radius = .025): number {
  const grid = new SpatialHashLite(target, radius);
  const n = source.length / 3, stride = Math.max(1, Math.ceil(n / 1500));
  let count = 0, matches = 0;
  for (let i = 0; i < n; i += stride) {
    const x = source[i*3], y = source[i*3+1], z = source[i*3+2];
    const px = matrix[0]*x + matrix[1]*y + matrix[2]*z + matrix[3];
    const py = matrix[4]*x + matrix[5]*y + matrix[6]*z + matrix[7];
    const pz = matrix[8]*x + matrix[9]*y + matrix[10]*z + matrix[11];
    count++;
    if (grid.withinPoint(px, py, pz, radius).length) matches++;
  }
  return count ? matches / count : 0;
}
