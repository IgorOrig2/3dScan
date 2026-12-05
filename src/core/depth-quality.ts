import type { DepthFrame } from './reconstruction';
import type { PointCloud } from './mesh';

/** Filter only sensor z-distance; zero remains invalid. Does not modify input or intrinsics. */
export function limitDepth(frame: DepthFrame, near: number, far: number): DepthFrame {
  if (!Number.isFinite(near) || !Number.isFinite(far) || near <= 0 || far <= near) throw new Error('Неверный диапазон глубины');
  const depth = new Float32Array(frame.depth.length);
  for (let i = 0; i < depth.length; i++) {
    const d = frame.depth[i];
    if (Number.isFinite(d) && d >= near && d <= far) depth[i] = d;
  }
  return { ...frame, depth };
}

/** Normal-direction spread. A single plane cannot constrain all six pose DOFs. */
export function normalSpread(cloud: PointCloud): number {
  const n = cloud.normals;
  if (!n || n.length < 9) return 0;
  let xx = 0, xy = 0, xz = 0, yy = 0, yz = 0, zz = 0;
  for (let i = 0; i < n.length; i += 3) {
    const x = n[i], y = n[i+1], z = n[i+2];
    if (![x, y, z].every(Number.isFinite)) return 0;
    xx += x*x; xy += x*y; xz += x*z; yy += y*y; yz += y*z; zz += z*z;
  }
  const trace = xx + yy + zz;
  if (trace < 1e-12) return 0;
  return Math.max(0, (xx * (yy*zz - yz*yz) - xy * (xy*zz - yz*xz) + xz * (xy*yz - yy*xz)) / (trace*trace*trace));
}

/** Robust initial volume centre from the 5th–95th percentile, in metres.
 * Suppresses isolated bad depth pixels but does not segment an object from background. */
export function robustCloudCenter(cloud: PointCloud): [number, number, number] {
  const p = cloud.positions;
  if (p.length < 3 || p.length % 3 !== 0) throw new Error('Нет точек для установки объёма');
  const result: [number, number, number] = [0, 0, 0];
  for (let axis = 0; axis < 3; axis++) {
    const values: number[] = [];
    for (let i = axis; i < p.length; i += 3) if (Number.isFinite(p[i])) values.push(p[i]);
    if (!values.length) throw new Error('Нет корректных точек для установки объёма');
    values.sort((a, b) => a - b);
    result[axis] = (values[Math.floor((values.length - 1) * .05)] + values[Math.ceil((values.length - 1) * .95)]) / 2;
  }
  return result;
}

/** Robust extent of the first view. Percentile trimming ignores rare outliers;
 * it is not segmentation, and does not promise coverage of subsequent views. */
export function initialVolume(cloud: PointCloud, requestedSize: number): { center: [number, number, number]; size: number; outside: number } {
  const p = cloud.positions, axes: number[][] = [[], [], []];
  for (let i = 0; i < p.length; i += 3) {
    if (Number.isFinite(p[i]) && Number.isFinite(p[i+1]) && Number.isFinite(p[i+2])) {
      for (let a = 0; a < 3; a++) axes[a].push(p[i+a]);
    }
  }
  if (!axes[0].length) throw new Error('Нет точек для установки объёма');
  const center: [number, number, number] = [0,0,0]; let extent = 0;
  for (let a = 0; a < 3; a++) {
    const v = axes[a].sort((x,y) => x-y);
    const low = v[Math.floor((v.length-1)*.005)], high = v[Math.ceil((v.length-1)*.995)];
    center[a] = (low+high)/2; extent = Math.max(extent, high-low);
  }
  const size = requestedSize > 0 ? requestedSize : Math.max(.3, Math.min(3.5, extent * 1.2 + .04));
  let outside = 0;
  for (let i = 0; i < p.length; i += 3) {
    if (Math.abs(p[i]-center[0]) > size/2 || Math.abs(p[i+1]-center[1]) > size/2 || Math.abs(p[i+2]-center[2]) > size/2) outside++;
  }
  return { center, size, outside };
}
