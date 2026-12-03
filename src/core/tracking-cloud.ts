import type { DepthFrame } from './reconstruction';
import type { PointCloud } from './mesh';

/** Bounded image-space sampling and local normals: no expanding 3-D neighbour search. */
export function trackingCloud(frame: DepthFrame, stride = 8): PointCloud {
  const { width: w, height: h, depth: d, intrinsics: k } = frame;
  const positions: number[] = [], normals: number[] = [];
  const pt = (x: number, y: number): [number, number, number] | null => {
    if (x < 0 || y < 0 || x >= w || y >= h) return null;
    const z = d[y * w + x];
    if (!(z > 0 && z <= 3)) return null;
    return [(x - k.cx) * z / k.fx, (y - k.cy) * z / k.fy, z];
  };
  for (let y = 0; y < h; y += stride) for (let x = 0; x < w; x += stride) {
    const p = pt(x, y); if (!p) continue;
    const a = pt(x + stride, y) ?? pt(x - stride, y);
    const b = pt(x, y + stride) ?? pt(x, y - stride);
    if (!a || !b || Math.abs(a[2] - p[2]) > .04 || Math.abs(b[2] - p[2]) > .04) continue;
    const ux = a[0] - p[0], uy = a[1] - p[1], uz = a[2] - p[2];
    const vx = b[0] - p[0], vy = b[1] - p[1], vz = b[2] - p[2];
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const len = Math.hypot(nx, ny, nz); if (len < 1e-10) continue;
    if (nx * p[0] + ny * p[1] + nz * p[2] > 0) { nx = -nx; ny = -ny; nz = -nz; }
    positions.push(...p); normals.push(nx / len, ny / len, nz / len);
  }
  return { positions: new Float32Array(positions), normals: new Float32Array(normals) };
}
