/**
 * SenseForge — synthetic scan source.
 *
 * Renders a classical bust with a signed-distance field that is pre-baked into a
 * dense voxel grid once, then sphere-traced per frame with trilinear lookups.
 * That keeps a 240×180 frame around 15 ms on a laptop, so the whole
 * scan → fuse → mesh → export pipeline is demonstrable with no hardware.
 *
 * The simulator is deliberately imperfect: it adds range noise, grazing-angle
 * dropouts and quantised depth, exactly the artifacts the cleanup tools exist
 * to remove.
 */

import { turntablePose, type DepthFrame, type Intrinsics } from './reconstruction';

const RES = 96;
const HALF = 0.25;
const CENTER_Y = 0.09;

interface SDFGrid {
  data: Float32Array;
  cell: number;
  res: number;
}

let cache: SDFGrid | null = null;

function sdEllipsoid(px: number, py: number, pz: number, cx: number, cy: number, cz: number, rx: number, ry: number, rz: number): number {
  const x = (px - cx) / rx, y = (py - cy) / ry, z = (pz - cz) / rz;
  const k0 = Math.sqrt(x * x + y * y + z * z);
  const k1 = Math.sqrt((x / rx) ** 2 + (y / ry) ** 2 + (z / rz) ** 2);
  return (k0 * (k0 - 1)) / (k1 || 1e-9);
}

function sdCylinderY(px: number, py: number, pz: number, cx: number, cy: number, cz: number, r: number, h: number): number {
  const x = px - cx, z = pz - cz;
  const d = Math.sqrt(x * x + z * z) - r;
  const dy = Math.abs(py - cy) - h;
  const ox = Math.max(d, 0), oy = Math.max(dy, 0);
  return Math.min(Math.max(d, dy), 0) + Math.sqrt(ox * ox + oy * oy);
}

function smin(a: number, b: number, k: number): number {
  const h = Math.max(0, Math.min(1, 0.5 + (0.5 * (b - a)) / k));
  return b * (1 - h) + a * h - k * h * (1 - h);
}

/** A classical marble bust, in metres, Y up, facing +Z. */
export function bustSDF(x: number, y: number, z: number): number {
  let d = 10;
  d = smin(d, sdEllipsoid(x, y, z, 0, 0.205, -0.004, 0.070, 0.090, 0.080), 0.020); // cranium
  d = smin(d, sdEllipsoid(x, y, z, 0, 0.158, 0.014, 0.058, 0.050, 0.060), 0.020);  // jaw
  d = smin(d, sdEllipsoid(x, y, z, 0, 0.183, 0.070, 0.012, 0.019, 0.017), 0.007);  // nose
  d = smin(d, sdEllipsoid(x, y, z, -0.070, 0.196, -0.006, 0.013, 0.019, 0.011), 0.008); // ear
  d = smin(d, sdEllipsoid(x, y, z, 0.070, 0.196, -0.006, 0.013, 0.019, 0.011), 0.008);  // ear
  d = smin(d, sdEllipsoid(x, y, z, 0, 0.252, -0.012, 0.062, 0.040, 0.060), 0.025);  // hair mass
  d = smin(d, sdCylinderY(x, y, z, 0, 0.108, 0.002, 0.038, 0.030), 0.022);          // neck
  d = smin(d, sdEllipsoid(x, y, z, 0, 0.030, 0.000, 0.148, 0.070, 0.078), 0.040);   // shoulders
  d = smin(d, sdEllipsoid(x, y, z, 0, -0.014, 0.006, 0.118, 0.058, 0.068), 0.032);  // chest
  d = smin(d, sdCylinderY(x, y, z, 0, -0.082, 0, 0.082, 0.028), 0.010);             // plinth
  return d;
}

function getGrid(): SDFGrid {
  if (cache) return cache;
  const data = new Float32Array(RES * RES * RES);
  const cell = (HALF * 2) / RES;
  let t = 0;
  for (let k = 0; k < RES; k++) {
    const z = -HALF + (k + 0.5) * cell;
    for (let j = 0; j < RES; j++) {
      const y = CENTER_Y - HALF + (j + 0.5) * cell;
      for (let i = 0; i < RES; i++) {
        const x = -HALF + (i + 0.5) * cell;
        data[t++] = bustSDF(x, y, z);
      }
    }
  }
  cache = { data, cell, res: RES };
  return cache;
}

/**
 * Trilinear sample. Outside the baked volume the returned value must still be a
 * valid lower bound on the true distance, otherwise sphere tracing overshoots
 * and the ray skips the object entirely — so we return the distance to the box.
 */
function sampleSDF(g: SDFGrid, x: number, y: number, z: number): number {
  const dx = Math.max(-HALF - x, 0, x - HALF);
  const dy = Math.max(CENTER_Y - HALF - y, 0, y - (CENTER_Y + HALF));
  const dz = Math.max(-HALF - z, 0, z - HALF);
  if (dx > 0 || dy > 0 || dz > 0) return Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz), g.cell);
  const fx = (x + HALF) / g.cell - 0.5;
  const fy = (y - CENTER_Y + HALF) / g.cell - 0.5;
  const fz = (z + HALF) / g.cell - 0.5;
  if (fx < 0 || fy < 0 || fz < 0 || fx > g.res - 1.001 || fy > g.res - 1.001 || fz > g.res - 1.001) return g.cell;

  const i = fx | 0, j = fy | 0, k = fz | 0;
  const tx = fx - i, ty = fy - j, tz = fz - k;
  const d = g.data;
  const r = g.res, rr = r * r;
  const idx = (a: number, b: number, c: number) => a + b * r + c * rr;
  const c000 = d[idx(i, j, k)], c100 = d[idx(i + 1, j, k)];
  const c010 = d[idx(i, j + 1, k)], c110 = d[idx(i + 1, j + 1, k)];
  const c001 = d[idx(i, j, k + 1)], c101 = d[idx(i + 1, j, k + 1)];
  const c011 = d[idx(i, j + 1, k + 1)], c111 = d[idx(i + 1, j + 1, k + 1)];
  const x00 = c000 + (c100 - c000) * tx;
  const x10 = c010 + (c110 - c010) * tx;
  const x01 = c001 + (c101 - c001) * tx;
  const x11 = c011 + (c111 - c011) * tx;
  const y0 = x00 + (x10 - x00) * ty;
  const y1 = x01 + (x11 - x01) * ty;
  return y0 + (y1 - y0) * tz;
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >>> 17;
    s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

export interface SimulateOptions {
  /** turntable angle of the model in radians (the frame carries the matching camera pose) */
  theta: number;
  intrinsics: Intrinsics;
  distance?: number;
  noise?: number;
  dropout?: boolean;
  seed?: number;
  frameId?: number;
  timestamp?: number;
}

const OBJECT_RADIUS = 0.30;

export function simulateFrame(opts: SimulateOptions): DepthFrame {
  const { theta, intrinsics: K } = opts;
  const distance = opts.distance ?? 0.45;
  const noise = opts.noise ?? 0.0009;
  const dropout = opts.dropout !== false;
  const g = getGrid();
  const w = K.width, h = K.height;
  const depth = new Float32Array(w * h);
  const color = new Uint8ClampedArray(w * h * 3);
  const rnd = makeRng((opts.seed ?? 12345) + (opts.frameId ?? 0) * 7919);

  const cosT = Math.cos(theta), sinT = Math.sin(theta);
  // light direction in model space
  const Lx = -0.42, Ly = 0.66, Lz = 0.62;
  const Ll = Math.hypot(Lx, Ly, Lz);
  const lx = Lx / Ll, ly = Ly / Ll, lz = Lz / Ll;

  // bounding sphere around the object, in camera space
  const scx = 0, scy = -CENTER_Y, scz = distance;
  const R = OBJECT_RADIUS;

  for (let v = 0; v < h; v++) {
    const dy = (v - K.cy) / K.fy;
    for (let u = 0; u < w; u++) {
      const dx = (u - K.cx) / K.fx;
      const invLen = 1 / Math.sqrt(dx * dx + dy * dy + 1);
      const rx = dx * invLen, ry = dy * invLen, rz = invLen;

      // ray-sphere
      const ox = -scx, oy = -scy, oz = -scz;
      const b = ox * rx + oy * ry + oz * rz;
      const c = ox * ox + oy * oy + oz * oz - R * R;
      const disc = b * b - c;
      if (disc < 0) continue;
      const sq = Math.sqrt(disc);
      let t = Math.max(0, -b - sq);
      const tMax = -b + sq;

      let hit = -1;
      let guard = 0;
      while (t < tMax && guard++ < 400) {
        const px = rx * t, py = ry * t, pz = rz * t;
        // camera -> model (Y up), then rotate about Y
        const mx0 = px, my0 = -py + CENTER_Y, mz0 = -(pz - distance);
        const mx = mx0 * cosT - mz0 * sinT;
        const mz = mx0 * sinT + mz0 * cosT;
        const d = sampleSDF(g, mx, my0, mz);
        if (d < 0.0004) { hit = t; break; }
        t += Math.max(d * 0.9, 0.0008);
      }
      if (hit < 0) continue;

      const px = rx * hit, py = ry * hit, pz = rz * hit;
      const mx0 = px, my0 = -py + CENTER_Y, mz0 = -(pz - distance);
      const mx = mx0 * cosT - mz0 * sinT;
      const mz = mx0 * sinT + mz0 * cosT;

      // Outward surface normal from the SDF gradient, in model space.
      const e = 0.0016;
      const nx0 = sampleSDF(g, mx + e, my0, mz) - sampleSDF(g, mx - e, my0, mz);
      const ny0 = sampleSDF(g, mx, my0 + e, mz) - sampleSDF(g, mx, my0 - e, mz);
      const nz0 = sampleSDF(g, mx, my0, mz + e) - sampleSDF(g, mx, my0, mz - e);
      const gl = Math.hypot(nx0, ny0, nz0) || 1;
      const nx = nx0 / gl, ny = ny0 / gl, nz = nz0 / gl;

      // model -> camera: R_y(theta) then flip Y and Z (the mapping above is
      // y_model = -y_cam + C, z_model = -(z_cam - distance)).
      const cgx = nx * cosT + nz * sinT;
      const cgy = -ny;
      const cgz = nx * sinT - nz * cosT;

      const cosView = -(cgx * rx + cgy * ry + cgz * rz);
      if (dropout && cosView < 0.22) continue; // grazing angle -> sensor returns nothing

      // Sensor convention (RealSense / OpenNI / Sense): depth is the Z coordinate,
      // not the distance along the ray. Storing the ray length would inflate every
      // off-axis surface point by 1/cos(angle) and bulge the fused model.
      const z = pz + (rnd() - 0.5) * noise * 2;
      const i = v * w + u;
      depth[i] = z;

      // shade in model space, where the key light is defined
      const lambert = nx * lx + ny * ly + nz * lz;
      const diff = Math.max(0, lambert);
      const spec = Math.pow(Math.max(0, lambert), 26) * 0.55;
      const ao = Math.min(1, 0.34 + diff * 0.86);
      const grain = 0.94 + rnd() * 0.12;
      const base = [0.86, 0.83, 0.78];
      color[i * 3] = Math.min(255, base[0] * (ao + spec) * grain * 255);
      color[i * 3 + 1] = Math.min(255, base[1] * (ao + spec * 0.95) * grain * 255);
      color[i * 3 + 2] = Math.min(255, base[2] * (ao + spec * 0.9) * grain * 255);
    }
  }

  // Camera pose for this turntable angle (camera -> world, world = the camera
  // frame of the theta = 0 view, Y down / Z forward), so the frame fuses into
  // one sharp model: the model spins about the vertical axis through
  // camera-space (0, distance), which is the camera orbiting that axis.
  const pose = turntablePose(theta, 0, distance);

  return {
    width: w,
    height: h,
    depth,
    color,
    intrinsics: K,
    pose,
    timestamp: opts.timestamp ?? performance.now(),
    frameId: opts.frameId ?? 0,
  };
}
