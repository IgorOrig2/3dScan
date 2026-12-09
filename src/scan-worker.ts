import { TSDFVolume, depthFrameToCloud, depthStats, turntablePose, type DepthFrame } from './core/reconstruction';
import type { PointCloud } from './core/mesh';
import { icpRegister, type ICPResult } from './core/icp';
import { TrackingGate, plausibleTracking, snapshotVolume, restoreVolume, neighbourOverlap, type VolumeSnapshot } from './core/scan-safety';
import { trackingCloud } from './core/tracking-cloud';
import { limitDepth, normalSpread, initialVolume } from './core/depth-quality';

type Mode = 'icp' | 'turntable' | 'static';
let volume: TSDFVolume;
let resolution = 128, requestedSize = 0;
let centered = false, axis: [number, number] = [0, 0], frames = 0;
let lastCloud: PointCloud | null = null, lastPose: Float64Array | null = null, lastDelta: Float64Array | null = null;
let gate = new TrackingGate(), checkpoints: VolumeSnapshot[] = [];
let near = .4, far = 1.2;
let trackingReason = '';
let reference: DepthFrame | null = null;
let lastRms: number | null = null, lastPairs = 0;

/** Approximate translational seed; bounded because partial views can move their centroid. */
function centroidSeed(source: PointCloud, target: PointCloud): Float64Array | null {
  const mean = (p: Float32Array) => {
    let x = 0, y = 0, z = 0;
    for (let i = 0; i < p.length; i += 3) { x += p[i]; y += p[i+1]; z += p[i+2]; }
    const n = p.length / 3; return [x/n, y/n, z/n];
  };
  const a = mean(source.positions), b = mean(target.positions);
  const x = b[0]-a[0], y = b[1]-a[1], z = b[2]-a[2];
  if (!Number.isFinite(x+y+z) || Math.hypot(x,y,z) > .08) return null;
  return new Float64Array([1,0,0,x,0,1,0,y,0,0,1,z,0,0,0,1]);
}

function poseFor(frame: DepthFrame, mode: Mode, theta: number): Float64Array | null {
  if (mode !== 'icp') { gate.reset(); trackingReason = ''; }
  if (mode === 'turntable') return turntablePose(theta, axis[0], axis[1]);
  if (mode === 'static') return new Float64Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  lastRms = null; lastPairs = 0;
  const cloud = trackingCloud(frame);
  const n = cloud.positions.length / 3;
  if (n < 120) { trackingReason = 'Мало точек: проверьте дистанцию и освещение'; gate.accept(false); lastDelta = null; return null; }
  if (normalSpread(cloud) < .00035) { trackingReason = 'Мало геометрических деталей: плоскость не позволяет надёжно определить положение'; gate.accept(false); lastDelta = null; return null; }
  if (lastCloud && lastPose) {
    // During recovery try both the original pose and a bounded centroid guess.
    // No candidate is fused until it passes the same safety gates repeatedly.
    const candidates: (Float64Array | undefined)[] = gate.lost ? [undefined] : [lastDelta ?? undefined];
    const seed = gate.lost ? centroidSeed(cloud, lastCloud) : null;
    if (seed) candidates.push(seed);
    let best: { result: ICPResult; overlap: number } | null = null;
    for (const initial of candidates) {
      const result = icpRegister(cloud, lastCloud, { iterations: gate.lost ? 18 : 8, maxDistance: .06, trim: .8, initial });
      if (!plausibleTracking(result, n)) continue;
      const overlap = neighbourOverlap(cloud.positions, lastCloud.positions, result.matrix);
      if (overlap < .4) continue;
      if (!best || overlap > best.overlap || (overlap === best.overlap && result.rms < best.result.rms)) best = { result, overlap };
    }
    lastRms = best?.result.rms ?? null; lastPairs = best?.result.correspondences ?? 0;
    if (!gate.accept(!!best)) { trackingReason = best ? 'Совпадение найдено: удерживайте похожий вид для подтверждения' : 'Совпадение не найдено: медленно вернитесь к показанному виду'; lastDelta = null; return null; }
    const result = best!.result;
    const d = result.matrix, P = lastPose, M = new Float64Array(16);
    for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++)
      M[r * 4 + c] = P[r * 4] * d[c] + P[r * 4 + 1] * d[4+c] + P[r * 4 + 2] * d[8+c] + P[r * 4 + 3] * d[12+c];
    lastPose = M; lastDelta = Float64Array.from(d);
  } else {
    if (!gate.accept(true)) { trackingReason = 'Ожидание стабильного начального вида'; return null; }
    lastPose = new Float64Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  }
  lastCloud = cloud; trackingReason = '';
  return lastPose;
}

function downsampleReference(frame: DepthFrame): DepthFrame {
  const stride = Math.max(1, Math.ceil(frame.width / 160));
  const width = Math.ceil(frame.width / stride), height = Math.ceil(frame.height / stride);
  const depth = new Float32Array(width * height);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) depth[y*width+x] = frame.depth[(y*stride)*frame.width + x*stride];
  const k = frame.intrinsics;
  return { ...frame, width, height, depth, color: undefined, intrinsics: { width, height, fx: k.fx/stride, fy: k.fy/stride, cx: k.cx/stride, cy: k.cy/stride } };
}

self.onmessage = (e: MessageEvent) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      resolution = m.res; requestedSize = m.size;
      const size = requestedSize || .6;
      volume = new TSDFVolume({ resolution, size, truncation: Math.max(.006, size / resolution * 2.6) });
      near = m.near ?? .4; far = m.far ?? 1.2; trackingReason = ''; lastRms = null; lastPairs = 0;
      centered = false; frames = 0; reference = null; axis = [0,0]; lastCloud = null; lastPose = null; lastDelta = null; gate = new TrackingGate(); checkpoints = [];
    } else if (m.type === 'pause-resume') { gate.accept(false); lastDelta = null; }
    else if (m.type === 'frame') {
      const frame: DepthFrame = limitDepth(m.frame, near, far);
      const enoughDepth = depthStats(frame).validPixels > 400;
      let center: [number, number, number] | null = null;
      let outside = 0;
      if (!centered && enoughDepth) {
        const cloud = depthFrameToCloud(frame, 5);
        const fitted = initialVolume(cloud, requestedSize);
        center = fitted.center; outside = fitted.outside;
        if (requestedSize === 0 && volume.size !== fitted.size) volume = new TSDFVolume({ resolution, size: fitted.size, truncation: Math.max(.006, fitted.size / resolution * 2.6) });
        volume.recenter(center); axis = [center[0], center[2]]; centered = true;
      }
      let accepted = false, outsideFraction: number | null = null;
      if (!enoughDepth) {
        gate.accept(false); lastDelta = null;
        trackingReason = 'Мало точек в заданном диапазоне глубины';
      }
      if (centered && enoughDepth) {
        const pose = m.simulator ? frame.pose : poseFor(frame, m.mode, m.theta);
        if (pose !== null) {
          const transform = pose ?? new Float64Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
          const sample = depthFrameToCloud(frame, 8).positions;
          let outsideCount = 0;
          for (let i = 0; i < sample.length; i += 3) {
            const x = sample[i], y = sample[i+1], z = sample[i+2];
            const wx = transform[0]*x + transform[1]*y + transform[2]*z + transform[3];
            const wy = transform[4]*x + transform[5]*y + transform[6]*z + transform[7];
            const wz = transform[8]*x + transform[9]*y + transform[10]*z + transform[11];
            if (Math.abs(wx-volume.center[0]) > volume.size/2 || Math.abs(wy-volume.center[1]) > volume.size/2 || Math.abs(wz-volume.center[2]) > volume.size/2) outsideCount++;
          }
          outsideFraction = sample.length ? outsideCount / (sample.length / 3) : null;
          volume.integrate(frame, pose); accepted = true; frames++;
          if (m.mode === 'icp') reference = downsampleReference(frame);
          if (frames === 3 || (frames > 3 && (frames - 3) % 5 === 0)) {
            checkpoints.push(snapshotVolume(volume)); if (checkpoints.length > 2) checkpoints.shift();
          }
        }
      }
      // A rejected first view must not permanently choose the volume centre.
      if (!accepted && frames === 0) { centered = false; center = null; }
      const mesh = accepted && frames % (volume.res >= 160 ? 10 : 6) === 0 ? volume.extractMesh() : null;
      self.postMessage({ type: 'frame', frames, center, mesh, lost: gate.lost, reason: trackingReason, size: volume.size, outside, outsideFraction, rms: lastRms, pairs: lastPairs, hasCheckpoint: checkpoints.some(c => c.frames < frames), reference: gate.lost ? reference : null, mode: m.mode });
    } else if (m.type === 'rollback') {
      if (!checkpoints.length) throw new Error('Нет контрольной точки');
      const checkpoint = [...checkpoints].reverse().find(c => c.frames < frames);
      if (!checkpoint) throw new Error('Нет более ранней контрольной точки');
      restoreVolume(volume, checkpoint); frames = checkpoint.frames; checkpoints = checkpoints.filter(c => c.frames < frames);
      self.postMessage({ type: 'rollback', frames, mesh: volume.extractMesh() });
    } else if (m.type === 'finish') {
      self.postMessage({ type: 'finish', frames, mesh: frames >= 3 ? volume.extractMesh() : null });
    }
  } catch (error) {
    self.postMessage({ type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
};
