import { describe, expect, it } from 'vitest';
import { TrackingGate, plausibleTracking, snapshotVolume, restoreVolume } from '@core/scan-safety';
import { TSDFVolume } from '@core/reconstruction';
import type { ICPResult } from '@core/icp';

const good = (): ICPResult => ({ matrix: new Float64Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]), rms: .002, iterations: 5, correspondences: 500, converged: true, metric: 'point-to-plane' });
describe('scan safety', () => {
  it('never accepts a lost frame and requires three successive matches to the last accepted view', () => {
    const g = new TrackingGate();
    expect(g.accept(true)).toBe(true);
    expect(g.accept(false)).toBe(false);
    expect(g.accept(true)).toBe(false);
    expect(g.accept(false)).toBe(false);
    expect(g.accept(true)).toBe(false);
    expect(g.accept(true)).toBe(false);
    expect(g.accept(true)).toBe(true);
    expect(g.lost).toBe(false);
  });
  it('rejects insufficient overlap, high error, large motion and invalid transforms', () => {
    const r = good(); expect(plausibleTracking(r, 1000)).toBe(true);
    expect(plausibleTracking({ ...r, correspondences: 50 }, 1000)).toBe(false);
    expect(plausibleTracking({ ...r, rms: .02 }, 1000)).toBe(false);
    const m = r.matrix.slice(); m[3] = .2;
    expect(plausibleTracking({ ...r, matrix: m }, 1000)).toBe(false);
    m[3] = NaN;
    expect(plausibleTracking({ ...r, matrix: m }, 1000)).toBe(false);
  });
  it('restores independent copies of the entire volume and its origin', () => {
    const v = new TSDFVolume({ resolution: 8 });
    v.sdf[3] = .2; v.weight[3] = 4; v.color[9] = .7; v.known[3] = 1; v.frames = 12; v.recenter([1,2,3]);
    const snap = snapshotVolume(v);
    v.sdf[3] = .9; v.weight[3] = 0; v.color[9] = 0; v.known[3] = 0; v.frames = 30; v.recenter([0,0,0]);
    restoreVolume(v, snap);
    expect(v.sdf[3]).toBeCloseTo(.2); expect(v.weight[3]).toBe(4); expect(v.color[9]).toBeCloseTo(.7);
    expect(v.known[3]).toBe(1); expect(v.frames).toBe(12); expect(v.center).toEqual([1,2,3]);
    v.sdf[3] = .4; expect(snap.sdf[3]).toBeCloseTo(.2);
  });
});

it('requires spatial neighbours rather than just a plane residual', async () => {
  const { neighbourOverlap } = await import('@core/scan-safety');
  const p = new Float32Array([0,0,.5, .01,0,.5, 0,.01,.5]);
  const identity = new Float64Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  expect(neighbourOverlap(p, p, identity, .005)).toBe(1);
  identity[3] = .3;
  expect(neighbourOverlap(p, p, identity, .005)).toBe(0);
});
