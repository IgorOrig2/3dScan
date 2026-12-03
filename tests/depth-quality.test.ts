import { describe, expect, it } from 'vitest';
import { limitDepth, normalSpread, robustCloudCenter } from '@core/depth-quality';
import { trackingCloud } from '@core/tracking-cloud';
import { simulateFrame } from '@core/simulator';
import type { DepthFrame } from '@core/reconstruction';

const K = { width: 200, height: 150, fx: 120, fy: 120, cx: 99.5, cy: 74.5 };

describe('capture quality safeguards', () => {
  it('filters depth without changing the source or camera calibration', () => {
    const f: DepthFrame = { width: 5, height: 1, intrinsics: { width: 5, height: 1, fx: 1, fy: 1, cx: 0, cy: 0 }, depth: new Float32Array([0, .2, .5, 1.4, NaN]), frameId: 1, timestamp: 7 };
    const out = limitDepth(f, .4, 1.2);
    expect(Array.from(out.depth)).toEqual([0, 0, .5, 0, 0]);
    expect(f.depth[1]).toBeCloseTo(.2); expect(out.intrinsics).toBe(f.intrinsics);
    expect(() => limitDepth(f, 1.2, .4)).toThrow();
  });
  it('rejects a planar normal field and detects varied normal directions', () => {
    const plane = { positions: new Float32Array(9), normals: new Float32Array([0,0,-1, 0,0,-1, 0,0,-1]) };
    const varied = { positions: new Float32Array(9), normals: new Float32Array([1,0,0, 0,1,0, 0,0,1]) };
    expect(normalSpread(plane)).toBe(0);
    expect(normalSpread(varied)).toBeGreaterThan(.03);
  });
  it('initial volume centre is not pulled away by isolated depth outliers', () => {
    const positions = new Float32Array(101 * 3);
    for (let i = 0; i < 100; i++) { positions[i * 3] = (i % 10) * .01; positions[i * 3 + 2] = .5; }
    positions[300] = 100; positions[302] = 100;
    const center = robustCloudCenter({ positions });
    expect(center[0]).toBeCloseTo(.045, 3); expect(center[2]).toBeCloseTo(.5, 3);
  });
  it('accepts nonplanar simulated bust normals while a plane is ambiguous', () => {
    const frame = simulateFrame({ theta: .3, intrinsics: K, frameId: 0, seed: 9 });
    expect(normalSpread(trackingCloud(frame, 4))).toBeGreaterThan(.00035);
    const plane = { ...frame, depth: new Float32Array(K.width * K.height).fill(.5) };
    expect(normalSpread(trackingCloud(plane, 4))).toBeLessThan(.00035);
  });
});
