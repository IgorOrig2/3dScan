import { afterEach, describe, expect, it, vi } from 'vitest';
import { trackingCloud } from '@core/tracking-cloud';
import { simulateFrame } from '@core/simulator';

const intrinsics = { width: 64, height: 48, fx: 48, fy: 48, cx: 31.5, cy: 23.5 };

describe('bounded background scan processing', () => {
  afterEach(() => vi.unstubAllGlobals());
  it('computes image-space normals without spatial expansion even for isolated points', () => {
    const depth = new Float32Array(64 * 48).fill(1);
    const frame = { width: 64, height: 48, depth, intrinsics, timestamp: 0, frameId: 0 };
    const cloud = trackingCloud(frame, 8);
    expect(cloud.positions.length / 3).toBeGreaterThan(20);
    expect(cloud.normals![2]).toBeLessThan(-.9);
    depth.fill(0); depth[0] = 1;
    expect(trackingCloud(frame, 8).positions.length).toBe(0);
  });
  it('does not integrate a featureless plane in handheld mode', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self);
    await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    send({ type: 'init', res: 32, size: 1, near: .2, far: 1.5 });
    const K = { width: 320, height: 240, fx: 250, fy: 250, cx: 159.5, cy: 119.5 };
    const frame = { width: 320, height: 240, intrinsics: K, depth: new Float32Array(320 * 240).fill(.5), timestamp: 0, frameId: 1 };
    send({ type: 'frame', frame, simulator: false, mode: 'icp', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ type: 'frame', frames: 0, lost: true });
    expect(messages.at(-1).reason).toContain('плоскость');
  });
  it('tracks a distinctive moving simulated surface and excludes invalid views', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self);
    await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    const K = { width: 320, height: 240, fx: 180, fy: 180, cx: 159.5, cy: 119.5 };
    send({ type: 'init', res: 32, size: 1, near: .1, far: 1.5 });
    for (let i = 0; i < 2; i++) {
      const frame = simulateFrame({ theta: .3 + i * .02, intrinsics: K, frameId: i, seed: 9, noise: 0 });
      send({ type: 'frame', frame, simulator: false, mode: 'icp', theta: 0 });
    }
    expect(messages.filter(m => m.type === 'frame').map(m => m.frames)).toEqual([1, 2]);
    const flat = { width: 320, height: 240, intrinsics: K, depth: new Float32Array(320 * 240).fill(.5), timestamp: 0, frameId: 3 };
    send({ type: 'frame', frame: flat, simulator: false, mode: 'icp', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ type: 'frame', frames: 2, lost: true });
    const recovery = simulateFrame({ theta: .32, intrinsics: K, frameId: 4, seed: 9, noise: 0 });
    for (let i = 0; i < 3; i++) send({ type: 'frame', frame: recovery, simulator: false, mode: 'icp', theta: 0 });
    expect(messages.filter(m => m.type === 'frame').slice(-3).map(m => m.frames)).toEqual([2, 2, 3]);
  }, 30000);
  it('integrates in the worker and can rollback and finalize', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self);
    await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    send({ type: 'init', res: 32, size: 1, near: .1, far: 1.5 });
    for (let i = 0; i < 3; i++) {
      const frame = simulateFrame({ theta: i * .02, intrinsics, frameId: i, seed: 1 });
      send({ type: 'frame', frame, simulator: true, mode: 'static', theta: 0 });
    }
    expect(messages.filter(m => m.type === 'frame').map(m => m.frames)).toEqual([1, 2, 3]);
    send({ type: 'rollback' });
    expect(messages.at(-1).type).toBe('rollback'); expect(messages.at(-1).frames).toBe(1);
    send({ type: 'finish' });
    expect(messages.at(-1)).toMatchObject({ type: 'finish', frames: 1, mesh: null });
    expect(messages.filter(m => m.type === 'error')).toEqual([]);
  });
});
