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
    expect(messages.at(-1).reference).toBeNull();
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
    expect(messages.at(-1).reference.depth.length).toBeGreaterThan(0);
    const recovery = simulateFrame({ theta: .32, intrinsics: K, frameId: 4, seed: 9, noise: 0 });
    for (let i = 0; i < 3; i++) send({ type: 'frame', frame: recovery, simulator: false, mode: 'icp', theta: 0 });
    expect(messages.filter(m => m.type === 'frame').slice(-3).map(m => m.frames)).toEqual([2, 2, 3]);
  }, 30000);
  it('recovers a similar but not identical simulated view without fusing flat lost frames', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self); await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    const K = { width: 320, height: 240, fx: 180, fy: 180, cx: 159.5, cy: 119.5 };
    send({ type: 'init', res: 32, size: 1, near: .1, far: 1.5 });
    const frame = simulateFrame({ theta: .3, intrinsics: K, frameId: 1, seed: 9, noise: 0 });
    send({ type: 'frame', frame, mode: 'icp', theta: 0 });
    const flat = { ...frame, depth: new Float32Array(K.width*K.height).fill(.5) };
    send({ type: 'frame', frame: flat, mode: 'icp', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ frames: 1, lost: true });
    for (let i = 0; i < 3; i++) {
      const similar = simulateFrame({ theta: .36 + i*.001, intrinsics: K, frameId: i+3, seed: 9, noise: .0003 });
      send({ type: 'frame', frame: similar, mode: 'icp', theta: 0 });
    }
    expect(messages.filter(m => m.type === 'frame').slice(-3).map(m => m.frames)).toEqual([1, 1, 2]);
    expect(messages.at(-1).lost).toBe(false);
  }, 30000);
  it('auto fits both a small foreground subject and a larger background in the final mesh', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self);
    await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    const K = { width: 160, height: 120, fx: 145, fy: 145, cx: 79.5, cy: 59.5 };
    const depth = new Float32Array(K.width * K.height).fill(1.1);
    for (let y = 35; y < 85; y++) for (let x = 50; x < 110; x++) depth[y*K.width+x] = .55;
    const frame = { width: K.width, height: K.height, intrinsics: K, depth, timestamp: 0, frameId: 1 };
    send({ type: 'init', res: 64, size: 0, near: .2, far: 3 });
    for (let i = 0; i < 3; i++) send({ type: 'frame', frame, mode: 'static', theta: 0 });
    expect(messages.at(-1).frames).toBe(3);
    send({ type: 'finish' });
    const mesh = messages.at(-1).mesh;
    expect(mesh.indices.length).toBeGreaterThan(0);
    const z = Array.from(mesh.positions as Float32Array).filter((_, i) => i % 3 === 2);
    expect(Math.min(...z)).toBeLessThan(.65); expect(Math.max(...z)).toBeGreaterThan(1.0);
  });
  it('does not count missing depth frames after initialisation, including static mode', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self); await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    const K = { width: 64, height: 48, fx: 48, fy: 48, cx: 31.5, cy: 23.5 };
    const frame = { width: K.width, height: K.height, intrinsics: K, depth: new Float32Array(K.width*K.height).fill(.6), timestamp: 0, frameId: 1 };
    send({ type: 'init', res: 32, size: .6, near: .2, far: 1.5 });
    send({ type: 'frame', frame, mode: 'static', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ frames: 1, lost: false });
    const empty = { ...frame, depth: new Float32Array(frame.depth.length) };
    send({ type: 'frame', frame: empty, mode: 'static', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ frames: 1, lost: true });
    send({ type: 'frame', frame, mode: 'static', theta: 0 });
    expect(messages.at(-1)).toMatchObject({ frames: 2, lost: false });
  });
  it('integrates in the worker and can rollback and finalize', async () => {
    vi.resetModules();
    const messages: any[] = [];
    const self = { postMessage: (m: unknown) => messages.push(m), onmessage: (_e: any) => {} };
    vi.stubGlobal('self', self);
    await import('../src/scan-worker');
    const send = (data: any) => self.onmessage({ data });
    send({ type: 'init', res: 32, size: 1, near: .1, far: 1.5 });
    for (let i = 0; i < 4; i++) {
      const frame = simulateFrame({ theta: i * .02, intrinsics, frameId: i, seed: 1 });
      send({ type: 'frame', frame, simulator: true, mode: 'static', theta: 0 });
    }
    expect(messages.filter(m => m.type === 'frame').map(m => m.frames)).toEqual([1, 2, 3, 4]);
    send({ type: 'rollback' });
    expect(messages.at(-1).type).toBe('rollback'); expect(messages.at(-1).frames).toBe(3);
    send({ type: 'finish' });
    expect(messages.at(-1)).toMatchObject({ type: 'finish', frames: 3 });
    expect(messages.at(-1).mesh).not.toBeNull();
    expect(messages.filter(m => m.type === 'error')).toEqual([]);
  });
});
