import { describe, it, expect, vi, afterEach } from 'vitest';
import { DaemonBackend } from '@core/scanner';
import { createRequire } from 'node:module';
const { startLocalServer } = createRequire(import.meta.url)('../desktop/local-server.cjs');

// Opt-in integration test against a local synthetic daemon, never a physical camera.
const target = process.env.SENSEFORGE_TEST_DAEMON;
describe.skipIf(!target)('live daemon websocket integration', () => {
  afterEach(() => vi.unstubAllGlobals());
  it('connects and repeatedly starts and stops real websocket streams', async () => {
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173', search: '' } });
    let frames = 0;
    const backend = new DaemonBackend({ onFrame: () => { frames++; }, onState: () => {}, onDevice: () => {}, onTelemetry: () => {} });
    try {
      expect(await backend.connect(target)).not.toBeNull();
      for (let i = 0; i < 3; i++) {
        const before = frames;
        await backend.start({ width: 64, height: 48, fps: 10 });
        expect(backend.state).toBe('streaming');
        expect(frames).toBeGreaterThan(before);
        backend.stop();
      }
    } finally { backend.dispose(); }
  }, 30000);
  it('streams through the same-origin desktop proxy', async () => {
    const port = Number(new URL(target!).port);
    const proxy = await startLocalServer({ root: process.cwd(), daemonPort: port });
    const origin = `http://127.0.0.1:${proxy.port}`;
    vi.stubGlobal('window', { location: { protocol: 'http:', host: `127.0.0.1:${proxy.port}`, search: '' } });
    let frames = 0;
    const backend = new DaemonBackend({ onFrame: () => { frames++; }, onState: () => {}, onDevice: () => {}, onTelemetry: () => {} });
    try {
      expect(await backend.connect(origin + '/daemon')).not.toBeNull();
      await backend.start({ width: 64, height: 48, fps: 10 });
      expect(backend.state).toBe('streaming'); expect(frames).toBeGreaterThan(0);
    } finally { backend.dispose(); proxy.close(); }
  }, 30000);

});
