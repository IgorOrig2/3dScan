import { afterEach, describe, expect, it, vi } from 'vitest';
import { DaemonBackend, DAEMON_FRAME_MAGIC, DAEMON_HEADER_BYTES } from '@core/scanner';

class FakeSocket {
  static current: FakeSocket;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((ev: { data: string | ArrayBuffer }) => void) | null = null;
  onclose: (() => void) | null = null;
  binaryType = '';
  constructor(_url: string) { FakeSocket.current = this; queueMicrotask(() => this.onopen?.()); }
  send(_s: string) {}
  close() { queueMicrotask(() => this.onclose?.()); }
  message(data: string | ArrayBuffer) { this.onmessage?.({ data }); }
}
function frame(): ArrayBuffer {
  const b = new ArrayBuffer(DAEMON_HEADER_BYTES + 2); const v = new DataView(b);
  v.setUint32(0, DAEMON_FRAME_MAGIC, true); v.setUint16(16, 1, true); v.setUint16(18, 1, true);
  v.setUint16(DAEMON_HEADER_BYTES, 2000, true); return b;
}
afterEach(() => { vi.unstubAllGlobals(); });
describe('daemon stream startup', () => {
  it('waits for both the start acknowledgement and a valid depth frame', async () => {
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const b = new DaemonBackend({ onFrame: vi.fn(), onState: vi.fn(), onDevice: vi.fn(), onTelemetry: vi.fn() });
    const promise = b.start({ width: 640, height: 480, fps: 30 });
    await new Promise(r => setTimeout(r, 0));
    FakeSocket.current.message(JSON.stringify({ type:'status', telemetry:{ started:true } }));
    expect(b.state).toBe('connecting');
    FakeSocket.current.message(frame()); await promise;
    expect(b.state).toBe('streaming'); b.stop();
  });
  it('exposes the server error instead of claiming success', async () => {
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const onState = vi.fn();
    const b = new DaemonBackend({ onFrame: vi.fn(), onState, onDevice: vi.fn(), onTelemetry: vi.fn() });
    const promise = b.start({ width: 640, height: 480, fps: 30 });
    await new Promise(r => setTimeout(r, 0));
    FakeSocket.current.message(JSON.stringify({ type:'error', message:'unsupported profile' }));
    await promise;
    expect(b.state).toBe('error'); expect(onState).toHaveBeenCalledWith('error', 'unsupported profile');
  });
});
