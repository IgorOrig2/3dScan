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
  v.setFloat32(24, 1, true); v.setFloat32(28, 1, true);
  v.setUint16(DAEMON_HEADER_BYTES, 2000, true); return b;
}
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });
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
  it('cancels an in-progress start immediately and ignores late frames', async () => {
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const onFrame = vi.fn(), onState = vi.fn();
    const b = new DaemonBackend({ onFrame, onState, onDevice: vi.fn(), onTelemetry: vi.fn() });
    const pending = b.start({ width: 640, height: 480, fps: 30 });
    const old = FakeSocket.current; b.stop(); await pending;
    old.message(JSON.stringify({ type: 'status', telemetry: { started: true } })); old.message(frame());
    await Promise.resolve();
    expect(onFrame).not.toHaveBeenCalled(); expect(b.state).not.toBe('streaming');
    expect(onState).not.toHaveBeenCalledWith('error', expect.anything());
  });
  it('reports a stalled stream after startup and ignores its late frames', async () => {
    vi.useFakeTimers(); vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const onFrame = vi.fn(), onState = vi.fn();
    const b = new DaemonBackend({ onFrame, onState, onDevice: vi.fn(), onTelemetry: vi.fn() });
    const pending = b.start({ width: 640, height: 480, fps: 30 });
    await vi.runAllTicks();
    FakeSocket.current.message(JSON.stringify({ type:'status', telemetry:{ started:true } }));
    FakeSocket.current.message(frame()); await pending;
    expect(b.state).toBe('streaming');
    await vi.advanceTimersByTimeAsync(10000);
    expect(b.state).toBe('error'); expect(onState).toHaveBeenCalledWith('error', expect.stringContaining('кадры глубины не поступают'));
    FakeSocket.current.message(frame()); expect(onFrame).toHaveBeenCalledTimes(1);
    b.dispose();
  });
  it('does not let an old socket disrupt a newer start', async () => {
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const b = new DaemonBackend({ onFrame: vi.fn(), onState: vi.fn(), onDevice: vi.fn(), onTelemetry: vi.fn() });
    const first = b.start({ width: 640, height: 480, fps: 30 });
    const old = FakeSocket.current;
    const second = b.start({ width: 640, height: 480, fps: 30 }); await first;
    await Promise.resolve(); old.onclose?.();
    FakeSocket.current.message(JSON.stringify({ type:'status', telemetry:{ started:true } }));
    FakeSocket.current.message(frame()); await second;
    expect(b.state).toBe('streaming'); b.stop();
  });

  it('does not accept malformed calibration as the first frame', async () => {
    vi.stubGlobal('WebSocket', FakeSocket);
    vi.stubGlobal('window', { location: { protocol: 'http:', host: 'localhost:5173' } });
    const onFrame = vi.fn();
    const b = new DaemonBackend({ onFrame, onState: vi.fn(), onDevice: vi.fn(), onTelemetry: vi.fn() });
    const pending = b.start({ width: 640, height: 480, fps: 30 });
    await Promise.resolve();
    FakeSocket.current.message(JSON.stringify({ type:'status', telemetry:{ started:true } }));
    const malformed = frame(); new DataView(malformed).setFloat32(24, NaN, true);
    FakeSocket.current.message(malformed);
    expect(onFrame).not.toHaveBeenCalled(); expect(b.state).toBe('connecting');
    FakeSocket.current.message(frame()); await pending;
    expect(b.state).toBe('streaming'); b.stop();
  });

});
