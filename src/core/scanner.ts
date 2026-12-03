/**
 * SenseForge — scanner backends.
 *
 * The UI never talks to hardware directly. It talks to a `ScannerBackend`, of
 * which there are three:
 *
 *   simulator  – baked SDF bust, no hardware, always available (demo + CI)
 *   daemon     – WebSocket client for daemon/senseforge_daemon.py, which owns
 *                the real Sense 2 through experimental pyrealsense2 support on Windows
 *   webusb     – information only: enumerates USB and identifies the scanner.
 *                Browsers refuse to claim video-class interfaces, so real
 *                capture always goes through the daemon.
 *
 * Wire format for daemon frames (binary WebSocket message):
 *   u32 magic 0x31304653 ("SF01")
 *   u32 frameId
 *   u64 timestamp (ns)
 *   u16 width, u16 height
 *   u16 flags   bit0 = colour present, bit1 = intrinsics valid
 *   u16 reserved
 *   f32 fx, fy, cx, cy
 *   u16[width*height] depth, unit 0.25 mm, 0 = invalid
 *   u8[width*height*3] colour (optional, RGB)
 */

import type { DepthFrame, Intrinsics } from './reconstruction';

export const DAEMON_FRAME_MAGIC = 0x31304653;
export const DAEMON_HEADER_BYTES = 40;

export interface DeviceInfo {
  id: string;
  name: string;
  vendor?: string;
  product?: string;
  serial?: string;
  backend: 'simulator' | 'daemon' | 'webusb' | 'none';
  depthRange?: [number, number];
  usb?: { vendorId: number; productId: number };
}

export interface StreamConfig {
  width: number;
  height: number;
  fps: number;
}

export type BackendState = 'disconnected' | 'connecting' | 'ready' | 'streaming' | 'error';

export interface ScannerEvents {
  onFrame: (frame: DepthFrame) => void;
  onState: (state: BackendState, detail?: string) => void;
  onDevice: (device: DeviceInfo | null) => void;
  onTelemetry: (t: Record<string, number | string>) => void;
}

export abstract class ScannerBackend {
  abstract readonly kind: 'simulator' | 'daemon' | 'webusb';
  state: BackendState = 'disconnected';
  protected events: ScannerEvents;
  protected device: DeviceInfo | null = null;

  constructor(events: ScannerEvents) {
    this.events = events;
  }

  abstract connect(url?: string): Promise<DeviceInfo | null>;
  abstract start(cfg: StreamConfig): Promise<void>;
  abstract stop(): void;
  abstract dispose(): void;
  getDevice(): DeviceInfo | null { return this.device; }

  protected setState(s: BackendState, detail?: string): void {
    this.state = s;
    this.events.onState(s, detail);
  }
}

/* ------------------------------------------------------------------ */
/* Simulator                                                           */
/* ------------------------------------------------------------------ */

export class SimulatorBackend extends ScannerBackend {
  readonly kind = 'simulator' as const;
  private timer: ReturnType<typeof setInterval> | null = null;
  private theta = 0;
  private frameId = 0;
  private t0 = 0;
  private speed = 0.32; // rad/s
  rotating = true;
  noise = 0.0009;
  dropouts = true;

  constructor(events: ScannerEvents) {
    super(events);
    this.device = {
      id: 'sim',
      name: 'Sense 2 · Simulator',
      backend: 'simulator',
      vendor: 'SenseForge',
      product: 'Synthetic bust (SDF)',
      depthRange: [0.35, 3.0],
    };
  }

  async connect(): Promise<DeviceInfo | null> {
    this.setState('ready');
    this.events.onDevice(this.device);
    return this.device;
  }

  async start(cfg: StreamConfig): Promise<void> {
    this.stop();
    this.setState('streaming');
    this.t0 = performance.now();
    const K: Intrinsics = {
      fx: (cfg.width / 2) / Math.tan((87 * Math.PI) / 360),
      fy: (cfg.height / 2) / Math.tan((87 * Math.PI * (cfg.height / cfg.width)) / 360),
      cx: (cfg.width - 1) / 2,
      cy: (cfg.height - 1) / 2,
      width: cfg.width,
      height: cfg.height,
    };
    const interval = Math.max(33, Math.round(1000 / Math.max(1, cfg.fps)));
    this.timer = setInterval(() => {
      if (this.rotating) this.theta += (this.speed * interval) / 1000;
      const frame = simulateFrameSafe({ theta: this.theta, intrinsics: K, frameId: this.frameId, seed: 9137 });
      this.frameId++;
      const now = performance.now();
      this.events.onFrame(frame);
      this.events.onTelemetry({
        fps: Math.round(1000 / Math.max(1, interval)),
        theta: +((this.theta * 180) / Math.PI).toFixed(1),
        frames: this.frameId,
        elapsed: +((now - this.t0) / 1000).toFixed(1),
      });
    }, interval);
  }

  setRotation(on: boolean): void { this.rotating = on; }
  setSpeed(radPerSec: number): void { this.speed = radPerSec; }

  stop(): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (this.state === 'streaming') this.setState('ready');
  }

  dispose(): void {
    this.stop();
    this.setState('disconnected');
  }
}

// Imported lazily so the heavy simulator never blocks first paint.
import { simulateFrame as simulateFrameSafe } from './simulator';

/* ------------------------------------------------------------------ */
/* Daemon (real hardware)                                              */
/* ------------------------------------------------------------------ */

export class DaemonBackend extends ScannerBackend {
  readonly kind = 'daemon' as const;
  private ws: WebSocket | null = null;
  private url = '';
  private cfg: StreamConfig = { width: 320, height: 240, fps: 15 };
  private frameBytes = 0;
  private frames = 0;
  private t0 = 0;

  async connect(url?: string): Promise<DeviceInfo | null> {
    const target = url || daemonUrlFromLocation();
    this.url = target;
    this.setState('connecting', target);
    try {
      const res = await fetch(httpApiBase(target) + '/api/devices', { signal: AbortSignal.timeout(2500) });
      const devices = (await res.json()) as DeviceInfo[];
      // A stopped daemon has no open device, but start must be allowed to retry.
      this.device = devices[0] ?? { id: 'daemon-idle', name: 'Служба · сканер не открыт', backend: 'daemon' };
      this.events.onDevice(this.device);
      this.setState('ready');
      return this.device;
    } catch {
      this.setState('error', `Daemon unreachable at ${target}`);
      return null;
    }
  }

  private openSocket(): Promise<WebSocket> {
    return new Promise((resolve, reject) => {
      const ws = new WebSocket(wsUrlFromHttp(this.url));
      ws.binaryType = 'arraybuffer';
      const to = setTimeout(() => { try { ws.close(); } catch { /* noop */ } reject(new Error('timeout')); }, 5000);
      ws.onopen = () => { clearTimeout(to); resolve(ws); };
      ws.onerror = () => { clearTimeout(to); reject(new Error('socket error')); };
    });
  }

  async start(cfg: StreamConfig): Promise<void> {
    this.stop();
    this.cfg = cfg;
    this.setState('connecting');
    let ws: WebSocket;
    try {
      ws = await this.openSocket();
    } catch (e) {
      this.setState('error', `Cannot open stream: ${(e as Error).message}`);
      return;
    }
    this.ws = ws;
    this.frames = 0;
    this.frameBytes = 0;
    this.t0 = performance.now();
    // A WebSocket opening is not a successful camera start. Wait for the
    // daemon's explicit acknowledgement AND an actual valid depth frame.
    return new Promise<void>((resolve) => {
      let settled = false, started = false, gotFrame = false;
      const timer = setTimeout(() => fail('Нет кадров глубины за 20 секунд. Проверьте USB 3, режим камеры и окно службы.'), 20000);
      const fail = (message: string) => {
        if (settled) { this.setState('error', message); return; }
        settled = true;
        clearTimeout(timer);
        this.setState('error', message);
        this.stop();
        resolve();
      };
      const ready = () => {
        if (!settled && started && gotFrame) {
          settled = true;
          clearTimeout(timer);
          this.setState('streaming');
          resolve();
        }
      };
      ws.onmessage = (ev) => {
        if (typeof ev.data === 'string') {
          try {
            const msg = JSON.parse(ev.data);
            if (msg.type === 'error') { fail(String(msg.message || 'Ошибка службы захвата')); return; }
            if (msg.type === 'status') {
              if (msg.telemetry?.started === true) { started = true; ready(); }
              this.events.onTelemetry(msg.telemetry ?? {});
            }
          } catch { /* ignore malformed status */ }
          return;
        }
        const frame = decodeDaemonFrame(ev.data as ArrayBuffer);
        if (!frame) return;
        gotFrame = true;
        ready();
        this.frames++;
        this.frameBytes += (ev.data as ArrayBuffer).byteLength;
        const el = (performance.now() - this.t0) / 1000;
        this.events.onFrame(frame);
        this.events.onTelemetry({ frames: this.frames, fps: +(this.frames / Math.max(el, 0.001)).toFixed(1),
          throughput: `${((this.frameBytes / Math.max(el, 0.001)) / 1048576).toFixed(2)} MB/s` });
      };
      ws.onclose = () => {
        if (this.ws !== ws) return;
        this.ws = null;
        if (!settled) fail('Соединение со службой прервано до получения кадра.');
        else if (this.state === 'streaming') this.setState('error', 'Поток прерван. Проверьте окно службы захвата.');
      };
      try { ws.send(JSON.stringify({ type: 'start', width: cfg.width, height: cfg.height, fps: cfg.fps })); }
      catch { fail('Не удалось отправить команду запуска службе.'); }
    });
  }

  setExposure(v: number): void {
    this.ws?.send(JSON.stringify({ type: 'set', exposure: v }));
  }
  setLaser(on: boolean): void {
    this.ws?.send(JSON.stringify({ type: 'set', laser: on }));
  }

  stop(): void {
    if (this.ws) {
      try { this.ws.send(JSON.stringify({ type: 'stop' })); } catch { /* noop */ }
      try { this.ws.close(); } catch { /* noop */ }
      this.ws = null;
    }
    if (this.state === 'streaming') this.setState('ready');
  }

  dispose(): void {
    this.stop();
    this.setState('disconnected');
  }
}

export function decodeDaemonFrame(buf: ArrayBuffer): DepthFrame | null {
  if (buf.byteLength < DAEMON_HEADER_BYTES) return null;
  const dv = new DataView(buf);
  if (dv.getUint32(0, true) !== DAEMON_FRAME_MAGIC) return null;
  const frameId = dv.getUint32(4, true);
  const timestamp = Number(dv.getBigUint64(8, true));
  const width = dv.getUint16(16, true);
  const height = dv.getUint16(18, true);
  const flags = dv.getUint16(20, true);
  const fx = dv.getFloat32(24, true);
  const fy = dv.getFloat32(28, true);
  const cx = dv.getFloat32(32, true);
  const cy = dv.getFloat32(36, true);

  const depthCount = width * height;
  const depthBytes = depthCount * 2;
  if (buf.byteLength < DAEMON_HEADER_BYTES + depthBytes) return null;

  const depth = new Float32Array(depthCount);
  const base = DAEMON_HEADER_BYTES;
  for (let i = 0; i < depthCount; i++) {
    const raw = dv.getUint16(base + i * 2, true);
    depth[i] = raw === 0 ? 0 : raw * 0.00025; // 0.25 mm units -> metres
  }
  let color: Uint8ClampedArray | undefined;
  if (flags & 1) {
    const cb = base + depthBytes;
    if (buf.byteLength >= cb + depthCount * 3) {
      color = new Uint8ClampedArray(depthCount * 3);
      color.set(new Uint8Array(buf, cb, depthCount * 3));
    }
  }
  return {
    width, height, depth, color,
    intrinsics: { fx, fy, cx, cy, width, height },
    timestamp: timestamp / 1e6,
    frameId,
  };
}

/* ------------------------------------------------------------------ */
/* WebUSB probe (identification only)                                  */
/* ------------------------------------------------------------------ */

/** Minimal structural description of navigator.usb — lib.dom does not ship it. */
interface USBDeviceLike {
  vendorId: number;
  productId: number;
  productName?: string;
  manufacturerName?: string;
  serialNumber?: string;
}

export async function probeWebUSB(): Promise<DeviceInfo[]> {
  const nav = navigator as Navigator & {
    usb?: { requestDevice(o: object): Promise<USBDeviceLike>; getDevices(): Promise<USBDeviceLike[]> };
  };
  if (!nav.usb) return [];
  let devices: USBDeviceLike[] = [];
  try {
    devices = await nav.usb.getDevices();
  } catch {
    return [];
  }
  return devices
    .filter((d) => d.vendorId !== 0)
    .map((d) => ({
      id: `usb-${d.vendorId.toString(16)}-${d.productId.toString(16)}`,
      name: d.productName ?? `USB ${d.vendorId.toString(16).padStart(4, '0')}:${d.productId.toString(16).padStart(4, '0')}`,
      vendor: d.manufacturerName,
      product: d.productName,
      serial: d.serialNumber,
      backend: 'webusb' as const,
      usb: { vendorId: d.vendorId, productId: d.productId },
    }));
}

/* ------------------------------------------------------------------ */
/* URL helpers                                                         */
/* ------------------------------------------------------------------ */

/**
 * The browser must never dial 127.0.0.1 for the daemon (that address is the
 * user's own machine only when the app itself runs there). In the bundled
 * desktop build the page and the daemon share an origin, so we derive the
 * daemon base from window.location. For a remote host (for development
 * driving a PC) the user supplies ws://host:8765 explicitly.
 */
export function daemonUrlFromLocation(): string {
  const params = new URLSearchParams(window.location.search);
  const explicit = params.get('daemon');
  if (explicit) return explicit.replace(/\/$/, '');
  if (window.location.port === '5173' || window.location.port === '4173') return '';
  return `${window.location.protocol}//${window.location.hostname}:8765`;
}

function httpApiBase(url: string): string {
  if (!url) return '/daemon';
  return url.replace(/^ws/, 'http');
}

function wsUrlFromHttp(url: string): string {
  if (!url) return `${window.location.protocol === 'https:' ? 'wss' : 'ws'}://${window.location.host}/daemon/ws`;
  return `${url.replace(/^http/, 'ws')}/ws`;
}
