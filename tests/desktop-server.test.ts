import { afterEach, describe, expect, it } from 'vitest';
import { createRequire } from 'node:module';
import { createServer, type Server } from 'node:http';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { createHash } from 'node:crypto';
const require = createRequire(import.meta.url);
const { startLocalServer } = require('../desktop/local-server.cjs');

describe('Windows desktop local server', () => {
  let root = '', daemon: Server | undefined, app: { port: number; close: () => void } | undefined;
  afterEach(() => { app?.close(); daemon?.closeAllConnections(); daemon?.close(); if (root) rmSync(root, { recursive: true, force: true }); });
  it('serves the built UI, proxies HTTP and WebSocket, and rejects cross-origin access', async () => {
    root = mkdtempSync(path.join(tmpdir(), 'senseforge-desktop-'));
    writeFileSync(path.join(root, 'index.html'), '<h1>SenseForge</h1>');
    daemon = createServer((req, res) => { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify({ path: req.url })); });
    daemon.on('upgrade', (req, socket) => {
      expect(req.url).toBe('/ws');
      const accept = createHash('sha1').update(req.headers['sec-websocket-key'] + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
      socket.write(`HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ${accept}\r\n\r\n`);
      socket.write(Buffer.from([0x81, 2, 111, 107]));
      socket.on('error', () => {});
    });
    await new Promise<void>(resolve => daemon!.listen(0, '127.0.0.1', resolve));
    const port = (daemon.address() as { port: number }).port;
    app = await startLocalServer({ root, daemonPort: port });
    const base = `http://127.0.0.1:${app!.port}`;
    expect(await (await fetch(base + '/')).text()).toContain('SenseForge');
    expect(await (await fetch(base + '/daemon/api/health')).json()).toEqual({ path: '/api/health' });
    expect((await fetch(base + '/daemon/api/health', { headers: { Origin: 'http://evil.example' } })).status).toBe(403);
    expect((await fetch(base + '/%2e%2e%2fsecret')).status).toBe(403);
    const message = await new Promise<string>((resolve, reject) => {
      const ws = new WebSocket(base.replace('http:', 'ws:') + '/daemon/ws');
      ws.onmessage = event => { resolve(String(event.data)); ws.close(); };
      ws.onerror = () => reject(new Error('websocket proxy failed'));
    });
    expect(message).toBe('ok');
  });
});
