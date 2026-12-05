'use strict';
const http = require('node:http');
const net = require('node:net');
const fs = require('node:fs');
const path = require('node:path');

const mime = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.webmanifest': 'application/manifest+json', '.png': 'image/png', '.svg': 'image/svg+xml', '.woff2': 'font/woff2', '.ico': 'image/x-icon' };

/** Loopback-only static UI and local daemon proxy. The desktop shell owns this server. */
function startLocalServer({ root, daemonPort, port = 0 }) {
  root = path.resolve(root);
  const sockets = new Set();
  const server = http.createServer((req, res) => {
    if (!allowed(req, server)) { res.writeHead(403).end(); return; }
    let url;
    try { url = new URL(req.url, 'http://localhost'); } catch { res.writeHead(400).end(); return; }
    if (url.pathname.startsWith('/daemon/')) {
      const proxy = http.request({ hostname: '127.0.0.1', port: daemonPort, method: req.method, path: url.pathname.slice(7) + url.search, headers: { ...req.headers, host: `127.0.0.1:${daemonPort}` } }, response => {
        res.writeHead(response.statusCode || 502, response.headers); response.pipe(res);
      });
      proxy.on('error', () => { if (!res.headersSent) res.writeHead(502); res.end('Служба захвата недоступна'); });
      req.pipe(proxy); return;
    }
    if (req.method !== 'GET' && req.method !== 'HEAD') { res.writeHead(405).end(); return; }
    let name;
    try { name = decodeURIComponent(url.pathname); } catch { res.writeHead(400).end(); return; }
    const file = path.resolve(root, '.' + (name === '/' ? '/index.html' : name));
    if (!file.startsWith(root + path.sep)) { res.writeHead(403).end(); return; }
    fs.stat(file, (err, stat) => {
      if (err || !stat.isFile()) { res.writeHead(404).end(); return; }
      res.writeHead(200, { 'Content-Type': mime[path.extname(file).toLowerCase()] || 'application/octet-stream', 'Content-Length': stat.size, 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' });
      if (req.method === 'HEAD') { res.end(); return; }
      const stream = fs.createReadStream(file);
      stream.on('error', () => res.destroy()); stream.pipe(res);
    });
  });
  server.on('connection', socket => { sockets.add(socket); socket.on('close', () => sockets.delete(socket)); });
  server.on('upgrade', (req, socket, head) => {
    if (!allowed(req, server) || req.url !== '/daemon/ws') { socket.destroy(); return; }
    const upstream = net.connect(daemonPort, '127.0.0.1');
    upstream.on('error', () => socket.destroy()); socket.on('error', () => upstream.destroy());
    socket.on('close', () => upstream.destroy()); upstream.on('close', () => socket.destroy());
    upstream.on('connect', () => {
      const headers = { ...req.headers, host: `127.0.0.1:${daemonPort}` };
      const lines = Object.entries(headers).flatMap(([k, v]) => Array.isArray(v) ? v.map(item => `${k}: ${item}`) : [`${k}: ${v}`]);
      upstream.write(`GET /ws HTTP/1.1\r\n${lines.join('\r\n')}\r\n\r\n`);
      if (head.length) upstream.write(head);
      socket.pipe(upstream).pipe(socket);
    });
  });
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen(port, '127.0.0.1', () => {
      server.removeListener('error', reject);
      resolve({ server, port: server.address().port, close: () => { for (const socket of sockets) socket.destroy(); server.close(); } });
    });
  });
}
function allowed(req, server) {
  const address = server.address();
  if (!address || typeof address === 'string') return false;
  const origin = `http://127.0.0.1:${address.port}`;
  return req.headers.host === `127.0.0.1:${address.port}` &&
    (!req.headers.origin || req.headers.origin === origin) &&
    req.headers['sec-fetch-site'] !== 'cross-site';
}
module.exports = { startLocalServer };
