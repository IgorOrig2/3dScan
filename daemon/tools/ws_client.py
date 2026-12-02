#!/usr/bin/env python3
"""
Minimal SenseForge daemon client (stdlib only) — a quick way to check that the
daemon streams frames, from this PC or from another machine / the tablet:

    python3 daemon/tools/ws_client.py                       # 127.0.0.1:8765, 10 frames
    python3 daemon/tools/ws_client.py --url ws://192.168.1.20:8765/ws --frames 30 --size 640x480 --fps 30
    python3 daemon/tools/ws_client.py --dump frame.bin      # save one raw frame for inspection

Prints the decoded header of every frame and a depth summary.
"""

import argparse
import base64
import hashlib
import json
import os
import socket
import struct
import sys
import time
from urllib.parse import urlparse

MAGIC = 0x31304653
HEADER = struct.Struct("<IIQHHHHffff")
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def connect(url: str, timeout: float = 5.0):
    u = urlparse(url)
    host = u.hostname or "127.0.0.1"
    port = u.port or 8765
    path = u.path or "/ws"
    sock = socket.create_connection((host, port), timeout=timeout)
    key = base64.b64encode(os.urandom(16)).decode()
    sock.sendall((
        f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    ).encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise ConnectionError("closed during handshake")
        buf += chunk
    head = buf.split(b"\r\n\r\n", 1)[0].decode("latin-1")
    if "101" not in head.split("\r\n")[0]:
        raise ConnectionError(f"handshake failed: {head.splitlines()[0]}")
    expected = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
    if expected.lower() not in head.lower():
        raise ConnectionError("bad Sec-WebSocket-Accept")
    return sock, buf.split(b"\r\n\r\n", 1)[1]


def send_text(sock: socket.socket, obj: dict) -> None:
    payload = json.dumps(obj).encode()
    mask = os.urandom(4)
    n = len(payload)
    if n < 126:
        hdr = struct.pack(">BB", 0x81, 0x80 | n)
    else:
        hdr = struct.pack(">BBH", 0x81, 0x80 | 126, n)
    masked = bytes(payload[i] ^ mask[i % 4] for i in range(n))
    sock.sendall(hdr + mask + masked)


class Reader:
    def __init__(self, sock: socket.socket, pending: bytes = b"") -> None:
        self.sock = sock
        self.buf = pending

    def _need(self, n: int) -> bytes:
        while len(self.buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self.buf)))
            if not chunk:
                raise ConnectionError("socket closed")
            self.buf += chunk
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def frame(self):
        b = self._need(2)
        opcode = b[0] & 0x0F
        n = b[1] & 0x7F
        if n == 126:
            n = struct.unpack(">H", self._need(2))[0]
        elif n == 127:
            n = struct.unpack(">Q", self._need(8))[0]
        return opcode, self._need(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="ws://127.0.0.1:8765/ws")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--size", default=None, help="WxH to request, e.g. 320x240")
    ap.add_argument("--fps", type=int, default=None)
    ap.add_argument("--dump", help="save the last received frame (header+payload) to this file")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    sock, pending = connect(a.url)
    sock.settimeout(10)
    rd = Reader(sock, pending)
    cmd = {"type": "start"}
    if a.size:
        w, h = a.size.lower().split("x")
        cmd.update(width=int(w), height=int(h))
    if a.fps:
        cmd["fps"] = a.fps
    send_text(sock, cmd)
    t0 = time.time()
    got = 0
    last = b""
    try:
        while got < a.frames:
            op, payload = rd.frame()
            if op == 0x1:
                if not a.quiet:
                    print("text", payload.decode(errors="replace")[:200])
                continue
            if op == 0x8:
                print("server closed")
                break
            if op != 0x2:
                continue
            got += 1
            last = payload
            if len(payload) < HEADER.size:
                print("short frame", len(payload))
                continue
            magic, fid, ts, w, h, flags, _r, fx, fy, cx, cy = HEADER.unpack_from(payload, 0)
            if magic != MAGIC:
                print(f"bad magic {magic:#x}")
                continue
            depth = struct.unpack_from(f"<{w * h}H", payload, HEADER.size)
            valid = [d for d in depth if d]
            if not a.quiet or got == a.frames:
                mn = min(valid) * 0.25 if valid else 0
                mx = max(valid) * 0.25 if valid else 0
                mean = sum(valid) / len(valid) * 0.25 if valid else 0
                print(f"frame {fid} {w}x{h} flags={flags} K=({fx:.1f},{fy:.1f},{cx:.1f},{cy:.1f}) "
                      f"valid={len(valid)}/{len(depth)} depth mm: min={mn:.0f} mean={mean:.0f} max={mx:.0f} bytes={len(payload)}")
    except socket.timeout:
        print("timeout waiting for frames")
    finally:
        try:
            send_text(sock, {"type": "stop"})
        except Exception:
            pass
        sock.close()
    if a.dump and last:
        with open(a.dump, "wb") as f:
            f.write(last)
        print("saved", a.dump, len(last), "bytes")
    dt = time.time() - t0
    print(f"{got} frames in {dt:.2f}s ({got / dt if dt else 0:.1f} fps)")
    return 0 if got else 1


if __name__ == "__main__":
    sys.exit(main())
