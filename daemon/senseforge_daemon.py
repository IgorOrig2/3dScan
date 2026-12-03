#!/usr/bin/env python3
"""
SenseForge experimental capture daemon for Windows 10/11.

    python daemon/senseforge_daemon.py --backend realsense
    python daemon/senseforge_daemon.py --synthetic
    python daemon/senseforge_daemon.py --backend replay --replay scan.raw

Physical Sense 2 compatibility with pyrealsense2 is not yet verified.

Wire protocol (little-endian), mirrored by src/core/scanner.ts:
  HTTP  GET /api/devices        -> DeviceInfo[] JSON
        GET /api/health         -> {ok, backend, frames, uptime}
        GET /                   -> tiny status page
  WS    /ws   client -> server  text  {"type":"start","width":320,"height":240,"fps":15}
                                   text  {"type":"stop"}
                                   text  {"type":"set","exposure":..,"laser":true}
               server -> client  text  {"type":"status","telemetry":{...}}  (1 Hz)
                                   text  {"type":"error","message":"..."}
                                   binary frame:
                                     u32 magic 0x31304653 "SF01"
                                     u32 frameId
                                     u64 timestamp (ns, monotonic-ish)
                                     u16 width, u16 height
                                     u16 flags (bit0 = RGB follows, bit1 = intrinsics valid)
                                     u16 reserved
                                     f32 fx, fy, cx, cy          (pixels)
                                     u16[width*height] depth     (0.25 mm units, 0 = invalid)
                                     u8[width*height*3] RGB      (optional)

Capture backends: realsense (experimental), synthetic, replay.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
import traceback
from http import HTTPStatus
from typing import Any, Optional

MAGIC = 0x31304653
HEADER = struct.Struct("<IIQHHHHffff")
DEPTH_UNIT_M = 0.00025  # metres per LSB of the u16 depth payload

WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------

def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def now_ns() -> int:
    return time.monotonic_ns()


class DaemonError(Exception):
    pass


def to_depth_u16(depth_m: Any) -> bytes:
    """metres (float) -> packed u16 in 0.25 mm units, clipped, 0 = invalid."""
    try:
        import numpy as np  # type: ignore
        arr = np.asarray(depth_m, dtype=np.float32)
        raw = np.where(arr > 0, np.clip(np.rint(arr / DEPTH_UNIT_M), 1, 65535), 0).astype("<u2")
        return raw.tobytes()
    except ImportError:
        pass
    out = array_H()
    for v in depth_m:
        if v is None or v <= 0 or v != v:  # None / invalid / NaN
            out.append(0)
            continue
        q = int(round(v / DEPTH_UNIT_M))
        out.append(q if 1 <= q <= 65535 else 0)
    return out.tobytes()


def array_H():
    from array import array
    return array("H")


def scale_u16_mm(buf: bytes, shift: int = 2) -> bytes:
    """u16 millimetres -> u16 quarter-millimetres (<<2) without numpy."""
    try:
        import numpy as np  # type: ignore
        a = np.frombuffer(buf, dtype="<u2")
        return np.where(a > 0, np.minimum(a.astype(np.uint32) << shift, 65535), 0).astype("<u2").tobytes()
    except ImportError:
        pass
    from array import array
    src = array("H"); src.frombytes(buf)
    if sys.byteorder != "little":
        src.byteswap()
    out = array("H", [((v << shift) if v and (v << shift) < 65536 else 0) for v in src])
    if sys.byteorder != "little":
        out.byteswap()
    return out.tobytes()


class Intrinsics:
    __slots__ = ("fx", "fy", "cx", "cy")

    def __init__(self, fx: float, fy: float, cx: float, cy: float) -> None:
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.fx, self.fy, self.cx, self.cy)


class Frame:
    __slots__ = ("depth_m", "rgb", "intrinsics", "timestamp")

    def __init__(self, depth_m: Any, rgb: Optional[bytes], intrinsics: Intrinsics) -> None:
        self.depth_m = depth_m
        self.rgb = rgb
        self.intrinsics = intrinsics
        self.timestamp = now_ns()


# ----------------------------------------------------------------------------
# backends
# ----------------------------------------------------------------------------

class Backend:
    name = "base"

    def __init__(self, width: int, height: int, fps: int, color: bool) -> None:
        self.width, self.height, self.fps, self.want_color = width, height, fps, color

    def open(self) -> None: ...
    def read(self) -> Optional[Frame]: ...
    def close(self) -> None: ...
    def describe(self) -> dict[str, Any]:
        return {"backend": self.name}


class SyntheticBackend(Backend):
    """Procedural scene: a sphere sweeping across a sloped plane. For testing
    the daemon, proxy and app without hardware."""

    name = "synthetic"

    def __init__(self, width: int, height: int, fps: int, color: bool) -> None:
        super().__init__(width, height, fps, color)
        self.t0 = now_ns()
        self.intrinsics = Intrinsics(width * 0.9, height * 0.9, (width - 1) / 2, (height - 1) / 2)

    def read(self) -> Optional[Frame]:
        t = (now_ns() - self.t0) / 1e9
        try:
            import numpy as np  # type: ignore
            K = self.intrinsics
            xs = (np.arange(self.width) - K.cx) / K.fx
            ys = (np.arange(self.height) - K.cy) / K.fy
            X, Y = np.meshgrid(xs, ys)
            # plane at 0.9 m tilted away, sphere orbiting in front
            plane = 0.9 / (1.0 + 0.35 * Y)
            cx = 0.12 * np.sin(0.5 * t); cy = -0.02 + 0.06 * np.sin(0.9 * t); cz = 0.55
            r = 0.11
            a = X * X + Y * Y + 1.0
            b = -2.0 * (X * cx + Y * cy + cz)
            c = cx * cx + cy * cy + cz * cz - r * r
            disc = b * b - 4 * a * c
            hit = disc > 0
            tSphere = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a), np.inf)
            depth = np.minimum(plane, tSphere)
            depth += np.random.default_rng(0).normal(0, 0.0008, depth.shape)
            rgb = None
            if self.want_color:
                shade = np.clip(0.35 + 0.65 * (1.0 - (depth - depth.min()) / (np.ptp(depth) + 1e-6)), 0, 1)
                img = np.stack([shade, shade * 0.85, 1.0 - shade], axis=-1)
                rgb = (img * 255).astype(np.uint8).tobytes()
            return Frame(depth, rgb, self.intrinsics)
        except ImportError:
            depth = []
            K = self.intrinsics
            for v in range(self.height):
                y = (v - K.cy) / K.fy
                for u in range(self.width):
                    x = (u - K.cx) / K.fx
                    depth.append(0.9 / (1.0 + 0.35 * y) if y > -0.99 else 0.0)
            return Frame(depth, None, self.intrinsics)


class ReplayBackend(Backend):
    """Loops over a raw dump of u16 depth frames (little-endian, millimetres)."""

    name = "replay"

    def __init__(self, width: int, height: int, fps: int, color: bool, path: str) -> None:
        super().__init__(width, height, fps, color)
        self.path = path
        self.fh = None
        self.frame_bytes = width * height * 2
        self.intrinsics = Intrinsics(width * 0.9, height * 0.9, (width - 1) / 2, (height - 1) / 2)
        self._raw = b""

    def open(self) -> None:
        self.fh = open(self.path, "rb")

    def read(self) -> Optional[Frame]:
        assert self.fh is not None
        buf = self.fh.read(self.frame_bytes)
        if len(buf) < self.frame_bytes:
            self.fh.seek(0)
            buf = self.fh.read(self.frame_bytes)
            if len(buf) < self.frame_bytes:
                return None
        self._raw = scale_u16_mm(buf, shift=2)
        try:
            import numpy as np  # type: ignore
            depth = np.frombuffer(self._raw, dtype="<u2").astype(np.float32) * DEPTH_UNIT_M
        except ImportError:
            from array import array
            a = array("H"); a.frombytes(self._raw)
            depth = [v * DEPTH_UNIT_M for v in a]
        return Frame(depth, None, self.intrinsics)

    def close(self) -> None:
        if self.fh:
            self.fh.close()


class RealSenseBackend(Backend):
    """librealsense2 through pyrealsense2. The Sense 2 is enumerated as an
    Intel SR300-class device once the RealSense driver stack is installed."""

    name = "realsense"

    def __init__(self, width: int, height: int, fps: int, color: bool, serial: Optional[str] = None) -> None:
        super().__init__(width, height, fps, color)
        self.serial = serial
        self.pipe = None
        self.profile = None
        self.device_info: dict[str, Any] = {}
        self.intrinsics: Optional[Intrinsics] = None

    def open(self) -> None:
        try:
            import pyrealsense2 as rs  # type: ignore
        except ImportError as e:
            raise DaemonError(
                "pyrealsense2 is not installed. On Windows install a compatible pyrealsense2 and numpy in the SenseForge Python environment."
            ) from e
        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if self.serial:
            cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        if self.want_color:
            # SR300 colour runs at its own rate; 30 fps 640x480 is the safe default
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30 if self.fps > 30 else self.fps)
        try:
            self.profile = self.pipe.start(cfg)
        except Exception as e:  # librealsense raises RuntimeError with a useful message
            raise DaemonError(f"RealSense pipeline failed to start: {e}") from e
        dev = self.profile.get_device()
        self.device_info = {
            "name": dev.get_info(rs.camera_info.name) if dev.supports(rs.camera_info.name) else "RealSense",
            "serial": dev.get_info(rs.camera_info.serial_number) if dev.supports(rs.camera_info.serial_number) else "",
            "firmware": dev.get_info(rs.camera_info.firmware_version) if dev.supports(rs.camera_info.firmware_version) else "",
            "usb": dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "",
        }
        dprofile = self.profile.get_stream(rs.stream.depth).as_video_stream_profile()
        intr = dprofile.get_intrinsics()
        self.intrinsics = Intrinsics(intr.fx, intr.fy, intr.ppx, intr.ppy)
        if self.want_color:
            self.align = rs.align(rs.stream.depth)
        else:
            self.align = None
        # depth is in millimetres (z16) for RealSense devices
        self.depth_scale = self.profile.get_device().first_depth_sensor().get_depth_scale()
        log(f"RealSense: {self.device_info['name']} ({self.device_info['serial']}) fw={self.device_info['firmware']} "
            f"depth scale={self.depth_scale} intrinsics fx={intr.fx:.1f} fy={intr.fy:.1f} cx={intr.ppx:.1f} cy={intr.ppy:.1f}")

    def read(self) -> Optional[Frame]:
        rs = self.rs
        assert self.pipe is not None and self.intrinsics is not None
        try:
            frames = self.pipe.wait_for_frames(timeout_ms=2000)
        except Exception:
            return None
        if self.align is not None:
            frames = self.align.process(frames)
        depth_frame = frames.get_depth_frame()
        if not depth_frame:
            return None
        import numpy as np  # pyrealsense2 depends on numpy
        z = np.asanyarray(depth_frame.get_data()).astype(np.float32) * float(self.depth_scale)
        rgb = None
        if self.want_color:
            color_frame = frames.get_color_frame()
            if color_frame:
                rgb = np.asanyarray(color_frame.get_data()).tobytes()
        return Frame(z, rgb, self.intrinsics)

    def set_options(self, exposure: Optional[float] = None, laser: Optional[bool] = None) -> None:
        rs = self.rs
        assert self.profile is not None
        sensor = self.profile.get_device().first_depth_sensor()
        if exposure is not None:
            if not sensor.supports(rs.option.exposure):
                raise DaemonError("depth exposure is not supported by this device")
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 0.0)
            sensor.set_option(rs.option.exposure, float(exposure))
        if laser is not None:
            if sensor.supports(rs.option.emitter_enabled):
                sensor.set_option(rs.option.emitter_enabled, 1.0 if laser else 0.0)
            elif sensor.supports(rs.option.laser_power):
                limits = sensor.get_option_range(rs.option.laser_power)
                sensor.set_option(rs.option.laser_power, limits.max if laser else limits.min)
            else:
                raise DaemonError("emitter control is not supported by this device")

    def close(self) -> None:
        try:
            if self.pipe is not None:
                self.pipe.stop()
        except Exception:
            pass
        self.pipe = None

    def describe(self) -> dict[str, Any]:
        d = super().describe()
        d.update(self.device_info)
        return d


# ----------------------------------------------------------------------------
# capture thread
# ----------------------------------------------------------------------------

class Capture:
    """Runs the backend in a thread and hands frames to the WebSocket clients."""

    def __init__(self) -> None:
        self.backend: Optional[Backend] = None
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.transition_lock = threading.RLock()
        self.clients: set["Client"] = set()
        self.frames_total = 0
        self.fps_measured = 0.0
        self.last_error: Optional[str] = None
        self.started_at = time.time()
        self._stop = threading.Event()

    def start(self, backend: Backend) -> None:
        with self.transition_lock:
            with self.lock:
                if self.backend is not None:
                    return
                try:
                    backend.open()
                except Exception:
                    backend.close()
                    raise
                self.backend = backend
                self._stop.clear()
                self.last_error = None
                self.thread = threading.Thread(target=self._run, name="capture", daemon=True)
                self.thread.start()

    def stop(self) -> None:
        # Never stop the native pipeline while its thread is inside read().
        # RealSense wait_for_frames is bounded at 2 seconds; joining first avoids
        # calling pipe.stop concurrently with a native frame acquisition.
        with self.transition_lock:
            self._stop.set()
            thread = self.thread
            if thread and thread is not threading.current_thread():
                thread.join(timeout=4)
                if thread.is_alive():
                    raise DaemonError("Capture thread did not stop; restart the SenseForge capture service.")
            with self.lock:
                be = self.backend
                self.backend = None
                self.thread = None
            if be is not None:
                be.close()

    def _run(self) -> None:
        be = self.backend
        assert be is not None
        period = 1.0 / max(1, be.fps)
        n = 0
        t_fps = time.monotonic()
        while not self._stop.is_set() and self.backend is be:
            t0 = time.monotonic()
            try:
                frame = be.read()
            except DaemonError as e:
                self.last_error = str(e)
                self.broadcast_text({"type": "error", "message": str(e)})
                break
            except Exception as e:  # keep going, but tell the clients
                self.last_error = f"{type(e).__name__}: {e}"
                self.broadcast_text({"type": "error", "message": self.last_error})
                time.sleep(0.2)
                continue
            if self._stop.is_set() or self.backend is not be:
                break
            if frame is None:
                time.sleep(0.005)
                continue
            self.frames_total += 1
            n += 1
            if time.monotonic() - t_fps >= 1.0:
                self.fps_measured = n / (time.monotonic() - t_fps)
                n = 0
                t_fps = time.monotonic()
            payload = self.pack(be, frame)
            with self.lock:
                clients = list(self.clients)
            for c in clients:
                c.send_frame(payload)
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                time.sleep(dt)

    def pack(self, be: Backend, frame: Frame) -> bytes:
        depth = to_depth_u16(frame.depth_m)
        flags = 0
        if frame.rgb is not None:
            flags |= 1
        if frame.intrinsics is not None:
            flags |= 2
        hdr = HEADER.pack(MAGIC, self.frames_total & 0xFFFFFFFF, frame.timestamp,
                          be.width, be.height, flags, 0, *frame.intrinsics.as_tuple())
        return hdr + depth + (frame.rgb or b"")

    def broadcast_text(self, msg: dict[str, Any]) -> None:
        data = json.dumps(msg, separators=(",", ":"))
        with self.lock:
            clients = list(self.clients)
        for c in clients:
            c.send_text(data)

    def status(self) -> dict[str, Any]:
        be = self.backend
        return {
            "type": "status",
            "telemetry": {
                "frames": self.frames_total,
                "fps": round(self.fps_measured, 1),
                "uptime": round(time.time() - self.started_at, 1),
                "backend": be.name if be else None,
                "device": be.describe() if be else None,
                "width": be.width if be else 0,
                "height": be.height if be else 0,
                "error": self.last_error,
            },
        }

    def handle_command(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Returns a reply (or None). 'start' (re)configures the backend."""
        t = msg.get("type")
        if t == "start":
            w = int(msg.get("width") or 320); h = int(msg.get("height") or 240); f = int(msg.get("fps") or 15)
            return self.restart(w, h, f)
        if t == "stop":
            self.stop()
            return {"type": "status", "telemetry": {"stopped": True}}
        if t == "set":
            be = self.backend
            if isinstance(be, RealSenseBackend):
                try:
                    be.set_options(msg.get("exposure"), msg.get("laser"))
                except Exception as e:
                    return {"type": "error", "message": f"set failed: {e}"}
            return None
        return {"type": "error", "message": f"unknown command {t!r}"}

    def restart(self, width: int, height: int, fps: int) -> dict[str, Any]:
        """(Re)start the capture with a new stream configuration."""
        global ARGS
        try:
            with self.transition_lock:
                self.stop()
                be = make_backend(ARGS, width, height, fps)
                self.start(be)
            log(f"stream {width}x{height}@{fps} via {be.name}")
            return {"type": "status", "telemetry": {"started": True, "backend": be.name,
                                                     "width": width, "height": height, "fps": fps}}
        except Exception as e:
            log(f"ERROR: {e}")
            return {"type": "error", "message": str(e)}


# ----------------------------------------------------------------------------
# WebSocket server (RFC 6455, stdlib only)
# ----------------------------------------------------------------------------

class Client(threading.Thread):
    def __init__(self, sock: socket.socket, addr: Any, capture: Capture) -> None:
        super().__init__(daemon=True)
        self.sock = sock
        self.addr = addr
        self.capture = capture
        self.outq: "queue.Queue[Optional[bytes]]" = queue.Queue(maxsize=4)
        self.alive = True
        self.send_lock = threading.Lock()

    # -- framing ---------------------------------------------------------
    def _recv_exact(self, n: int) -> Optional[bytes]:
        chunks = []
        got = 0
        while got < n:
            try:
                chunk = self.sock.recv(min(n - got, 65536))
            except (socket.timeout, OSError):
                return None
            if not chunk:
                return None
            chunks.append(chunk)
            got += len(chunk)
        return b"".join(chunks)

    def _read_frame(self) -> Optional[tuple[int, bytes]]:
        hdr = self._recv_exact(2)
        if hdr is None:
            return None
        b0, b1 = hdr[0], hdr[1]
        fin = b0 & 0x80
        opcode = b0 & 0x0F
        masked = b1 & 0x80
        length = b1 & 0x7F
        if length == 126:
            ext = self._recv_exact(2)
            if ext is None:
                return None
            length = struct.unpack(">H", ext)[0]
        elif length == 127:
            ext = self._recv_exact(8)
            if ext is None:
                return None
            length = struct.unpack(">Q", ext)[0]
        if length > 16 * 1024 * 1024:
            return None
        mask = b""
        if masked:
            mask = self._recv_exact(4) or b""
            if len(mask) != 4:
                return None
        payload = self._recv_exact(length) or b""
        if len(payload) != length:
            return None
        if masked:
            payload = bytes(payload[i] ^ mask[i % 4] for i in range(length))
        return (opcode if fin else -(opcode + 1)), payload

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        n = len(payload)
        if n < 126:
            hdr = struct.pack(">BB", 0x80 | opcode, n)
        elif n < 65536:
            hdr = struct.pack(">BBH", 0x80 | opcode, 126, n)
        else:
            hdr = struct.pack(">BBQ", 0x80 | opcode, 127, n)
        with self.send_lock:
            self.sock.sendall(hdr + payload)

    # -- API -------------------------------------------------------------
    def send_text(self, text: str) -> None:
        try:
            self._send_frame(0x1, text.encode("utf-8"))
        except OSError:
            self.alive = False

    def send_frame(self, payload: bytes) -> None:
        """Queue a binary frame; drop it if the consumer lags (real-time matters more)."""
        if not self.alive:
            return
        try:
            self.outq.put_nowait(payload)
        except queue.Full:
            try:
                self.outq.get_nowait()
                self.outq.put_nowait(payload)
            except queue.Empty:
                pass

    def run(self) -> None:
        self.sock.settimeout(None)
        self.capture.lock.acquire()
        self.capture.clients.add(self)
        self.capture.lock.release()
        log(f"client {self.addr[0]}:{self.addr[1]} connected")
        sender = threading.Thread(target=self._sender, daemon=True)
        sender.start()
        try:
            self.send_text(json.dumps(self.capture.status(), separators=(",", ":")))
            buffer = b""
            while self.alive:
                got = self._read_frame()
                if got is None:
                    break
                opcode, payload = got  # negative = not the final fragment
                if opcode == 0x8:
                    break
                if opcode == 0x9:
                    self._send_frame(0xA, payload)
                    continue
                kind = opcode if opcode >= 0 else -opcode - 1
                if kind == 0x1:
                    buffer = payload
                elif kind == 0x0:
                    buffer += payload
                else:
                    continue
                if opcode < 0:
                    continue
                self._handle_text(buffer.decode("utf-8", errors="replace"))
                buffer = b""
        except Exception:
            traceback.print_exc()
        finally:
            self.alive = False
            with self.capture.lock:
                self.capture.clients.discard(self)
            try:
                self._send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            log(f"client {self.addr[0]}:{self.addr[1]} disconnected")

    def _sender(self) -> None:
        while self.alive:
            try:
                payload = self.outq.get(timeout=0.5)
            except queue.Empty:
                continue
            if payload is None:
                break
            try:
                self._send_frame(0x2, payload)
            except OSError:
                self.alive = False
                break

    def _handle_text(self, text: str) -> None:
        try:
            msg = json.loads(text)
        except json.JSONDecodeError:
            self.send_text(json.dumps({"type": "error", "message": "bad json"}))
            return
        log(f"<- {text[:120]}")
        reply = self.capture.handle_command(msg)
        if reply is not None:
            self.send_text(json.dumps(reply, separators=(",", ":")))


class HTTPServer:
    def __init__(self, host: str, port: int, capture: Capture) -> None:
        self.capture = capture
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(16)
        self.host, self.port = host, port

    def serve_forever(self) -> None:
        log(f"SenseForge daemon listening on http://{self.host}:{self.port}  (ws://{self.host}:{self.port}/ws)")
        while True:
            try:
                conn, addr = self.sock.accept()
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn, addr), daemon=True).start()

    def _read_request(self, conn: socket.socket) -> tuple[str, str, dict[str, str]]:
        conn.settimeout(5)
        data = b""
        while b"\r\n\r\n" not in data and len(data) < 65536:
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
        head = data.split(b"\r\n\r\n", 1)[0].decode("latin-1")
        lines = head.split("\r\n")
        method, path, _ = (lines[0].split(" ") + ["", "", ""])[:3] if lines else ("GET", "/", "")
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return method, path, headers

    def _respond(self, conn: socket.socket, status: HTTPStatus, body: bytes, ctype: str = "application/json") -> None:
        conn.sendall((
            f"HTTP/1.1 {status.value} {status.phrase}\r\n"
            f"Content-Type: {ctype}\r\nContent-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii") + body)

    def _handle(self, conn: socket.socket, addr: Any) -> None:
        handed_over = False
        try:
            method, path, headers = self._read_request(conn)
            if headers.get("upgrade", "").lower() == "websocket" and path.split("?")[0] == "/ws":
                handed_over = True  # the Client thread owns the socket from here on
                self._upgrade(conn, headers)
                return
            route = path.split("?")[0]
            if method == "OPTIONS":
                conn.sendall(b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\n"
                             b"Access-Control-Allow-Methods: GET, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n"
                             b"Content-Length: 0\r\n\r\n")
                return
            if route == "/api/devices":
                self._respond(conn, HTTPStatus.OK, json.dumps(self.devices()).encode("utf-8"))
            elif route == "/api/health":
                st = self.capture.status()["telemetry"]
                self._respond(conn, HTTPStatus.OK, json.dumps({"ok": True, **st}).encode("utf-8"))
            elif route == "/" or route == "/index.html":
                self._respond(conn, HTTPStatus.OK, self.page().encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._respond(conn, HTTPStatus.NOT_FOUND, b'{"error":"not found"}')
        except Exception as e:
            log(f"http error from {addr}: {e}")
            handed_over = False
        finally:
            if not handed_over:
                try:
                    conn.close()
                except Exception:
                    pass

    def devices(self) -> list[dict[str, Any]]:
        be = self.capture.backend
        if be is None:
            return []
        info = be.describe()
        return [{
            "id": f"{info.get('backend', 'none')}:{info.get('serial', info.get('card', '0'))}",
            "name": f"Sense 2 · {info.get('name', info.get('card', info.get('backend', 'daemon')))}",
            "vendor": "3D Systems / Intel RealSense",
            "product": info.get("name") or info.get("card") or info.get("backend"),
            "serial": info.get("serial", ""),
            "backend": "daemon",
            "depthRange": [0.3, 3.0],
        }]

    def page(self) -> str:
        st = self.capture.status()["telemetry"]
        rows = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in st.items())
        return f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<title>SenseForge daemon</title><meta name="viewport" content="width=device-width,initial-scale=1">
<style>body{{font-family:system-ui,sans-serif;background:#05070c;color:#dbe4f0;margin:0;padding:32px}}
h1{{color:#22d3ee;font-weight:600}} td{{padding:4px 14px 4px 0;border-bottom:1px solid #15202e}} table{{border-collapse:collapse}}
code{{background:#0f1a28;padding:2px 6px;border-radius:4px}}</style></head><body>
<h1>SenseForge capture daemon</h1>
<p>Канал захвата работает. Откройте приложение и выберите источник «Сканер через демон»,
либо добавьте к адресу приложения <code>?daemon=http://{self.host}:{self.port}</code>.</p>
<table>{rows}</table></body></html>"""

    def _upgrade(self, conn: socket.socket, headers: dict[str, str]) -> None:
        key = headers.get("sec-websocket-key")
        if not key:
            conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
            conn.close()
            return
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        conn.sendall((
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\nConnection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
        ).encode("ascii"))
        conn.settimeout(None)
        client = Client(conn, conn.getpeername(), self.capture)
        client.start()


# ----------------------------------------------------------------------------
# device probing (for --probe and diagnostics)
# ----------------------------------------------------------------------------

def list_usb_devices() -> list[dict[str, str]]:
    """USB ids without third-party libs: PowerShell on Windows."""
    out: list[dict[str, str]] = []
    if sys.platform.startswith("win"):
        try:
            import subprocess
            ps = ("Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -like 'USB\\VID_*' } | "
                  "ForEach-Object { $i=$_.InstanceId; '{0}|{1}|{2}' -f $i.Substring(8,4), $i.Substring(17,4), $_.FriendlyName }")
            txt = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20).stdout
            for line in txt.splitlines():
                parts = line.strip().split("|", 2)
                if len(parts) == 3:
                    out.append({"vid": parts[0], "pid": parts[1], "product": parts[2], "bus": ""})
        except Exception:
            pass
    return out


KNOWN_IDS = {
    ("8086", "0aa5"): "Intel RealSense SR300 depth (Sense 2 module)",
    ("8086", "0aa6"): "Intel RealSense SR300 RGB",
    ("8086", "0aa8"): "Intel RealSense SR300 (alternate PID)",
    ("8086", "0a66"): "Intel RealSense SR300 (alternate PID)",
    ("8086", "0adb"): "Intel RealSense SR300 (alternate PID)",
    ("8086", "0ad5"): "Intel RealSense SR300 (alternate PID)",
}


def device_info(device: Any, rs: Any) -> dict[str, str]:
    """Optional device descriptors differ between RealSense models and SDK versions."""
    result: dict[str, str] = {}
    for key, attribute in (("name", "name"), ("serial", "serial_number"),
                           ("firmware", "firmware_version"), ("usb", "usb_type_descriptor")):
        try:
            option = getattr(rs.camera_info, attribute, None)
            result[key] = device.get_info(option) if option is not None and device.supports(option) else ""
        except RuntimeError:
            result[key] = ""
    return result


def probe() -> int:
    print("USB devices:")
    found = False
    for d in list_usb_devices():
        tag = KNOWN_IDS.get((d["vid"].lower(), d["pid"].lower()), "")
        line = f"  {d['bus']:<12} {d['vid']}:{d['pid']}  {d.get('manufacturer','')} {d.get('product','')}"
        if tag:
            line += f"   <-- {tag}"
            found = True
        print(line)
    print()
    try:
        import pyrealsense2 as rs  # type: ignore
        ctx = rs.context()
        devs = list(ctx.query_devices())
        print(f"librealsense2: {len(devs)} device(s)")
        for d in devs:
            info = device_info(d, rs)
            print(f"  {info['name'] or 'RealSense'} s/n {info['serial'] or 'unknown'} "
                  f"fw {info['firmware'] or 'unknown'} usb {info['usb'] or 'unknown'}")
    except ImportError:
        print("librealsense2 (pyrealsense2): not installed -> the 'realsense' backend is unavailable")
    if not found:
        print("\nNo SR300-class device detected. Check the USB 3 cable (blue port, original 2 m cable), "
              "check the USB connection and that the device is powered.")
    return 0 if found else 1


# ----------------------------------------------------------------------------
# wiring
# ----------------------------------------------------------------------------

def make_backend(args: argparse.Namespace, width: int, height: int, fps: int) -> Backend:
    want = args.backend or "auto"
    order = ["realsense"] if want == "auto" else [want]
    errors: list[str] = []
    for name in order:
        try:
            if name == "synthetic":
                return SyntheticBackend(width, height, fps, args.color)
            if name == "replay":
                if not args.replay:
                    raise DaemonError("--replay needs a file")
                return ReplayBackend(width, height, fps, args.color, args.replay)
            if name == "realsense":
                return RealSenseBackend(width, height, fps, args.color, args.serial)
            raise DaemonError(f"unknown backend {name!r}")
        except DaemonError as e:
            errors.append(f"{name}: {e}")
            continue
    raise DaemonError("; ".join(errors) or "no backend available")


ARGS: argparse.Namespace  # set in main(); used by Capture.restart


def main() -> int:
    global ARGS
    ap = argparse.ArgumentParser(description="SenseForge capture daemon for the 3D Systems Sense 2")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (localhost by default)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--backend", choices=["auto", "realsense", "synthetic", "replay"], default="auto")
    ap.add_argument("--serial", help="realsense: device serial number")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=240)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--color", action="store_true", help="also stream RGB (aligned to depth)")
    ap.add_argument("--replay", help="replay: raw u16 depth dump (little-endian, mm)")
    ap.add_argument("--synthetic", action="store_true", help="shorthand for --backend synthetic")
    ap.add_argument("--probe", action="store_true", help="list USB / video / RealSense devices and exit")
    ap.add_argument("--no-start", action="store_true", help="serve but do not open the device until a client asks")
    args = ap.parse_args()
    if args.synthetic and args.backend == "auto":
        args.backend = "synthetic"
    ARGS = args

    if args.probe:
        return probe()

    capture = Capture()
    if not args.no_start:
        try:
            capture.start(make_backend(args, args.width, args.height, args.fps))
        except Exception as e:
            log(f"device not opened yet ({e})")
            log("the daemon keeps serving; the app's 'start' command will retry, or fix the setup and restart")

    def status_loop() -> None:
        while True:
            time.sleep(1.0)
            capture.broadcast_text(capture.status())

    threading.Thread(target=status_loop, daemon=True).start()
    server = HTTPServer(args.host, args.port, capture)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log("shutting down")
    finally:
        capture.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
