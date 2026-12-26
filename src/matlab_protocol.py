"""Local MATLAB transport. No Qt or SLM dependency; matrices are sent as bytes."""
from __future__ import annotations

import json
import socket
import struct
import threading
import time
import uuid
from typing import Callable

import numpy as np

PROTOCOL_VERSION = 1
DEFAULT_PORT = 47625
MAX_HEADER_BYTES = 65536
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
DTYPES = {"uint8": "u1", "uint16": "<u2", "single": "<f4", "double": "<f8"}
MODES = ("shift", "shape", "astig", "coma", "spher")


class ProtocolError(ValueError):
    pass


def _integer(value, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ProtocolError(f"{name} must be an integer.")
    if not minimum <= value <= maximum or int(value) != value:
        raise ProtocolError(f"{name} must be in [{minimum}, {maximum}].")
    return int(value)


def _recv_exact(sock: socket.socket, count: int, stopped: threading.Event, *, waiting_for_message=False) -> bytes:
    data = bytearray(count)
    view = memoryview(data)
    offset = 0
    deadline = None if waiting_for_message else time.monotonic() + 30.0
    while offset < count:
        if stopped.is_set():
            raise ConnectionAbortedError("Service stopped.")
        try:
            size = sock.recv_into(view[offset:])
        except socket.timeout:
            if deadline is not None and time.monotonic() > deadline:
                raise ProtocolError("Incomplete message timed out.")
            continue
        if not size:
            raise EOFError("MATLAB disconnected.")
        offset += size
        if deadline is None:
            deadline = time.monotonic() + 30.0
    return bytes(data)


def receive_message(sock: socket.socket, stopped: threading.Event) -> tuple[dict, bytes]:
    length = struct.unpack("<I", _recv_exact(sock, 4, stopped, waiting_for_message=True))[0]
    if not 1 <= length <= MAX_HEADER_BYTES:
        raise ProtocolError("Invalid JSON header length.")
    try:
        header = json.loads(_recv_exact(sock, length, stopped).decode("utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ProtocolError("Invalid JSON header.") from exc
    if not isinstance(header, dict):
        raise ProtocolError("Header must be a JSON object.")
    length = _integer(header.get("payload_bytes", 0), "payload_bytes", 0, MAX_PAYLOAD_BYTES)
    return header, _recv_exact(sock, length, stopped)


def send_message(sock: socket.socket, header: dict, payload: bytes = b"") -> None:
    header = dict(header, payload_bytes=len(payload))
    encoded = json.dumps(header, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > MAX_HEADER_BYTES or len(payload) > MAX_PAYLOAD_BYTES:
        raise ProtocolError("Message is too large.")
    sock.sendall(struct.pack("<I", len(encoded)) + encoded)
    if payload:
        sock.sendall(payload)


def decode_matrix(header: dict, payload: bytes, *, mask: bool = False) -> np.ndarray:
    rows = _integer(header.get("rows"), "rows", 2, 32768)
    cols = _integer(header.get("cols"), "cols", 2, 32768)
    dtype_name = header.get("dtype")
    if not isinstance(dtype_name, str) or dtype_name not in DTYPES or (mask and dtype_name != "uint8"):
        raise ProtocolError("Masks require uint8; scans support uint8, uint16, single or double.")
    order = header.get("order", "F")
    if order not in ("F", "C"):
        raise ProtocolError("order must be F (MATLAB column order) or C (row order).")
    dtype = np.dtype(DTYPES[dtype_name])
    if rows * cols * dtype.itemsize != len(payload):
        raise ProtocolError("Matrix dimensions and payload length do not match.")
    result = np.frombuffer(payload, dtype=dtype).reshape((rows, cols), order=order).copy()
    if not mask:
        if not np.isfinite(result).all() or np.any(result < 0):
            raise ProtocolError("Scans must contain finite, nonnegative intensities.")
        if float(np.max(result)) > np.finfo(np.float32).max:
            raise ProtocolError("Scan intensity exceeds the optimizer's float32 range.")
        if float(np.max(result)) == float(np.min(result)):
            raise ProtocolError("A constant scan cannot be used to optimize a donut.")
    return result


def start_options(header: dict, image: np.ndarray) -> dict:
    center = header.get("center_xy")
    if not isinstance(center, list) or len(center) != 2:
        raise ProtocolError("center_xy must be [x_column, y_row].")
    index_base = _integer(header.get("index_base", 1), "index_base", 0, 1)
    try:
        x, y = (float(value) - index_base for value in center)
    except (TypeError, ValueError) as exc:
        raise ProtocolError("Invalid center_xy.") from exc
    rows, cols = image.shape
    if not np.isfinite([x, y]).all() or not (0 <= x < cols and 0 <= y < rows):
        raise ProtocolError("center_xy is outside the scan matrix.")
    edge = min(x, y, cols - 1 - x, rows - 1 - y)
    radius = float(header.get("radius_px", 0.9 * edge))
    if not np.isfinite(radius) or not 3 <= radius <= edge:
        raise ProtocolError("radius_px must be >= 3 and the full circle must fit inside the scan.")
    modes = header.get("modes", list(MODES))
    if not isinstance(modes, list) or not modes or any(not isinstance(m, str) or m not in MODES for m in modes):
        raise ProtocolError(f"modes must be a nonempty array chosen from {MODES}.")
    result = {"center": (x, y), "radius": radius, "modes": [m for m in MODES if m in modes]}
    # Limits are independent of the legacy camera optimizer.
    bounds = {
        "settle_ms": (100.0, 0, 10000),
        "scan_timeout_s": (300.0, 0.1, 86400),
        "pixel_size_um": (1.0, 0.000001, 1000),
        "x_step": (0.05, 0.001, 10),
        "y_step": (0.05, 0.001, 10),
        "min_step": (0.01, 0.0001, 5),
        "shrink_factor": (2.0, 2, 10),
        "alpha_step": (0.1, 0.1, 10),
        "beta_step": (0.1, 0.1, 10),
        "rotation_step_deg": (1.0, 0.1, 10),
    }
    for key, (default, low, high) in bounds.items():
        value = float(header.get(key, default))
        if not np.isfinite(value) or not low <= value <= high:
            raise ProtocolError(f"{key} must be in [{low}, {high}].")
        result[key] = value
    result["max_evaluations"] = _integer(header.get("max_evaluations", 200), "max_evaluations", 1, 100000)
    result["angles"] = _integer(header.get("angles", 10), "angles", 2, 360)
    result["slot"] = _integer(header.get("slot", 0), "slot", 0, 15)
    return result


class ScanSession:
    """One connected client, one outstanding scan, cancellable from any thread."""

    def __init__(self, send: Callable[[dict], None]):
        self.id = uuid.uuid4().hex
        self.send = send
        self.ready = threading.Event()
        self.canceled = threading.Event()
        self.condition = threading.Condition()
        self.pending_id: str | None = None
        self.image: np.ndarray | None = None
        self.shape: tuple[int, int] | None = None
        self.reason = "Optimization canceled."
        self.active = False
        self.sequence = 0

    def begin(self, shape):
        with self.condition:
            self.id = uuid.uuid4().hex
            self.ready.clear()
            self.canceled.clear()
            self.pending_id = None
            self.image = None
            self.shape = shape
            self.sequence = 0
            self.active = True

    def cancel(self, reason="Optimization canceled.") -> None:
        with self.condition:
            self.reason = reason
            self.canceled.set()
            self.condition.notify_all()

    def request_scan(self, timeout: float, mode: str) -> np.ndarray:
        while not self.ready.wait(0.05):
            if self.canceled.is_set():
                raise RuntimeError(self.reason)
        with self.condition:
            if self.canceled.is_set():
                raise RuntimeError(self.reason)
            self.sequence += 1
            self.pending_id = f"{self.id}:{self.sequence}"
            self.image = None
            self.send({"type": "acquire", "session_id": self.id, "scan_id": self.pending_id,
                       "mode": mode, "rows": self.shape[0], "cols": self.shape[1]})
            deadline = time.monotonic() + timeout
            try:
                while self.image is None:
                    if self.canceled.is_set():
                        raise RuntimeError(self.reason)
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Timed out waiting for MATLAB to complete the requested scan.")
                    self.condition.wait(min(remaining, 0.1))
                return self.image
            finally:
                self.pending_id = None
                self.image = None

    def submit_scan(self, header: dict, image: np.ndarray) -> None:
        with self.condition:
            if self.canceled.is_set() or not self.active:
                raise ProtocolError("No active optimization for this client.")
            if self.pending_id is None or header.get("scan_id") != self.pending_id:
                raise ProtocolError("Unexpected or stale scan_id.")
            if self.image is not None:
                raise ProtocolError("This scan_id has already been submitted.")
            if image.shape != self.shape:
                raise ProtocolError("Scan dimensions must remain unchanged throughout a run.")
            self.image = image
            self.condition.notify_all()


class MatlabServer:
    """One local client at a time. Commands are delegated to the Qt controller."""

    def __init__(self, dispatch, disconnected, log, port: int = DEFAULT_PORT):
        self.dispatch, self.disconnected, self.log = dispatch, disconnected, log
        self.stopped = threading.Event()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            self.listener.bind(("127.0.0.1", port))
            self.listener.listen(1)
            self.listener.settimeout(0.2)
        except Exception:
            self.listener.close()
            raise
        self.port = self.listener.getsockname()[1]
        self.connection: socket.socket | None = None
        self.session: ScanSession | None = None
        self.send_lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name="MATLAB service", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _send(self, header: dict, connection=None) -> None:
        with self.send_lock:
            if (self.connection is None or self.stopped.is_set()
                    or (connection is not None and connection is not self.connection)):
                raise ConnectionAbortedError("MATLAB is not connected.")
            send_message(self.connection, header)

    def _run(self) -> None:
        while not self.stopped.is_set():
            try:
                conn, _ = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.connection = conn
            conn.settimeout(0.5)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            session = ScanSession(lambda header, connection=conn: self._send(header, connection))
            self.session = session
            try:
                self._send({"type": "hello", "protocol_version": PROTOCOL_VERSION})
                while not self.stopped.is_set():
                    header, payload = receive_message(conn, self.stopped)
                    try:
                        response = self.dispatch(session, header, payload)
                    except Exception as exc:
                        response = {"type": "error", "message": str(exc)}
                    response["request_id"] = header.get("request_id")
                    self._send(response)
                    if response["type"] == "started":
                        session.ready.set()
            except (OSError, EOFError, ProtocolError) as exc:
                if not self.stopped.is_set():
                    self.log(str(exc))
            finally:
                session.cancel("MATLAB disconnected or service stopped.")
                self.disconnected(session)
                conn.close()
                self.connection = None
                self.session = None

    def close(self) -> None:
        self.stopped.set()
        if self.session is not None:
            self.session.cancel("MATLAB service stopped.")
        self.listener.close()
        if self.connection is not None:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self.thread.is_alive():
            self.thread.join(1.0)
