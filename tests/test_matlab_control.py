"""Protocol and Qt integration checks using a fake SDK, never real SLM hardware."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import time
import traceback
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from PIL import Image
from PySide6 import QtCore, QtWidgets

from camera_window import CameraWindow
from matlab_control import install_matlab_control
from matlab_protocol import (MatlabServer, ProtocolError, ScanSession, decode_matrix,
                             receive_message, send_message, start_options)
from slm_control_window import SlmControlWindow
from slm_params import SlmParams
from slm_params_window import SlmParamsWindow
from slm_store import SlmParamsStore
from vortex_window import VortexWindow


def matrix_message(kind, image, **extra):
    dtype = {"uint8": "uint8", "uint16": "uint16", "float32": "single", "float64": "double"}[image.dtype.name]
    return dict(type=kind, rows=image.shape[0], cols=image.shape[1], dtype=dtype, order="F", **extra), image.tobytes(order="F")


class ProtocolTests(unittest.TestCase):
    def test_matlab_column_order_and_little_endian(self):
        for dtype in ("uint8", "uint16", "float32", "float64"):
            image = (np.arange(35).reshape(5, 7) * 3).astype(dtype)
            header, payload = matrix_message("scan", image)
            np.testing.assert_array_equal(decode_matrix(header, payload), image)
        image = np.arange(35, dtype=np.float64).reshape(5, 7)
        header, _ = matrix_message("scan", image)
        header["order"] = "C"
        np.testing.assert_array_equal(decode_matrix(header, image.tobytes()), image)

    def test_fragmented_and_consecutive_messages(self):
        left, right = socket.socketpair()
        right.settimeout(0.1)
        header = {"type": "ping", "payload_bytes": 3}
        encoded = json.dumps(header).encode()
        wire = struct.pack("<I", len(encoded)) + encoded + b"abc"

        def write_fragments():
            for i in range(0, len(wire), 3):
                left.sendall(wire[i:i + 3])
            send_message(left, {"type": "status"})

        thread = threading.Thread(target=write_fragments)
        thread.start()
        try:
            self.assertEqual(receive_message(right, threading.Event()), (header, b"abc"))
            self.assertEqual(receive_message(right, threading.Event())[0]["type"], "status")
        finally:
            thread.join()
            left.close()
            right.close()

    def test_invalid_matrix_and_matlab_center_conversion(self):
        image = np.arange(400, dtype=np.float64).reshape(20, 20)
        header, payload = matrix_message("start", image, center_xy=[11, 10])
        options = start_options(header, image)
        self.assertEqual(options["center"], (10., 9.))
        self.assertEqual(options["modes"], ["shift", "shape", "astig", "coma", "spher"])
        for changes in ({"center_xy": [0, 5]}, {"radius_px": 100}, {"modes": ["invalid"]},
                        {"scan_timeout_s": -1}, {"max_evaluations": 1.5}):
            with self.assertRaises((ProtocolError, ValueError)):
                start_options(dict(header, **changes), image)
        with self.assertRaises(ProtocolError):
            decode_matrix(header, payload[:-1])
        for value in (float("nan"), float("inf"), -1.0):
            bad = image.copy()
            bad[0, 0] = value
            h, p = matrix_message("scan", bad)
            with self.assertRaises(ProtocolError):
                decode_matrix(h, p)

    def test_pending_scan_correlation_timeout_and_cancellation(self):
        session = ScanSession(lambda message: None)
        session.begin((20, 20))
        session.ready.set()
        with self.assertRaises(ProtocolError):
            session.submit_scan({"scan_id": "stale"}, np.ones((20, 20)))
        with self.assertRaises(TimeoutError):
            session.request_scan(0.02, "shift")
        self.assertIsNone(session.pending_id)
        session.cancel("stopped by test")
        with self.assertRaisesRegex(RuntimeError, "stopped by test"):
            session.request_scan(1, "shift")


class FakeSlm:
    def __init__(self, sdk_thread):
        self.sdk_thread = sdk_thread
        self._dll = self
        self.writes = []
        self.displays = []
        self.fail = False
        self.last_mask = None

    def _bID(self, index):
        return 0

    def Write_FMemArray(self, bid, pointer, count, cols, rows, slot):
        if QtCore.QThread.currentThread() != self.sdk_thread:
            raise RuntimeError("SDK called from the wrong thread")
        if self.fail:
            return 0
        self.last_mask = np.ctypeslib.as_array(pointer).reshape(rows, cols).copy()
        self.writes.append((slot, time.monotonic()))
        return 1

    def change_display_slot(self, slot):
        self.displays.append((slot, time.monotonic()))

    def close(self):
        pass


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)
        cls.temp = tempfile.TemporaryDirectory()
        QtCore.QCoreApplication.setOrganizationName("SLM-MATLAB-test")
        QtCore.QCoreApplication.setApplicationName("isolated")
        QtCore.QSettings.setDefaultFormat(QtCore.QSettings.IniFormat)
        QtCore.QSettings.setPath(QtCore.QSettings.IniFormat, QtCore.QSettings.UserScope, cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        QtCore.QSettings().clear()
        store = SlmParamsStore()
        self.params = SlmParamsWindow(store)
        self.vortex = VortexWindow(store, self.params)
        self.camera = CameraWindow()
        self.control = SlmControlWindow(store, self.params, self.vortex, self.camera)
        self.vortex.set_slm_control(self.control)
        self.vortex.set_camera_window(self.camera)
        store.set_params(SlmParams(32, 24, 12.5e-6, 12.5e-6, 96.8, 204, Path("test.json")))
        self.fake = FakeSlm(self.control.slm_thread)
        self.control.slm_worker.slm = self.fake
        self.control._slm_connected = True
        self.control.btn_disconnect.setEnabled(True)
        install_matlab_control(self.control)
        self.assertFalse(self.control.chk_matlab_control.isChecked())
        self.assertIsNone(self.control._matlab_control)
        with patch("matlab_control.MatlabServer", side_effect=lambda *args: MatlabServer(*args, port=0)):
            self.control.chk_matlab_control.setChecked(True)
        self.remote = self.control._matlab_control
        self.assertIsNotNone(self.remote.server)
        self.port = self.remote.server.port
        y, x = np.mgrid[:64, :64]
        radius = np.hypot(x - 32, y - 32)
        self.image = (1 + 1000 * np.exp(-((radius - 14) / 3) ** 2)).astype(np.float64)
        self.events = []

    def tearDown(self):
        self.remote.disable_service()
        self.pump_until(lambda: self.remote._thread is None)
        self.control.shutdown()
        self.vortex.force_close()
        self.params.force_close()
        self.camera.force_close()
        self.remote.hide()
        self.control.hide()
        self.app.processEvents()

    def pump_until(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.app.processEvents()
        self.assertTrue(predicate(), "Timed out waiting for the Qt/network operation")

    def client(self, function):
        errors = []
        done = threading.Event()

        def run():
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=4) as sock:
                    sock.settimeout(0.1)
                    self.assertEqual(self.read(sock)["type"], "hello")
                    function(sock)
            except BaseException:
                errors.append(traceback.format_exc())
            finally:
                done.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self.pump_until(done.is_set, timeout=12)
        thread.join(1)
        if errors:
            self.fail(errors[0])
        self.pump_until(lambda: self.remote._thread is None)

    def read(self, sock):
        header, payload = receive_message(sock, threading.Event())
        self.assertFalse(payload)
        self.events.append(header)
        return header

    def start(self, sock, **options):
        settings = dict(center_xy=[33, 33], radius_px=22, settle_ms=0, scan_timeout_s=2)
        settings.update(options)
        header, payload = matrix_message("start", self.image, **settings)
        send_message(sock, header, payload)
        message = self.read(sock)
        self.assertEqual(message["type"], "started", message)
        # Isolate test artifacts from real output masks.
        self.remote.session.output_dir = Path(self.temp.name) / message["session_id"]
        return message

    def complete(self, sock):
        while True:
            message = self.read(sock)
            kind = message["type"]
            if kind == "acquire":
                self.assertTrue(self.fake.displays, "Acquisition requested before SDK display acknowledgement")
                header, payload = matrix_message("scan", self.image, scan_id=message["scan_id"])
                send_message(sock, header, payload)
            elif kind == "mode_finished":
                self.assertTrue(Path(message["mask_path"]).exists())
                self.assertTrue(Path(message["parameters_path"]).exists())
            elif kind == "finished":
                return message
            elif kind not in ("accepted",):
                self.fail(f"Unexpected message: {message}")

    def test_all_modes_complete_restart_and_keep_camera_path(self):
        def run(sock):
            send_message(sock, {"type": "ping", "request_id": "p1"})
            self.assertEqual(self.read(sock)["request_id"], "p1")
            first = self.start(sock, max_evaluations=2)
            result = self.complete(sock)
            self.assertEqual([r["mode"] for r in result["results"]], ["shift", "shape", "astig", "coma", "spher"])
            np.testing.assert_array_equal(np.asarray(Image.open(result["results"][-1]["mask_path"])), self.fake.last_mask)
            send_message(sock, {"type": "status"})
            self.assertFalse(self.read(sock)["running"])
            second = self.start(sock, max_evaluations=1, modes=["shift"])
            self.assertNotEqual(first["session_id"], second["session_id"])
            self.complete(sock)

        self.client(run)
        self.assertFalse(self.camera.is_running())
        self.assertTrue(self.vortex.isEnabled())
        self.assertGreater(self.remote.source.get_last_frame().max(), 255)
        self.vortex._open_donut_opt()
        legacy = self.vortex._donut_window
        self.assertIs(legacy._camera, self.camera)
        self.assertNotIsInstance(legacy, type(self.remote))
        self.assertIsNone(legacy._thread)

    def test_cancel_waiting_for_scan_and_reject_stale_scan(self):
        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"])
            requested = self.read(sock)
            self.assertEqual(requested["type"], "acquire")
            header, payload = matrix_message("scan", self.image, scan_id="stale")
            send_message(sock, header, payload)
            self.assertEqual(self.read(sock)["type"], "error")
            send_message(sock, {"type": "cancel"})
            kinds = set()
            while "stopped" not in kinds or "cancel_requested" not in kinds:
                kinds.add(self.read(sock)["type"])

        self.client(run)
        self.assertTrue(self.vortex.isEnabled())
        self.assertFalse(self.remote.session.active)

    def test_disconnect_releases_optimizer(self):
        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"])
            self.assertEqual(self.read(sock)["type"], "acquire")

        self.client(run)
        self.assertTrue(self.vortex.isEnabled())

    def test_reconnect_does_not_receive_events_from_previous_client(self):
        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"])
            self.assertEqual(self.read(sock)["type"], "acquire")
            sock.shutdown(socket.SHUT_RDWR)
            sock.close()
            with socket.create_connection(("127.0.0.1", self.port), timeout=3) as new_sock:
                new_sock.settimeout(0.1)
                self.assertEqual(self.read(new_sock)["type"], "hello")
                while True:
                    send_message(new_sock, {"type": "status"})
                    status = self.read(new_sock)
                    self.assertEqual(status["type"], "status", status)
                    if not status["running"]:
                        break
                    time.sleep(0.02)
                self.start(new_sock, max_evaluations=1, modes=["shift"])
                self.complete(new_sock)

        self.client(run)

    def test_sdk_failure_does_not_trigger_a_scan(self):
        self.fake.fail = True

        def run(sock):
            self.start(sock, max_evaluations=1, modes=["shift"])
            failure = self.read(sock)
            self.assertEqual(failure["type"], "failed", failure)
            self.assertIn("Failed to write", failure["message"])

        self.client(run)
        self.assertFalse(any(m["type"] == "acquire" for m in self.events))

    def test_scan_timeout_reports_failure(self):
        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"], scan_timeout_s=0.1)
            self.assertEqual(self.read(sock)["type"], "acquire")
            failure = self.read(sock)
            self.assertEqual(failure["type"], "failed")
            self.assertIn("Timed out", failure["message"])

        self.client(run)

    def test_minimum_step_converges_without_using_entire_budget(self):
        def run(sock):
            self.start(sock, max_evaluations=100, modes=["shape"], min_step=0.1,
                       rotation_step_deg=0.1, angles=2)
            result = self.complete(sock)["results"][0]
            self.assertEqual(result["reason"], "minimum_step")
            self.assertLess(result["evaluations"], 100)

        self.client(run)

    def test_settling_delay_precedes_acquire_and_scan_error_keeps_reason(self):
        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"], settle_ms=100)
            requested = self.read(sock)
            self.assertEqual(requested["type"], "acquire")
            self.assertGreaterEqual(time.monotonic() - self.fake.displays[-1][1], 0.09)
            send_message(sock, {"type": "scan_error", "scan_id": requested["scan_id"],
                                "message": "scanner is unavailable"})
            while True:
                message = self.read(sock)
                if message["type"] == "stopped":
                    self.assertIn("scanner is unavailable", message["message"])
                    break

        self.client(run)

    def test_set_mask_and_service_disable_release_port(self):
        image = np.arange(32 * 24, dtype=np.uint8).reshape(24, 32)

        def run(sock):
            header, payload = matrix_message("set_mask", image, slot=3)
            send_message(sock, header, payload)
            self.assertEqual(self.read(sock)["type"], "mask_applied")

        self.client(run)
        np.testing.assert_array_equal(self.fake.last_mask, image)
        self.control.chk_matlab_control.setChecked(False)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind(("127.0.0.1", self.port))

    def test_close_control_window_stops_remote_work_before_sdk_shutdown(self):
        acquired = threading.Event()

        def run(sock):
            self.start(sock, max_evaluations=3, modes=["shift"])
            self.assertEqual(self.read(sock)["type"], "acquire")
            acquired.set()
            # Service shutdown closes this socket; no scan is supplied.
            try:
                while sock.recv(1024):
                    pass
            except (socket.timeout, OSError):
                pass

        errors = []

        def connect():
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=3) as sock:
                    sock.settimeout(1)
                    self.read(sock)
                    run(sock)
            except BaseException:
                errors.append(traceback.format_exc())

        thread = threading.Thread(target=connect, daemon=True)
        thread.start()
        self.pump_until(acquired.is_set)
        self.control.close()
        self.pump_until(lambda: self.remote._thread is None)
        thread.join(2)
        self.assertFalse(errors, errors)
        self.assertIsNone(self.remote.server)
        self.assertFalse(self.control.slm_thread.isRunning())


if __name__ == "__main__":
    unittest.main()
