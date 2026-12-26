"""Optional MATLAB service and a separate Donut Optimization dialog.

Only install_matlab_control() is added to the application entrypoint. Existing
camera windows, camera optimization, SDK methods and settings stay unchanged.
"""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from donut_optimization_window import DonutOptimizationWindow
from matlab_optimization import MatlabCostWorker, ScanImageSource, SlmProxy, ThreadExecutor, VortexProxy
from matlab_protocol import DEFAULT_PORT, MODES, MatlabServer, ProtocolError, decode_matrix, start_options


class MatlabControl(DonutOptimizationWindow):
    network_log = QtCore.Signal(str)
    client_lost = QtCore.Signal(object)
    cancel_requested = QtCore.Signal(object)
    direct_finished = QtCore.Signal()

    def __init__(self, control, checkbox):
        self.source = ScanImageSource()
        self.server = None
        self.session = None
        self.options = None
        self._results = []
        self._stage_result = None
        self._stage_error = None
        self._locked = []
        self._direct_busy = False
        self.checkbox = checkbox
        super().__init__(control._vortex_window, control, self.source, control)
        self.setWindowTitle("Donut Optimization - MATLAB Scan")
        self.gui = ThreadExecutor(self)
        self.device = ThreadExecutor()
        self.device.moveToThread(control.slm_thread)
        control.slm_thread.finished.connect(self.device.deleteLater)
        self.network_log.connect(self._append_log)
        self.client_lost.connect(self._on_client_lost)
        self.cancel_requested.connect(self._on_client_lost)
        self.direct_finished.connect(self._end_direct)
        self.service_label = QtWidgets.QLabel(f"MATLAB service: 127.0.0.1:{DEFAULT_PORT}")
        self.layout().insertWidget(0, self.service_label)
        self.btn_pick_center.setEnabled(False)
        self.btn_pick_circle.setEnabled(False)
        self.btn_clear_manual.setEnabled(False)
        self.btn_start.setEnabled(False)
        self.btn_start.setToolTip("Send a start message from MATLAB with the scan and selected center.")
        self.spin_settle.setRange(0, 10000)
        self.dsb_px_um.setRange(0.000001, 1000)
        self.dsb_px_um.setDecimals(6)
        for label in self.findChildren(QtWidgets.QLabel):
            if label.text() == "Camera pixel size":
                label.setText("Scan pixel size")

    def _restore_settings(self):
        # Deliberately do not load the camera target or camera optimizer settings.
        pass

    def _save_settings(self):
        # Remote options are supplied per run; never overwrite the camera settings.
        pass

    def enable_service(self):
        if self.server is None:
            self.server = MatlabServer(self._dispatch, self.client_lost.emit, self.network_log.emit)
            self.server.start()
        self._append_log(f"Listening on 127.0.0.1:{self.server.port}; waiting for MATLAB.")
        self.show()
        self.raise_()

    def disable_service(self):
        self._stop()
        if self.server is not None:
            self.server.close()
            self.server = None
        self._append_log("MATLAB service stopped.")

    def shutdown(self):
        self.disable_service()
        if self._thread is not None:
            self._thread.quit()
            self._thread.wait(10000)

    def _dispatch(self, session, header, payload):
        kind = header.get("type")
        server = self.server
        if server is None:
            raise RuntimeError("MATLAB service is stopped.")
        stopped = server.stopped
        if kind == "ping":
            return {"type": "pong", "protocol_version": 1}
        if kind == "status":
            return self.gui.call(self._status, stopped)
        if kind == "start":
            image = decode_matrix(header, payload)
            options = start_options(header, image)
            return self.gui.call(lambda: self._start_run(session, image, options), stopped)
        if kind == "scan":
            image = decode_matrix(header, payload)
            session.submit_scan(header, image)
            return {"type": "accepted", "scan_id": header.get("scan_id")}
        if kind == "cancel":
            session.cancel()
            self.cancel_requested.emit(session)
            return {"type": "cancel_requested"}
        if kind == "scan_error":
            if header.get("scan_id") != session.pending_id or session.pending_id is None:
                raise ProtocolError("Unexpected or stale scan_id.")
            session.cancel(f"MATLAB scan failed: {str(header.get('message', 'unspecified error'))[:2000]}")
            self.cancel_requested.emit(session)
            return {"type": "accepted", "scan_id": header["scan_id"]}
        if kind == "set_mask":
            image = decode_matrix(header, payload, mask=True)
            slot = header.get("slot", 0)
            if isinstance(slot, bool) or not isinstance(slot, (int, float)) or int(slot) != slot or not 0 <= slot <= 818:
                raise ProtocolError("slot must be an integer in [0, 818].")
            shape = self.gui.call(self._begin_direct, stopped)
            try:
                proxy = SlmProxy(self._slm.slm_worker, self.device, shape, stopped)
                proxy.send_mask_to_slot(image, int(slot))
            finally:
                self.direct_finished.emit()
            return {"type": "mask_applied", "slot": int(slot)}
        raise ProtocolError("Unknown message type. Use ping, status, start, scan, scan_error, cancel or set_mask.")

    def _require_idle_slm(self):
        if self._thread is not None or self._direct_busy:
            raise RuntimeError("MATLAB optimization is already running or stopping.")
        camera_optimizer = self._vortex._donut_window
        if camera_optimizer is not None and camera_optimizer._thread is not None:
            raise RuntimeError("Camera Donut Optimization is running. Stop it before using MATLAB control.")
        if not self._slm._slm_connected:
            raise RuntimeError("Connect the SLM in SLM Control first.")
        params = self._slm._require_params()
        if params is None:
            raise RuntimeError("Load the SLM parameters first.")
        return params.ny, params.nx

    def _begin_direct(self):
        shape = self._require_idle_slm()
        self._direct_busy = True
        self._lock_controls()
        return shape

    def _end_direct(self):
        self._direct_busy = False
        self._unlock_controls()

    def _status(self):
        return {"type": "status", "running": self._thread is not None,
                "direct_mask_busy": self._direct_busy,
                "slm_connected": self._slm._slm_connected,
                "mode": self._active_scan_mode,
                "session_id": None if self.session is None else self.session.id,
                "results": self._results}

    def _start_run(self, session, image, options):
        shape = self._require_idle_slm()
        self.session, self.options, self._slm_shape = session, options, shape
        session.begin(image.shape)
        self.source.publish(image)
        self._manual_center = options["center"]
        self._circle_center = options["center"]
        self._manual_radius = options["radius"]
        self._update_manual_labels()
        fields = {
            "settle_ms": self.spin_settle, "pixel_size_um": self.dsb_px_um,
            "x_step": self.dsb_x_step, "y_step": self.dsb_y_step,
            "min_step": self.dsb_fast_min_step, "shrink_factor": self.dsb_fast_shrink,
            "alpha_step": self.dsb_shape_step_alpha, "beta_step": self.dsb_shape_step_beta,
            "rotation_step_deg": self.dsb_shape_step_rot, "angles": self.spin_angles,
            "slot": self.spin_slot,
        }
        for key, widget in fields.items():
            value = options[key]
            widget.setValue(int(value) if isinstance(widget, QtWidgets.QSpinBox) else value)
        mode_widgets = [self.chk_scan_shift, self.chk_scan_shape, self.chk_scan_astig,
                        self.chk_scan_coma, self.chk_scan_spher]
        for mode, widget in zip(MODES, mode_widgets):
            widget.setChecked(mode in options["modes"])
        self.chk_filter.setChecked(False)
        self._scan_queue = list(options["modes"])
        self._results = []
        self.progress.setValue(0)
        if any(m in options["modes"] for m in ("astig", "coma", "spher")):
            self._vortex.chk_use_zernike.setChecked(True)
        self._lock_controls()
        self._start_next_scan()
        self.show()
        return {"type": "started", "session_id": session.id, "modes": options["modes"],
                "center_xy": [v + 1 for v in options["center"]], "index_base": 1,
                "radius_px": options["radius"]}

    def _lock_controls(self):
        widgets = [self._vortex, self._slm._params_window, self._slm.btn_disconnect,
                   self._slm.btn_send_to_slot, self._slm.btn_change_display]
        widgets.extend(self.findChildren(QtWidgets.QGroupBox))
        if self._vortex._donut_window is not None:
            widgets.append(self._vortex._donut_window)
        self._locked = [(w, w.isEnabled()) for w in widgets]
        for widget, _ in self._locked:
            widget.setEnabled(False)

    def _unlock_controls(self):
        for widget, enabled in self._locked:
            widget.setEnabled(enabled)
        self._locked = []

    def _start(self):
        self._append_log("Start a run from MATLAB by sending the initial scan and center_xy.")

    def _start_next_scan(self):
        self._active_scan_mode = self._scan_queue.pop(0)
        settings = self._build_scan_settings(self._active_scan_mode)
        canceled = self.session.canceled
        vortex = VortexProxy(self._vortex, self.gui, canceled)
        slm = SlmProxy(self._slm.slm_worker, self.device, self._slm_shape, canceled)
        self._stage_result = None
        self._stage_error = None
        self._thread = QtCore.QThread(self)
        self._worker = MatlabCostWorker(vortex, slm, self.source, settings, self.session, self.options)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.log.connect(self._append_log)
        self._worker.progress.connect(self._on_progress)
        self._worker.dark_center.connect(self._on_dark_center_update)
        self._worker.debug_data.connect(self._on_debug_data)
        self._worker.finished.connect(self._on_scan_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._thread.quit, QtCore.Qt.DirectConnection)
        self._worker.failed.connect(self._thread.quit, QtCore.Qt.DirectConnection)
        self._worker.finished.connect(self._worker.deleteLater)
        self._worker.failed.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._stage_finished)
        self._thread.start()
        self.btn_stop.setEnabled(True)
        self._append_log(f"Starting MATLAB {self._active_scan_mode} optimization.")

    def _on_scan_finished(self, result):
        self._stage_result = result

    def _on_failed(self, message):
        self._stage_error = message
        self._append_error(message)

    def _stage_finished(self):
        thread = self._thread
        self._thread = self._worker = None
        thread.deleteLater()
        result = self._stage_result
        if result is not None and self._stage_error is None and not self.session.canceled.is_set():
            params = result["parameters"]
            self._vortex.set_offsets_mm(params["offset_x_mm"], params["offset_y_mm"])
            self._vortex.set_shape_params(axis_rotation_deg=params["axis_rotation_deg"],
                                          phase_offset_deg=params["phase_offset_deg"],
                                          alpha=params["alpha"], beta=params["beta"])
            self._vortex.set_zernike_values(astig_v=params["c_astig_v"], astig_o=params["c_astig_o"],
                                            coma_x=params["c_coma_x"], coma_y=params["c_coma_y"],
                                            spher=params["c_spher"])
            result = dict(result, mode=self._active_scan_mode)
            self._results.append(result)
            self._send_event({"type": "mode_finished", "session_id": self.session.id, **result})
            if self._scan_queue:
                self._start_next_scan()
                return
            self.progress.setValue(100)
            self._send_event({"type": "finished", "session_id": self.session.id,
                              "results": self._results, "parameters": params})
            self._append_log("MATLAB optimization complete; best mask is displayed on the SLM.")
        else:
            message = self.session.reason if self.session.canceled.is_set() else self._stage_error
            kind = "stopped" if self.session.canceled.is_set() else "failed"
            self._send_event({"type": kind, "session_id": self.session.id, "message": message,
                              "results": self._results})
        self.session.active = False
        self._scan_queue = []
        self._active_scan_mode = None
        self.btn_stop.setEnabled(False)
        self._unlock_controls()

    def _send_event(self, event):
        try:
            self.session.send(event)
        except OSError as exc:
            self._append_log(str(exc))

    def _stop(self, *args, **kwargs):
        if self._worker is not None:
            self._worker.stop()
            self._scan_queue = []
            self._append_log("Stopping MATLAB optimization...")

    def _on_client_lost(self, session):
        if session is self.session and self._thread is not None:
            self._stop()


def install_matlab_control(control):
    """Add the optional service beside Camera Viewer without modifying its flow."""
    checkbox = QtWidgets.QCheckBox("MATLAB Control")
    checkbox.setToolTip(f"Enable the local MATLAB service on 127.0.0.1:{DEFAULT_PORT}.")
    layout = control.chk_window_camera.parentWidget().layout()
    layout.insertWidget(layout.indexOf(control.chk_window_camera) + 1, checkbox)
    control.chk_matlab_control = checkbox
    control._matlab_control = None

    def toggle(enabled):
        if enabled:
            try:
                if control._matlab_control is None:
                    control._matlab_control = MatlabControl(control, checkbox)
                control._matlab_control.enable_service()
            except Exception as exc:
                checkbox.blockSignals(True)
                checkbox.setChecked(False)
                checkbox.blockSignals(False)
                control._append_error(f"Cannot start MATLAB service: {exc}")
        elif control._matlab_control is not None:
            control._matlab_control.disable_service()

    def shutdown():
        if control._matlab_control is not None:
            control._matlab_control.shutdown()

    class CloseFilter(QtCore.QObject):
        def eventFilter(self, watched, event):
            if event.type() == QtCore.QEvent.Close:
                # Stop remote work before the existing closeEvent closes the SDK.
                shutdown()
            return False

    checkbox.toggled.connect(toggle)
    control._matlab_close_filter = CloseFilter(control)
    control.installEventFilter(control._matlab_close_filter)
    QtWidgets.QApplication.instance().aboutToQuit.connect(shutdown)
    return checkbox
