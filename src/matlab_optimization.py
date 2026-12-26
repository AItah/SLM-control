"""Adapters for reusing Donut Optimization with requested MATLAB scans.

The camera optimizer, its cost calculation and the legacy SLM wrapper are untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
from PySide6 import QtCore

from donut_optimization_window import CostScanWorker
from slm_cls import SLMError


@dataclass
class _Call:
    function: object
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    started: bool = False
    canceled: bool = False
    value: object = None
    error: BaseException | None = None


class ThreadExecutor(QtCore.QObject):
    """Run GUI work on the GUI thread and SDK work on the existing SLM thread."""
    requested = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.requested.connect(self._execute, QtCore.Qt.QueuedConnection)

    @QtCore.Slot(object)
    def _execute(self, job):
        with job.lock:
            if job.canceled:
                job.done.set()
                return
            job.started = True
        try:
            job.value = job.function()
        except BaseException as exc:
            job.error = exc
        finally:
            job.done.set()

    def call(self, function, canceled=None):
        if canceled is not None and canceled.is_set():
            raise RuntimeError("Operation canceled.")
        if QtCore.QThread.currentThread() == self.thread():
            return function()
        job = _Call(function)
        self.requested.emit(job)
        deadline = time.monotonic() + 30.0
        while not job.done.wait(0.02):
            if (canceled is not None and canceled.is_set()) or time.monotonic() >= deadline:
                with job.lock:
                    # An SDK call already in progress must finish before releasing the SLM.
                    if job.started:
                        continue
                    job.canceled = True
                raise RuntimeError("Operation canceled or target thread did not respond.")
        if job.error is not None:
            raise job.error
        return job.value


class ScanImageSource(QtCore.QObject):
    """Camera-shaped interface, backed by complete scans rather than a live stream."""
    point_selected = QtCore.Signal(object)
    circle_selected = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._image = None
        self._time = 0.0

    def publish(self, image):
        with self._lock:
            self._image = image.copy()
            self._time = time.monotonic()

    def is_running(self):
        with self._lock:
            return self._image is not None

    def get_last_frame(self):
        with self._lock:
            return None if self._image is None else self._image.copy()

    def get_last_frame_time(self):
        with self._lock:
            return self._time

    def set_selected_point(self, point, emit=False):
        if emit:
            self.point_selected.emit(point)

    def set_selected_circle(self, center, radius, emit=False):
        if emit:
            self.circle_selected.emit((*center, radius))


class VortexProxy:
    def __init__(self, vortex, executor, canceled):
        self.vortex, self.executor, self.canceled = vortex, executor, canceled

    def __getattr__(self, name):
        if name not in ("get_offsets_mm", "get_zernike_values", "get_shape_params", "build_mask_with_params"):
            raise AttributeError(name)
        return lambda *args, **kwargs: self.executor.call(
            lambda: getattr(self.vortex, name)(*args, **kwargs), self.canceled
        )

    def bounds(self, mode):
        names = {
            "shift": ("dsb_offset_x_mm", "dsb_offset_y_mm"),
            "astig": ("dsb_astig_v", "dsb_astig_o"),
            "coma": ("dsb_coma_x", "dsb_coma_y"),
            "spher": ("dsb_spher",),
            "shape": ("dsb_alpha", "dsb_beta", "dsb_axis_rotation_deg"),
        }[mode]
        return self.executor.call(lambda: [
            (getattr(self.vortex, n).minimum(), getattr(self.vortex, n).maximum(),
             getattr(self.vortex, n).decimals()) for n in names
        ], self.canceled)


class SlmProxy:
    def __init__(self, worker, executor, shape, canceled):
        self.worker, self.executor, self.shape, self.canceled = worker, executor, shape, canceled

    def send_mask_to_slot(self, mask, slot):
        array = np.ascontiguousarray(mask, dtype=np.uint8)
        if array.shape != self.shape:
            raise ValueError(f"Mask shape {array.shape} does not match SLM {self.shape}.")

        def upload():
            if self.canceled.is_set():
                raise RuntimeError("Operation canceled.")
            slm = self.worker.slm
            if slm is None:
                raise SLMError("SLM is not connected.")
            rows, cols = array.shape
            # Keep the ndarray alive throughout the call and pass its existing buffer.
            # This fast path is confined to MATLAB; legacy write_frame_array is unchanged.
            pointer = np.ctypeslib.as_ctypes(array.reshape(-1))
            if slm._dll.Write_FMemArray(slm._bID(0), pointer, array.size, cols, rows, slot) != 1:
                raise SLMError("Failed to write MATLAB frame array.")
            slm.change_display_slot(slot)

        self.executor.call(upload, self.canceled)
        return True


class MatlabCostWorker(CostScanWorker):
    """Use the existing mask generation and cost evaluation with scan handshakes.

    A bounded directional search mirrors the camera search, with an explicit exit
    at minimum step and a per-mode evaluation budget for unattended operation.
    """
    def __init__(self, vortex, slm, source, settings, session, options):
        super().__init__(vortex, slm, source, settings)
        self.session, self.options = session, options
        self._history = []
        self._best_cost = float("inf")
        self._best_point = None

    def stop(self):
        super().stop()
        if not self.session.canceled.is_set():
            self.session.cancel()

    def _sleep_with_cancel(self, duration_s):
        # The inherited evaluator calls this immediately after sending the mask.
        # SlmProxy has already waited for successful upload AND display-slot change.
        super()._sleep_with_cancel(self._settings.settle_ms / 1000.0)
        image = self.session.request_scan(self.options["scan_timeout_s"], self._settings.scan_mode)
        self._camera.publish(image)

    def _run_scan(self):
        result = self._run_fast_search()
        if not self._running or self.session.canceled.is_set():
            raise RuntimeError("Optimization canceled.")
        # The last tested candidate is not necessarily the best one.
        kwargs = self._parameters(result["a"], result["b"], self._base, result["c"])
        mask = self._vortex.build_mask_with_params(**kwargs)
        self._slm.send_mask_to_slot(mask, self._settings.slot)
        super()._sleep_with_cancel(self._settings.settle_ms / 1000.0)
        result["parameters"] = kwargs
        result["dark_center_xy"] = list(self._current_dark)
        result["index_base"] = 0
        folder = self._output_folder()
        mask_path = folder / f"{self._settings.scan_mode}_best.bmp"
        params_path = folder / f"{self._settings.scan_mode}_result.json"
        Image.fromarray(mask).save(mask_path)
        result["mask_path"], result["parameters_path"] = str(mask_path), str(params_path)
        params_path.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        return result

    def _output_folder(self):
        folder = getattr(self.session, "output_dir", None)
        if folder is None:
            folder = Path(__file__).resolve().parent.parent / "out_mask" / "matlab_runs" / self.session.id
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _write_csv(self, rows, labels):
        path = self._output_folder() / f"{self._settings.scan_mode}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow([*labels, "cost", "step_x", "step_y"])
            writer.writerows(rows)
        return str(path)

    def _write_csv_shape(self, rows):
        path = self._output_folder() / "shape.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["alpha", "beta", "rotation_deg", "cost", "step_alpha", "step_beta", "step_rot_deg"])
            writer.writerows(rows)
        return str(path)

    def _parameters(self, a, b, base, c=None):
        kwargs = dict(base)
        mode = self._settings.scan_mode
        if mode == "shift":
            kwargs.update(offset_x_mm=a, offset_y_mm=b)
        elif mode == "astig":
            kwargs.update(c_astig_v=a, c_astig_o=b)
        elif mode == "coma":
            kwargs.update(c_coma_x=a, c_coma_y=b)
        elif mode == "shape":
            kwargs.update(alpha=a, beta=b, axis_rotation_deg=c)
        else:
            kwargs.update(c_spher=a)
        return kwargs

    def _run_fast_search(self):
        xs, ys, labels, self._base = self._scan_grid()
        mode = self._settings.scan_mode
        if mode == "shape":
            point = np.array([self._base["alpha"], self._base["beta"], self._base["axis_rotation_deg"]])
            steps = np.array([self._settings.shape_step_alpha, self._settings.shape_step_beta,
                              self._settings.shape_step_rot_deg], dtype=float)
        elif mode == "spher":
            point = np.array([xs[len(xs) // 2]])
            steps = np.array([self._settings.x_step_mm], dtype=float)
        else:
            point = np.array([xs[len(xs) // 2], ys[len(ys) // 2]])
            steps = np.array([self._settings.x_step_mm, self._settings.y_step_mm], dtype=float)
        bounds = np.array(self._vortex.bounds(mode))
        minimum = min(1.0, self._settings.fast_min_step / max(float(steps.max()), 1e-9))
        scale = 1.0
        reason = "minimum_step"

        def evaluate(candidate):
            if not self._running or self.session.canceled.is_set():
                raise RuntimeError("Optimization canceled.")
            a = float(candidate[0])
            b = float(candidate[1]) if candidate.size > 1 else a
            c = float(candidate[2]) if candidate.size > 2 else None
            cost = self._evaluate_cost(a, b, self._base, c)
            if not math.isfinite(cost):
                raise ValueError("The scan did not produce a finite donut score.")
            row = (a, b, c, cost, *(steps * scale))
            self._history.append(row)
            if cost < self._best_cost:
                self._best_cost, self._best_point = cost, candidate.copy()
            self.log.emit(f"MATLAB {mode}: parameters={candidate.tolist()}, cost={cost:.6g}")
            self.progress.emit(len(self._history), self.options["max_evaluations"])
            return cost

        best = evaluate(point)
        while len(self._history) < self.options["max_evaluations"]:
            if point.size == 1:
                directions = [np.array([1.0]), np.array([-1.0])]
            else:
                cx, cy = self._circle_center
                angle0 = math.atan2(self._current_dark[1] - cy, self._current_dark[0] - cx)
                directions = []
                for i in range(self._settings.angles_count):
                    angle = angle0 + 2 * math.pi * i / self._settings.angles_count
                    direction = [math.cos(angle), math.sin(angle)]
                    if point.size == 3:
                        direction.append(0.0)
                    directions.append(np.array(direction))
                if point.size == 3:
                    directions.extend([np.array([0., 0., 1.]), np.array([0., 0., -1.])])
            improved = False
            for direction in directions:
                while len(self._history) < self.options["max_evaluations"]:
                    candidate = np.clip(point + direction * steps * scale, bounds[:, 0], bounds[:, 1])
                    candidate = np.array([round(v, int(d)) for v, d in zip(candidate, bounds[:, 2])])
                    if np.allclose(candidate, point, rtol=0, atol=1e-12):
                        break
                    cost = evaluate(candidate)
                    if cost >= best:
                        break
                    point, best, improved = candidate, cost, True
                if improved:
                    break
            if improved:
                continue
            if scale <= minimum:
                break
            scale = max(minimum, scale / self._settings.fast_shrink_factor)
        if len(self._history) >= self.options["max_evaluations"]:
            reason = "evaluation_limit"
        point = self._best_point
        if mode == "shape":
            rows = [(r[0], r[1], r[2], r[3], r[4], r[5], r[6]) for r in self._history]
            csv_path = self._write_csv_shape(rows)
        else:
            rows = [(r[0], r[1], r[3], r[4], r[5] if len(r) > 5 else 0.0) for r in self._history]
            csv_path = self._write_csv(rows, labels)
        return {"a": float(point[0]), "b": float(point[1]) if point.size > 1 else float(point[0]),
                "c": float(point[2]) if point.size > 2 else None,
                "cost": self._best_cost, "evaluations": len(self._history),
                "reason": reason, "csv_path": csv_path}
