import time
import math
from pathlib import Path

from iSpy.vision.pipelines.base import VisionPipeline
from iSpy.vision.Object import Object
from iSpy.vision import triangulation
import cv2
import numpy as np
import logging
import threading
from iSpy.units import inches_to_output


class _BatchItem:
    __slots__ = ("preprocessed", "orig_shape", "event", "result", "error")

    def __init__(self, preprocessed: np.ndarray, orig_shape):
        self.preprocessed = preprocessed
        self.orig_shape = orig_shape
        self.event = threading.Event()
        self.result = None
        self.error: BaseException | None = None


class SharedEngineBatcher:
    """Coalesce preprocessed frames from multiple cameras into one TRT launch.

    Activated only when two or more cameras share the exact same TensorRT
    engine file with ``max_batch_size > 1`` and ``requested_batch_size > 1``.
    Each camera still preprocesses, annotates, and maps ROI offsets on its own
    thread, so ``frame_offset`` and ``full_shape`` stay isolated per camera.
    """

    def __init__(
        self,
        model,
        max_batch_size: int,
        wait_s: float = 0.005,
    ):
        self.model = model
        self.max_batch_size = max(1, int(max_batch_size))
        self.wait_s = max(0.0, float(wait_s))
        self._cond = threading.Condition()
        self._pending: list[_BatchItem] = []
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="SharedEngineBatcher",
        )
        self._thread.start()

    def infer(self, preprocessed: np.ndarray, orig_shape):
        item = _BatchItem(preprocessed, orig_shape)
        with self._cond:
            if self._stopped:
                raise RuntimeError("SharedEngineBatcher is stopped")
            self._pending.append(item)
            if len(self._pending) >= self.max_batch_size:
                self._cond.notify()
            elif len(self._pending) == 1:
                self._cond.notify()
        item.event.wait()
        if item.error is not None:
            raise item.error
        return item.result

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            pending = self._pending
            self._pending = []
            self._cond.notify_all()
        for item in pending:
            item.error = RuntimeError("SharedEngineBatcher stopped")
            item.event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._pending and not self._stopped:
                    self._cond.wait(timeout=0.05)
                if not self._pending and self._stopped:
                    return
                if len(self._pending) < self.max_batch_size and self.wait_s > 0:
                    deadline = time.perf_counter() + self.wait_s
                    while (
                        len(self._pending) < self.max_batch_size
                        and not self._stopped
                    ):
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            break
                        self._cond.wait(timeout=remaining)
                batch = self._pending[: self.max_batch_size]
                del self._pending[: len(batch)]
            self._flush(batch)

    def _flush(self, batch: list[_BatchItem]) -> None:
        if not batch:
            return
        actual_n = len(batch)
        tensors = [item.preprocessed for item in batch]
        shapes = [item.orig_shape for item in batch]
        engine_max = max(1, int(getattr(self.model, "max_batch_size", 1) or 1))
        is_dynamic = bool(getattr(self.model, "is_dynamic_batch", False))
        # Fixed-batch engines reject partial batches at set_input_shape(), so
        # pad a timed-out flush by repeating the last frame and drop the extras.
        if not is_dynamic and actual_n < engine_max:
            pad_count = engine_max - actual_n
            tensors = tensors + [tensors[-1]] * pad_count
            shapes = shapes + [shapes[-1]] * pad_count
        try:
            results = self.model._infer_engine_batch(tensors, shapes)
            if len(results) < actual_n:
                raise RuntimeError(
                    f"Shared engine batch returned {len(results)} result(s) "
                    f"for {actual_n} frame(s)"
                )
        except BaseException as exc:
            for item in batch:
                item.error = exc
                item.event.set()
            return
        for item, result in zip(batch, results[:actual_n]):
            item.result = result
            item.event.set()


class MultipleCameraHandler:
    def __init__(self, cameras: list[VisionPipeline], config=None):
        self.cameras = cameras
        self.logger = logging.getLogger(__name__)
        self._stopped = False
        self._max_residual = (
            config.get("triangulation_max_residual", 0.5) if config else 0.5
        )
        self._match_gate = (
            config.get("triangulation_match_distance", 2.0) if config else 2.0
        )
        unit = str((config or {}).get("unit", "frc")).lower().strip()
        self._inches_to_output_unit = inches_to_output(unit)

        self._objects: list[list[Object]] = [[] for _ in cameras]
        self._frames = [None] * len(cameras)
        self._locks = [threading.Lock() for _ in cameras]
        self._fresh = [threading.Event() for _ in cameras]
        self._stop_events = [threading.Event() for _ in cameras]
        self._shared_batchers: list[SharedEngineBatcher] = []
        self._threads = []

        self._attach_shared_engine_batchers()

        for i, cam in enumerate(cameras):
            self._threads.append(
                threading.Thread(target=self._camera_loop, args=(i, cam), daemon=True)
            )
            self._threads[-1].start()

    def _attach_shared_engine_batchers(self) -> None:
        groups: dict[str, list[VisionPipeline]] = {}
        for cam in self.cameras:
            model = getattr(cam, "model", None)
            if model is None or getattr(model, "model_type", None) != "engine":
                continue
            engine_max = max(1, int(getattr(model, "max_batch_size", 1) or 1))
            requested = max(1, int(getattr(cam, "requested_batch_size", 1) or 1))
            model_file = getattr(cam, "yolo_model_file", None) or ""
            if engine_max <= 1 or requested <= 1 or not model_file:
                continue
            key = str(Path(model_file).resolve())
            groups.setdefault(key, []).append(cam)

        for key, group in groups.items():
            if len(group) < 2:
                continue
            leader_model = group[0].model
            engine_max = max(1, int(getattr(leader_model, "max_batch_size", 1) or 1))
            is_dynamic = bool(getattr(leader_model, "is_dynamic_batch", False))
            max_requested = max(
                1, max(int(getattr(c, "requested_batch_size", 1) or 1) for c in group)
            )
            target_batch = (
                min(engine_max, max_requested, len(group))
                if is_dynamic
                else engine_max
            )
            if target_batch <= 1:
                continue
            batcher = SharedEngineBatcher(leader_model, max_batch_size=target_batch)
            self._shared_batchers.append(batcher)
            for cam in group:
                cam._shared_batcher = batcher
            self.logger.info(
                "Cross-camera TensorRT batcher active for %d cameras on %s "
                "(target_batch=%d, engine_max=%d, dynamic=%s)",
                len(group),
                Path(key).name,
                target_batch,
                engine_max,
                is_dynamic,
            )

    @staticmethod
    def _camera_name(camera, index: int) -> str:
        for attr in ("config", "_camera_config"):
            cfg = getattr(camera, attr, None)
            if cfg is None:
                continue
            try:
                name = cfg.get("name") if hasattr(cfg, "get") else None
            except Exception:
                name = None
            if name:
                return str(name)
        return f"Camera {index + 1}"

    def _camera_loop(self, i: int, camera: VisionPipeline):
        stop_event = self._stop_events[i]
        last_timestamp = None
        while not self._stopped and not stop_event.is_set():
            if getattr(camera, "is_image", False):
                time.sleep(0.01)
            else:
                timestamp = getattr(camera, "frame_timestamp", None)
                if timestamp is not None and timestamp == last_timestamp:
                    time.sleep(0.005)
                    continue
                last_timestamp = timestamp
            try:
                if camera.in_calibration_mode():
                    objects, frame = [], camera.get_raw_frame()
                else:
                    objects, frame = camera.run()
                if frame is None:
                    objects, frame = [], camera.get_frame()
            except Exception as e:
                self.logger.warning(f"Camera {camera.source} error: {e}")
                objects, frame = [], camera.get_frame()
                time.sleep(0.05)  # Dont starve CPU
            try:
                camera_name = self._camera_name(camera, i)
                tagged = []
                for obj in objects or []:
                    if not getattr(obj, "source_cameras", None):
                        try:
                            obj.source_cameras = [camera_name]
                            obj.source_camera = camera_name
                        except Exception:
                            pass
                    tagged.append(obj)
                with self._locks[i]:
                    self._objects[i] = tagged
                    self._frames[i] = frame
                self._fresh[i].set()
            except Exception:
                pass

    def predict(self) -> list[Object]:
        for event in self._fresh:
            if not event.wait(timeout=0.2):
                self.logger.debug("Camera timed out waiting for fresh frame")
            event.clear()

        per_camera: list[list[Object]] = []
        for i in range(len(self.cameras)):
            with self._locks[i]:
                per_camera.append(list(self._objects[i]))

        return self._merge_with_triangulation(per_camera)

    def _merge_with_triangulation(
        self, per_camera: list[list["Object"]]
    ) -> list["Object"]:
        used: set[tuple[int, int]] = set()
        merged: list[Object] = []

        for cam_a in range(len(per_camera)):
            for idx_a, obj_a in enumerate(per_camera[cam_a]):
                if (cam_a, idx_a) in used:
                    continue
                best = None  # (residual, cam_b, idx_b, point)
                if obj_a.ray_origin is not None:
                    for cam_b in range(cam_a + 1, len(per_camera)):
                        for idx_b, obj_b in enumerate(per_camera[cam_b]):
                            if (cam_b, idx_b) in used:
                                continue
                            if obj_b.name != obj_a.name or obj_b.ray_origin is None:
                                continue
                            rough = math.hypot(obj_a.x - obj_b.x, obj_a.y - obj_b.y)
                            if rough > self._match_gate:
                                continue
                            ray_a = triangulation.Ray(
                                obj_a.ray_origin, obj_a.ray_direction
                            )
                            ray_b = triangulation.Ray(
                                obj_b.ray_origin, obj_b.ray_direction
                            )
                            result = triangulation.closest_point_between_rays(
                                ray_a, ray_b, max_residual=self._max_residual
                            )
                            if result is None:
                                continue
                            point, residual = result
                            if best is None or residual < best[0]:
                                best = (residual, cam_b, idx_b, point)

                if best is not None:
                    residual, cam_b, idx_b, point = best
                    obj_a.x, obj_a.y, obj_a.z = (
                        float(point[0]) * self._inches_to_output_unit,
                        float(point[1]) * self._inches_to_output_unit,
                        float(point[2]) * self._inches_to_output_unit,
                    )
                    obj_a.depth_source = "triangulated"
                    sources = list(getattr(obj_a, "source_cameras", None) or [])
                    for source in getattr(obj_b, "source_cameras", None) or []:
                        if source not in sources:
                            sources.append(source)
                    try:
                        obj_a.source_cameras = sources
                        if not getattr(obj_a, "source_camera", None) and sources:
                            obj_a.source_camera = sources[0]
                    except Exception:
                        pass
                    used.add((cam_b, idx_b))

                used.add((cam_a, idx_a))
                merged.append(obj_a)

        return merged

    def get_combined_frame(self, display_width=640):
        frames = []
        for i, cam in enumerate(self.cameras):
            with self._locks[i]:
                f = self._frames[i]
            if f is None:
                f = cam.get_frame()
            if f is not None:
                frames.append(f.copy())

        if not frames:
            return None
        if len(frames) == 1:
            f = frames[0]
        else:
            target_h = min(f.shape[0] for f in frames)
            resized = []
            for f in frames:
                h, w = f.shape[:2]
                if h != target_h:
                    new_w = int(w * (target_h / h))
                    f = cv2.resize(f, (new_w, target_h), interpolation=cv2.INTER_AREA)
                resized.append(f)
            f = np.hstack(resized)

        h, w = f.shape[:2]
        if w > display_width:
            scale = display_width / w
            f = cv2.resize(
                f, (display_width, int(h * scale)), interpolation=cv2.INTER_AREA
            )
        return f

    def get_camera_frames(self) -> dict[str, np.ndarray]:
        result = {}
        for i, cam in enumerate(self.cameras):
            with self._locks[i]:
                f = self._frames[i]
            if f is None:
                continue
            name = (
                cam.config.get("name", f"Camera {i + 1}")
                if hasattr(cam, "config")
                else f"Camera {i + 1}"
            )
            result[name] = f.copy()
        return result

    def destroy(self):
        self._stopped = True
        for batcher in getattr(self, "_shared_batchers", ()):
            batcher.stop()
        for cam in self.cameras:
            cam.destroy()
