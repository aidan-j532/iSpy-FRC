import logging
import time

import numpy as np

from iSpy.plugins.bases import TrackerBase
from iSpy.vision.Object import Object
from iSpy.algorithms.KalmanTrack import KalmanTrack

_EMA_ALPHA = 0.3

class EKFTracker(TrackerBase):
    plugin_name = "ekf_tracker"

    breakdown_label = "EKF tracker"
    breakdown_color = "#f4a261"

    @classmethod
    def config_schema(cls) -> dict:
        return {
            "process_noise": {
                "type": "number",
                "label": "Process Noise",
                "hint": "Trust the motion model less (higher = track follows "
                "measurements faster, more responsive but noisier).",
                "default": 0.5,
            },
            "measurement_noise": {
                "type": "number",
                "label": "Measurement Noise",
                "hint": "Trust each detection less (higher = smoother, more "
                "laggy; lower = closer to raw detections).",
                "default": 0.1,
            },
            "distance_threshold": {
                "type": "number",
                "label": "Merge Distance (m)",
                "hint": "Detections closer than this to an existing tracked "
                "object (m) are merged into it instead of spawning a "
                "new one.",
                "default": 0.5,
            },
            "stale_threshold": {
                "type": "number",
                "label": "Stale Threshold (s)",
                "hint": "Tracked objects not seen for this many seconds are dropped.",
                "default": 1.0,
            },
        }

    def __init__(self, context: dict):
        super().__init__(context)
        self.logger = logging.getLogger(__name__)

        self.tracked_objects: list[Object] = []
        self._filters: dict[int, tuple[KalmanTrack, float]] = {}

        raw_threshold = self.config.get("distance_threshold", 0.5)
        if raw_threshold is None or raw_threshold < 0:
            self.distance_threshold = 0.5
            self.logger.warning(
                "distance_threshold invalid or missing, defaulting to 0.5"
            )
        else:
            self.distance_threshold = float(raw_threshold)

        raw_process = self.config.get("process_noise", 0.5)
        raw_measurement = self.config.get("measurement_noise", 0.1)
        self.process_noise = float(raw_process if raw_process is not None else 0.5)
        self.measurement_noise = float(
            raw_measurement if raw_measurement is not None else 0.1
        )
        self.stale_threshold = float(self.config.get("stale_threshold", 1.0))

    def _new_filter(self, position) -> KalmanTrack:
        """Build the per-track motion filter.

        Subclasses can override this to change the filter model without
        copying the matching and lifecycle logic.
        """
        return KalmanTrack(
            position,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
        )

    def update(
        self,
        new_detections: list[Object],
        robot_x: float = 0.0,
        robot_y: float = 0.0,
        robot_yaw: float = 0.0,
        robot_z: float = 0.0,
    ) -> list[Object]:

        for obj in self.tracked_objects:
            obj.update()

        self.tracked_objects = [o for o in self.tracked_objects if not o.destroyed]

        self._merge(new_detections)

        self._extrapolate_missing()

        return self.tracked_objects

    def _merge(self, detections: list[Object]):
        for det in detections:
            if not self._exists_and_update(det):
                det.alive_time = self.stale_threshold
                det.reset_time()
                self.tracked_objects.append(det)
                now = time.monotonic()
                self._filters[det.id] = (
                    self._new_filter(det.get_position()),
                    now,
                )

    def _exists_and_update(self, new_det: Object) -> bool:
        if not self.tracked_objects:
            return False

        for existing in self.tracked_objects:
            if existing.id == new_det.id:
                self._update_existing(existing, new_det)
                return True

        new_pos = np.array(new_det.get_position())

        for existing in self.tracked_objects:
            existing_pos = np.array(existing.get_position())

            if np.isnan(new_pos).any() or np.isnan(existing_pos).any():
                continue

            if np.linalg.norm(new_pos - existing_pos) < self.distance_threshold:
                if not self._same_identity(new_det, existing):
                    continue

                self._update_existing(existing, new_det, new_pos)
                return True

        return False

    def _update_existing(
        self, existing: Object, new_det: Object, new_pos: np.ndarray | None = None
    ) -> None:
        existing.reset_time()
        if new_pos is None:
            new_pos = np.array(new_det.get_position())

        now = time.monotonic()
        filt, last_t = self._filters.get(existing.id, (None, None))
        if filt is None:
            filt = self._new_filter(existing.get_position())
        dt = (now - last_t) if last_t is not None else 0.0
        smoothed = filt.predict_measure(dt, new_pos)
        self._filters[existing.id] = (filt, now)

        existing.x = float(smoothed[0])
        existing.y = float(smoothed[1])
        existing.z = float(smoothed[2])

        for attribute in ("roll", "pitch", "yaw"):
            previous = getattr(existing, attribute)
            current = getattr(new_det, attribute)
            delta = (current - previous + np.pi) % (2 * np.pi) - np.pi
            setattr(
                existing,
                attribute,
                (previous + _EMA_ALPHA * delta) % (2 * np.pi),
            )

        existing.name = new_det.name
        existing.confidence = new_det.confidence
        existing.vis_meta = dict(new_det.vis_meta or {})
        existing.keypoints_3d = new_det.keypoints_3d
        existing.ray_origin = new_det.ray_origin
        existing.ray_direction = new_det.ray_direction
        existing.depth_source = new_det.depth_source
        existing.vis_type = new_det.vis_type
        existing.source_camera = new_det.source_camera
        existing.source_cameras = list(new_det.source_cameras)

    def _extrapolate_missing(self):
        now = time.monotonic()
        for obj in self.tracked_objects:
            entry = self._filters.get(obj.id)
            if entry is None:
                continue
            filt, last_t = entry
            dt = now - last_t if last_t is not None else 0.0
            if dt <= 0.0:
                continue
            forecast = filt.extrapolate(dt)
            obj.x = float(forecast[0])
            obj.y = float(forecast[1])
            obj.z = float(forecast[2])

    @staticmethod
    def _same_identity(a: Object, b: Object) -> bool:
        name_a = getattr(a, "name", "") or ""
        name_b = getattr(b, "name", "") or ""
        if not name_a and not name_b:
            return True
        return bool(name_a) and bool(name_b) and name_a == name_b

    def get_tracked_objects(self) -> list[Object]:
        return self.tracked_objects

    def run(self):
        return self.tracked_objects

    def stop(self):
        self.tracked_objects.clear()
        self._filters.clear()
