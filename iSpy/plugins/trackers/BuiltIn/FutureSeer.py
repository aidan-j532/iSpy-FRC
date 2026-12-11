"""FutureSeer: predictive object tracking with a 3D field view.

FutureSeer keeps the EKF tracker's identity matching and smoothing, then
projects every live track forward along its estimated velocity. The projected
path and its endpoint are published to the 3D viewer as overlays, so the field
shows not just where an object is, but where it is likely to be.
"""

from __future__ import annotations

import itertools
import logging
import math
import time

import numpy as np

from iSpy import units as unit_packs
from iSpy.algorithms.KalmanTrack import KalmanTrack

# Import the module, not the class: the plugin loader registers every
# TrackerBase subclass it finds in a plugin file, so importing EKFTracker
# directly would register a second "ekf_tracker".
import iSpy.plugins.trackers.BuiltIn.EKFTracker as _ekf_tracker_module

_DEFAULT_COLOR = "#38bdf8"
_GHOST_COLOR = "#f59e0b"
_overlay_serial = itertools.count(1)


class _FutureSeerFilter(KalmanTrack):
    """Constant-velocity filter with process noise scaled by elapsed time.

    ``KalmanTrack`` adds its full process-noise matrix on every predict, which
    makes the same settings behave differently at 15 fps and 60 fps. Scaling Q
    by dt keeps the smoothing consistent across loop rates.
    """

    def predict(self, dt: float) -> np.ndarray:
        dt = max(float(dt), 0.0)
        transition = np.eye(6)
        transition[0, 3] = dt
        transition[1, 4] = dt
        transition[2, 5] = dt
        self.x = transition @ self.x
        self.P = (
            transition @ self.P @ transition.T
            + self.Q * max(dt, 1e-3)
        )
        return self.x


class FutureSeer(_ekf_tracker_module.EKFTracker):
    """Predictive object tracker that draws future motion in the 3D field.

    Use it in place of ``ekf_tracker`` when you want smoothed tracks plus a
    forward-looking path. Each track gets a cyan prediction line and an amber
    ghost marker at the end of the horizon.
    """

    plugin_name = "FRC/future_seer"

    breakdown_label = "FutureSeer"
    breakdown_color = "#38bdf8"

    @classmethod
    def config_schema(cls) -> dict:
        schema = dict(super().config_schema())
        schema.update(
            {
                "prediction_horizon_s": {
                    "type": "number",
                    "label": "Prediction Horizon (s)",
                    "hint": "How far ahead the 3D field projects each track. "
                    "Set 0 to keep tracking without drawing predictions.",
                    "default": 1.0,
                },
                "prediction_steps": {
                    "type": "number",
                    "label": "Prediction Steps",
                    "hint": "Number of line segments in the projected path. "
                    "Higher is smoother but costs a little more per track.",
                    "default": 12,
                },
                "show_prediction_path": {
                    "type": "toggle",
                    "label": "Show Prediction Path",
                    "hint": "Draw the projected motion line in the 3D viewer.",
                    "default": True,
                },
                "show_camera_overlay": {
                    "type": "toggle",
                    "label": "Show On Camera Feed",
                    "hint": "Draw the projected path and horizon marker on the "
                    "live camera feed.",
                    "default": True,
                },
                "show_prediction_marker": {
                    "type": "toggle",
                    "label": "Show Horizon Marker",
                    "hint": "Draw a ghost marker where the track is predicted "
                    "to be at the end of the horizon.",
                    "default": True,
                },
                "prediction_color": {
                    "type": "text",
                    "label": "Prediction Color",
                    "hint": "Hex color for the projected path, for example "
                    "#38bdf8.",
                    "default": _DEFAULT_COLOR,
                },
                "prediction_width": {
                    "type": "number",
                    "label": "Prediction Line Width",
                    "hint": "Pixel width of the projected path.",
                    "default": 3.0,
                },
                "prediction_marker_radius_m": {
                    "type": "number",
                    "label": "Horizon Marker Radius (m)",
                    "hint": "Radius of the ghost marker in meters. The viewer "
                    "converts it to the active unit pack.",
                    "default": 0.06,
                },
                "min_speed_m_s": {
                    "type": "number",
                    "label": "Minimum Speed (m/s)",
                    "hint": "Optional speed cutoff for drawing predictions. Set "
                    "to 0 to show every detected track, including stationary ones.",
                    "default": 0.0,
                },
                "min_track_age_s": {
                    "type": "number",
                    "label": "Minimum Track Age (s)",
                    "hint": "Optional warm-up before drawing predictions. Set to "
                    "0 to show detections immediately.",
                    "default": 0.0,
                },
                "min_detection_confidence": {
                    "type": "number",
                    "label": "Minimum Detection Confidence",
                    "hint": "Ignore detections below this confidence (0 disables).",
                    "default": 0.0,
                },
                "missed_prediction_timeout_s": {
                    "type": "number",
                    "label": "Missed Prediction Timeout (s)",
                    "hint": "Fade predictions after a track has not seen a fresh "
                    "detection for this long.",
                    "default": 0.5,
                },
                "max_prediction_speed_m_s": {
                    "type": "number",
                    "label": "Maximum Prediction Speed (m/s)",
                    "hint": "Reject implausible velocity spikes above this limit.",
                    "default": 10.0,
                },
                "adaptive_horizon": {
                    "type": "toggle",
                    "label": "Adaptive Prediction Horizon",
                    "hint": "Shorten predictions while tracks are young, uncertain, "
                    "or recently missed.",
                    "default": True,
                },
            }
        )
        return schema

    def __init__(self, context: dict):
        super().__init__(context)
        self.logger = logging.getLogger(__name__)

        self._viewer = self.context.get("viewer3d")
        self._overlay_prefix = f"future_seer:{next(_overlay_serial)}"
        self._overlay_ids: set[str] = set()
        self._unit = self._resolve_unit()
        self._track_birth: dict[int, float] = {}
        self._smoothed_velocity: dict[int, np.ndarray] = {}

        self.prediction_horizon_s = self._clamp_float(
            self.config.get("prediction_horizon_s", 1.0), 0.0, 10.0, 1.0
        )
        self.prediction_steps = self._clamp_int(
            self.config.get("prediction_steps", 12), 1, 64, 12
        )
        self.show_prediction_path = self._as_bool(
            self.config.get("show_prediction_path", True), True
        )
        self.show_camera_overlay = self._as_bool(
            self.config.get("show_camera_overlay", True), True
        )
        self.show_prediction_marker = self._as_bool(
            self.config.get("show_prediction_marker", True), True
        )
        self.prediction_color = self._color(
            self.config.get("prediction_color", _DEFAULT_COLOR), _DEFAULT_COLOR
        )
        self.prediction_width = self._clamp_float(
            self.config.get("prediction_width", 3.0), 1.0, 12.0, 3.0
        )
        self.prediction_marker_radius_m = self._clamp_float(
            self.config.get("prediction_marker_radius_m", 0.06),
            0.005,
            1.0,
            0.06,
        )
        self.min_speed_m_s = self._clamp_float(
            self.config.get("min_speed_m_s", 0.0), 0.0, 10.0, 0.0
        )
        self.min_track_age_s = self._clamp_float(
            self.config.get("min_track_age_s", 0.0), 0.0, 10.0, 0.0
        )
        self.min_detection_confidence = self._clamp_float(
            self.config.get("min_detection_confidence", 0.0), 0.0, 1.0, 0.0
        )
        self.missed_prediction_timeout_s = self._clamp_float(
            self.config.get("missed_prediction_timeout_s", 0.5),
            0.0,
            10.0,
            0.5,
        )
        self.max_prediction_speed_m_s = self._clamp_float(
            self.config.get("max_prediction_speed_m_s", 10.0),
            0.1,
            100.0,
            10.0,
        )
        self.adaptive_horizon = self._as_bool(
            self.config.get("adaptive_horizon", True), True
        )

    def _resolve_unit(self) -> str:
        config = self.global_config
        if config is None:
            return "frc"
        try:
            unit = config.get("unit", "frc")
        except Exception:
            return "frc"
        return str(unit or "frc")

    def _new_filter(self, position) -> KalmanTrack:
        return _FutureSeerFilter(
            position,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
        )

    def update(
        self,
        new_detections,
        robot_x: float = 0.0,
        robot_y: float = 0.0,
        robot_yaw: float = 0.0,
        robot_z: float = 0.0,
    ):
        if self.min_detection_confidence > 0.0:
            new_detections = [
                obj
                for obj in (new_detections or [])
                if float(getattr(obj, "confidence", 0.0) or 0.0)
                >= self.min_detection_confidence
            ]
        tracked = super().update(
            new_detections, robot_x, robot_y, robot_yaw, robot_z
        )
        now = time.monotonic()
        live_ids = {obj.id for obj in tracked}
        for track_id in live_ids:
            self._track_birth.setdefault(track_id, now)
        for track_id in (
            set(self._track_birth)
            | set(self._smoothed_velocity)
        ) - live_ids:
            self._track_birth.pop(track_id, None)
            self._smoothed_velocity.pop(track_id, None)
        self._publish_predictions()
        return tracked

    def _publish_predictions(self) -> None:
        now = time.monotonic()

        # Drop filters for tracks that have already been retired.
        live_ids = {obj.id for obj in self.tracked_objects}
        for track_id in list(self._filters):
            if track_id not in live_ids:
                self._filters.pop(track_id, None)
            if track_id not in live_ids:
                self._track_birth.pop(track_id, None)
                self._smoothed_velocity.pop(track_id, None)

        desired: dict[str, dict] = {}
        for obj in self.tracked_objects:
            entry = self._filters.get(obj.id)
            if entry is None:
                continue
            filt, last_t = entry
            dt_now = max(0.0, now - last_t) if last_t is not None else 0.0
            velocity = np.asarray(filt.get_velocity(), dtype=float)
            if not np.all(np.isfinite(velocity)):
                continue

            # The pipeline tracks a bottom-centre ground point (the object's
            # feet).  Draw from the middle of the detection instead, without
            # changing the tracked position used for matching/distance.
            center_offset = np.zeros(3, dtype=float)
            obj_meta = getattr(obj, "vis_meta", None)
            if isinstance(obj_meta, dict) and "center_offset" in obj_meta:
                candidate = np.asarray(obj_meta["center_offset"], dtype=float)
                if candidate.shape == (3,) and np.all(np.isfinite(candidate)):
                    center_offset = candidate

            speed_out = float(np.linalg.norm(velocity))
            unit_scale = max(unit_packs.meters_to_output(self._unit), 1e-9)
            speed_m_s = speed_out / unit_scale

            previous_velocity = self._smoothed_velocity.get(obj.id)
            if previous_velocity is None:
                smoothed_velocity = velocity
            else:
                smoothing = 0.35
                smoothed_velocity = (
                    smoothing * velocity
                    + (1.0 - smoothing) * previous_velocity
                )
            self._smoothed_velocity[obj.id] = smoothed_velocity

            speed_limit_native = self.max_prediction_speed_m_s * unit_scale
            smoothed_speed = float(np.linalg.norm(smoothed_velocity))
            if smoothed_speed > speed_limit_native:
                smoothed_velocity = (
                    smoothed_velocity / smoothed_speed * speed_limit_native
                )

            track_age = max(
                0.0,
                now - self._track_birth.get(obj.id, now),
            )
            covariance = getattr(filt, "P", None)
            uncertainty_native = 0.0
            if covariance is not None:
                covariance = np.asarray(covariance, dtype=float)
                if covariance.shape == (6, 6) and np.all(np.isfinite(covariance)):
                    uncertainty_native = float(
                        np.sqrt(max(0.0, np.trace(covariance[:3, :3]) / 3.0))
                    )
            reliability = 1.0
            if self.min_track_age_s > 0.0:
                reliability *= min(1.0, track_age / self.min_track_age_s)
            if smoothed_speed > 0.0:
                reliability *= max(
                    0.25,
                    1.0 - min(1.0, uncertainty_native / max(smoothed_speed, 0.25)),
                )
            if dt_now > 0.0:
                reliability *= max(
                    0.15,
                    1.0 - min(
                        1.0,
                        dt_now / max(self.missed_prediction_timeout_s, 0.01),
                    ),
                )
            reliability = float(min(1.0, max(0.0, reliability)))

            horizon = self.prediction_horizon_s
            if self.adaptive_horizon:
                horizon *= 0.5 + 0.5 * reliability

            missed = dt_now > self.missed_prediction_timeout_s
            smoothed_speed_m_s = float(np.linalg.norm(smoothed_velocity)) / unit_scale
            want_prediction = (
                horizon > 0.0
                and track_age >= self.min_track_age_s
                and not missed
                and smoothed_speed_m_s >= self.min_speed_m_s
                and reliability >= 0.25
            )
            endpoint = (
                filt.get_position()
                + smoothed_velocity * (dt_now + horizon)
                + center_offset
            )
            if not np.all(np.isfinite(endpoint)):
                continue
            published_endpoint = unit_packs.published_point_from_native(
                endpoint, self._unit
            )

            native_points: list[list[float]] = []
            published_points: list[list[float]] = []
            wants_path = (
                want_prediction
                and (
                    self.show_camera_overlay
                    or self.show_prediction_path
                    or self.show_prediction_marker
                )
            )
            if wants_path:
                for index in range(self.prediction_steps + 1):
                    t = horizon * index / self.prediction_steps
                    point = (
                        filt.get_position()
                        + smoothed_velocity * (dt_now + t)
                        + center_offset
                    )
                    if not np.all(np.isfinite(point)):
                        native_points = []
                        published_points = []
                        break
                    native_points.append([float(value) for value in point])
                    published_points.append(
                        [
                            float(value)
                            for value in unit_packs.published_point_from_native(
                                point, self._unit
                            )
                        ]
                    )

            if not isinstance(getattr(obj, "vis_meta", None), dict):
                obj.vis_meta = {}
            metadata = {
                "velocity": [float(value) for value in velocity],
                "smoothed_velocity": [
                    float(value) for value in smoothed_velocity
                ],
                "speed": float(np.linalg.norm(smoothed_velocity)),
                "speed_m_s": smoothed_speed_m_s,
                "track_age_s": track_age,
                "missed_s": dt_now,
                "reliability": reliability,
                "uncertainty_m": uncertainty_native / unit_scale,
                "detection_confidence": float(
                    getattr(obj, "confidence", 0.0) or 0.0
                ),
                "predicted": (
                    published_points[-1]
                    if published_points
                    else [float(value) for value in published_endpoint]
                ),
                "horizon_s": horizon,
                "unit": self._unit,
                "camera_overlay": self.show_camera_overlay,
                "color": self.prediction_color,
                "width": self.prediction_width,
            }
            if native_points:
                metadata["path"] = native_points
                metadata["path_published"] = published_points
            obj.vis_meta["future_seer"] = metadata

            if not published_points:
                continue

            current = published_points[0]
            label = f"{getattr(obj, 'name', 'object')} #{obj.id}"
            if self.show_prediction_path and len(published_points) >= 2:
                desired[f"{self._overlay_prefix}:{obj.id}:path"] = {
                    "type": "polyline",
                    "x": current[0],
                    "y": current[1],
                    "z": current[2],
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "color": self.prediction_color,
                    "label": f"{label} +{horizon:g}s",
                    "data": {
                        "points": published_points,
                        "width": self.prediction_width,
                        "opacity": 0.85,
                    },
                }
            if self.show_prediction_marker:
                marker = published_points[-1]
                desired[f"{self._overlay_prefix}:{obj.id}:marker"] = {
                    "type": "sphere",
                    "x": marker[0],
                    "y": marker[1],
                    "z": marker[2],
                    "roll": 0.0,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "color": _GHOST_COLOR,
                    "label": (
                        f"{label} predicted "
                        f"{smoothed_speed_m_s:.2f} m/s "
                        f"({reliability:.0%})"
                    ),
                    "data": {
                        "radius": self.prediction_marker_radius_m * unit_scale,
                        "reliability": reliability,
                        "speed_m_s": smoothed_speed_m_s,
                    },
                }

        self._sync_overlays(desired)

    def _sync_overlays(self, desired: dict[str, dict]) -> None:
        if self._viewer is None:
            self._overlay_ids.clear()
            return
        for overlay_id, overlay in desired.items():
            self._viewer.add_overlay(overlay_id, overlay)
        for overlay_id in self._overlay_ids - set(desired):
            self._viewer.remove_overlay(overlay_id)
        self._overlay_ids = set(desired)

    @staticmethod
    def _clamp_float(value, low: float, high: float, default: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return float(default)
        if not math.isfinite(number):
            return float(default)
        return min(high, max(low, number))

    @staticmethod
    def _clamp_int(value, low: int, high: int, default: int) -> int:
        try:
            number = int(float(value))
        except (TypeError, ValueError, OverflowError):
            return int(default)
        return min(high, max(low, number))

    @staticmethod
    def _as_bool(value, default: bool) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        if value is None:
            return default
        return bool(value)

    @staticmethod
    def _color(value, default: str) -> str:
        text = str(value or "").strip()
        if text.startswith("#") and len(text) in (4, 7):
            try:
                int(text[1:], 16)
            except ValueError:
                return default
            if len(text) == 4:
                text = "#" + "".join(ch * 2 for ch in text[1:])
            return text
        return default

    def stop(self):
        self._sync_overlays({})
        super().stop()
