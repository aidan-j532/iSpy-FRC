import logging
import os
import signal
import threading
import time
from collections import deque
from pathlib import Path

from iSpy.vision.transforms import Transform2D as Pose2d, _as_transform as _as_pose2d

from iSpy.config.iSpyConfig import iSpyAddonConfig, iSpyConfig
from iSpy.core import network_policy, performance
from iSpy.core.control_channel import ControlServer, update_service_state
from iSpy.core.rollback import RollBack
from iSpy.plugins._loader import load_plugins
from iSpy.plugins.bases import (
    FrameProcessorBase,
    TrackerBase,
    UtilityBase,
    find_duplicate_output_keys,
)
from iSpy.utilities.MultipleCameraHandler import MultipleCameraHandler
from iSpy.validations.model_validator import (
    enforce_model_organization,
    validate_model_organization,
)
from iSpy.vision.pipelines.base import OfflineUnavailablePipeline, VisionPipeline
from iSpy.web.Backend.WebApp import create_app

PROJECT_ROOT = Path(__file__).resolve()
while not (PROJECT_ROOT / "plugins").exists():
    if PROJECT_ROOT.parent == PROJECT_ROOT:
        raise RuntimeError("Could not locate 'plugins' directory above iSpy.py")
    PROJECT_ROOT = PROJECT_ROOT.parent

_PLUGIN_ROOT = PROJECT_ROOT / "plugins"

class iSpy:
    def __init__(
        self,
        config: iSpyConfig,
        cameras: list[VisionPipeline] | None = None,
        web_app=None,
        dry: bool = False,
    ):
        self.config = config
        self._dry = bool(dry)
        self.logger = logging.getLogger(__name__)
        update_service_state(phase="initializing vision")

        self.web_app = web_app
        if self.web_app is None and (self._dry or performance.effective_app_mode(config)):
            update_service_state(phase="starting web UI", web_enabled=True)
            if performance.web_forced_on() and not performance.get_profile().web_enabled:
                self.logger.warning(
                    "ISPY_FORCE_WEB: web UI forced on for this run despite "
                    "performance profile %s (%d) - nothing is saved.",
                    performance.get_profile().label,
                    performance.get_level(),
                )
            self.web_app = create_app(cameras=[], config=config)
            threading.Thread(
                target=self.web_app.run, daemon=True, name="iSpyWebServer"
            ).start()

        if self._dry:
            self.logger.info("Dry run: skipping camera/pipeline initialization.")
            cameras = []
        elif cameras is None:
            cameras = self._build_cameras_from_config(config)
        self.cameras = cameras
        self._warn_batch_size_mismatch()

        # Frame deduplication + effective FPS tracking.
        # _last_processed_ts maps camera id -> last processed frame timestamp,
        # so we can skip the heavy pipeline when a camera re-sends the same frame.
        self._last_processed_ts: dict[int, float | None] = {}
        # Last completed loop payload per camera/handler. Duplicate-timestamp
        # ticks reuse the annotated result instead of synthesizing a raw one.
        self._last_solo_results: dict[int, dict] = {}
        self._last_multi_results: dict[int, dict] = {}
        # Timestamps of each unique frame that fully completed the pipeline.
        # Used to compute honest "new detections per second" FPS.
        self._completed_frame_times: deque = deque()

        self.shutdown_event = threading.Event()
        self.restart_requested = False
        self.pause_event = threading.Event()
        os.makedirs("Outputs", exist_ok=True)

        signal.signal(signal.SIGINT, lambda *_: self._handle_shutdown())
        signal.signal(signal.SIGTERM, lambda *_: self._handle_shutdown())

        if len(cameras) == 0:
            if not self._dry:
                self.logger.warning("No cameras provided - vision will not run.")
            self.camera_handler = None
        elif len(cameras) == 1:
            self.logger.info("Single camera mode.")
            self.camera_handler = None
        else:
            self.logger.info("%d cameras - multi mode.", len(cameras))
            self.camera_handler = MultipleCameraHandler(cameras, config)
        if self.web_app is not None:
            self.web_app.set_cameras(self.cameras)

        from iSpy.plugins.selection import SelectionState

        self.selection = SelectionState()

        self._base_context = {
            "config": config,
            "global_config": config,
            "cameras": self.cameras,
            "flask_app": self.web_app.flask_app if self.web_app else None,
            "vision_instance": self,
            "viewer3d": self.web_app.modules.get("viewer3d") if self.web_app else None,
            "selection": self.selection,
        }

        tracker_classes = load_plugins(_PLUGIN_ROOT / "trackers", TrackerBase)
        self.trackers = {}  # No default trackers
        for name, settings in self._enabled_addons("trackers"):
            if name in tracker_classes:
                if not self._gate_addon("tracker", name, tracker_classes[name], settings):
                    continue
                self.trackers[name] = tracker_classes[name](
                    self._addon_context(tracker_classes[name], settings)
                )
            else:
                self.logger.warning("Unknown tracker: %s", name)

        self.camera_trackers: dict[str, dict] = {}
        self._camera_tracker_configs: dict[str, list[str]] = {}
        tracker_settings = dict(self._enabled_addons("trackers"))
        raw_cams = config.get("camera_configs", {}) or {}
        if isinstance(raw_cams, dict):
            for cam_name, cam_cfg in raw_cams.items():
                if not isinstance(cam_cfg, dict) or "trackers" not in cam_cfg:
                    continue
                names = cam_cfg.get("trackers")
                names = names if isinstance(names, list) else []
                clean_names = [str(name) for name in names if str(name).strip()]
                self._camera_tracker_configs[str(cam_name)] = clean_names
                instances = {}
                for name in clean_names:
                    cls = tracker_classes.get(name)
                    if cls is None:
                        self.logger.warning(
                            "Camera '%s' references unknown tracker '%s' - skipping it.",
                            cam_name,
                            name,
                        )
                        continue
                    if name not in tracker_settings:
                        self.logger.warning(
                            "Camera '%s' references disabled tracker '%s' - skipping it.",
                            cam_name,
                            name,
                        )
                        continue
                    settings = tracker_settings.get(name, {})
                    if not self._gate_addon("tracker", name, cls, settings):
                        continue
                    try:
                        instances[name] = cls(
                            self._addon_context(cls, settings)
                        )
                    except Exception:
                        self.logger.exception(
                            "Failed to initialize tracker '%s' for camera '%s'",
                            name,
                            cam_name,
                        )
                self.camera_trackers[str(cam_name)] = instances

        utility_classes = load_plugins(_PLUGIN_ROOT / "utilities", UtilityBase)
        self.utilities = {}

        try:
            self.utilities["rollback"] = RollBack(
                self._addon_context(RollBack, config.get("rollback", {}))
            )
        except Exception:
            self.logger.exception("Failed to initialize the rollback recorder")

        for name, settings in self._enabled_addons("utilities"):
            if name == "rollback":
                continue
            if self.replay_mode and utility_classes.get(name) is not None and getattr(
                utility_classes[name], "disabled_in_replay", False
            ):
                continue
            if name in utility_classes:
                if not self._gate_addon(
                    "utility", name, utility_classes[name], settings
                ):
                    continue
                try:
                    self.utilities[name] = utility_classes[name](
                        self._addon_context(utility_classes[name], settings)
                    )
                except Exception:
                    self.logger.exception(
                        "Failed to initialize utility plugin: %s", name
                    )
            else:
                self.logger.warning("Unknown utility plugin: %s", name)

        for key, names in find_duplicate_output_keys(self.utilities).items():
            self.logger.warning(
                "Enabled utilities %s declare the same output_key '%s' - "
                "they will overwrite each other's addon_data value each tick "
                "(update order decides the winner).",
                ", ".join(names),
                key,
            )

        self.transform_providers = [
            u
            for u in self.utilities.values()
            if hasattr(u, "transform_detections")
            and callable(getattr(u, "transform_detections", None))
        ]

        frame_processor_classes = load_plugins(
            _PLUGIN_ROOT / "frame_processors", FrameProcessorBase
        )
        self.frame_processors = {}
        for name, settings in self._enabled_addons("frame_processors"):
            if name in frame_processor_classes:
                if not self._gate_addon(
                    "frame_processor", name, frame_processor_classes[name], settings
                ):
                    continue
                try:
                    self.frame_processors[name] = frame_processor_classes[name](
                        self._addon_context(frame_processor_classes[name], settings)
                    )
                except Exception:
                    self.logger.exception(
                        "Failed to initialize frame processor: %s", name
                    )
            else:
                self.logger.warning("Unknown frame processor: %s", name)

        # Validate plugins (best-effort): log errors but never shut down.
        self._validate_plugins()

        logging.getLogger("werkzeug").setLevel(logging.WARNING)

        if self.web_app:
            dash = self.web_app.modules.get("dashboard")
            if dash and hasattr(dash, "set_plugins"):
                dash.set_plugins(self.trackers, self.utilities, self.frame_processors)
            self._register_code_parts()
            self.web_app.set_vision_instance(self)

        self._silence_external_loggers()

        if self.frame_processors:
            self._attach_frame_processors()

        if self.web_app:
            self.web_app.set_vision_instance(self)

    def _attach_frame_processors(self):
        for camera in self.cameras:
            cam_cfg = getattr(camera, "_camera_config", None)
            assigned = (
                cam_cfg.get("frame_processors")
                if hasattr(cam_cfg, "get")
                else None
            )
            if isinstance(assigned, list):
                processors = []
                for name in assigned:
                    processor = self.frame_processors.get(name)
                    if processor is None:
                        self.logger.warning(
                            "Camera '%s' references unknown frame processor '%s' - "
                            "skipping it.",
                            cam_cfg.get("name", "?"),
                            name,
                        )
                        continue
                    processors.append(processor)
            else:
                processors = list(self.frame_processors.values())

            for processor in processors:
                camera.add_frame_processor(processor)

    def _warn_batch_size_mismatch(self):
        """Warn when a model's batch size exceeds the configured camera count.

        The model config (or artifact sidecar when unset) is the batching
        contract: a fixed ``batch_size=N`` model needs at least N cameras
        feeding frames to keep a cross-camera batch full. Fewer cameras means
        batched launches would wait for frames that never arrive, so inference
        falls back to one frame per launch (or pads partial flushes).
        Dynamic-batch engines tolerate any camera count up to their maximum.
        """
        camera_count = len(self.cameras or [])
        if camera_count < 1:
            return
        for camera in self.cameras:
            model = getattr(camera, "model", None)
            if getattr(model, "is_dynamic_batch", False):
                continue
            raw_batch = getattr(camera, "requested_batch_size", None)
            if raw_batch is None:
                camera_config = getattr(camera, "config", None)
                if camera_config is None:
                    continue
                try:
                    raw_batch = camera_config.get_pipeline_setting("batch_size")
                    if raw_batch is None:
                        vm = camera_config.get_pipeline_setting("vision_model") or {}
                        raw_batch = vm.get("batch_size")
                except Exception:
                    continue
            try:
                batch = max(1, int(raw_batch or 1))
            except (TypeError, ValueError):
                continue
            if batch > 1 and batch > camera_count:
                self.logger.warning(
                    "Camera '%s': model batch_size=%d but only %d camera(s) "
                    "are configured. Batched inference needs at least %d "
                    "cameras (or a dynamic-batch engine); continuing one "
                    "frame per launch.",
                    getattr(camera, "_cam_name", getattr(camera, "source", "?")),
                    batch,
                    camera_count,
                    batch,
                )

    @staticmethod
    def _build_cameras_from_config(config: iSpyConfig) -> list[VisionPipeline]:
        repo_root = Path.cwd()
        from iSpy.config.iSpyConfig import get_pipeline_settings
        from iSpy.validations.model_validator import enforce_model_organization
        from iSpy.vision.pipelines import get_pipeline_classes

        is_valid, corrected_model_path = enforce_model_organization(
            repo_root, config.config
        )
        if corrected_model_path:
            for cam_cfg in config.config["camera_configs"].values():
                if not isinstance(cam_cfg, dict):
                    continue
                vm = get_pipeline_settings(cam_cfg).get("vision_model")
                if isinstance(vm, dict):
                    vm["file_path"] = corrected_model_path

        pipeline_classes = get_pipeline_classes()
        cameras = []
        for cam_name in config.camera_configs:
            cam_config = config.camera_config(cam_name)
            pipeline = cam_config.pipeline_name()
            cls = pipeline_classes.get(pipeline)
            if cls is None:
                logging.getLogger(__name__).warning(
                    "Unknown pipeline '%s' for camera '%s'", pipeline, cam_name
                )
                continue
            if network_policy.is_offline():
                try:
                    settings = dict(cam_config.pipeline_settings() or {})
                    reqs = list(cls.network_requirements(settings) or [])
                except Exception:
                    logging.getLogger(__name__).exception(
                        "network_requirements() failed for pipeline '%s' - "
                        "assuming no internet needs.",
                        pipeline,
                    )
                    reqs = []
                critical = [r for r in reqs if r.critical]
                if critical:
                    reason = "; ".join(f"{r.name}: {r.reason}" for r in critical)
                    network_policy.record_skip("pipeline", cam_name, reason)
                    logging.getLogger(__name__).warning(
                        "Offline mode: camera '%s' pipeline '%s' needs the "
                        "internet - %s. Camera kept with an error status.",
                        cam_name,
                        pipeline,
                        reason,
                    )
                    try:
                        cameras.append(
                            OfflineUnavailablePipeline(cam_config, config, reason)
                        )
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Camera '%s': offline placeholder failed to "
                            "initialize - skipping it.",
                            cam_name,
                        )
                    continue
                optional = [r for r in reqs if not r.critical]
                if optional:
                    feature = ", ".join(r.name for r in optional)
                    reason = "; ".join(r.reason for r in optional)
                    network_policy.record_degraded("pipeline", cam_name, feature, reason)
                    logging.getLogger(__name__).warning(
                        "Offline mode: camera '%s' pipeline '%s' runs with "
                        "reduced features - %s",
                        cam_name,
                        pipeline,
                        reason,
                    )
            try:
                cameras.append(cls(cam_config, config))
            except Exception:
                logging.getLogger(__name__).exception(
                    "Camera '%s' (pipeline '%s') failed to initialize - "
                    "skipping it. Fix its config or model, then restart. "
                    "The remaining cameras are still starting.",
                    cam_name,
                    pipeline,
                )

        if not cameras:
            logging.getLogger(__name__).error("No cameras configured or detected.")
        return cameras

    def _enabled_addons(self, addon_type: str) -> list[tuple[str, dict]]:
        raw = self.config.get_nested("plugins", addon_type, default={})
        if not isinstance(raw, dict):
            return []
        out = []
        for name, settings in raw.items():
            if not isinstance(name, str):
                continue
            out.append((name, settings if isinstance(settings, dict) else {}))
        return out

    def _gate_addon(self, group: str, name: str, cls, settings: dict) -> bool:
        if not network_policy.is_offline():
            return True
        try:
            reqs = list(cls.network_requirements(settings) or [])
        except Exception:
            self.logger.exception(
                "network_requirements() failed for %s '%s' - assuming no "
                "internet needs.",
                group,
                name,
            )
            return True
        critical = [r for r in reqs if r.critical]
        if critical:
            reason = "; ".join(f"{r.name}: {r.reason}" for r in critical)
            network_policy.record_skip(group, name, reason)
            self.logger.warning(
                "Offline mode: skipping %s '%s' - %s", group, name, reason
            )
            return False
        optional = [r for r in reqs if not r.critical]
        if optional:
            feature = ", ".join(r.name for r in optional)
            reason = "; ".join(r.reason for r in optional)
            network_policy.record_degraded(group, name, feature, reason)
            self.logger.warning(
                "Offline mode: %s '%s' runs with reduced features - %s",
                group,
                name,
                reason,
            )
        return True

    def _register_code_parts(self):
        metrics = self.web_app.modules.get("metrics") if self.web_app else None
        if metrics is None or not hasattr(metrics, "set_code_parts"):
            return
        parts = {}
        for group in (self.trackers, self.utilities, self.frame_processors):
            for name, inst in group.items():
                get_parts = getattr(inst, "get_breakdown_parts", None)
                if get_parts is None:
                    continue
                try:
                    addon_parts = get_parts() or {}
                except Exception:
                    addon_parts = {}
                for key, value in addon_parts.items():
                    if isinstance(value, (tuple, list)) and len(value) == 2:
                        parts.setdefault(key, tuple(value))
        for camera in self.cameras:
            try:
                pipeline_parts = camera.get_code_parts() or {}
            except Exception:
                pipeline_parts = {}
            for key, (label, color) in pipeline_parts.items():
                parts.setdefault(key, (label, color))
        metrics.set_code_parts(parts)

    def _reset_frame_processor_times(self):
        for processor in self.frame_processors.values():
            if self._addon_breakdown_parts(processor):
                processor._last_code_seconds = 0.0

    @staticmethod
    def _addon_breakdown_parts(addon) -> dict:
        get_parts = getattr(addon, "get_breakdown_parts", None)
        if get_parts is None:
            return {}
        try:
            parts = get_parts() or {}
        except Exception:
            return {}
        return parts if isinstance(parts, dict) else {}

    def _merge_frame_processor_times(self, code_times: dict) -> float:
        total = 0.0
        for name, processor in self.frame_processors.items():
            parts = self._addon_breakdown_parts(processor)
            if not parts:
                continue
            seconds = getattr(processor, "_last_code_seconds", None)
            if seconds is None:
                continue
            key = getattr(processor, "plugin_name", name)
            if key in parts:
                code_times[key] = seconds
            total += seconds
        return total

    def _addon_context(self, addon_cls, settings: dict) -> dict:
        ctx = dict(self._base_context)
        ctx["config"] = iSpyAddonConfig(settings, defaults=addon_cls.default_settings())
        return ctx

    def _silence_external_loggers(self):
        for name in logging.root.manager.loggerDict:
            if not name.startswith("iSpy"):
                logging.getLogger(name).setLevel(logging.WARNING)

    def _validate_plugins(self):
        groups = [getattr(self, "trackers", {}), getattr(self, "utilities", {}),
                  getattr(self, "frame_processors", {})]
        for group in groups:
            for name, inst in (group or {}).items():
                try:
                    errors = inst.validate() if hasattr(inst, "validate") else []
                except Exception as e:
                    errors = [str(e)]
                for err in (errors or []):
                    self.logger.error("Plugin '%s' validation: %s", name, err)
        for cam_name, instances in getattr(self, "camera_trackers", {}).items():
            for name, inst in (instances or {}).items():
                try:
                    errors = inst.validate() if hasattr(inst, "validate") else []
                except Exception as e:
                    errors = [str(e)]
                for err in (errors or []):
                    self.logger.error(
                        "Plugin '%s' (camera '%s') validation: %s", name, cam_name, err
                    )

    def reload_camera(self, cam_key: str, new_config: dict):
        raise RuntimeError(
            "reload_camera was removed - camera settings require a vision "
            "restart to take effect."
        )

    def request_restart(self):
        self.restart_requested = True
        self._handle_shutdown()

    def request_stop(self):
        # A stop is not a restart: clear the restart flag so the runtime
        # main loop treats the shutdown as a normal exit.
        self.restart_requested = False
        self._handle_shutdown()

    def _handle_shutdown(self):
        if self.shutdown_event.is_set():
            return
        self.logger.info("Shutdown signal received.")
        self.shutdown_event.set()

    def _stop_all_plugins(self):
        plugins = {**self.trackers, **self.utilities}
        for camera_name, instances in getattr(self, "camera_trackers", {}).items():
            for name, plugin in instances.items():
                plugins[f"{camera_name}:{name}"] = plugin
        for name, plugin in plugins.items():
            if plugin is None:
                continue
            if hasattr(plugin, "stop"):
                try:
                    plugin.stop()
                except Exception:
                    self.logger.exception("Error stopping plugin '%s'", name)

    @property
    def replay_mode(self) -> bool:
        return bool(self.cameras) and all(
            callable(getattr(camera, "replay_pose", None)) for camera in self.cameras
        )

    def _get_pose(self, code_times: dict | None = None):
        for provider in getattr(self, "transform_providers", []):
            try:
                rp = provider.get_reference_pose()
            except Exception:
                rp = None
            if rp is not None:
                return _as_pose2d(rp)
        for camera in self.cameras:
            replay_pose = getattr(camera, "replay_pose", None)
            if callable(replay_pose):
                pose = replay_pose()
                if pose is not None:
                    return _as_pose2d(pose)
        return None

    def _apply_transforms(self, detections):
        for provider in getattr(self, "transform_providers", []):
            try:
                detections = provider.transform_detections(detections)
                if detections is None:
                    detections = []
            except Exception:
                self.logger.exception("Transform provider failed")
        return detections

    @staticmethod
    def _tag_detections(detections, camera_name: str):
        for obj in detections or []:
            if getattr(obj, "source_cameras", None):
                continue
            try:
                obj.source_cameras = [camera_name]
                obj.source_camera = camera_name
            except Exception:
                pass
        return detections

    def _tracker_items_for_camera(self, camera_name: str):
        configs = getattr(self, "_camera_tracker_configs", {})
        camera_trackers = getattr(self, "camera_trackers", {})
        if camera_name in configs:
            return True, list(camera_trackers.get(camera_name, {}).items())
        return False, list(self.trackers.items())

    def _run_tracker_sequence(self, detections, items, code_times):
        for name, tracker in items:
            t_one = time.perf_counter()
            detections = tracker.update(detections)
            if self._addon_breakdown_parts(tracker):
                key = getattr(tracker, "plugin_name", name)
                code_times[key] = time.perf_counter() - t_one
        return detections

    def _run_lane_trackers(self, detections, code_times):
        configs = getattr(self, "_camera_tracker_configs", {})
        camera_trackers = getattr(self, "camera_trackers", {})
        if not configs:
            return self._run_tracker_sequence(
                detections, list(self.trackers.items()), code_times
            )

        combined = []
        seen = set()
        handled = set()
        for camera_name, instances in camera_trackers.items():
            lane_objects = [
                obj
                for obj in detections or []
                if camera_name
                in (getattr(obj, "source_cameras", None) or [])
            ]
            for obj in lane_objects:
                handled.add(id(obj))
            lane_objects = self._run_tracker_sequence(
                lane_objects, list(instances.items()), code_times
            )
            self._tag_detections(lane_objects, camera_name)
            for obj in lane_objects or []:
                if id(obj) not in seen:
                    seen.add(id(obj))
                    combined.append(obj)

        legacy = [
            obj
            for obj in detections or []
            if id(obj) not in handled
            and not (
                getattr(obj, "source_cameras", None)
                and any(
                    camera in configs
                    for camera in obj.source_cameras
                )
            )
        ]
        if legacy:
            legacy = self._run_tracker_sequence(
                legacy, list(self.trackers.items()), code_times
            )
            for obj in legacy:
                if id(obj) not in seen:
                    seen.add(id(obj))
                    combined.append(obj)
        return combined

    def _utility_frame_data(self, frame_data: dict, name: str) -> dict:
        raw = self.config.get("utility_sources") if self.config is not None else None
        if not isinstance(raw, dict) or name not in raw:
            return frame_data
        sources = raw.get(name)
        if not isinstance(sources, list):
            return frame_data
        wanted = {str(source) for source in sources if str(source).strip()}
        detections = [
            obj
            for obj in frame_data.get("detections", []) or []
            if wanted.intersection(getattr(obj, "source_cameras", None) or [])
        ]
        scoped = dict(frame_data)
        scoped["detections"] = detections
        scoped["detection_count"] = len(detections)
        scoped["utility_sources"] = sorted(wanted)
        return scoped

    def _update_utilities(self, frame_data: dict):
        code_times = frame_data.setdefault("code_times", {})
        t_util = time.perf_counter()
        opted_utilities_s = 0.0
        for name, util in self.utilities.items():
            t0 = time.perf_counter()
            try:
                scoped = (
                    frame_data
                    if name == "rollback"
                    else self._utility_frame_data(frame_data, name)
                )
                util.update(scoped)
            except Exception:
                self.logger.exception("Utility update failed")
            if self._addon_breakdown_parts(util):
                key = getattr(util, "plugin_name", name)
                code_times[key] = time.perf_counter() - t0
                opted_utilities_s += code_times[key]
        code_times["utilities"] = max(
            0.0, time.perf_counter() - t_util - opted_utilities_s
        )

    def _update_web(self, frame_data: dict):
        if self.web_app:
            self.web_app.update(frame_data)

    def run_multi_vision(self, handler):
        try:
            objects = handler.predict()
            return objects, handler.get_combined_frame()
        except Exception:
            self.logger.exception("Multi-vision exception")
            return [], None

    def run_solo_vision(self, camera):
        try:
            if camera.in_calibration_mode():
                return [], camera.get_raw_frame()
            objects, frame = camera.run()
            return objects, frame
        except Exception:
            self.logger.exception("Solo-vision exception")
            return [], camera.get_frame() if hasattr(camera, "get_frame") else None

    def validate_vision_model(self, repo_root: Path | None = None):
        if repo_root is None:
            repo_root = Path(__file__).resolve().parents[1]
        validation_result = validate_model_organization(repo_root)
        if validation_result.orphan_models:
            for p, r in validation_result.orphan_models.items():
                self.logger.warning("Orphan model %s: %s", p, r)
        return enforce_model_organization(repo_root, self.config.config)

    def get_default_config(self):
        return self.config.get_default_config()

    def _control_server(self) -> ControlServer:
        return ControlServer(
            {
                "PAUSE": self.pause_event.set,
                "RESUME": self.pause_event.clear,
                "SHUTDOWN": self._handle_shutdown,
            }
        )

    def run(self, duration_s: float | None = None):
        if self._dry:
            self._run_dry_mode(duration_s)
            return
        if not self.cameras:
            self.logger.error("No cameras provided.")
            return

        update_service_state(status="running", phase="running")

        control = self._control_server()
        try:
            control.start()
        except OSError:
            self.logger.exception(
                "Control channel failed to start - service pause/resume unavailable."
            )
            control = None

        if duration_s is not None:

            def _stop():
                time.sleep(duration_s)
                self._handle_shutdown()

            threading.Thread(target=_stop, daemon=True).start()

        try:
            if len(self.cameras) == 1:
                self.run_solo_mode()
            else:
                self.run_multi_mode()
        finally:
            if control is not None:
                control.stop()

    def _run_dry_mode(self, duration_s: float | None = None):
        self.logger.info("Dry run: web UI only, no vision pipelines. Press Ctrl+C to stop.")
        update_service_state(status="running", phase="running (dry)")
        control = self._control_server()
        try:
            control.start()
        except OSError:
            self.logger.exception("Control channel failed to start - service pause/resume unavailable.")
            control = None

        if duration_s is not None:

            def _stop():
                time.sleep(duration_s)
                self._handle_shutdown()

            threading.Thread(target=_stop, daemon=True).start()

        max_fps = self.config.get("max_fps", 0)
        if not max_fps or max_fps <= 0:
            max_fps = 30
        print_fps = performance.get_profile().fps_console_print
        fps = 0.0
        try:
            while not self.shutdown_event.is_set():
                if self.pause_event.is_set():
                    time.sleep(0.05)
                    continue

                t_start = time.perf_counter()
                frame_data = {
                    "fps": round(fps, 1),
                    "vision_s": 0.0,
                    "camera_lag_s": 0.0,
                    "detection_count": 0,
                    "loop_s": 0.0,
                    "detections": [],
                    "cameras": [],
                    "raw_frames": {},
                    "code_times": {},
                }
                t_web = time.perf_counter()
                self._update_web(frame_data)
                frame_data["code_times"]["web"] = time.perf_counter() - t_web

                elapsed = time.perf_counter() - t_start
                sleep_time = max(0.0, 1.0 / max_fps - elapsed)
                time.sleep(sleep_time)
                fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
                if print_fps:
                    print("\rFPS: %.1f (dry)   " % fps, end="")
        finally:
            if print_fps:
                print()
            self._stop_all_plugins()
            if self.web_app:
                self.web_app.stop()
            if control is not None:
                control.stop()

    def _run_dry_mode(self, duration_s: float | None = None):
        self.logger.info("Dry run: web UI only, no vision pipelines. Press Ctrl+C to stop.")
        update_service_state(status="running", phase="running (dry)")
        control = self._control_server()
        try:
            control.start()
        except OSError:
            self.logger.exception("Control channel failed to start - service pause/resume unavailable.")
            control = None

        if duration_s is not None:

            def _stop():
                time.sleep(duration_s)
                self._handle_shutdown()

            threading.Thread(target=_stop, daemon=True).start()

        max_fps = self.config.get("max_fps", 0)
        if not max_fps or max_fps <= 0:
            max_fps = 30
        print_fps = performance.get_profile().fps_console_print
        fps = 0.0
        try:
            while not self.shutdown_event.is_set():
                if self.pause_event.is_set():
                    time.sleep(0.05)
                    continue

                t_start = time.perf_counter()
                frame_data = {
                    "fps": round(fps, 1),
                    "vision_s": 0.0,
                    "camera_lag_s": 0.0,
                    "detection_count": 0,
                    "loop_s": 0.0,
                    "detections": [],
                    "cameras": [],
                    "raw_frames": {},
                    "code_times": {},
                }
                t_web = time.perf_counter()
                self._update_web(frame_data)
                frame_data["code_times"]["web"] = time.perf_counter() - t_web

                elapsed = time.perf_counter() - t_start
                sleep_time = max(0.0, 1.0 / max_fps - elapsed)
                time.sleep(sleep_time)
                fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
                if print_fps:
                    print("\rFPS: %.1f (dry)   " % fps, end="")
        finally:
            if print_fps:
                print()
            self._stop_all_plugins()
            if self.web_app:
                self.web_app.stop()
            if control is not None:
                control.stop()

    @staticmethod
    def _camera_name(cam, index: int = 0) -> str:
        for attr in ("config", "_camera_config"):
            cfg = getattr(cam, attr, None)
            if cfg is None:
                continue
            try:
                name = cfg.get("name") if hasattr(cfg, "get") else None
            except Exception:
                name = None
            if name:
                return str(name)
        return f"Camera {index + 1}"

    @classmethod
    def _camera_label(cls, cam, index: int) -> str:
        return cls._camera_name(cam, index)

    def _recorder_wants_frames(self) -> bool:
        recorder = self.utilities.get("rollback")
        wants = getattr(recorder, "wants_raw_frames", None)
        if not callable(wants):
            return False
        try:
            return bool(wants())
        except Exception:
            return True

    def _annotations_wanted(self) -> bool:
        if not performance.get_profile().annotate_only_when_watched:
            return True
        web = self.web_app
        if web is None:
            return False
        try:
            return web.anyone_watching()
        except Exception:
            return True

    def _raw_frames(self, cams) -> dict:
        if not self._recorder_wants_frames():
            return {}
        frames = {}
        for i, cam in enumerate(cams):
            try:
                live = getattr(cam, "is_image", False) or cam._connected
                if not live or cam.get_frame_age() > 1.0:
                    continue
                frame = cam.get_raw_frame()
            except Exception:
                continue
            if frame is None:
                continue
            frames[self._camera_label(cam, i)] = frame
        return frames

    @staticmethod
    def _camera_inference_time_s(camera) -> float | None:
        getter = getattr(camera, "get_inference_time_s", None)
        if not callable(getter):
            return None
        try:
            value = getter()
        except Exception:
            return None
        if value is None:
            return None
        try:
            return max(0.0, float(value))
        except (TypeError, ValueError):
            return None

    def _get_camera_timestamp(self, camera) -> float | None:
        """Read a camera's current frame timestamp safely (under its lock)."""
        try:
            lock = getattr(camera, "frame_lock", None)
            if lock is not None:
                with lock:
                    return getattr(camera, "frame_timestamp", None)
            return getattr(camera, "frame_timestamp", None)
        except Exception:
            return None

    @staticmethod
    def _cache_loop_result(cache: dict, key, frame_data: dict) -> None:
        snapshot = dict(frame_data)
        # A duplicate tick must not re-record raw frames or report stale timings.
        snapshot["raw_frames"] = {}
        snapshot["code_times"] = {}
        if isinstance(snapshot.get("camera_frames"), dict):
            snapshot["camera_frames"] = dict(snapshot["camera_frames"])
        cache[key] = snapshot

    def _duplicate_frame_data(
        self, cached: dict, *, loop_s: float, camera_lag_s: float
    ) -> dict:
        frame_data = dict(cached)
        frame_data.update(
            {
                "fps": 0,
                "loop_s": loop_s,
                "vision_s": 0.0,
                "camera_lag_s": camera_lag_s,
                "cameras": self.cameras,
                "raw_frames": {},
                "code_times": {},
                "skipped": True,
            }
        )
        return frame_data

    def _run_loop_body_solo(self, camera) -> dict:
        t0 = time.perf_counter()
        code_times = {}
        camera_lag_s = camera.get_frame_age()

        # Dedup: skip the heavy pipeline if this camera re-sent the same frame.
        cam_key = id(camera)
        current_ts = self._get_camera_timestamp(camera)
        last_processed_ts = getattr(self, "_last_processed_ts", {})
        last_ts = last_processed_ts.get(cam_key)
        cached = getattr(self, "_last_solo_results", {}).get(cam_key)
        if (
            cached is not None
            and current_ts is not None
            and last_ts is not None
            and current_ts == last_ts
        ):
            loop_s = time.perf_counter() - t0
            return self._duplicate_frame_data(
                cached, loop_s=loop_s, camera_lag_s=camera_lag_s
            )

        raw_frames = self._raw_frames([camera])

        t_vis = time.perf_counter()
        self._reset_frame_processor_times()
        detections, frame = self.run_solo_vision(camera)
        vision_s = time.perf_counter() - t_vis
        vision_s -= self._merge_frame_processor_times(code_times)
        code_times["vision"] = max(0.0, vision_s)
        inference_s = self._camera_inference_time_s(camera) or 0.0

        pose = self._get_pose(code_times)

        t_transform = time.perf_counter()
        detections = self._apply_transforms(detections)
        code_times["transforms"] = max(0.0, time.perf_counter() - t_transform)

        t_track = time.perf_counter()
        camera_name = self._camera_name(camera)
        detections = self._tag_detections(detections, camera_name)
        _explicit, tracker_items = self._tracker_items_for_camera(camera_name)
        detections = self._run_tracker_sequence(
            detections, tracker_items, code_times
        )
        code_times["trackers"] = max(0.0, time.perf_counter() - t_track)

        if hasattr(camera, "get_code_times"):
            try:
                for key, val in (camera.get_code_times() or {}).items():
                    code_times[key] = val
            except Exception:
                pass

        loop_s = time.perf_counter() - t0

        pipeline_name = getattr(camera, "plugin_name", "unknown")
        pipeline_settings = {}
        camera_config_dict = {}
        try:
            from iSpy.config.iSpyConfig import get_pipeline_settings

            camera_config_dict = dict(getattr(camera, "_camera_config", {}) or {})
            pipeline_settings = dict(get_pipeline_settings(camera_config_dict) or {})
        except Exception:
            pass

        frame_data = {
            "detections": detections,
            "detection_count": len(detections),
            "frame": frame,
            "fps": round(1 / loop_s, 1) if loop_s > 0 else 0,
            "loop_s": loop_s,
            "vision_s": inference_s,
            "camera_lag_s": camera_lag_s,
            "cameras": self.cameras,
            "raw_frames": raw_frames,
            "code_times": code_times,
            "debug_data": {},
            "pipeline_name": pipeline_name,
            "pipeline_settings": pipeline_settings,
            "camera_config": camera_config_dict,
            "reference_pose": (
                {
                    "x": pose.X(),
                    "y": pose.Y(),
                    "heading": pose.rotation().radians(),
                }
                if pose is not None
                else None
            ),
        }
        if hasattr(camera, "get_debug_data"):
            frame_data["debug_data"] = camera.get_debug_data() or {}
        if not camera.in_calibration_mode():
            annotate = self._annotations_wanted()
            if annotate and hasattr(camera, "get_debug_frame"):
                debug_frame = camera.get_debug_frame(frame)
                if debug_frame is not None:
                    frame_data["debug_frame"] = debug_frame
            if annotate and hasattr(camera, "plot"):
                plotted_frame = camera.plot(frame)
                if plotted_frame is not None:
                    draw = getattr(camera, "draw_track_predictions", None)
                    if callable(draw):
                        try:
                            drawn = draw(plotted_frame, detections)
                            if drawn is not None:
                                plotted_frame = drawn
                        except Exception:
                            self.logger.exception(
                                "Camera prediction overlay failed"
                            )
                    frame_data["frame"] = plotted_frame
                    frame_data["debug_frame"] = plotted_frame
        if not hasattr(self, "_last_processed_ts"):
            self._last_processed_ts = {}
        self._last_processed_ts[cam_key] = current_ts
        if not hasattr(self, "_last_solo_results"):
            self._last_solo_results = {}
        self._cache_loop_result(self._last_solo_results, cam_key, frame_data)
        if not hasattr(self, "_completed_frame_times"):
            self._completed_frame_times = deque()
        self._completed_frame_times.append(time.perf_counter())
        return frame_data

    def _annotate_camera_frames(self, handler, frames, detections) -> dict:
        """Draw per-camera tracker predictions on the split camera feeds.

        ``MultipleCameraHandler`` supplies the already-annotated frame for each
        camera.  Predictions are published in world space, so only draw them on
        cameras that actually saw the object.
        """
        if not frames:
            return frames
        annotated = dict(frames)
        objects = list(detections or [])
        for index, camera in enumerate(getattr(handler, "cameras", None) or []):
            name = self._camera_name(camera, index)
            frame = annotated.get(name)
            if frame is None:
                continue
            draw = getattr(camera, "draw_track_predictions", None)
            if not callable(draw):
                continue
            relevant = [
                obj
                for obj in objects
                if name in (getattr(obj, "source_cameras", None) or [])
            ]
            if not relevant:
                continue
            try:
                drawn = draw(frame, relevant)
                if drawn is not None:
                    annotated[name] = drawn
            except Exception:
                self.logger.exception(
                    "Camera prediction overlay failed for %s", name
                )
        return annotated

    def _run_loop_body_multi(self, handler) -> dict:
        t0 = time.perf_counter()
        code_times = {}
        ages = [cam.get_frame_age() for cam in handler.cameras]
        camera_lag_s = sum(ages) / len(ages) if ages else 0.0

        # Dedup: skip the heavy pipeline if no camera has a new frame.
        handler_key = id(handler)
        cached = getattr(self, "_last_multi_results", {}).get(handler_key)
        any_new_frame = cached is None
        if not any_new_frame:
            last_processed_ts = getattr(self, "_last_processed_ts", {})
            for cam in handler.cameras:
                cam_key = id(cam)
                current_ts = self._get_camera_timestamp(cam)
                last_ts = last_processed_ts.get(cam_key)
                if current_ts is None or last_ts is None or current_ts != last_ts:
                    any_new_frame = True
                    break
        if not any_new_frame:
            loop_s = time.perf_counter() - t0
            return self._duplicate_frame_data(
                cached, loop_s=loop_s, camera_lag_s=camera_lag_s
            )

        raw_frames = self._raw_frames(handler.cameras)

        t_vis = time.perf_counter()
        self._reset_frame_processor_times()
        detections, frame = self.run_multi_vision(handler)
        vision_s = time.perf_counter() - t_vis
        vision_s -= self._merge_frame_processor_times(code_times)
        code_times["vision"] = max(0.0, vision_s)
        inference_samples = [
            value
            for value in (self._camera_inference_time_s(cam) for cam in handler.cameras)
            if value is not None
        ]
        inference_s = (
            sum(inference_samples) / len(inference_samples)
            if inference_samples
            else 0.0
        )

        pose = self._get_pose(code_times)

        t_transform = time.perf_counter()
        detections = self._apply_transforms(detections)
        code_times["transforms"] = max(0.0, time.perf_counter() - t_transform)

        t_track = time.perf_counter()
        detections = self._run_lane_trackers(detections, code_times)
        code_times["trackers"] = max(0.0, time.perf_counter() - t_track)

        for cam in handler.cameras:
            if hasattr(cam, "get_code_times"):
                try:
                    for key, val in (cam.get_code_times() or {}).items():
                        code_times[key] = val
                except Exception:
                    pass

        loop_s = time.perf_counter() - t0

        pipeline_names = set()
        for cam in handler.cameras:
            pipeline_names.add(getattr(cam, "plugin_name", "unknown"))

        camera_frames = handler.get_camera_frames()
        if self._annotations_wanted():
            camera_frames = self._annotate_camera_frames(
                handler, camera_frames, detections
            )

        frame_data = {
            "detections": detections,
            "detection_count": len(detections),
            "frame": frame,
            "fps": round(1 / loop_s, 1) if loop_s > 0 else 0,
            "loop_s": loop_s,
            "vision_s": inference_s,
            "camera_lag_s": camera_lag_s,
            "cameras": self.cameras,
            "camera_frames": camera_frames,
            "raw_frames": raw_frames,
            "code_times": code_times,
            "debug_data": {},
            "pipeline_name": ",".join(sorted(pipeline_names)),
            "pipeline_settings": {},
            "camera_config": {},
            "reference_pose": (
                {
                    "x": pose.X(),
                    "y": pose.Y(),
                    "heading": pose.rotation().radians(),
                }
                if pose is not None
                else None
            ),
        }
        if hasattr(handler, "get_camera_debug_data"):
            frame_data["debug_data"] = handler.get_camera_debug_data() or {}
        if self._annotations_wanted() and hasattr(handler, "get_camera_debug_frame"):
            debug_frame = handler.get_camera_debug_frame(frame)
            if debug_frame is not None:
                frame_data["debug_frame"] = debug_frame

        for cam in handler.cameras:
            cam_key = id(cam)
            current_ts = self._get_camera_timestamp(cam)
            if current_ts is not None:
                if not hasattr(self, "_last_processed_ts"):
                    self._last_processed_ts = {}
                self._last_processed_ts[cam_key] = current_ts
        if not hasattr(self, "_last_multi_results"):
            self._last_multi_results = {}
        self._cache_loop_result(self._last_multi_results, handler_key, frame_data)
        if not hasattr(self, "_completed_frame_times"):
            self._completed_frame_times = deque()
        self._completed_frame_times.append(time.perf_counter())

        return frame_data

    @staticmethod
    def _apply_loop_timing(frame_data: dict, loop_s: float) -> None:
        if loop_s <= 0:
            return
        frame_data["loop_s"] = loop_s
        frame_data["fps"] = round(1.0 / loop_s, 1)

    _LIVE_FPS_WINDOW_S = 1.0

    @staticmethod
    def _processed_frame_count(cameras) -> int | None:
        cameras = list(cameras or ())
        if not cameras:
            return None
        total = 0
        for camera in cameras:
            count = getattr(camera, "inference_count", None)
            if isinstance(count, bool) or not isinstance(count, int):
                return None
            total += count
        return total

    def _update_live_fps(
        self,
        cameras,
        state: dict,
        *,
        fallback_fps: float,
        now: float | None = None,
    ) -> float | None:
        count = self._processed_frame_count(cameras)
        if count is None:
            return fallback_fps
        now = time.perf_counter() if now is None else now
        started = state.get("started")
        if started is None:
            state["started"] = now
            state["count"] = count
            return state.get("fps")
        elapsed = now - started
        if elapsed >= self._LIVE_FPS_WINDOW_S:
            state["fps"] = max(0, count - state["count"]) / elapsed
            state["started"] = now
            state["count"] = count
        return state.get("fps")

    @staticmethod
    def _format_console_status(
        live_fps: float | None, loop_fps: float, inf_ms: float
    ) -> str:
        live = "--" if live_fps is None else f"{live_fps:.1f}"
        status = (
            f"\rLive: {live} FPS | Loop: {loop_fps:.1f} Hz | Inf: {inf_ms:.1f}ms"
        )
        if inf_ms > 0:
            status += f" | Dev cap: ~{1000.0 / inf_ms:.0f} FPS"
        return status + "   "

    def run_solo_mode(self):
        max_fps = self.config.get("max_fps", 0)
        print_fps = performance.get_profile().fps_console_print
        last_frame_data = None
        last_loop_s = 0.0
        live_fps_state: dict = {}
        try:
            camera = self.cameras[0]
            self.run_solo_vision(camera)
            while not self.shutdown_event.is_set():
                camera = self.cameras[0]
                if self._replay_at_end():
                    break
                if self.pause_event.is_set():
                    live_fps_state.clear()
                    if last_frame_data is not None:
                        frozen = {**last_frame_data, "fps": 0, "raw_frames": {}}
                        self._update_utilities(frozen)
                        self._update_web(frozen)
                    time.sleep(0.05)
                    continue

                t_start = time.perf_counter()
                frame_data = self._run_loop_body_solo(camera)
                last_frame_data = frame_data
                # Report the last complete iteration (body + utilities + web).
                self._apply_loop_timing(frame_data, last_loop_s)

                # Replace raw loop-rate FPS with honest new-detections-per-second FPS.
                completed_times = getattr(self, "_completed_frame_times", None)
                if completed_times is not None:
                    now = time.perf_counter()
                    cutoff = now - 1.0
                    while completed_times and completed_times[0] < cutoff:
                        completed_times.popleft()
                    frame_data["fps"] = round(len(completed_times), 1)

                self._update_utilities(frame_data)

                t_web = time.perf_counter()
                self._update_web(frame_data)
                frame_data["code_times"]["web"] = time.perf_counter() - t_web
                last_loop_s = time.perf_counter() - t_start

                if max_fps > 0:
                    elapsed = time.perf_counter() - t_start
                    sleep_time = max(0, 1.0 / max_fps - elapsed)
                    time.sleep(sleep_time)

                actual_fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
                if print_fps:
                    live_fps = self._update_live_fps(
                        [camera], live_fps_state, fallback_fps=actual_fps
                    )
                    inf_ms = frame_data.get("vision_s", 0) * 1000
                    print(
                        self._format_console_status(live_fps, actual_fps, inf_ms),
                        end="",
                    )

        finally:
            if print_fps:
                print()
            self._stop_all_plugins()
            if self.web_app:
                self.web_app.stop()
            if self.cameras:
                self.cameras[0].destroy()

    def run_multi_mode(self):
        handler = self.camera_handler
        if handler is None:
            self.logger.error("Multi-camera handler not initialized.")
            return
        cameras = getattr(handler, "cameras", self.cameras)
        max_fps = self.config.get("max_fps", 0)
        print_fps = performance.get_profile().fps_console_print
        live_fps_state: dict = {}
        try:
            self.logger.info("Multi mode - warming up...")
            self.run_multi_vision(handler)
            self.logger.info("Warm-up complete.")

            last_frame_data = None
            last_loop_s = 0.0
            while not self.shutdown_event.is_set():
                if self._replay_at_end():
                    break
                if self.pause_event.is_set():
                    live_fps_state.clear()
                    if last_frame_data is not None:
                        frozen = {**last_frame_data, "fps": 0, "raw_frames": {}}
                        self._update_utilities(frozen)
                        self._update_web(frozen)
                    time.sleep(0.05)
                    continue

                t_start = time.perf_counter()
                frame_data = self._run_loop_body_multi(handler)
                last_frame_data = frame_data
                # Report the last complete iteration (body + utilities + web).
                self._apply_loop_timing(frame_data, last_loop_s)

                # Replace raw loop-rate FPS with honest new-detections-per-second FPS.
                completed_times = getattr(self, "_completed_frame_times", None)
                if completed_times is not None:
                    now = time.perf_counter()
                    cutoff = now - 1.0
                    while completed_times and completed_times[0] < cutoff:
                        completed_times.popleft()
                    frame_data["fps"] = round(len(completed_times), 1)

                self._update_utilities(frame_data)

                t_web = time.perf_counter()
                self._update_web(frame_data)
                frame_data["code_times"]["web"] = time.perf_counter() - t_web
                last_loop_s = time.perf_counter() - t_start

                if max_fps > 0:
                    elapsed = time.perf_counter() - t_start
                    sleep_time = max(0, 1.0 / max_fps - elapsed)
                    time.sleep(sleep_time)

                actual_fps = 1.0 / max(time.perf_counter() - t_start, 1e-6)
                if print_fps:
                    live_fps = self._update_live_fps(
                        cameras, live_fps_state, fallback_fps=actual_fps
                    )
                    inf_ms = frame_data.get("vision_s", 0) * 1000
                    print(
                        self._format_console_status(live_fps, actual_fps, inf_ms),
                        end="",
                    )

        finally:
            if print_fps:
                print()
            self._stop_all_plugins()
            if self.web_app:
                self.web_app.stop()
            handler.destroy()

    def _replay_at_end(self) -> bool:
        sources = [getattr(camera, "_delegate", camera) for camera in self.cameras]
        if not sources or not all(
            getattr(source, "camera_type", None) == "replay" for source in sources
        ):
            return False
        finished = []
        for source in sources:
            status = getattr(source, "replay_finished", False)
            finished.append(bool(status() if callable(status) else status))
        return all(finished)

