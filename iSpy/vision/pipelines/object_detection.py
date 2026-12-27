import json
import logging
import math
import queue
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from iSpy import units as unit_packs
from iSpy.config.iSpyConfig import (
    get_pipeline_settings,
    iSpyCameraConfig,
    iSpyConfig,
)
from iSpy.vision import calibration as cam_calibration
from iSpy.vision import triangulation
from iSpy.vision.genericYolo import Box, GenericYolo, ModelFileError, Results
from iSpy.vision.Object import Object
from iSpy.vision.pipelines.base import VisionPipeline
from iSpy.vision.pipelines.optimizable import OptimizableModelPipeline
from iSpy.vision._safe_imports import ensure_torch_imported

_VM_PIPELINE_SETTING_KEYS = (
    "quantize",
    "min_conf",
    "target_format",
    "input_size",
    "quantization_dataset",
    "optimize",
    "batch_size",
    "tpu_dtype",
)
_VM_PIPELINE_SETTING_LEGACY = {"quantize": "quantized", "optimize": "auto_opt"}

# BGR colors matching FutureSeer's 3D overlays.
_FUTURE_SEER_PATH_BGR = (248, 189, 56)  # #38bdf8
_FUTURE_SEER_MARKER_BGR = (11, 158, 245)  # #f59e0b


def _hex_to_bgr(value, default):
    """Convert a tracker's CSS hex color to OpenCV BGR, with a fallback."""
    if not isinstance(value, str) or not value.startswith("#"):
        return default
    digits = value[1:]
    if len(digits) == 3:
        digits = "".join(char * 2 for char in digits)
    if len(digits) != 6:
        return default
    try:
        red = int(digits[0:2], 16)
        green = int(digits[2:4], 16)
        blue = int(digits[4:6], 16)
    except ValueError:
        return default
    return (blue, green, red)

# Object detection exposes only auto/onnx conversion in the UI. 'auto' can
# select a quantizable hardware backend, while an explicit ONNX export stays
# float. Legacy configs may still hold a specific quantizable format, so those
# values are accepted by the gate too.
_QUANTIZABLE_OPTIMIZE_CHOICES = (
    "auto",
    "rknn",
    "tflite",
    "openvino",
    "engine",
    "hailo",
    "qnn",
)

def _put_latest(target: queue.Queue, item) -> None:
    try:
        target.put_nowait(item)
        return
    except queue.Full:
        pass
    try:
        target.get_nowait()
    except queue.Empty:
        pass
    try:
        target.put_nowait(item)
    except queue.Full:
        pass

def _merge_vm_pipeline_settings(vm: dict, camera_config: iSpyCameraConfig) -> dict:
    merged = dict(vm)
    for key in _VM_PIPELINE_SETTING_KEYS:
        value = camera_config.get_pipeline_setting(key)
        if value is None:
            legacy = _VM_PIPELINE_SETTING_LEGACY.get(key)
            if legacy is not None:
                value = camera_config.get_pipeline_setting(legacy)
        if value is not None:
            merged[key] = value
    return merged

class ObjectDetectionPipeline(OptimizableModelPipeline, VisionPipeline):
    plugin_name = "object_detection"
    calibration_sections = ["charuco", "focal"]

    @classmethod
    def calibration_sections_for(cls, settings: dict | None = None) -> list[str]:
        # Size-based estimation is calibrated with the known-object focal/FOV
        # wizard. Ground-plane estimation instead needs mount geometry and
        # per-class plane heights, edited in the 3D ground-plane tab.
        mode = str((settings or {}).get("z_mode") or "ground_plane")
        if mode == "size_based":
            return ["charuco", "focal"]
        return ["charuco", "ground_plane"]

    @classmethod
    def uses_model_profile(cls) -> bool:
        return True

    @classmethod
    def derive_profile_name(cls, settings: dict) -> str:
        vm = settings.get("vision_model")
        if isinstance(vm, dict):
            src = vm.get("source_pt") or vm.get("file_path") or ""
            if src:
                return Path(str(src)).stem
        return "model profile"

    @classmethod
    def check_profile(cls, settings: dict) -> dict:
        vm = settings.get("vision_model")
        if not isinstance(vm, dict):
            return {
                "valid": False,
                "level": "error",
                "message": "No vision_model configured.",
                "details": {},
            }
        src = vm.get("source_pt") or vm.get("file_path") or ""
        pt = Path(str(src))
        if not pt.is_absolute():
            pt = Path.cwd() / pt
        details = {
            "file_path": src,
            "task": "unknown",
            "nc": None,
            "input_size": None,
            "size_mb": None,
            "active_format": "pytorch",
        }
        if not pt.exists():
            return {
                "valid": False,
                "level": "error",
                "message": f"Model file missing: {src}",
                "details": details,
            }
        try:
            details["size_mb"] = round(pt.stat().st_size / (1024 * 1024), 2)
        except OSError:
            details["size_mb"] = None
        try:
            from iSpy.vision.metadata import read_metadata
        except Exception:
            read_metadata = None
        meta = read_metadata(pt) if read_metadata is not None else None
        if meta is None:
            return {
                "valid": False,
                "level": "error",
                "message": f"Missing metadata sidecar for {pt.name}",
                "details": details,
            }
        details.update(
            {
                "task": meta.get("task", "unknown"),
                "nc": meta.get("nc"),
                "input_size": meta.get("input_size"),
            }
        )
        fmt = str(settings.get("target_format") or "auto").strip().lower()
        active = cls.recommended_format() if fmt == "auto" else fmt
        details["active_format"] = active
        if fmt and fmt != "auto":
            try:
                from iSpy.vision.optimizer import existing_artifact_for
            except Exception:
                return {
                    "valid": True,
                    "level": "ok",
                    "message": "ready",
                    "details": details,
                }
            artifact = existing_artifact_for(pt, fmt)
            if artifact:
                details["file_path"] = artifact
            else:
                return {
                    "valid": True,
                    "level": "warn",
                    "message": (
                        f"{active} artifact not built yet - falls back to the .pt."
                    ),
                    "details": details,
                }
        return {"valid": True, "level": "ok", "message": "ready", "details": details}

    @classmethod
    def network_requirements(cls, settings: dict) -> list:
        from iSpy.vision.pipelines.optimizable import offline_build_requirements

        return offline_build_requirements(settings)

    def __init__(
        self,
        camera_config: iSpyCameraConfig,
        config: iSpyConfig,
        core_mask=None,
        use_tpu_pipeline: bool = True,
        benchmark_frames: list[np.ndarray] | None = None,
    ):
        self.logger = logging.getLogger(__name__)

        self.config = camera_config
        self._ispy_config = config
        self._cam_name = camera_config.get("name", "?")
        self._preproc_thread: threading.Thread | None = None
        self._tpu_device_thread: threading.Thread | None = None
        self._tpu_post_thread: threading.Thread | None = None
        self._engine_device_thread: threading.Thread | None = None
        self._engine_gpu_thread: threading.Thread | None = None
        self._enable_tpu_pipeline = bool(use_tpu_pipeline)
        self._benchmark_frames = benchmark_frames
        self._benchmark_frame_index = 0
        self._benchmark_pause = False
        self._tpu_stop = threading.Event()
        self._metrics_lock = threading.Lock()
        self._timing_samples = deque(maxlen=4096)
        self._timing_samples_seen = 0
        self._next_frame_sequence = 0

        try:
            self.known_calibration_distance = camera_config["calibration"]["distance"]
            self.ball_d_inches = camera_config["calibration"]["game_piece_size"]
            self.known_calibration_pixel_height = camera_config["calibration"]["size"]
            self.fov = camera_config["calibration"]["fov"]
            self.grayscale = camera_config.get("grayscale", False)
            _pos_unit = config.get("unit", "frc")
            # Camera mount values are typed in the active pack's published
            # frame (WPILib for "frc"); the pipeline works in native iSpy
            # inches/degrees.
            (
                self.camera_x,
                self.camera_y,
                self.camera_height,
            ) = unit_packs.native_point_from_published_input(
                (
                    camera_config["x"],
                    camera_config["y"],
                    camera_config["height"],
                ),
                _pos_unit,
            )
            self.camera_yaw, self.camera_pitch_angle = unit_packs.native_camera_angles(
                _pos_unit,
                camera_config["yaw"],
                camera_config["pitch"],
            )
            _legacy_z = camera_config.get("z")
            if _legacy_z not in (None, 0, 0.0):
                self.logger.warning(
                    "Camera '%s': config key 'z' (%s) is deprecated and ignored - "
                    "'height' is the single mount-height field feeding "
                    "triangulation.",
                    self._cam_name,
                    _legacy_z,
                )
        except KeyError as e:
            raise ValueError(f"Missing camera config key: {e}")

        self.object_heights = self._parse_object_heights(
            camera_config.get_pipeline_setting("object_heights")
        )
        self.object_sizes = self._parse_object_sizes(
            camera_config.get_pipeline_setting("object_sizes")
        )
        self._geometry_warning_logged = False
        from iSpy.vision.ModelInspector import fill_missing_config

        vm_cfg = camera_config.get_pipeline_setting("vision_model")
        if not isinstance(vm_cfg, dict) or not vm_cfg:
            raise RuntimeError(
                f"Camera '{self._cam_name}' uses pipeline 'object_detection' "
                "but has no vision_model block in its pipeline settings."
            )
        vm_cfg = _merge_vm_pipeline_settings(vm_cfg, camera_config)
        try:
            vm_filled = fill_missing_config(dict(vm_cfg))
        except (ModelFileError, ValueError, TypeError, OSError) as e:
            self.logger.error(
                "Camera '%s': could not normalize model config %s - using raw "
                "config; this camera will run without detection until fixed.",
                camera_config.get("name", "?"),
                e,
            )
            vm_filled = dict(vm_cfg)
        self.margin = vm_filled.get("margin", vm_cfg.get("margin", 0))
        raw_min_conf = vm_filled.get("min_conf", vm_cfg.get("min_conf", 0.5))
        self.min_confidence = float(raw_min_conf) if raw_min_conf is not None else 0.5
        self.z_mode = str(
            camera_config.get_pipeline_setting(
                "z_mode", vm_cfg.get("z_mode", "ground_plane")
            )
        )
        self.z_mode = "ground_plane" if self.z_mode != "size_based" else "size_based"
        self.yolo_model_file = vm_filled.get("file_path", vm_cfg.get("file_path", ""))
        self.input_size = tuple(vm_filled.get("input_size", (640, 640)))
        raw_quantize = vm_filled.get("quantize", vm_cfg.get("quantize"))
        if raw_quantize is None:
            raw_quantize = vm_filled.get("quantized", vm_cfg.get("quantized"))
        if raw_quantize is None:
            raw_quantize = False
        self.quantize = bool(raw_quantize)
        cam_auto_opt = vm_cfg.get("optimize")
        if cam_auto_opt is None:
            cam_auto_opt = vm_cfg.get("auto_opt")  # legacy key
        if cam_auto_opt is None:
            cam_auto_opt = False
        self._auto_opt = self._normalize_auto_opt(cam_auto_opt)
        self._requested_format = str(vm_cfg.get("target_format") or "auto")
        self.quantization_dataset = vm_cfg.get("quantization_dataset") or None
        self._target_format: str | None = None
        self.frame_sync = config.get("frame_sync", False)
        if self.frame_sync:
            self.logger.warning(
                "Frame sync is enabled. This may introduce latency in detection (you probaly don't want this)."
            )

        self.core_mask = core_mask
        self.unit = config["unit"]
        self.debug_mode = config["debug_mode"]
        self.gui_available = False

        self.conversions = unit_packs.output_conversions()

        try:
            if (
                self.known_calibration_pixel_height <= 0
                or self.known_calibration_distance <= 0
            ):
                self.logger.info(
                    "Calibration values must be positive, defaulting focal length to 1"
                )
                self.focal_length_pixels = 1.0
            else:
                self.focal_length_pixels = (
                    self.known_calibration_pixel_height
                    * self.known_calibration_distance
                ) / self.ball_d_inches
        except ZeroDivisionError:
            self.logger.warning(
                "Calibration game_piece_size is 0, defaulting focal length to 1"
            )
            self.focal_length_pixels = 1.0

        super().__init__(camera_config, self.input_size, self.grayscale)

        if self._optimization_requested():
            self._resync_stale_model_file_path(config)
        try:
            self.model = GenericYolo(vm_filled, self.core_mask, iSpy_config=config)
        except (ModelFileError, ValueError) as e:
            self.logger.error(
                "Camera '%s': %s — this camera will run without detection until fixed.",
                camera_config.get("name", "?"),
                e,
            )
            self.model = None

        self._class_names: dict[int, str] = {0: "object"}
        try:
            from iSpy.vision.metadata import read_metadata

            meta = read_metadata(Path(self.yolo_model_file))
            if meta and isinstance(meta.get("names"), dict):
                self._class_names = {int(k): str(v) for k, v in meta["names"].items()}
        except Exception:
            pass

        self._tpu_pipeline = bool(
            self._enable_tpu_pipeline
            and self.model is not None
            and self.model.model_type == "tpu"
        )
        self._preproc_q: queue.Queue = queue.Queue(
            maxsize=2 if self._tpu_pipeline else 1
        )
        self._tpu_device_q: queue.Queue = queue.Queue(maxsize=2)
        self._tpu_result_q: queue.Queue = queue.Queue(maxsize=2)
        self._engine_device_q: queue.Queue = queue.Queue(maxsize=2)
        self._engine_result_q: queue.Queue = queue.Queue(maxsize=2)
        self._engine_stop = threading.Event()
        self._engine_drain_done = threading.Event()
        self.inference_count = 0
        self.detections_seen = 0
        self._use_pipeline = bool(
            self.model is not None
            and self.model.model_type in ("rknn", "onnx", "tflite", "engine")
        ) or self._tpu_pipeline

        # Batching contract: the model config's batch_size is the request; the
        # engine's bindings are the capability. Warn (and keep running one
        # frame per launch) when the engine can't honor the requested batch.
        try:
            requested_batch = max(
                1,
                int(
                    vm_filled.get("batch_size")
                    or vm_cfg.get("batch_size")
                    or 1
                ),
            )
        except (TypeError, ValueError):
            requested_batch = 1
        self.requested_batch_size = requested_batch
        self._shared_batcher = None
        if requested_batch > 1 and self.model is not None:
            if getattr(self.model, "model_type", None) == "engine":
                engine_max = max(
                    1, int(getattr(self.model, "max_batch_size", 1) or 1)
                )
                if engine_max < requested_batch:
                    message = (
                        f"Batching requested (batch_size={requested_batch}) but "
                        f"this TensorRT engine supports batch={engine_max}. "
                        f"Rebuild the engine with batch={requested_batch} to "
                        "enable batched inference; running one frame per "
                        "launch meanwhile."
                    )
                    self.logger.warning("Camera '%s': %s", self._cam_name, message)
                    self._set_status(message)

        self._last_inference_ms: float | None = None
        self._last_result: Results | None = None
        self._last_frame: np.ndarray | None = None
        self.last_time = time.perf_counter()
        self._pipeline_timeout = 0.1
        self._last_objects: list[Object] = []

        if self._use_pipeline:
            self._preproc_thread = threading.Thread(
                target=self._preprocess_worker,
                daemon=True,
                name=f"PreProc-{self.source}",
            )
            self._preproc_thread.start()
        if self._tpu_pipeline:
            self._start_tpu_workers()
        if getattr(self.model, "model_type", None) == "engine":
            self._start_engine_workers()

        self._optimizing = False
        self._optimize_error: str | None = None
        if self._optimization_requested() and not self._optimized_active():
            self.logger.info(
                "Camera '%s': optimization requested - building %s artifact",
                self._cam_name,
                self._target_format_cached(),
            )
            ensure_torch_imported()
            threading.Thread(
                target=self._optimize_runner,
                daemon=True,
                name=f"Optimize-{self._cam_name}",
            ).start()

    def _persist_file_path(self, file_path: str, config: iSpyConfig | None):
        vm_out = self.config.get_pipeline_setting("vision_model")
        if isinstance(vm_out, dict):
            vm_out["file_path"] = file_path
        if config is None:
            return
        try:
            cams = config.config.get("camera_configs", {})
            for key, entry in cams.items():
                if not isinstance(entry, dict):
                    continue
                if entry.get("name") == self._cam_name or key == self._cam_name:
                    entry_vm = get_pipeline_settings(entry).get("vision_model")
                    if isinstance(entry_vm, dict):
                        entry_vm["file_path"] = file_path
            config.save(quiet=True)
        except Exception:
            self.logger.exception("Failed to persist corrected vision_model.file_path")

    @staticmethod
    def _parse_class_sizes(raw, value_key: str) -> dict[str, float]:
        """Read a UI row list (or dict / JSON) into ``class -> size`` map."""
        if not raw:
            return {}
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError):
                return {}
        if isinstance(raw, dict):
            out = {}
            for name, size in raw.items():
                try:
                    size = float(size or 0)
                except (TypeError, ValueError):
                    continue
                if str(name).strip() and size > 0:
                    out[str(name).strip()] = size
            return out
        if not isinstance(raw, list):
            return {}
        out = {}
        for row in raw:
            if not isinstance(row, dict):
                continue
            name = str(row.get("class_name", "") or "").strip()
            if not name:
                continue
            try:
                size = float(row.get(value_key, 0) or 0)
            except (TypeError, ValueError):
                continue
            if size > 0:
                out[name] = size
        return out

    @classmethod
    def _parse_object_heights(cls, raw) -> dict[str, float]:
        return cls._parse_class_sizes(raw, "height_in")

    @classmethod
    def _parse_object_sizes(cls, raw) -> dict[str, float]:
        return cls._parse_class_sizes(raw, "size_in")

    @classmethod
    def config_schema(cls) -> dict:
        schema = {
            "vision_model": {
                "type": "model",
                "label": "YOLO Model (.pt)",
                "default": "",
                "help": "Pick a .pt model from the Yolo Models library. The "
                "chosen file is used for detection and as the source "
                "for optimization builds.",
            },
            "min_conf": {
                "type": "number",
                "label": "Min confidence",
                "default": 0.5,
                "step": 0.05,
            },
            "batch_size": {
                "type": "number",
                "label": "Batch size",
                "default": 1,
                "min": 1,
                "step": 1,
                "help": "Target inference batch size for batch-capable models "
                "(such as TensorRT engines built with batch > 1 or TPU). "
                "When connected cameras are fewer than batch_size or the "
                "engine cannot run that batch, inference falls back to one "
                "frame per launch with a warning.",
            },
            "z_mode": {
                "type": "select",
                "label": "Depth estimation",
                "default": "ground_plane",
                "options": ["size_based", "ground_plane"],
                "help": "How distance to a detected object is computed.\n"
                "size_based: uses the known object size + calibration "
                "distance to go from pixel height to distance. Set each "
                "class's real-world height in Calibrate > Focal.\n"
                "ground_plane: casts the detection ray and intersects "
                "it with the plane the object sits on (Object heights "
                "above ground). If the primary method fails, the other "
                "is used as a fallback.",
            },
            "object_heights": {
                "type": "list",
                "label": "Object heights above ground",
                "help": "Per-class flat height (inches) above the ground "
                "plane. Distance is found by intersecting the "
                "detection ray with a plane at this height instead of "
                "the floor. Classes without an entry are assumed to "
                "sit on the ground. This is a flat per-class height "
                "assumption, not a full 3D size-based fallback.",
                "gated_by": "z_mode",
                "gate_values": {"z_mode": "ground_plane"},
                "default": [],
                "fields": {
                    # 'classes' tells the UI to fill this from the model's
                    # metadata names instead of asking for typed text
                    "class_name": {"type": "text", "label": "Class", "classes": True},
                    "height_in": {
                        "type": "number",
                        "label": "Height (in)",
                        "default": 0,
                        "step": 0.5,
                    },
                },
            },
            "object_sizes": {
                "type": "list",
                "label": "Class sizes for distance",
                "help": "Real-world height (inches) of each YOLO class, used "
                "by size-based distance estimation with the detected "
                "box height. Classes without an entry fall back to the "
                "calibrated game piece size. Configure this in "
                "Calibrate > Focal while the depth mode is size_based; it "
                "is not shown in the pipeline editor. Good starting "
                "points: person ~67 in, sports ball ~9 in.",
                "gated_by": "z_mode",
                "gate_values": {"z_mode": "size_based"},
                "calibration_only": True,
                "default": [],
                "fields": {
                    "class_name": {"type": "text", "label": "Class", "classes": True},
                    "size_in": {
                        "type": "number",
                        "label": "Height (in)",
                        "default": 0,
                        "step": 0.5,
                    },
                },
            },
        }
        schema.update(cls._optimization_schema(target_formats=("auto", "onnx")))
        # The Optimize/Convert select is this pipeline's target-format choice,
        # so a separate target-format field is redundant. Older configs still
        # load the key; the editor just no longer exposes it.
        schema.pop("target_format", None)
        # Only show quantization when conversion is enabled on a target that
        # can actually be quantized. The quantize folder stays gated by this
        # toggle but moves out of the separate Optimization section.
        schema["quantize"].update(
            {
                "gated_by": "optimize",
                "gate_values": {
                    "optimize": list(_QUANTIZABLE_OPTIMIZE_CHOICES),
                },
                "help": "Quantize the optimized artifact (int8). Only shown "
                "for conversion targets that support quantization; 'auto' "
                "picks a quantizable hardware backend when available.",
            }
        )
        schema["quantization_dataset"].pop("quantization", None)
        return schema

    @classmethod
    def uses_user_model(cls) -> bool:
        return True

    def _resolve_model_path(self, path: str) -> Path | None:
        if not path:
            return None
        p = Path(path)
        if not p.is_absolute():
            p = Path(__file__).resolve().parents[3] / p
        return p

    def _source_model_path(self) -> Path | None:
        vm = self._current_vm_config()
        source = vm.get("source_pt") or vm.get("file_path")
        p = self._resolve_model_path(str(source or ""))
        if p is not None and p.exists() and p.suffix.lower() == ".pt":
            return p
        return None

    def _optimized_artifact_path(self) -> Path | None:
        src = self._source_model_path()
        if src is None:
            return None
        from iSpy.vision.optimizer import _desired_output_path

        try:
            p = _desired_output_path(src, self._target_format_cached())
        except Exception:
            return None
        if p.exists():
            if self._target_format_cached() == "engine":
                from iSpy.vision.optimizer import (
                    _engine_usable,
                    _stored_engine_quantize,
                )

                if not _engine_usable(p):
                    self.logger.warning(
                        "Ignoring TensorRT engine %s - it is incompatible with "
                        "this runtime, failed validation, or was not validated.",
                        p,
                    )
                    return None
                stored_quantize = _stored_engine_quantize(p)
                if stored_quantize is None:
                    # Legacy engines have no quantize flag; they predate the
                    # INT8 path, so they are FP32.
                    stored_quantize = False
                if stored_quantize != bool(getattr(self, "quantize", False)):
                    self.logger.info(
                        "TensorRT engine %s was built with quantize=%s but "
                        "quantize=%s is configured - rebuilding it.",
                        p,
                        stored_quantize,
                        bool(getattr(self, "quantize", False)),
                    )
                    return None
            return p
        return None

    def _optimized_active(self) -> bool:
        if getattr(self, "model", None) is None:
            return False
        if getattr(self.model, "model_type", "") == "tpu":
            return True
        path = str(getattr(self, "yolo_model_file", "") or "")
        target_format = self._target_format_cached()
        if not path or self._path_format(path) != target_format:
            return False
        expected = self._optimized_artifact_path()
        if target_format == "engine":
            # Only an actually loadable, quality-validated engine counts.
            return expected is not None and self._resolve_model_path(path) == expected
        if expected is not None:
            return self._resolve_model_path(path) == expected
        src = self._source_model_path()
        if src is not None:
            from iSpy.vision.optimizer import _artifact_name

            return Path(path).name == _artifact_name(src, target_format)
        return True

    def needs_calibration_to_run(self) -> bool:
        vm_cfg = self.config.get_pipeline_setting("vision_model")
        task = "detect"
        if isinstance(vm_cfg, dict):
            task = vm_cfg.get("task", "detect")
        return task == "pose"

    def is_ready(self) -> tuple[bool, str]:
        cal_level, cal_msg = self.calibration_status()
        if not self._optimization_requested():
            model_ok = self.model is not None
            if cal_level == "red":
                self._set_status(cal_msg)
                return False, cal_msg
            if cal_level == "yellow":
                self._set_status(cal_msg)
                return model_ok, cal_msg
            status = "ready" if model_ok else "error: no model configured/found"
            self._set_status(status)
            return model_ok, status

        if self._optimizing:
            self._set_status("optimizing")
            return False, "optimizing"

        if not self._optimized_active():
            status = self._optimize_error or "optimizing"
            self._set_status(status)
            return False, status

        if cal_level == "red":
            self._set_status(cal_msg)
            return False, cal_msg
        if cal_level == "yellow":
            self._set_status(cal_msg)
            return True, cal_msg
        self._set_status("ready")
        return True, "ready"

    def optimize(self, **kwargs) -> str:
        if self._optimizing:
            return "optimizing"

        artifact = self._optimized_artifact_path()
        if artifact is not None:
            try:
                self._activate_optimized_model(str(artifact))
                return "ready"
            except Exception:
                pass  # stale/broken artifact - rebuild below

        source_pt = self._source_model_path()
        if source_pt is None:
            return "error: optimize failed - source .pt not found"

        self._optimizing = True
        try:
            target = self._target_format_cached()
            if target == "tpu":
                self.logger.info(
                    "Camera '%s': TPU backend - keeping .pt, no conversion.",
                    self._cam_name,
                )
                self._activate_optimized_model(
                    str(source_pt), vm_extra={"device": "tpu"}
                )
                return "ready"

            from iSpy.vision.optimizer import _convert_model_subprocess

            convert_kwargs = {
                "quantize": bool(self.quantize),
                "force": True,
                "dataset_path": self.quantization_dataset,
            }
            if target == "engine" and getattr(self, "requested_batch_size", 1) > 1:
                convert_kwargs["batch_size"] = int(self.requested_batch_size)
            converted = _convert_model_subprocess(
                str(source_pt),
                target,
                list(self.input_size),
                **convert_kwargs,
            )
            converted_path = self._resolve_model_path(str(converted or ""))
            if (
                converted_path is None
                or not converted_path.exists()
                or converted_path.suffix.lower() == ".pt"
            ):
                raise RuntimeError(
                    f"{target} build produced no artifact (got '{converted}')"
                )
            self._activate_optimized_model(str(converted_path))
            return "ready"
        except Exception as exc:
            self.logger.exception(
                "Optimization failed for camera '%s': %s", self._cam_name, exc
            )
            return f"error: optimize failed - {exc}"
        finally:
            self._optimizing = False

    def _current_vm_config(self) -> dict:
        vm = self.config.get_pipeline_setting("vision_model")
        if isinstance(vm, dict):
            vm = json.loads(json.dumps(vm))
        else:
            vm = {
                "file_path": getattr(self, "yolo_model_file", ""),
                "input_size": list(getattr(self, "input_size", (640, 640))),
            }
        return _merge_vm_pipeline_settings(vm, self.config)

    def _activate_optimized_model(
        self, artifact_path: str, vm_extra: dict | None = None
    ):
        vm = self._current_vm_config()
        vm["file_path"] = artifact_path
        quantize = bool(
            getattr(
                self,
                "quantize",
                vm.get("quantize", vm.get("quantized", False)),
            )
        )
        vm["quantize"] = quantize
        if vm_extra:
            vm.update(vm_extra)

        from iSpy.vision.ModelInspector import fill_missing_config

        new_model = GenericYolo(
            fill_missing_config(vm),
            self.core_mask,
            iSpy_config=self._ispy_config,
        )
        if getattr(self, "_tpu_pipeline", False):
            self._stop_tpu_workers()
        if getattr(self, "_engine_device_thread", None) is not None:
            self._stop_engine_workers()
        self.model = new_model
        self.yolo_model_file = artifact_path
        self.quantize = quantize
        self._tpu_pipeline = bool(
            getattr(self, "_enable_tpu_pipeline", True)
            and getattr(new_model, "model_type", None) == "tpu"
        )
        model_type = getattr(new_model, "model_type", None)
        self._use_pipeline = model_type in (
            "rknn",
            "onnx",
            "tflite",
            "engine",
        ) or self._tpu_pipeline
        if self._tpu_pipeline:
            self._preproc_q = queue.Queue(maxsize=2)
            self._tpu_device_q = queue.Queue(maxsize=2)
            self._tpu_result_q = queue.Queue(maxsize=2)
        if self._use_pipeline and (
            self._preproc_thread is None or not self._preproc_thread.is_alive()
        ):
            self._preproc_thread = threading.Thread(
                target=self._preprocess_worker,
                daemon=True,
                name=f"PreProc-{self.source}",
            )
            self._preproc_thread.start()
        if self._tpu_pipeline:
            self._start_tpu_workers()
        if model_type == "engine":
            self._engine_device_q = queue.Queue(maxsize=2)
            self._engine_result_q: queue.Queue = queue.Queue(maxsize=2)
            self._engine_stop = threading.Event()
            self._engine_drain_done = threading.Event()
            self._start_engine_workers()

        try:
            from iSpy.vision.metadata import read_metadata

            meta = read_metadata(Path(artifact_path))
            if meta and isinstance(meta.get("names"), dict):
                self._class_names = {int(k): str(v) for k, v in meta["names"].items()}
        except Exception:
            pass

        vm_out = self.config.get_pipeline_setting("vision_model")
        if isinstance(vm_out, dict):
            vm_out["file_path"] = artifact_path
            vm_out["quantize"] = quantize
            if vm_extra:
                vm_out.update(vm_extra)
        if self._ispy_config is not None:
            cams = self._ispy_config.config.get("camera_configs", {})
            for key, entry in cams.items():
                if not isinstance(entry, dict):
                    continue
                if entry.get("name") == self._cam_name or key == self._cam_name:
                    entry_vm = get_pipeline_settings(entry).get("vision_model")
                    if isinstance(entry_vm, dict):
                        entry_vm["file_path"] = artifact_path
                        entry_vm["quantize"] = quantize
                        if vm_extra:
                            entry_vm.update(vm_extra)
            try:
                self._ispy_config.save(quiet=True)
            except Exception:
                pass
        self.logger.info(
            "Camera '%s': optimized model active at %s", self._cam_name, artifact_path
        )

    def _letterbox(self, img: np.ndarray, target_size: tuple) -> tuple:
        h, w = img.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h))
        pad_w = target_w - new_w
        pad_h = target_h - new_h
        top = pad_h // 2
        left = pad_w // 2
        padded = cv2.copyMakeBorder(
            resized,
            top,
            pad_h - top,
            left,
            pad_w - left,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114),
        )
        return padded, scale, left, top

    def _letterbox_into(
        self, img: np.ndarray, dst: np.ndarray, target_size: tuple
    ) -> None:
        h, w = img.shape[:2]
        target_w, target_h = target_size
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        top = (target_h - new_h) // 2
        left = (target_w - new_w) // 2
        resized = cv2.resize(img, (new_w, new_h))
        dst[:] = 114
        dst[top : top + new_h, left : left + new_w] = resized

    def _next_input_frame(self):
        frames = getattr(self, "_benchmark_frames", None)
        if frames:
            index = getattr(self, "_benchmark_frame_index", 0)
            self._benchmark_frame_index = (index + 1) % len(frames)
            return frames[index].copy()
        return self.get_frame()

    def _preprocess_worker(self):
        last_ts = None
        while not self.stopped:
            if self._benchmark_pause:
                time.sleep(0.001)
                continue
            if self.is_image:
                frame = self._next_input_frame()
                ts = 0
                frame_offset = (0, 0)
                full_shape = frame.shape if frame is not None else None

                time.sleep(1 / 100)  # Simulate a 100 fps camera
            else:
                if self._frame_processors:
                    # Frame processors (e.g. ROI crop) transform the frame
                    # before inference; get_processed_frame() also reports the
                    # accumulated pixel offset so detections can be mapped
                    # back onto the full camera frame.
                    frame, ts, frame_offset, full_shape = self.get_processed_frame()
                    if ts is None:
                        ts = last_ts  # placeholder/image frame - treat as stale
                else:
                    with self.frame_lock:
                        frame = self.frame
                        ts = self.frame_timestamp
                    frame_offset = (0, 0)
                    full_shape = frame.shape if frame is not None else None
                if frame is None or ts == last_ts:
                    self._frame_event.wait(timeout=0.05)
                    self._frame_event.clear()
                    continue

            last_ts = ts
            orig_shape = frame.shape
            frame_started = time.perf_counter()
            start = time.perf_counter()
            if self._tpu_pipeline:
                preprocessed = self.model._preprocess_tpu_frame(frame)
            else:
                preprocessed = self.model._preprocess_frame(frame)
            item = {
                "sequence": self._next_frame_sequence,
                "preprocessed": preprocessed,
                "frame": frame.copy(),
                "orig_shape": orig_shape,
                "frame_offset": frame_offset,
                "full_shape": full_shape,
                "queued_at": frame_started,
                "preprocess_ms": (time.perf_counter() - start) * 1000,
            }
            self._next_frame_sequence += 1
            if self._tpu_pipeline:
                _put_latest(self._preproc_q, item)
            elif getattr(self.model, "model_type", None) == "engine":
                # Engine models run the 3-stage pipeline: preprocess (this thread)
                # -> device (GPU, async) -> drain (sync+D2H+postprocess, drain thread).
                _put_latest(self._engine_device_q, item)
            else:
                self._preproc_q.put(
                    (preprocessed, frame, orig_shape, frame_offset, full_shape)
                )

    def _start_tpu_workers(self) -> None:
        if self._tpu_device_thread and self._tpu_device_thread.is_alive():
            return
        self._tpu_stop.clear()
        self._tpu_device_thread = threading.Thread(
            target=self._tpu_device_worker,
            daemon=True,
            name=f"TPUDevice-{self.source}",
        )
        self._tpu_post_thread = threading.Thread(
            target=self._tpu_postprocess_worker,
            daemon=True,
            name=f"TPUPost-{self.source}",
        )
        self._tpu_device_thread.start()
        self._tpu_post_thread.start()

    def _stop_tpu_workers(self) -> None:
        self._tpu_stop.set()
        for thread in (self._tpu_device_thread, self._tpu_post_thread):
            if thread and thread.is_alive():
                thread.join(timeout=5)
        self._tpu_device_thread = None
        self._tpu_post_thread = None

    def _tpu_device_worker(self) -> None:
        while not self.stopped and not self._tpu_stop.is_set():
            try:
                first = self._preproc_q.get(timeout=0.05)
            except queue.Empty:
                continue
            if not isinstance(first, dict):
                continue

            model = self.model
            batch_size = max(1, int(getattr(model, "batch_size", 1)))
            items = [first]
            target_fps = 100 if self.is_image else self.config.get("fps_cap", 30)
            batch_wait = min(0.25, (batch_size - 1) / max(float(target_fps), 1.0))
            deadline = time.perf_counter() + batch_wait
            while len(items) < batch_size:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                try:
                    items.append(self._preproc_q.get(timeout=remaining))
                except queue.Empty:
                    break

            try:
                device_start = time.perf_counter()
                outputs = model.forward_tpu_batch(
                    [item["preprocessed"] for item in items]
                )
                if len(outputs) != len(items):
                    raise RuntimeError(
                        f"TPU returned {len(outputs)} outputs for {len(items)} frames"
                    )
                device_ms = (time.perf_counter() - device_start) * 1000 / len(items)
                with self._metrics_lock:
                    self.inference_count += len(items)
                _put_latest(self._tpu_device_q, (items, outputs, device_ms))
            except Exception:
                self.logger.exception("Camera '%s': TPU inference failed", self._cam_name)

    def _tpu_postprocess_worker(self) -> None:
        while not self.stopped and not self._tpu_stop.is_set():
            try:
                items, outputs, device_ms = self._tpu_device_q.get(timeout=0.05)
            except queue.Empty:
                continue

            model = self.model
            for item, output in zip(items, outputs):
                post_start = time.perf_counter()
                try:
                    result = model.postprocess_tpu_output(output, item["orig_shape"])
                except Exception:
                    self.logger.exception(
                        "Camera '%s': TPU postprocessing failed", self._cam_name
                    )
                    continue
                postprocess_ms = (time.perf_counter() - post_start) * 1000
                stage_ms = {
                    "preprocess": item["preprocess_ms"],
                    "device": device_ms,
                    "postprocess": postprocess_ms,
                }
                self._record_inference(
                    result, item["queued_at"], stage_ms, count_inference=False
                )
                _put_latest(
                    self._tpu_result_q,
                    (
                        item["sequence"],
                        result,
                        item["frame"],
                        item["orig_shape"],
                        item.get("frame_offset", (0, 0)),
                        item.get("full_shape"),
                    ),
                )

    def _start_engine_workers(self) -> None:
        if self._engine_device_thread and self._engine_device_thread.is_alive():
            return
        self._engine_stop.clear()
        self._engine_drain_done.clear()
        self._engine_device_thread = threading.Thread(
            target=self._engine_device_worker,
            daemon=True,
            name=f"EngineDevice-{self.source}",
        )
        self._engine_gpu_thread = threading.Thread(
            target=self._engine_gpu_worker,
            daemon=True,
            name=f"EngineGPU-{self.source}",
        )
        self._engine_device_thread.start()
        self._engine_gpu_thread.start()

    def _stop_engine_workers(self) -> None:
        self._engine_stop.set()
        for thread in (self._engine_device_thread, self._engine_gpu_thread):
            if thread and thread.is_alive():
                thread.join(timeout=5)
        self._engine_device_thread = None
        self._engine_gpu_thread = None

    def _publish_engine_result(
        self, item: dict, results: Results | None, gpu_ms: float
    ) -> None:
        frame = item.get("frame")
        ts = item.get("ts", item.get("queued_at", time.perf_counter()))
        annotated_frame = frame.copy() if frame is not None else None
        if annotated_frame is not None and results is not None:
            try:
                annotated_frame = results.plot(
                    annotated_frame.copy(),
                    class_names=self._class_names,
                    text_scale=getattr(self, "label_text_scale", 1.0),
                )
            except Exception:
                self.logger.exception(
                    "Camera '%s': engine result plotting failed",
                    self._cam_name,
                )

        stage_ms = {
            "preprocess": item.get("preprocess_ms", 0.0),
            "device": gpu_ms,
            "postprocess": 0.0,
        }
        self._record_inference(results, ts, stage_ms, count_inference=True)
        # Plotting above ran in processed-frame coordinates on the
        # processed frame. Map detection coordinates back onto the
        # full camera frame so world-space math stays correct when a
        # frame processor (e.g. ROI crop) moved the frame origin.
        if item.get("frame_offset", (0, 0)) != (0, 0):
            self._map_results_to_full_frame(
                results,
                item["frame_offset"],
                item.get("full_shape"),
            )
        with self._metrics_lock:
            self._last_result = results
            self._last_frame = annotated_frame

    def _engine_device_worker(self) -> None:
        """Launch GPU inference for preprocessed frames (async, no sync).

        The kernel is launched on the shared engine stream and returns
        immediately. Before launching the next frame's kernel we wait for the
        previous frame's outputs to be drained (_engine_drain_done), so the
        shared output buffers are never overwritten before being read back.
        When a cross-camera ``SharedEngineBatcher`` is attached, frames are
        submitted to the shared batcher instead and published directly while
        preserving each camera's ``frame_offset`` and ``full_shape``.
        """
        launched_first = False
        while not self.stopped and not self._engine_stop.is_set():
            try:
                item = self._engine_device_q.get(timeout=0.05)
            except queue.Empty:
                continue
            preprocessed = item["preprocessed"]
            orig_shape = item["orig_shape"]
            batcher = getattr(self, "_shared_batcher", None)
            if batcher is not None:
                try:
                    inference_start = time.perf_counter()
                    results = batcher.infer(preprocessed, orig_shape)
                    # batcher.infer() wall-clock includes waiting for other
                    # cameras' frames - that is not GPU time. Report the true
                    # kernel duration when the timing events provided one.
                    gpu_ms = self._device_stage_ms(
                        model, (time.perf_counter() - inference_start) * 1000
                    )
                    self._publish_engine_result(item, results, gpu_ms)
                except Exception:
                    self.logger.exception(
                        "Camera '%s': shared engine batch inference failed",
                        self._cam_name,
                    )
                continue
            try:
                if not launched_first:
                    launched_first = True
                else:
                    self._engine_drain_done.wait(timeout=5.0)
                    self._engine_drain_done.clear()
                seq = self.model._engine_stage_async(preprocessed)
                _put_latest(
                    self._engine_result_q,
                    {
                        "seq": seq,
                        "orig_shape": orig_shape,
                        "frame": item.get("frame"),
                        "frame_offset": item.get("frame_offset", (0, 0)),
                        "full_shape": item.get("full_shape"),
                        "ts": item.get("queued_at", time.perf_counter()),
                        "preprocess_ms": item.get("preprocess_ms", 0.0),
                    },
                )
            except Exception:
                self.logger.exception(
                    "Camera '%s': engine device stage failed", self._cam_name
                )

    def _engine_gpu_worker(self) -> None:
        """Poll the GPU completion event, D2H, postprocess and annotate.

        Runs on its own thread so the GPU wait (polled non-blockingly via a CUDA
        event) and the (CPU) postprocess/plot work never block the main loop.
        Once the outputs are drained (D2H) it signals _engine_drain_done so the
        device worker may launch the next kernel, overlapping this frame's CPU
        postprocess with the next frame's GPU kernel.
        """
        while not self.stopped and not self._engine_stop.is_set():
            try:
                item = self._engine_result_q.get(timeout=0.05)
            except queue.Empty:
                continue
            model = self.model
            seq = item["seq"]
            orig_shape = item["orig_shape"]
            try:
                inference_start = time.perf_counter()
                outputs = model._engine_fetch(seq)
                # Outputs drained (D2H) from the shared buffers - the device
                # worker may launch the next kernel now.
                self._engine_drain_done.set()
                gpu_ms = self._device_stage_ms(
                    model, (time.perf_counter() - inference_start) * 1000
                )

                results = model.postprocess(outputs, orig_shape)
                self._publish_engine_result(item, results, gpu_ms)
            except Exception:
                self.logger.exception(
                    "Camera '%s': engine GPU stage failed", self._cam_name
                )
            finally:
                # Make sure the device worker is never left waiting if this
                # frame's fetch failed.
                self._engine_drain_done.set()

    @staticmethod
    def _device_stage_ms(model, wall_clock_ms: float) -> float:
        """Device-stage time for metrics: the true GPU kernel duration when the
        engine recorded it (CUDA timing events), else the wall-clock fallback.

        The wall-clock around fetch/infer includes CPU scheduling and, for the
        shared batcher, waiting for other cameras - none of that is GPU time,
        and reporting it made the console 'dev cap' swing wildly.
        """
        kernel_ms = getattr(model, "_last_kernel_ms", None)
        try:
            kernel_ms = float(kernel_ms)
        except (TypeError, ValueError):
            kernel_ms = None
        if kernel_ms is not None and kernel_ms >= 0:
            return kernel_ms
        return max(0.0, wall_clock_ms)

    def _record_inference(
        self,
        result: Results,
        started: float,
        stage_ms: dict,
        count_inference: bool = True,
    ) -> None:
        sample = dict(stage_ms)
        sample["latency"] = (time.perf_counter() - started) * 1000
        with self._metrics_lock:
            if count_inference:
                self.inference_count += 1
            self.detections_seen += len(result.boxes)
            self._timing_samples.append(sample)
            self._timing_samples_seen += 1
            self._last_inference_ms = max(0.0, float(sample.get("device", 0.0) or 0.0))

    # Number of recent device samples averaged for the console metric. The
    # Orin's DVFS downclocks the GPU while it idles between camera frames, so
    # individual kernel times vary (5-25ms measured); a short rolling mean is
    # a stable estimate of the real per-frame device cost.
    _INFERENCE_SMOOTHING_SAMPLES = 12

    def get_inference_time_s(self) -> float | None:
        with self._metrics_lock:
            if self._last_inference_ms is None:
                return None
            samples = [
                float(s.get("device", 0.0) or 0.0)
                for s in self._timing_samples
                if s.get("device") is not None
            ][-self._INFERENCE_SMOOTHING_SAMPLES :]
            if not samples:
                return self._last_inference_ms / 1000.0
            return (sum(samples) / len(samples)) / 1000.0

    def benchmark_metrics(self, since_count: int = 0) -> dict:
        with self._metrics_lock:
            samples = list(self._timing_samples)
            sample_start = max(0, self._timing_samples_seen - len(samples))
            samples = samples[max(0, since_count - sample_start) :]
            detections = self.detections_seen
        if not samples:
            return {"samples": [], "detections": detections}
        stages = ("preprocess", "device", "postprocess")
        return {
            "samples": samples,
            "detections": detections,
            "stage_ms": {
                stage: sum(sample.get(stage, 0.0) for sample in samples) / len(samples)
                for stage in stages
            },
        }

    def _focal_length_px_fov(self, img_w: int) -> float:
        intr = cam_calibration.intrinsics_for_frame(
            self.config.get("calibration", {}), img_w, 1
        )
        if intr is not None:
            return float(intr[0][0, 0])
        if self.fov and self.fov > 0:
            return (img_w / 2.0) / math.tan(math.radians(self.fov / 2.0))
        return self.focal_length_pixels  # fallback when FOV isnt calibrated

    def _pixel_ray(
        self, pixel_x: float, pixel_y: float, img_w: int, img_h: int
    ) -> triangulation.Ray:
        f = self._focal_length_px_fov(img_w)
        return triangulation.pixel_to_ray(
            pixel_x,
            pixel_y,
            img_w,
            img_h,
            f,
            self.camera_x,
            self.camera_y,
            self.camera_height,
            self.camera_yaw,
            self.camera_pitch_angle,
        )

    def _filter_box(self, box: Box, img_w: int, img_h: int) -> bool:
        x1, y1, x2, y2 = box.xyxy
        h_px = y2 - y1
        if (
            x1 < self.margin
            or y1 < self.margin
            or x2 > (img_w - self.margin)
            or y2 > (img_h - self.margin)
        ):
            return False
        if h_px == 0:
            return False
        return True

    def _box_to_world_point(
        self,
        box: Box,
        img_w: int,
        img_h: int,
        ground_z: float = 0.0,
        *,
        return_source: bool = False,
    ):
        x1, y1, x2, y2 = box.xyxy
        ray = self._pixel_ray((x1 + x2) / 2.0, y2, img_w, img_h)
        gp = triangulation.ground_plane_intersection(ray, ground_z=ground_z)
        sb = self._size_based_point(box, img_w, img_h, ground_z=ground_z)
        scale = self.conversions.get(self.unit, self.conversions["meter"])

        if self.z_mode == "ground_plane":
            if gp is not None:
                result = (gp * scale, "ground_plane")
                return result if return_source else result[0]
            if sb is not None:
                result = (sb, "size_based")
                return result if return_source else result[0]
            return (None, "none") if return_source else None
        if sb is not None:
            result = (sb, "size_based")
            return result if return_source else result[0]
        if gp is not None:
            result = (gp * scale, "ground_plane")
            return result if return_source else result[0]
        return (None, "none") if return_source else None

    def _class_size_inches(self, box: Box) -> float | None:
        """Return a positive calibrated class or fallback size, if available."""
        class_name = self._class_names.get(box.cls_id, f"class_{box.cls_id}")
        try:
            size = float(self.object_sizes.get(class_name, 0) or 0)
        except (TypeError, ValueError):
            size = 0.0
        if size <= 0:
            try:
                size = float(self.ball_d_inches or 0)
            except (TypeError, ValueError):
                return None
        return size if math.isfinite(size) and size > 0 else None

    @staticmethod
    def _box_height_px(box: Box) -> float:
        return max(0.0, float(box.xyxy[3]) - float(box.xyxy[1]))

    def _size_based_distance(
        self, box: Box, img_w: int | None = None
    ) -> float | None:
        # The calibration measures object *height* in pixels, so use the box
        # height here too. Averaging width and height distorted every class
        # whose boxes are not square (humans especially).
        height_px = self._box_height_px(box)
        object_size = self._class_size_inches(box)
        if height_px <= 0 or object_size is None:
            return None
        focal_length = (
            self._focal_length_px_fov(img_w)
            if img_w is not None
            else self.focal_length_pixels
        )
        if not math.isfinite(focal_length) or focal_length <= 0:
            return None
        return (object_size * focal_length) / height_px

    def _size_based_point(
        self, box: Box, img_w: int, img_h: int, ground_z: float = 0.0
    ) -> np.ndarray | None:
        x1, y1, x2, y2 = box.xyxy
        distance_los = self._size_based_distance(box, img_w)
        if distance_los is None:
            return None
        cx = (x1 + x2) / 2.0
        base = self._pixel_to_world_coordinates(
            cx,
            (y1 + y2) / 2.0,
            distance_los,
            img_w,
            img_h,
            obj_height_z=ground_z,
        )
        scale = self.conversions.get(self.unit, self.conversions["meter"])
        return np.array([base[0], base[1], ground_z * scale], dtype=np.float64)

    def _pixel_to_world_coordinates(
        self,
        pixel_x: float,
        pixel_y: float,
        distance_los: float,
        img_w: int,
        img_h: int,
        obj_height_z: float = 0.0,
    ) -> np.ndarray:
        pixel_offset_x = pixel_x - img_w / 2.0
        focal_length = self._focal_length_px_fov(img_w)
        horizontal_angle_rad = math.atan(pixel_offset_x / focal_length)

        vertical_delta = max(self.camera_height - obj_height_z, 0.0)
        if vertical_delta > 0 and distance_los > vertical_delta:
            true_horiz = math.sqrt(distance_los**2 - vertical_delta**2)
        else:
            true_horiz = distance_los * math.cos(math.radians(self.camera_pitch_angle))

        left_right = true_horiz * math.sin(horizontal_angle_rad)
        forward = true_horiz * math.cos(horizontal_angle_rad)

        yaw_rad = math.radians(self.camera_yaw)
        cos_y, sin_y = math.cos(yaw_rad), math.sin(yaw_rad)
        x_rot = left_right * cos_y + forward * sin_y
        y_rot = forward * cos_y - left_right * sin_y

        scale = self.conversions.get(self.unit, self.conversions["meter"])
        return np.array(
            [(x_rot + self.camera_x) * scale, (y_rot + self.camera_y) * scale],
            dtype=np.float32,
        )

    def _map_results_to_full_frame(
        self, results: Results, offset, full_shape
    ) -> None:
        """Shift detection coordinates from a processed frame onto the full frame.

        Frame processors may crop/translate the frame before inference (see
        ``FrameProcessorBase.get_frame_offset``). Plotting already ran on the
        processed frame with processed coordinates; this runs afterwards so
        published results, world-coordinate math, calibration and full-frame
        overlays all use full-frame pixel coordinates.
        """
        if results is None:
            return
        try:
            dx, dy = int(offset[0]), int(offset[1])
        except (TypeError, ValueError, IndexError):
            return
        if not dx and not dy:
            return
        for box in results.boxes:
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[:4])
            box.xyxy = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
        for kpt in results.keypoints or []:
            if isinstance(kpt, np.ndarray) and kpt.ndim >= 2 and kpt.shape[-1] >= 2:
                kpt[..., 0] = kpt[..., 0] + dx
                kpt[..., 1] = kpt[..., 1] + dy
        if full_shape is not None:
            results.orig_shape = full_shape

    def get_yolo_data(self) -> tuple[Results | None, np.ndarray | None]:
        if self.model is None:
            frame = self.get_frame()
            return None, frame

        frame_offset = (0, 0)
        frame_full_shape = None

        if self._tpu_pipeline:
            try:
                (
                    _sequence,
                    results,
                    annotated_frame,
                    _orig_shape,
                    frame_offset,
                    frame_full_shape,
                ) = self._tpu_result_q.get(
                    timeout=None if self.frame_sync else self._pipeline_timeout
                )
            except queue.Empty:
                return self._last_result, self._last_frame
            self._last_result = results
            self._last_frame = annotated_frame
            # Map detection coordinates back onto the full camera frame so
            # world-space math stays correct when a frame processor (e.g. ROI
            # crop) moved the frame origin.
            if frame_offset != (0, 0):
                self._map_results_to_full_frame(
                    results, frame_offset, frame_full_shape
                )
        elif self._use_pipeline:
            if getattr(self.model, "model_type", None) == "engine":
                # Engine models run the 3-stage pipeline on background threads
                # (preprocess -> GPU -> drain+annotate). get_yolo_data() simply
                # reads the latest already-annotated result (already mapped to
                # the full frame by the drain worker), so the main loop is
                # never blocked on a GPU sync.
                with self._metrics_lock:
                    results = self._last_result
                    annotated_frame = self._last_frame
                return results, annotated_frame
            try:
                (
                    preprocessed,
                    orig_frame,
                    orig_shape,
                    frame_offset,
                    frame_full_shape,
                ) = self._preproc_q.get(
                    timeout=None if self.frame_sync else self._pipeline_timeout
                )
            except queue.Empty:
                return self._last_result, self._last_frame

            inference_start = time.perf_counter()
            results = self.model.predict_preprocessed(preprocessed, orig_shape)
            annotated_frame = orig_frame.copy()
            self._last_result = results
            self._last_frame = annotated_frame
            stage_ms = getattr(self.model, "last_tpu_stage_ms", None) or {
                "preprocess": 0.0,
                "device": (time.perf_counter() - inference_start) * 1000,
                "postprocess": 0.0,
            }
            self._record_inference(
                results,
                inference_start,
                stage_ms,
            )
        else:
            frame, _ts, frame_offset, frame_full_shape = self.get_processed_frame()
            if frame is None:
                self.logger.warning("No frame available.")
                return None, None
            clean_frame = frame.copy()  # keep clean copy before prediction
            inference_start = time.perf_counter()
            results = self.model.predict(frame, orig_shape=frame.shape)
            annotated_frame = clean_frame  # use untouched frame
            self._last_result = results
            self._last_frame = annotated_frame
            self._record_inference(
                results,
                inference_start,
                {
                    "preprocess": 0.0,
                    "device": (time.perf_counter() - inference_start) * 1000,
                    "postprocess": 0.0,
                },
            )

        if annotated_frame is not None:
            annotated_frame = results.plot(annotated_frame.copy(), class_names=self._class_names, text_scale=getattr(self, "label_text_scale", 1.0))
            if self.debug_mode:
                new_time = time.perf_counter()
                fps = 1 / max(new_time - self.last_time, 1e-6)
                self.last_time = new_time
                cv2.putText(
                    annotated_frame,
                    f"FPS: {int(fps)}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )
                if self.gui_available:
                    cv2.imshow("YOLO Detections", annotated_frame)
                    cv2.waitKey(1)
            self._last_frame = annotated_frame

        # The shared plot above ran in processed-frame coordinates; map the
        # published results back onto the full camera frame for world math.
        self._map_results_to_full_frame(results, frame_offset, frame_full_shape)

        return results, annotated_frame

    def _camera_point_to_world(self, pt: tuple[float, float, float]) -> np.ndarray:
        scale = self.conversions.get(self.unit, self.conversions["meter"])
        return (
            triangulation.camera_point_to_world(
                pt,
                self.camera_x,
                self.camera_y,
                self.camera_height,
                self.camera_yaw,
                self.camera_pitch_angle,
            )
            * scale
        )

    def _pnp_point_to_world(self, pt: tuple[float, float, float]) -> np.ndarray:
        return self._camera_point_to_world(
            (
                pt[0] * unit_packs.METERS_TO_INCHES,
                pt[1] * unit_packs.METERS_TO_INCHES,
                pt[2] * unit_packs.METERS_TO_INCHES,
            )
        )

    def _pnp_to_world_coordinates(self, tvec: tuple[float, float, float]) -> np.ndarray:
        return self._pnp_point_to_world(tvec)

    def _euler_to_matrix(self, roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        return rz @ ry @ rx

    def _matrix_to_euler(self, R: np.ndarray) -> tuple[float, float, float]:
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        if sy > 1e-6:
            roll = math.atan2(R[2, 1], R[2, 2])
            pitch = math.atan2(-R[2, 0], sy)
            yaw = math.atan2(R[1, 0], R[0, 0])
        else:
            roll = math.atan2(-R[1, 2], R[1, 1])
            pitch = math.atan2(-R[2, 0], sy)
            yaw = 0.0
        return roll, pitch, yaw

    def _euler_to_world_frame(
        self, roll: float, pitch: float, yaw: float
    ) -> tuple[float, float, float]:
        R_cam = self._euler_to_matrix(roll, pitch, yaw)
        R_robot = triangulation.camera_rotation_to_world(
            R_cam, self.camera_yaw, self.camera_pitch_angle
        )
        return self._matrix_to_euler(R_robot)

    def _box_to_object(
        self, box: Box, img_w: int, img_h: int, keypoints_2d: np.ndarray | None = None
    ) -> Object | None:
        bottom_x = (box.xyxy[0] + box.xyxy[2]) / 2.0
        bottom_y = box.xyxy[3]
        ray = self._pixel_ray(bottom_x, bottom_y, img_w, img_h)
        class_name = self._class_names.get(box.cls_id, f"class_{box.cls_id}")
        obj_plane_z = float(self.object_heights.get(class_name, 0.0))
        scale = self.conversions.get(self.unit, self.conversions["meter"])

        depth_source = "monocular"
        if box.translation is not None:
            pt = self._pnp_to_world_coordinates(box.translation)
        else:
            pt, depth_source = self._box_to_world_point(
                box, img_w, img_h, ground_z=obj_plane_z, return_source=True
            )
            if pt is None:
                if not self._geometry_warning_logged:
                    self.logger.warning(
                        "Camera '%s': cannot calculate a 3D detection position. "
                        "Set valid mount height/pitch for ground-plane mode or "
                        "calibrate a positive object size for size-based fallback; "
                        "detections without valid geometry are omitted instead of "
                        "being placed at (0, 0, 0).",
                        self._cam_name,
                    )
                    self._geometry_warning_logged = True
                return None
            pt = np.array([pt[0], pt[1], obj_plane_z * scale])

        # The tracked position is the bottom-centre ground point (the object's
        # "feet").  Keep the box-centre point too, so visual overlays such as
        # FutureSeer can anchor their path on the middle of the detection
        # without changing the tracked position or its distance estimate.
        center_point = pt
        if box.translation is None:
            center_x = (box.xyxy[0] + box.xyxy[2]) / 2.0
            center_y = (box.xyxy[1] + box.xyxy[3]) / 2.0
            center_ray = self._pixel_ray(center_x, center_y, img_w, img_h)
            center_ground = triangulation.ground_plane_intersection(
                center_ray, ground_z=obj_plane_z
            )
            if center_ground is not None:
                center_point = center_ground * scale
        center_offset = np.asarray(center_point, dtype=float) - np.asarray(
            pt, dtype=float
        )
        vis_meta = {
            "center_offset": [float(value) for value in center_offset[:3]],
        }

        roll, pitch, yaw = 0.0, 0.0, 0.0
        if box.rotation is not None:
            roll, pitch, yaw = self._euler_to_world_frame(*box.rotation)
        z = float(pt[2]) if len(pt) > 2 else 0.0

        kpts_3d_robot = None
        if box.keypoints_3d is not None:
            kpts_3d_robot = [
                self._pnp_point_to_world(tuple(kpt)).tolist()
                for kpt in box.keypoints_3d
            ]
        elif keypoints_2d is not None:
            distance_los = self._size_based_distance(box, img_w)
            if distance_los is not None:
                f = self._focal_length_px_fov(img_w)
                cx = img_w / 2.0
                cy = img_h / 2.0
                kpts_3d_robot = []
                for kp in keypoints_2d:
                    kp_x, kp_y = kp[0], kp[1]
                    fx_cam = (kp_x - cx) * distance_los / f
                    fy_cam = (kp_y - cy) * distance_los / f
                    fz_cam = distance_los
                    rpt = self._camera_point_to_world((fx_cam, fy_cam, fz_cam))
                    kpts_3d_robot.append(rpt.tolist())

        return Object(
            float(pt[0]),
            float(pt[1]),
            z=z,
            roll=roll,
            pitch=pitch,
            yaw=yaw,
            name=class_name,
            confidence=box.conf,
            keypoints_3d=kpts_3d_robot,
            ray_origin=ray.origin,
            ray_direction=ray.direction,
            depth_source=depth_source,
            vis_meta=vis_meta,
        )

    def run(self):
        frame = self._next_input_frame()
        if frame is None:
            return [], None

        if not self._is_processable(require_calibration=False):
            return [], frame

        data, annotated = self.get_yolo_data()
        if data is None or annotated is None:
            return [], frame

        # Pixel boxes and keypoints need no camera calibration. Only publish
        # field positions after calibration makes their geometry meaningful.
        self._gate_uncalibrated(frame)
        if not self.calibration_ready():
            self._last_objects = []
            return [], annotated

        img_h, img_w = data.orig_shape[:2]
        objects: list[Object] = []
        kp_iter = iter(data.keypoints) if data.keypoints else None
        for box in data.boxes:
            if not self._filter_box(box, img_w, img_h):
                if kp_iter:
                    next(kp_iter, None)
                continue
            kp = next(kp_iter) if kp_iter else None
            obj = self._box_to_object(box, img_w, img_h, keypoints_2d=kp)
            if obj is not None:
                objects.append(obj)
        self._last_objects = objects
        return objects, annotated

    def run_with_supplied_data(self, data: Results) -> list[Object]:
        if not self._is_processable():
            return []
        img_h, img_w = data.orig_shape[:2]
        objects: list[Object] = []
        kp_iter = iter(data.keypoints) if data.keypoints else None
        for box in data.boxes:
            if not self._filter_box(box, img_w, img_h):
                if kp_iter:
                    next(kp_iter, None)
                continue
            kp = next(kp_iter) if kp_iter else None
            obj = self._box_to_object(box, img_w, img_h, keypoints_2d=kp)
            if obj is not None:
                objects.append(obj)
        return objects

    def plot(self, frame):
        if frame is None:
            return None
        if frame is getattr(self, "_last_frame", None):
            # get_yolo_data() already annotated this exact frame; replotting
            # would double-draw boxes/labels in the solo loop.
            return frame
        result = getattr(self, "_last_result", None)
        if result is None:
            return frame
        try:
            return result.plot(frame.copy(), class_names=self._class_names, text_scale=getattr(self, "label_text_scale", 1.0))
        except Exception:
            return frame

    def project_point(self, point, img_w: int, img_h: int):
        """Project a native-frame point (in output units) into this camera's image."""
        scale = unit_packs.inches_to_output(self.unit)
        if scale <= 0:
            return None
        native = (
            float(point[0]) / scale,
            float(point[1]) / scale,
            float(point[2]) / scale,
        )
        return triangulation.world_to_pixel(
            native,
            img_w,
            img_h,
            self._focal_length_px_fov(img_w),
            self.camera_x,
            self.camera_y,
            self.camera_height,
            self.camera_yaw,
            self.camera_pitch_angle,
        )

    @staticmethod
    def _clamp_pixel(point, img_w: int, img_h: int) -> tuple[int, int]:
        limit_x = max(img_w * 4, 1000)
        limit_y = max(img_h * 4, 1000)
        x = max(-limit_x, min(limit_x, int(round(float(point[0])))))
        y = max(-limit_y, min(limit_y, int(round(float(point[1])))))
        return (x, y)

    def draw_track_predictions(self, frame, detections):
        """Draw FutureSeer prediction paths on an annotated camera frame."""
        if frame is None:
            return frame
        img_h, img_w = frame.shape[:2]
        out = None
        for obj in detections or []:
            meta = getattr(obj, "vis_meta", None)
            if not isinstance(meta, dict):
                continue
            future = meta.get("future_seer")
            if not isinstance(future, dict):
                continue
            if not future.get("camera_overlay", True):
                continue
            path = future.get("path") or []
            if not isinstance(path, (list, tuple)) or len(path) < 2:
                continue

            projected = []
            for point in path:
                try:
                    projected.append(self.project_point(point, img_w, img_h))
                except Exception:
                    projected.append(None)
            if not any(
                pixel is not None
                and -img_w <= pixel[0] <= 2 * img_w
                and -img_h <= pixel[1] <= 2 * img_h
                for pixel in projected
            ):
                continue

            if out is None:
                out = frame.copy()
            try:
                thickness = int(round(float(future.get("width", 3) or 3)))
            except (TypeError, ValueError):
                thickness = 3
            thickness = max(2, min(12, thickness))
            path_color = _hex_to_bgr(future.get("color"), _FUTURE_SEER_PATH_BGR)

            segment = []
            for pixel in projected + [None]:
                if pixel is None:
                    if len(segment) >= 2:
                        points = np.array(
                            [
                                self._clamp_pixel(p, img_w, img_h)
                                for p in segment
                            ],
                            dtype=np.int32,
                        )
                        cv2.polylines(
                            out,
                            [points],
                            False,
                            path_color,
                            thickness,
                            cv2.LINE_AA,
                        )
                        if np.linalg.norm(
                            np.asarray(segment[-1]) - np.asarray(segment[0])
                        ) >= 5:
                            cv2.arrowedLine(
                                out,
                                self._clamp_pixel(segment[0], img_w, img_h),
                                self._clamp_pixel(segment[-1], img_w, img_h),
                                path_color,
                                max(1, thickness - 1),
                                cv2.LINE_AA,
                                tipLength=0.25,
                            )
                    segment = []
                else:
                    segment.append(pixel)

            if projected:
                detection_center = projected[0]
                anchor = next(
                    (
                        pixel
                        for pixel in projected
                        if pixel is not None
                        and 0 <= pixel[0] < img_w
                        and 0 <= pixel[1] < img_h
                    ),
                    next((pixel for pixel in projected if pixel is not None), None),
                )
                if anchor is not None:
                    reliability = float(future.get("reliability", 1.0) or 1.0)
                    speed_m_s = float(future.get("speed_m_s", 0.0) or 0.0)
                    anchor = self._clamp_pixel(anchor, img_w, img_h)
                    name = str(getattr(obj, "name", None) or "object")
                    label = (
                        f"{name} #{getattr(obj, 'id', '?')} "
                        f"{speed_m_s:.2f} m/s  {reliability:.0%}"
                    )
                    (label_width, label_height), baseline = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
                    )
                    label_x = min(
                        max(4, anchor[0] + 8),
                        max(4, img_w - label_width - 8),
                    )
                    label_y = min(
                        max(label_height + 4, anchor[1] - 8),
                        max(label_height + 4, img_h - baseline - 4),
                    )
                    cv2.rectangle(
                        out,
                        (label_x - 3, label_y - label_height - 3),
                        (label_x + label_width + 3, label_y + baseline + 2),
                        (24, 31, 42),
                        -1,
                    )
                    cv2.putText(
                        out,
                        label,
                        (label_x, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        path_color,
                        1,
                        cv2.LINE_AA,
                    )

            last = next(
                (pixel for pixel in reversed(projected) if pixel is not None),
                None,
            )
            if last is not None and 0 <= last[0] < img_w and 0 <= last[1] < img_h:
                center = self._clamp_pixel(last, img_w, img_h)
                radius = max(4, thickness + 2)
                cv2.circle(
                    out,
                    center,
                    radius,
                    _FUTURE_SEER_MARKER_BGR,
                    -1,
                    cv2.LINE_AA,
                )
            if (
                detection_center is not None
                and 0 <= detection_center[0] < img_w
                and 0 <= detection_center[1] < img_h
            ):
                center = self._clamp_pixel(detection_center, img_w, img_h)
                cv2.circle(
                    out,
                    center,
                    max(5, thickness + 3),
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        return out if out is not None else frame

    def destroy(self):
        super().destroy()
        self._tpu_stop.set()
        self._engine_stop.set()
        for thread in (
            self._preproc_thread,
            self._tpu_device_thread,
            self._tpu_post_thread,
            self._engine_device_thread,
            self._engine_gpu_thread,
        ):
            if thread and thread.is_alive():
                thread.join(timeout=5)

    def release(self):
        self.destroy()
