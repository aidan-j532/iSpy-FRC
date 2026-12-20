import json
import logging
import os
import tempfile
import threading
from pathlib import Path

_BOOT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path.cwd()

_CONFIG_WRITE_LOCK = threading.RLock()

_MODEL_BACKED_PIPELINES = ("object_detection",)

_CAMERA_CORE_KEYS = {
    "name",
    "source",
    "device_id",
    "grayscale",
    "x",
    "y",
    "z",
    "height",
    "yaw",
    "pitch",
    "calibration",
    "exposure_time",
    "gain",
    "capture_fps",
    "fps_cap",
    "label_text_scale",
    "capture_max",
    "capture_width",
    "capture_height",
    "brightness",
    "contrast",
    "saturation",
    "gamma",
    "white_balance",
    "tint",
    "csi",
    "path",
    "camera_type",
    "tello_ip",
    "tello_command_port",
    "tello_video_port",
    "frame_processors",
    "trackers",
}

# Old configs carried a routing label that no longer has a consumer. Drop it
# during normalization rather than letting it leak into pipeline settings.
_LEGACY_CAMERA_KEYS = ("subsystem",)

_CAMERA_TYPE_KEYS = (
    "camera_type",
    "tello_ip",
    "tello_command_port",
    "tello_video_port",
)

_VISION_MODEL_SETTINGS_KEYS = (
    "min_conf",
    "quantize",
    "quantization_dataset",
    "optimize",
    "target_format",
    "batch_size",
    "tpu_dtype",
)

def _default_camera_pitch() -> float:
    # Default camera pitch makes a horizontally-forward camera render
    # looking forward for the selected unit pack.
    try:
        from iSpy import units as _unit_packs

        return float(_unit_packs.unit_default_camera_pitch("frc"))
    except Exception:
        return 0.0


_LEGACY_SETTING_ALIASES = {
    "auto_opt": "optimize",
    "quantized": "quantize",
}

_ADDON_TYPES = ("trackers", "utilities", "frame_processors")

def _compat_table(helper) -> dict:
    """Build a legacy conversion table from the canonical unit packs."""
    try:
        from iSpy import units as _unit_packs

        return helper(_unit_packs)
    except Exception:
        logging.getLogger(__name__).exception(
            "Could not build unit conversion compatibility table"
        )
        return {}


def _input_conversions(_unit_packs) -> dict:
    table = _unit_packs.input_conversions()
    table.setdefault("frc", 1.0)
    return table


def _output_conversions(_unit_packs) -> dict:
    table = _unit_packs.output_conversions()
    table.setdefault("frc", _unit_packs.inches_to_output("frc"))
    return table


def _unit_labels(_unit_packs) -> dict:
    labels = {}
    for pack in _unit_packs.list_unit_packs():
        label = str(pack.get("labels", {}).get("input", ""))
        if label:
            labels[str(pack["key"]).lower()] = label
            for alias in pack.get("aliases", []):
                labels.setdefault(str(alias).lower(), label)
    labels.setdefault("frc", _unit_packs.unit_input_label("frc"))
    return labels


# Compatibility tables for code that still imports the old module constants.
# They are derived from Units/*.json, which is the source of truth.
_UNIT_TO_INCHES = _compat_table(_input_conversions)
_INCHES_TO_OUTPUT_UNIT = _compat_table(_output_conversions)
_UNIT_LABELS = _compat_table(_unit_labels)

def unit_to_inches(value: float, unit: str) -> float:
    key = (unit or "frc").lower().strip()
    try:
        from iSpy.units import input_to_inches as _i2i

        return value * _i2i(key)
    except Exception:
        return value * _UNIT_TO_INCHES.get(key, 1.0)

def unit_to_output(value: float, unit: str) -> float:
    key = (unit or "frc").lower().strip()
    try:
        from iSpy.units import input_to_inches as _i2i, inches_to_output as _i2o

        return value * _i2i(key) * _i2o(key)
    except Exception:
        inches = _UNIT_TO_INCHES.get(key, 1.0)
        factor = _INCHES_TO_OUTPUT_UNIT.get(
            key, _INCHES_TO_OUTPUT_UNIT.get("frc", 0.0254)
        )
        return value * inches * factor

def unit_label(unit: str) -> str:
    key = str(unit or "").lower().strip()
    try:
        from iSpy.units import unit_input_label

        return unit_input_label(key)
    except Exception:
        return _UNIT_LABELS.get(key, unit)

_ADDON_LEGACY_FOLDS = (
    ("dbscan", "trackers", "FRC/object_tracker", None),  # special: dict
    (
        "distance_threshold",
        "trackers",
        "FRC/object_tracker",
        "distance_threshold",
    ),
    ("stale_threshold", "trackers", "FRC/object_tracker", "stale_threshold"),
)

_ADDON_RENAMES = (
    ("object_tracker", "trackers", "FRC/object_tracker"),
    ("network_table_handler", "utilities", "FRC/network_table_handler"),
    ("example_tracker", "trackers", "example/example_tracker"),
    ("example_utility", "utilities", "example/example_utility"),
    ("example_frame_processor", "frame_processors", "example/example_frame_processor"),
)

_MERGED_HEALTH_ADDONS = ("health_reporter", "status_reporter")



_ADDON_LEGACY_FLAGS = {
    "use_network_tables": ("utilities", "FRC/network_table_handler"),
}

_ADDON_LEGACY_SETTINGS = {
    "network_tables_ip": (
        "utilities",
        "FRC/network_table_handler",
        "network_tables_ip",
    ),
}

def _normalize_vision_model_settings(settings: dict) -> None:
    if not isinstance(settings, dict):
        return
    vm = settings.get("vision_model")
    if not isinstance(vm, dict):
        return
    for key in _VISION_MODEL_SETTINGS_KEYS:
        if key in vm and key in settings:
            del vm[key]
    for legacy, canonical in _LEGACY_SETTING_ALIASES.items():
        if legacy in vm and (canonical in vm or canonical in settings):
            del vm[legacy]
        if legacy in settings and canonical in settings:
            del settings[legacy]

def default_vision_model() -> dict:
    pts = sorted((_REPO_ROOT / "YoloModels" / "pytorch").glob("*.pt"))
    user_pts = [p for p in pts if not p.name.startswith("_default")]
    if user_pts:
        rel = f"YoloModels/pytorch/{user_pts[0].name}"
    else:
        fuel = next(
            (p for p in pts if p.name == "_default_v26_detect_for_fuel.pt"), None
        )
        if fuel:
            rel = f"YoloModels/pytorch/{fuel.name}"
        else:
            detect = next((p for p in pts if p.name == "_default_detect.pt"), None)
            rel = (
                f"YoloModels/pytorch/{detect.name}"
                if detect
                else "YoloModels/pytorch/_default_detect.pt"
            )
    return {"file_path": rel, "source_pt": rel, "min_conf": 0.5}

def is_model_backed_pipeline(pipeline: str) -> bool:
    return str(pipeline or "") in _MODEL_BACKED_PIPELINES

def get_pipeline_name(cam_entry: dict) -> str:
    if not isinstance(cam_entry, dict):
        return "object_detection"
    p = cam_entry.get("pipeline")
    if isinstance(p, str) and p:
        return p
    if isinstance(p, dict):
        name = p.get("name")
        if isinstance(name, str) and name:
            return name
    return "object_detection"

def get_pipeline_settings(cam_entry: dict) -> dict:
    if not isinstance(cam_entry, dict):
        return {}
    p = cam_entry.get("pipeline")
    if isinstance(p, dict) and isinstance(p.get("settings"), dict):
        return p["settings"]
    return {
        k: v
        for k, v in cam_entry.items()
        if k not in _CAMERA_CORE_KEYS
        and k not in _LEGACY_CAMERA_KEYS
        and k != "pipeline"
    }

def normalize_camera_entry(cam_entry: dict) -> dict:
    if not isinstance(cam_entry, dict):
        return cam_entry
    for legacy_key in _LEGACY_CAMERA_KEYS:
        cam_entry.pop(legacy_key, None)
    p = cam_entry.get("pipeline")
    if isinstance(p, dict):
        settings = p.get("settings")
        if not isinstance(settings, dict):
            p["settings"] = settings = {}
        for k, v in list(cam_entry.items()):
            if k in _CAMERA_CORE_KEYS or k == "pipeline":
                continue
            settings.setdefault(k, v)
            cam_entry.pop(k)
        return cam_entry
    if isinstance(p, str):
        settings = {
            k: v
            for k, v in cam_entry.items()
            if k not in _CAMERA_CORE_KEYS and k != "pipeline"
        }
        for k in settings:
            cam_entry.pop(k)
        cam_entry["pipeline"] = {"name": p, "settings": settings}
        return cam_entry
    settings = {
        k: v
        for k, v in cam_entry.items()
        if k not in _CAMERA_CORE_KEYS and k != "pipeline"
    }
    for k in settings:
        cam_entry.pop(k)
    cam_entry["pipeline"] = {"name": "object_detection", "settings": settings}
    return cam_entry

def ensure_camera_entries_ready(camera_configs: dict) -> None:
    if not isinstance(camera_configs, dict):
        return
    for cam_cfg in camera_configs.values():
        if not isinstance(cam_cfg, dict):
            continue
        normalize_camera_entry(cam_cfg)
        if is_model_backed_pipeline(get_pipeline_name(cam_cfg)) and not isinstance(
            get_pipeline_settings(cam_cfg).get("vision_model"), dict
        ):
            get_pipeline_settings(cam_cfg)["vision_model"] = default_vision_model()
        _normalize_vision_model_settings(get_pipeline_settings(cam_cfg))

class iSpyConfig:
    def __init__(self, file_path: str = None, create: bool = True):
        self.logger = logging.getLogger(__name__)

        self.default_config = {
            "num_gpus": "auto",
            "temperature_unit": "fahrenheit",
            "temperature_warning": 80,
            
            "device": 0,
            "onnx_cpu_threads": 0,
            "onnx_backend": "auto",
            # "frc" = FRC/WPILib convention: outputs in meters (what robot code
            # expects, matches Limelight/PhotonVision), calibration inputs in inches.
            "unit": "frc",
            "debug_mode": True,
            "frame_sync": False,
            "admin": False,
            "allow_remote_restart": True,
            "log_level": "INFO",
            "log_file": "Outputs/log.txt",
            "health_stale_threshold": 1.0,
            "metrics": True,
            "performance_level": 4,
            "app_mode": True,
            "game_mode_web_off_next_run": False,
            "game_mode_app_mode_backup": None,
            "offline_mode": False,
            "internet_connection": False,
            "max_fps": 0,
            "onboarding": {
                "completed": False,
            },
            "camera_configs": {
                "default_cam": {
                    "name": "default_cam",
                    "camera_type": "opencv",
                    "source": 0,
                    "grayscale": False,
                    "calibration": {
                        "distance": 0.0,
                        "game_piece_size": 0.0,
                        "size": 0,
                        "fov": 0,
                    },
                    "yaw": 0,
                    "pitch": _default_camera_pitch(),
                    "height": 0,
                    "x": 0,
                    "y": 0,
                    "pipeline": {
                        "name": "object_detection",
                        "settings": {
                            "vision_model": {
                                "file_path": "YoloModels/pytorch/_default_v26_detect_for_fuel.pt",
                                "source_pt": "YoloModels/pytorch/_default_v26_detect_for_fuel.pt",
                                "min_conf": 0.5,
                                "optimize": "off",
                                "quantize": False,
                            },
                        },
                    },
                }
            },
            "model_profiles": {},
            "rollback": {
                "enabled": True,
                "data_dir": "VideoRecordings",
                "fps": 30.0,
                "max_queue": 60,
                "downsample": 1,
                "segment_minutes": 5,
                "max_total_mb": 2048,
            },
            "utility_sources": {},
            "plugins": {
                "trackers": {},
                "utilities": {},
                "frame_processors": {},
            },
        }
        self.config = json.loads(json.dumps(self.default_config))
        self.file_path = file_path

        if create and file_path is not None and not Path(file_path).exists():
            self.save()

        if file_path:
            self.load_from_file(file_path)

        self._check_config()
        self._migrate_addons()
        self._migrate_camera_configs()
        self._rebuild_camera_configs()
        try:
            self._configure_logging()
        except Exception:
            self.logger.exception("Failed to configure logging from config")

    def search_for_config(self) -> str:
        config_dir = _REPO_ROOT / "Config"
        if not config_dir.exists():
            raise FileNotFoundError(f"Config directory not found at {config_dir}")
        config_files = list(config_dir.rglob("*.json"))
        if not config_files:
            raise FileNotFoundError("No .json config files found in Config/")
        chosen = str(config_files[0])
        self.logger.info("Found config files: %s  ->  using %s", config_files, chosen)
        return chosen

    def _check_config(self):
        self.config.setdefault("camera_configs", {})
        self.config.setdefault("model_profiles", {})
        self.config.setdefault("plugins", {})
        self.config["plugins"].setdefault("trackers", {})
        self.config["plugins"].setdefault("utilities", {})
        self.config["plugins"].setdefault("frame_processors", {})

    def _migrate_addons(self):
        plugins = self.config.setdefault("plugins", {})
        for addon_type in _ADDON_TYPES:
            current = plugins.get(addon_type)
            if isinstance(current, list):
                plugins[addon_type] = {
                    name: {} for name in current if isinstance(name, str)
                }
            elif not isinstance(current, dict):
                plugins[addon_type] = {}

        trackers = plugins.setdefault("trackers", {})
        utilities = plugins.setdefault("utilities", {})
        frame_processors = plugins.setdefault("frame_processors", {})

        for old_name, addon_type, new_name in _ADDON_RENAMES:
            target = {
                "trackers": trackers,
                "utilities": utilities,
                "frame_processors": frame_processors,
            }.get(addon_type)
            if target is None or old_name not in target:
                continue
            target.setdefault(new_name, {})
            settings = target.pop(old_name)
            if isinstance(settings, dict):
                target[new_name] = {**target[new_name], **settings}

        dbscan = self.config.get("dbscan")
        if isinstance(dbscan, dict) and "path_planner" in trackers:
            for legacy_key, target_key in (
                ("epsilon", "epsilon"),
                ("min_samples", "min_samples"),
            ):
                if legacy_key in dbscan:
                    trackers["path_planner"].setdefault(target_key, dbscan[legacy_key])

        for legacy_key, addon_type, addon_name, target_key in _ADDON_LEGACY_FOLDS:
            if target_key is None:
                continue  # dbscan handled above, folded into path_planner
            value = self.config.get(legacy_key)
            if value is not None:
                target = {"trackers": trackers, "utilities": utilities}[addon_type]
                if addon_name in target:
                    target[addon_name].setdefault(target_key, value)

        for flag, (addon_type, addon_name) in _ADDON_LEGACY_FLAGS.items():
            if self.config.get(flag):
                {"trackers": trackers, "utilities": utilities}[addon_type].setdefault(
                    addon_name, {}
                )

        migrated_stale = None
        for gone_name in _MERGED_HEALTH_ADDONS:
            gone = utilities.pop(gone_name, None)
            if isinstance(gone, dict) and isinstance(
                gone.get("stale_threshold"), (int, float)
            ):
                migrated_stale = gone["stale_threshold"]
        if migrated_stale is None:
            top_stale = self.config.get("stale_threshold")
            if isinstance(top_stale, (int, float)):
                migrated_stale = top_stale
        if migrated_stale is not None:
            self.config["health_stale_threshold"] = migrated_stale

        rollback = self.config.setdefault("rollback", {})
        rollback_defaults = self.default_config.get("rollback", {})
        legacy_dir = self.config.get("record_dir")
        if legacy_dir is not None and rollback.get(
            "data_dir", rollback_defaults.get("data_dir")
        ) == rollback_defaults.get("data_dir"):
            rollback["data_dir"] = legacy_dir

        for legacy_key, (
            addon_type,
            addon_name,
            target_key,
        ) in _ADDON_LEGACY_SETTINGS.items():
            value = self.config.get(legacy_key)
            if value is not None:
                target = {"trackers": trackers, "utilities": utilities}[addon_type]
                if addon_name in target:
                    target[addon_name].setdefault(target_key, value)

        for legacy_key in (
            "dbscan",
            "distance_threshold",
            "stale_threshold",
            "record_mode",
            "record_dir",
            "use_network_tables",
            "network_tables_ip",
        ):
            self.config.pop(legacy_key, None)

    def _migrate_legacy_vision_model(self, data: dict) -> None:
        vm = data.pop("vision_model", None)
        if not isinstance(vm, dict):
            return
        cams = data.get("camera_configs")
        if not isinstance(cams, dict):
            return
        consumed = False
        for name, cam_cfg in cams.items():
            if not isinstance(cam_cfg, dict):
                continue
            normalize_camera_entry(cam_cfg)
            if not is_model_backed_pipeline(get_pipeline_name(cam_cfg)):
                continue
            settings = get_pipeline_settings(cam_cfg)
            if isinstance(settings.get("vision_model"), dict):
                continue  # camera already has its own model - leave it alone
            self.logger.info(
                "Migrating legacy top-level vision_model into camera '%s'.", name
            )
            settings["vision_model"] = json.loads(json.dumps(vm))
            consumed = True
        if not consumed:
            self.logger.warning(
                "Legacy top-level vision_model was found but no camera consumed "
                "it (empty camera_configs?); removing the key. Re-add the model "
                "from the Camera Settings page if it is still needed."
            )

    def _migrate_camera_configs(self):
        cams = self.config.get("camera_configs", {})
        if not isinstance(cams, dict):
            self.config["camera_configs"] = cams = {}
        for name, cam_cfg in cams.items():
            if not isinstance(cam_cfg, dict):
                continue
            normalize_camera_entry(cam_cfg)
            _normalize_vision_model_settings(get_pipeline_settings(cam_cfg))
            if is_model_backed_pipeline(get_pipeline_name(cam_cfg)) and not isinstance(
                get_pipeline_settings(cam_cfg).get("vision_model"), dict
            ):
                self.logger.info(
                    "Camera '%s' is missing a vision_model block - adding default.",
                    name,
                )
                get_pipeline_settings(cam_cfg)["vision_model"] = default_vision_model()

    def get_default_config(self) -> dict:
        return self.default_config

    def camera_config(self, cam_name: str) -> "iSpyCameraConfig":
        cfg = self.camera_configs.get(cam_name)
        if cfg is None:
            raise KeyError(
                f"No camera config named '{cam_name}'. "
                f"Available: {list(self.camera_configs)}"
            )
        return cfg

    def _rebuild_camera_configs(self):
        cams = self.config.get("camera_configs", {})
        if not isinstance(cams, dict):
            self.config["camera_configs"] = cams = {}
        self.camera_configs = {
            name: iSpyCameraConfig(cam_cfg) for name, cam_cfg in cams.items()
        }

    def load_from_file(self, file_path: str):
        try:
            with open(file_path, "r", encoding="utf-8-sig") as f:
                data = json.load(f)
            if isinstance(data, dict) and "vision_model" in data:
                self._migrate_legacy_vision_model(data)
            self._update_config(data)
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Config at {file_path} is invalid JSON ({e}). Fix it or run "
                "'boot -f' to start from a fresh default configuration."
            ) from e
        except FileNotFoundError:
            raise RuntimeError(
                f"Config file not found at {file_path}. Run 'boot -f' to "
                "create a fresh default configuration."
            ) from None
        finally:
            try:
                self._configure_logging()
            except Exception:
                self.logger.exception(
                    "Failed to apply logging configuration after loading file"
                )

    def save(self, quiet=False):
        try:
            if self.file_path:
                if not quiet:
                    self.logger.info("Config saved to %s", self.file_path)
            else:
                self.logger.info(
                    "No config file path set; saving to Config/config.json"
                )
                self.file_path = str(_REPO_ROOT / "Config" / "config.json")

            target = Path(self.file_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(self.config, indent=4).encode("utf-8")

            with _CONFIG_WRITE_LOCK:
                fd, tmp_name = tempfile.mkstemp(
                    dir=str(target.parent), prefix=target.name + ".", suffix=".tmp"
                )
                try:
                    with os.fdopen(fd, "wb") as f:
                        f.write(payload)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(tmp_name, target)
                finally:
                    try:
                        os.unlink(tmp_name)
                    except OSError:
                        pass
        except Exception as e:
            self.logger.error("Failed to save config to %s: %s", self.file_path, e)

    def get(self, key, default=None):
        return self.config.get(key, default)

    def get_nested(self, *keys, default=None):
        val = self.config
        try:
            for key in keys:
                val = val[key]
            return val
        except (KeyError, TypeError):
            return default

    def addon_entries(self, addon_type: str) -> dict:
        if addon_type not in _ADDON_TYPES:
            return {}
        entries = self.get_nested("plugins", addon_type, default={})
        if not isinstance(entries, dict):
            return {}
        return entries

    def get_addon_settings(self, addon_type: str, addon_name: str) -> dict:
        entries = self.addon_entries(addon_type)
        if addon_name not in entries:
            return None
        settings = entries[addon_name]
        return settings if isinstance(settings, dict) else {}

    def get_addon_setting(self, addon_type, addon_name, key, default=None):
        settings = self.get_addon_settings(addon_type, addon_name)
        if settings is None:
            return default
        if key in settings:
            return settings[key]
        return default

    def is_addon_enabled(self, addon_type: str, addon_name: str) -> bool:
        return self.get_addon_settings(addon_type, addon_name) is not None

    def enable_addon(
        self,
        addon_type: str,
        addon_name: str,
        settings: dict | None = None,
        save: bool = True,
    ) -> None:
        if addon_type not in _ADDON_TYPES:
            return
        entries = self.addon_entries(addon_type)
        if addon_name not in entries:
            entries[addon_name] = {}
        if isinstance(settings, dict):
            entries[addon_name].update(settings)
        if save:
            self.save()

    def disable_addon(
        self, addon_type: str, addon_name: str, save: bool = True
    ) -> None:
        if addon_type not in _ADDON_TYPES:
            return
        entries = self.addon_entries(addon_type)
        if addon_name in entries:
            del entries[addon_name]
        if save:
            self.save()

    def set_addon_settings(
        self, addon_type: str, addon_name: str, settings: dict, save: bool = True
    ) -> None:
        if addon_type not in _ADDON_TYPES:
            return
        entries = self.addon_entries(addon_type)
        if addon_name not in entries:
            return
        entries[addon_name] = settings if isinstance(settings, dict) else {}
        if save:
            self.save()

    def update_addon_settings(
        self, addon_type: str, addon_name: str, settings: dict, save: bool = True
    ) -> None:
        if addon_type not in _ADDON_TYPES:
            return
        entries = self.addon_entries(addon_type)
        if addon_name not in entries:
            return
        current = entries[addon_name]
        if not isinstance(current, dict):
            current = {}
        current.update(settings if isinstance(settings, dict) else {})
        entries[addon_name] = current
        if save:
            self.save()

    def model_profiles(self, pipeline: str) -> dict:
        profiles = self.get("model_profiles", {})
        if not isinstance(profiles, dict):
            return {}
        entries = profiles.get(str(pipeline))
        return entries if isinstance(entries, dict) else {}

    def get_model_profile(self, pipeline: str, name: str) -> dict | None:
        entries = self.model_profiles(pipeline)
        if name not in entries:
            return None
        settings = entries[name]
        return settings if isinstance(settings, dict) else {}

    def upsert_model_profile(
        self, pipeline: str, name: str, settings: dict, save: bool = True
    ) -> None:
        profiles = self.get("model_profiles", {})
        if not isinstance(profiles, dict):
            self.config["model_profiles"] = profiles = {}
        entries = profiles.setdefault(str(pipeline), {})
        if not isinstance(entries, dict):
            entries = {}
        entries[str(name)] = json.loads(json.dumps(settings if isinstance(settings, dict) else {}))
        profiles[str(pipeline)] = entries
        if save:
            self.save()

    def delete_model_profile(self, pipeline: str, name: str, save: bool = True) -> bool:
        entries = self.model_profiles(pipeline)
        if name not in entries:
            return False
        del entries[name]
        if save:
            self.save()
        return True

    def set(self, *keys_and_value):
        if len(keys_and_value) < 2:
            return
        *keys, value = keys_and_value
        target = self.config
        for key in keys[:-1]:
            if key not in target or not isinstance(target[key], dict):
                target[key] = {}
            target = target[key]
        target[keys[-1]] = value
        if keys[-1] == "camera_configs":
            self._rebuild_camera_configs()

    def _update_config(self, data: dict, current_dict: dict = None):
        if current_dict is None:
            current_dict = self.config
        if (
            isinstance(data, dict)
            and "vision_model" in data
            and current_dict is self.config
        ):
            raise ValueError(
                "A top-level 'vision_model' key is no longer supported - "
                "model settings are configured per camera under "
                "pipeline.settings.vision_model (Camera Settings page)."
            )
        for key, value in data.items():
            if key == "camera_configs":
                if not isinstance(value, dict):
                    continue
                if current_dict is not self.config:
                    current_dict[key] = value
                else:
                    self.config[key] = json.loads(json.dumps(value))
                    ensure_camera_entries_ready(self.config[key])
                    self._rebuild_camera_configs()
            elif (
                isinstance(value, dict)
                and key in current_dict
                and isinstance(current_dict[key], dict)
            ):
                self._update_config(value, current_dict[key])
            else:
                current_dict[key] = value

    def _configure_logging(self):
        level_str = self.config.get("log_level", "INFO")
        level = getattr(logging, str(level_str).upper(), logging.INFO)
        if not isinstance(level, int):
            level = logging.INFO

        root = logging.getLogger()
        root.handlers.clear()
        root.setLevel(logging.NOTSET)  # let children decide

        logging.getLogger("iSpy").setLevel(level)

        fmt = logging.Formatter(
            "%(asctime)s [iSpy] %(levelname)s:%(name)s: %(message)s"
        )

        class _iSpyFilter(logging.Filter):
            def filter(self, record):
                return record.name.startswith("iSpy")

        sh = logging.StreamHandler()
        sh.setLevel(logging.NOTSET)
        sh.setFormatter(fmt)
        sh.addFilter(_iSpyFilter())
        root.addHandler(sh)

        log_file = self.config.get("log_file")
        if log_file:
            log_path = Path(log_file)
            if not log_path.is_absolute():
                log_path = _REPO_ROOT / log_path
            log_path.parent.mkdir(parents=True, exist_ok=True)

            fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
            fh.setLevel(logging.NOTSET)
            fh.setFormatter(fmt)
            fh.addFilter(_iSpyFilter())
            root.addHandler(fh)

    def __getitem__(self, args):
        if isinstance(args, tuple):
            return self.get_nested(*args)
        return self.get(args)

    def __call__(self, *keys):
        return self.get_nested(*keys)

    def __getattr__(self, item: str):
        if item.startswith("_") or item in {
            "config",
            "logger",
            "default_config",
            "camera_configs",
        }:
            raise AttributeError(item)
        val = self.get(item)
        if val is None:
            raise AttributeError(f"No config attribute or key named '{item}'")
        return val

class iSpyCameraConfig:
    DEFAULTS = {
        "name": "default",
        "x": 0,
        "y": 0,
        "z": 0,
        "height": 0,
        "pitch": _default_camera_pitch(),
        "yaw": 0,
        "grayscale": False,
        "brightness": 0,
        "contrast": 0,
        "saturation": 0,
        "white_balance": 0,
        "tint": 0,
        "gamma": 1.0,
        "calibration": {"size": 0, "distance": 0, "game_piece_size": 0, "fov": 0},
        "source": "/dev/video0",
        "device_id": None,
        "capture_fps": 0,
        "capture_max": False,
        "capture_width": 0,
        "capture_height": 0,
        "pipeline": {"name": "object_detection", "settings": {}},
    }

    def __init__(self, config_dict: dict = None):
        self.data = json.loads(json.dumps(self.DEFAULTS))
        if config_dict:
            self.data.update(config_dict)

    def pipeline_entry(self) -> dict:
        p = self.data.get("pipeline")
        if isinstance(p, dict):
            if not isinstance(p.get("settings"), dict):
                p["settings"] = {}
            return p
        settings = {
            k: v
            for k, v in self.data.items()
            if k not in _CAMERA_CORE_KEYS and k != "pipeline"
        }
        for k in settings:
            self.data.pop(k)
        entry = {"name": get_pipeline_name(self.data), "settings": settings}
        self.data["pipeline"] = entry
        return entry

    def pipeline_name(self) -> str:
        return get_pipeline_name(self.data)

    def pipeline_settings(self) -> dict:
        return self.pipeline_entry()["settings"]

    def get_pipeline_setting(self, key, default=None):
        settings = self.pipeline_entry()["settings"]
        if key in settings:
            return settings[key]
        if key not in _CAMERA_CORE_KEYS and key in self.data:
            return self.data[key]
        return default

    def set_pipeline_setting(self, key, value):
        self.pipeline_entry()["settings"][key] = value

    def __getitem__(self, key):
        return self.data[key]

    def get(self, key, default=None):
        return self.data.get(key, default)

    def __contains__(self, key):
        return key in self.data
class iSpyAddonConfig:
    def __init__(self, settings: dict | None = None, defaults: dict | None = None):
        self.data: dict = {}
        if isinstance(settings, dict):
            self.data.update(settings)
        if isinstance(defaults, dict):
            for key, value in defaults.items():
                self.data.setdefault(key, value)

    def get(self, key, default=None):
        return self.data.get(key, default)

    def get_nested(self, *keys, default=None):
        val = self.data
        try:
            for key in keys:
                val = val[key]
            return val
        except (KeyError, TypeError):
            return default

    def set(self, key, value):
        self.data[key] = value

    def setdefault(self, key, value):
        return self.data.setdefault(key, value)

    def items(self):
        return self.data.items()

    def keys(self):
        return self.data.keys()

    def to_dict(self) -> dict:
        return json.loads(json.dumps(self.data))

    def __getitem__(self, key):
        return self.data[key]

    def __contains__(self, key):
        return key in self.data
