"""Checks a submitted config against the schemas the rest of iSpy declares.

Cameras, pipelines, add-ons and the rollback recorder each publish a
``config_schema()``. Top-level settings have none, so their types come from
``iSpyConfig.default_config`` plus the few rules in ``_global_fields``.

Unknown setting names are allowed on purpose: nothing reads them, and the
config loader promises to preserve them.
"""

from __future__ import annotations

import json
import logging

from iSpy.config.iSpyConfig import (
    _ADDON_RENAMES,
    _MERGED_HEALTH_ADDONS,
    get_pipeline_name,
    get_pipeline_settings,
    iSpyCameraConfig,
)
from iSpy.config.schema_fields import schema_value_error
from iSpy.core import performance
from iSpy.core.rollback import RollBack
from iSpy.plugins._loader import load_plugins
from iSpy.units import list_unit_packs, resolve_unit_pack
from iSpy.vision.Cameras import get_camera_classes
from iSpy.vision.pipelines import get_pipeline_classes
from iSpy.vision.pipelines.optimizable import SUPPORTED_TARGET_FORMATS
from iSpy.web.Backend.PluginStatus import (
    _ADDON_TYPES_FROM_PTYPE,
    _PLUGIN_ROOT,
    _TYPE_MAP,
)

logger = logging.getLogger(__name__)

# Names the config loader still migrates or ignores, so old exports import.
_LEGACY_ADDON_NAMES = {old for old, _, _ in _ADDON_RENAMES} | {
    *_MERGED_HEALTH_ADDONS,
    "rollback",
    "roll_back",
}


def new_config_problems(submitted, config) -> list[str]:
    """Problems ``submitted`` would introduce into ``config``.

    A problem the running config already has is not reported, so one old value
    can't block every other change.
    """
    problems = config_problems(submitted, config.default_config)
    if not problems:
        return []
    existing = set(config_problems(config.config, config.default_config))
    return [problem for problem in problems if problem not in existing]


def config_problems(data, defaults: dict) -> list[str]:
    """Every schema mismatch in a full or partial config, as readable text."""
    if not isinstance(data, dict):
        return ["The config must be a JSON object"]

    problems: list[str] = []
    fields = _global_fields()
    for key, value in data.items():
        if key == "camera_configs":
            _check_cameras(value, problems)
        elif key == "plugins":
            _check_plugins(value, problems)
        elif key == "rollback":
            _check_fields(value, RollBack.config_schema(), key, problems)
        elif key == "model_profiles":
            _check_model_profiles(value, problems)
        elif key == "utility_sources":
            if _is_object(value, key, problems):
                for name, sources in value.items():
                    _check_names(sources, f"{key}.{name}", problems)
        elif key == "editor_graph":
            _is_object(value, key, problems)
        elif key == "unit":
            if not isinstance(value, str) or resolve_unit_pack(value) is None:
                packs = ", ".join(str(pack["key"]) for pack in list_unit_packs())
                _add(problems, key, f"must be one of: {packs}", value)
        elif key == "num_gpus":
            if value != "auto" and not _is_count(value):
                _add(problems, key, 'must be "auto" or a whole number', value)
        elif key == "device":
            if not isinstance(value, str) and not _is_count(value):
                _add(problems, key, "must be a device number or name", value)
        elif key in fields:
            _check_value(value, fields[key], key, problems)
        elif isinstance(defaults.get(key), dict):
            _check_fields(value, _fields_from_defaults(defaults[key]), key, problems)
        else:
            _check_value(
                value, _fields_from_defaults({key: defaults.get(key)}).get(key),
                key, problems,
            )
    return problems


def _global_fields() -> dict:
    return {
        "temperature_unit": {"type": "select", "options": ["celsius", "fahrenheit"]},
        "log_level": {
            "type": "select",
            "options": ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        },
        "performance_level": {
            "type": "select",
            "options": list(range(performance.MIN_LEVEL, performance.MAX_LEVEL + 1)),
        },
        "max_fps": {"type": "number", "min": 0},
        "health_stale_threshold": {"type": "number", "min": 0},
        "game_mode_app_mode_backup": {"type": "toggle", "nullable": True},
    }


def _fields_from_defaults(defaults: dict) -> dict:
    fields = {}
    for key, default in defaults.items():
        if isinstance(default, bool):
            stype = "toggle"
        elif isinstance(default, (int, float)):
            stype = "number"
        elif isinstance(default, str):
            stype = "text"
        else:
            continue
        fields[key] = {"type": stype, "default": default}
    return fields


def _add(problems: list[str], path: str, error: str, value) -> None:
    shown = json.dumps(value)
    if len(shown) > 60:
        shown = shown[:57] + "..."
    problems.append(f"{path} {error} (got {shown})")


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_object(value, path: str, problems: list[str]) -> bool:
    if isinstance(value, dict):
        return True
    _add(problems, path, "must be an object", value)
    return False


def _check_value(value, defn, path: str, problems: list[str]) -> None:
    if isinstance(defn, dict):
        error = schema_value_error(value, defn)
        if error:
            _add(problems, path, error, value)


def _check_fields(values, schema: dict, path: str, problems: list[str]) -> None:
    if _is_object(values, path, problems):
        for key, value in values.items():
            _check_value(value, schema.get(key), f"{path}.{key}", problems)


def _check_names(value, path: str, problems: list[str]) -> None:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        _add(problems, path, "must be a list of names", value)


def _schema_of(cls) -> dict:
    # Add-ons can be user-written, so a broken schema must not block saving.
    try:
        schema = cls.config_schema()
    except Exception:
        logger.exception("Failed to read config schema of %s", cls.__name__)
        return {}
    return schema if isinstance(schema, dict) else {}


def _check_cameras(cameras, problems: list[str]) -> None:
    if not _is_object(cameras, "camera_configs", problems):
        return
    for name, camera in cameras.items():
        path = f"camera_configs.{name}"
        if _is_object(camera, path, problems):
            _check_camera(camera, path, problems)


def _check_camera(camera: dict, path: str, problems: list[str]) -> None:
    defaults = iSpyCameraConfig.DEFAULTS
    fields = _fields_from_defaults(defaults)

    camera_type = camera.get("camera_type", "opencv")
    classes = get_camera_classes()
    if not isinstance(camera_type, str) or camera_type not in classes:
        options = ", ".join(classes)
        _add(problems, f"{path}.camera_type", f"must be one of: {options}", camera_type)
    else:
        fields.update(_schema_of(classes[camera_type]))
    fields["source"] = {"type": "source"}

    for key, value in camera.items():
        key_path = f"{path}.{key}"
        if key in ("camera_type", "pipeline"):
            continue
        if key == "calibration":
            _check_fields(
                value, _fields_from_defaults(defaults[key]), key_path, problems
            )
        elif key in ("trackers", "frame_processors"):
            _check_names(value, key_path, problems)
        # Defaults can sit outside the form's limits: capture_fps 0 is "auto".
        elif key not in defaults or value != defaults[key] or (
            isinstance(value, bool) != isinstance(defaults[key], bool)
        ):
            _check_value(value, fields.get(key), key_path, problems)

    _check_pipeline(camera, f"{path}.pipeline", problems)


def _check_pipeline(camera: dict, path: str, problems: list[str]) -> None:
    pipeline = camera.get("pipeline", {})
    if isinstance(pipeline, dict):
        name = pipeline.get("name", "")
        if not isinstance(name, str):
            _add(problems, f"{path}.name", "must be text", name)
            return
        if "settings" in pipeline and not _is_object(
            pipeline["settings"], f"{path}.settings", problems
        ):
            return
    elif not isinstance(pipeline, str):  # older configs store just the name
        _add(problems, path, "must be an object", pipeline)
        return

    name = get_pipeline_name(camera)
    classes = get_pipeline_classes()
    if name not in classes:
        options = ", ".join(classes)
        _add(problems, f"{path}.name", f"must be one of: {options}", name)
        return
    _check_pipeline_settings(
        get_pipeline_settings(camera), name, f"{path}.settings", problems
    )


def _check_pipeline_settings(
    settings, pipeline: str, path: str, problems: list[str]
) -> None:
    if not _is_object(settings, path, problems):
        return
    schema = dict(_schema_of(get_pipeline_classes()[pipeline]))
    # The form offers a short list, but the pipelines also accept every export
    # format, and older configs store optimize as true/false.
    for key in ("optimize", "target_format"):
        if key in schema:
            options = [*schema[key].get("options", []), *SUPPORTED_TARGET_FORMATS]
            schema[key] = {
                "type": "select",
                "options": list(dict.fromkeys([*options, True, False])),
            }
    _check_fields(settings, schema, path, problems)

    # Model settings may also sit inside vision_model (the shipped default does).
    model = settings.get("vision_model")
    if isinstance(model, dict):
        text = {"type": "text", "nullable": True}
        _check_fields(
            model,
            {**schema, "file_path": text, "source_pt": text},
            f"{path}.vision_model",
            problems,
        )


def _check_model_profiles(profiles, problems: list[str]) -> None:
    if not _is_object(profiles, "model_profiles", problems):
        return
    classes = get_pipeline_classes()
    for pipeline, entries in profiles.items():
        path = f"model_profiles.{pipeline}"
        if not _is_object(entries, path, problems):
            continue
        for name, settings in entries.items():
            if pipeline in classes:
                _check_pipeline_settings(
                    settings, pipeline, f"{path}.{name}", problems
                )
            else:
                _is_object(settings, f"{path}.{name}", problems)


def _check_plugins(plugins, problems: list[str]) -> None:
    if not _is_object(plugins, "plugins", problems):
        return
    for ptype, addon_type in _ADDON_TYPES_FROM_PTYPE.items():
        if addon_type not in plugins:
            continue
        entries = plugins[addon_type]
        path = f"plugins.{addon_type}"
        if not _is_object(entries, path, problems) or not entries:
            continue
        subdir, base_cls, _, _ = _TYPE_MAP[ptype]
        classes = load_plugins(_PLUGIN_ROOT / subdir, base_cls)
        for name, settings in entries.items():
            entry_path = f"{path}.{name}"
            if name in classes:
                _check_fields(settings, _schema_of(classes[name]), entry_path, problems)
            elif name not in _LEGACY_ADDON_NAMES:
                problems.append(f"{entry_path} is not an installed add-on")
