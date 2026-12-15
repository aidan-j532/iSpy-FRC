
from __future__ import annotations

import math
from typing import Any

CORE_ARTIFACT_TYPES = frozenset({"model", "source", "browse"})

MODEL_PATH_KEYS = ("file_path", "source_pt", "path", "name")

def _defn(schema: dict, key: str) -> dict:
    value = schema.get(key)
    return value if isinstance(value, dict) else {}

def _effective_value(schema: dict, settings: dict, key: str) -> Any:
    if isinstance(settings, dict) and key in settings:
        return settings[key]
    return _defn(schema, key).get("default")

def gate_is_active(schema: dict, settings: dict, defn: dict) -> bool:
    """Whether a schema field's gates are satisfied.

    ``gated_by`` keeps its original truthiness meaning (a string or a list of
    setting names). ``gate_values`` adds value-aware gating: it maps a gate
    setting to the value (or list of values) that makes the field visible.
    This lets a select like ``z_mode`` decide which fields apply without
    introducing a second, parallel visibility system.

    Gates are chained: if a gate's own field is hidden by an earlier gate,
    its stored value must not keep later fields visible. For example, a
    stale ``quantize: true`` cannot reveal the quantization folder once
    ``optimize`` has been switched to a non-quantizable target.
    """
    return _gate_is_active(schema, settings or {}, defn, set())


def _gate_is_active(schema: dict, settings: dict, defn: dict, seen: set[str]) -> bool:
    if not isinstance(defn, dict):
        return True
    gate = defn.get("gated_by")
    raw_values = defn.get("gate_values")
    values = raw_values if isinstance(raw_values, dict) else {}
    if isinstance(gate, (list, tuple, set)):
        gates = tuple(gate)
    elif gate:
        gates = (gate,)
    else:
        gates = ()
    names = [name for name in gates if isinstance(name, str)]
    names.extend(name for name in values if name not in names)
    if not names:
        return True
    for name in names:
        if name not in seen:
            source = _defn(schema, name)
            if (source.get("gated_by") or source.get("gate_values")) and not _gate_is_active(
                schema, settings, source, seen | {name}
            ):
                return False
        actual = _effective_value(schema, settings, name)
        if name in values:
            expected = values[name]
            allowed = expected if isinstance(expected, (list, tuple, set)) else (expected,)
            if not any(actual == value for value in allowed):
                return False
        elif not bool(actual):
            return False
    return True

def setting_is_required(schema: dict, key: str, settings: dict | None = None) -> bool:
    defn = _defn(schema, key)
    # Calibration-only fields are edited in the per-camera calibration wizard,
    # never in the pipeline editor, so they must not block pipeline completion.
    if defn.get("calibration_only"):
        return False
    if not gate_is_active(schema, settings or {}, defn):
        return False
    explicit = defn.get("required")
    if explicit is not None:
        return bool(explicit)
    if defn.get("nullable"):
        return False
    if defn.get("type") in CORE_ARTIFACT_TYPES:
        return True
    if "default" not in defn:
        return True
    return not value_is_blank(defn.get("default"), defn)

def required_setting_keys(schema: dict, settings: dict | None = None) -> list[str]:
    if not isinstance(schema, dict):
        return []
    settings = settings if isinstance(settings, dict) else {}
    return [
        key
        for key in schema
        if setting_is_required(schema, key, settings)
    ]

def value_is_blank(value: Any, defn: dict | None = None) -> bool:
    if value is None:
        return True
    stype = (defn or {}).get("type")
    if stype == "model":
        if isinstance(value, dict):
            return not any(
                str(value.get(key) or "").strip() for key in MODEL_PATH_KEYS
            )
        if isinstance(value, (list, tuple)):
            return not any(str(part or "").strip() for part in value)
        return not str(value).strip()
    if stype in ("source", "browse", "text", "number", "select"):
        return not str(value).strip()
    if stype == "list":
        return isinstance(value, (list, tuple)) and len(value) == 0
    if stype == "range":
        return not isinstance(value, (list, tuple)) or len(value) != 2
    return False

def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )

def schema_value_error(value: Any, defn: dict) -> str | None:
    """Explain why a stored value doesn't fit its schema field, or return None.

    Unlike the form handlers this never coerces: it checks values that are
    about to be written to the config exactly as given. Field types it doesn't
    know (a custom add-on's, for example) are accepted.
    """
    if value is None and defn.get("nullable"):
        return None
    stype = defn.get("type")
    if stype == "number":
        if not _is_number(value):
            return "must be a number"
        if "min" in defn and value < defn["min"]:
            return f"must be at least {defn['min']}"
        if "max" in defn and value > defn["max"]:
            return f"must be at most {defn['max']}"
    elif stype == "toggle":
        if not isinstance(value, bool):
            return "must be true or false"
    elif stype in ("text", "browse"):
        if not isinstance(value, str):
            return "must be text"
    elif stype == "select":
        options = defn.get("options")
        # Compare bool-ness too: in Python, True == 1.
        if options and not any(
            value == option and isinstance(value, bool) == isinstance(option, bool)
            for option in options
        ):
            return "must be one of: " + ", ".join(str(option) for option in options)
    elif stype == "source":
        if not isinstance(value, str) and not (
            isinstance(value, int) and not isinstance(value, bool) and value >= 0
        ):
            return "must be a device number, path or URL"
    elif stype == "model":
        # Anything else is silently replaced by the default model on load.
        if not isinstance(value, dict) and not value_is_blank(value, defn):
            return "must be an object with a file_path"
    elif stype == "range":
        if (
            not isinstance(value, list)
            or len(value) != 2
            or not all(_is_number(part) for part in value)
        ):
            return "must be a list of two numbers"
        low, high = defn.get("min", 0), defn.get("max", 255)
        if not all(low <= part <= high for part in value):
            return f"must be between {low} and {high}"
        if value[0] > value[1] and not defn.get("wrap"):
            return "must have its low end first"
    elif stype == "list":
        if not isinstance(value, list):
            return "must be a list"
        fields = defn.get("fields") or {}
        for index, row in enumerate(value, start=1):
            if not isinstance(row, dict):
                return f"row {index} must be an object"
            for key, field in fields.items():
                if key in row:
                    error = schema_value_error(row[key], field)
                    if error:
                        return f"row {index} '{key}' {error}"
    return None

def setting_is_complete(
    schema: dict, key: str, settings: dict | None = None
) -> bool:
    if not isinstance(settings, dict) or key not in settings:
        return False
    return not value_is_blank(settings[key], _defn(schema, key))

def completion_for_schema(schema: dict, settings: dict | None = None) -> dict:
    settings = settings if isinstance(settings, dict) else {}
    required = required_setting_keys(schema, settings)
    missing = [
        key for key in required if not setting_is_complete(schema, key, settings)
    ]
    total = len(required)
    done = total - len(missing)
    percent = 100 if total == 0 else int(round((done / total) * 100))
    labels = {
        key: str(_defn(schema, key).get("label") or key) for key in required
    }
    return {
        "required": required,
        "missing": missing,
        "missing_labels": [labels[key] for key in missing],
        "done": done,
        "total": total,
        "percent": percent,
        "complete": not missing,
    }
