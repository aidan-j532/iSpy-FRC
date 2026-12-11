import math


def label_text_scale(value=1.0):
    if value is None:
        return 1.0
    if isinstance(value, bool):
        raise ValueError("Object label size must be between 0.5 and 4.")
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ValueError("Object label size must be between 0.5 and 4.")
    if not math.isfinite(value) or not 0.5 <= value <= 4:
        raise ValueError("Object label size must be between 0.5 and 4.")
    return value
