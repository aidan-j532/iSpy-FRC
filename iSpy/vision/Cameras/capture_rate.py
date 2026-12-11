import math


MIN_CAPTURE_FPS = 1
MAX_CAPTURE_FPS = 240


def capture_rate(value=30):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not MIN_CAPTURE_FPS <= value <= MAX_CAPTURE_FPS
        or not math.isfinite(value)
        or int(value) != value
    ):
        raise ValueError(
            f"Capture FPS must be a whole number from {MIN_CAPTURE_FPS} "
            f"to {MAX_CAPTURE_FPS}."
        )
    return int(value)


def preview_rate(entry):
    value = (entry or {}).get("capture_fps", 20)
    try:
        return capture_rate(value)
    except ValueError:
        return 20


def configure_macos_rate(source, width, height, fps):
    from AVFoundation import AVCaptureDevice, AVMediaTypeVideo, AVMediaTypeMuxed
    from CoreMedia import CMTimeMake, CMVideoFormatDescriptionGetDimensions

    devices = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo))
    devices += list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed))
    devices.sort(key=lambda device: str(device.uniqueID()))
    index = int(source)
    if not 0 <= index < len(devices):
        return False
    device = devices[index]
    supported = []
    for fmt in device.formats():
        dims = CMVideoFormatDescriptionGetDimensions(fmt.formatDescription())
        if (dims.width, dims.height) != (width, height):
            continue
        for rate in fmt.videoSupportedFrameRateRanges():
            minimum = float(rate.minFrameRate())
            maximum = float(rate.maxFrameRate())
            if not math.isfinite(minimum) or not math.isfinite(maximum):
                continue
            selected_rate = min(float(fps), maximum)
            if selected_rate >= minimum:
                supported.append((selected_rate, fmt))
    if not supported:
        return False
    selected_rate, selected_format = max(supported, key=lambda item: item[0])
    locked, error = device.lockForConfiguration_(None)
    if not locked:
        raise RuntimeError(f"Could not configure camera frame rate: {error}")
    try:
        device.setActiveFormat_(selected_format)
        duration = CMTimeMake(
            1_000_000, round(1_000_000 * selected_rate)
        )
        device.setActiveVideoMinFrameDuration_(duration)
        device.setActiveVideoMaxFrameDuration_(duration)
    finally:
        device.unlockForConfiguration()
    return selected_rate
