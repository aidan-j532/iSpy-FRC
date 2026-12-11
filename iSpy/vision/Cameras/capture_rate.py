def capture_rate(value=30):
    if isinstance(value, bool) or value not in (30, 60, 100):
        raise ValueError("Capture FPS must be 30, 60, or 100.")
    return int(value)


def preview_rate(entry):
    value = (entry or {}).get("capture_fps", 20)
    return value if value in (20, 30, 60, 100) else 20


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
        if any(rate.minFrameRate() <= fps <= rate.maxFrameRate() for rate in fmt.videoSupportedFrameRateRanges()):
            supported.append(fmt)
    if not supported:
        return False
    locked, error = device.lockForConfiguration_(None)
    if not locked:
        raise RuntimeError(f"Could not configure camera frame rate: {error}")
    try:
        device.setActiveFormat_(supported[-1])
        duration = CMTimeMake(1, fps)
        device.setActiveVideoMinFrameDuration_(duration)
        device.setActiveVideoMaxFrameDuration_(duration)
    finally:
        device.unlockForConfiguration()
    return True
