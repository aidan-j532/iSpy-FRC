from iSpy.vision.Cameras import _discovery
from iSpy.vision.Cameras.base import CameraBase

class OpenCVCamera(CameraBase):
    camera_type = "opencv"
    plugin_name = "opencv"

    @classmethod
    def config_schema(cls) -> dict:
        source_help = (
            "Device index (0), a /dev/video* path, an rtsp:// or http:// "
            "stream URL, or a static image file path."
        )
        return {
            "source": {
                "type": "source",
                "label": "Source",
                "default": 0,
                "help": source_help,
            },
            "device_id": {
                "type": "text",
                "label": "Device ID",
                "default": "",
                "help": "Hardware identifier reported by discovery "
                "(auto-filled when you pick a discovered camera).",
            },
            "capture_fps": {
                "type": "number",
                "label": "Capture FPS",
                "default": 0,
                "help": "Rate requested from the camera (0 = use FPS Cap if set, "
                "otherwise the driver default). Set 60+ to use a high-speed mode.",
            },
            "fps_cap": {
                "type": "number",
                "label": "Processed FPS Cap",
                "default": 0,
                "help": "Maximum processed frames per second, applied after capture "
                "(0 = uncapped).",
            },
            "capture_fps": {
                "type": "number",
                "label": "Capture FPS",
                "default": 30,
                "min": 1,
                "max": 240,
                "step": 1,
                "help": "Request 1–240 FPS. When supported modes can be listed, the best rate at or below your request is selected; otherwise the camera's accepted or default mode is used.",
            },
            "exposure_time": {
                "type": "number",
                "label": "Exposure Time",
                "default": 100,
                "help": "Camera exposure, arbitrary units (UVC/v4l2).",
            },
            "gain": {
                "type": "number",
                "label": "Gain",
                "default": 200,
                "help": "Camera gain, arbitrary units (UVC/v4l2).",
            },
            "brightness": {
                "type": "number",
                "label": "Brightness",
                "default": 0,
                "help": "Post-processing brightness offset (-100..100).",
            },
            "contrast": {
                "type": "number",
                "label": "Contrast",
                "default": 0,
                "help": "Post-processing contrast boost (-100..100).",
            },
            "saturation": {
                "type": "number",
                "label": "Saturation",
                "default": 0,
                "help": "Post-processing saturation boost (-100..100).",
            },
            "gamma": {
                "type": "number",
                "label": "Gamma",
                "default": 1.0,
                "help": "Post-processing gamma correction (0.3..3.0).",
            },
            "white_balance": {
                "type": "number",
                "label": "White Balance",
                "default": 0,
                "help": "Post-processing white balance (-100..100).",
            },
            "tint": {
                "type": "number",
                "label": "Tint",
                "default": 0,
                "help": "Post-processing tint (-100..100).",
            },
        }

    @classmethod
    def discover(cls, claimed_sources: set | None = None) -> list[dict]:
        return _discovery.probe_opencv_devices(claimed_sources)
