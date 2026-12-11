import logging
import socket
import time
from copy import deepcopy

import cv2

from iSpy.config.iSpyConfig import iSpyCameraConfig
from iSpy.vision.Cameras.OpenCVCamera import OpenCVCamera

_TELLO_DEFAULT_IP = "192.168.10.1"
_TELLO_DEFAULT_COMMAND_PORT = 8889
_TELLO_DEFAULT_VIDEO_PORT = 11111

_COMMAND_TIMEOUT_S = 3.0
_HANDSHAKE_RETRIES = 3
_HANDSHAKE_RETRY_DELAY_S = 1.0

_QUICK_HANDSHAKE_RETRIES = 1
_QUICK_COMMAND_TIMEOUT_S = 1.5

class TelloCamera(OpenCVCamera):
    camera_type = "tello"
    plugin_name = "tello_edu"

    @classmethod
    def get_available_sources(cls, claimed_sources: set | None = None) -> list[dict]:
        source = f"udp://0.0.0.0:{_TELLO_DEFAULT_VIDEO_PORT}"
        claimed = {str(item) for item in (claimed_sources or set())}
        if source in claimed:
            return []
        return [{"path": source, "name": "Tello video stream", "device_id": None}]

    def _default_stream_url(self) -> str:
        return f"udp://0.0.0.0:{self._video_port}"

    @classmethod
    def config_schema(cls) -> dict:
        return {
            "source": {
                "type": "text",
                "label": "Source",
                "default": f"udp://0.0.0.0:{_TELLO_DEFAULT_VIDEO_PORT}",
                "help": "Video stream URL. Auto-filled with the drone's UDP "
                "feed; leave it unless you know what you are doing.",
            },
            "tello_ip": {
                "type": "text",
                "label": "Tello IP",
                "default": _TELLO_DEFAULT_IP,
                "help": "IP of the Tello's on-board access point.",
            },
            "tello_command_port": {
                "type": "number",
                "label": "Command Port",
                "default": _TELLO_DEFAULT_COMMAND_PORT,
                "help": "UDP port the Tello listens for AT commands on.",
            },
            "tello_video_port": {
                "type": "number",
                "label": "Video Port",
                "default": _TELLO_DEFAULT_VIDEO_PORT,
                "help": "Local UDP port the Tello's H.264 video stream arrives on.",
            },
            "fps_cap": {
                "type": "number",
                "label": "FPS Cap",
                "default": 0,
                "help": "Maximum processed frames per second (0 = uncapped).",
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
        }

    def __init__(self, camera_config, input_size=None, grayscale=False, **kwargs):
        self._tello_ip = str(
            camera_config.get("tello_ip", _TELLO_DEFAULT_IP) or _TELLO_DEFAULT_IP
        )
        try:
            self._command_port = int(
                str(
                    camera_config.get("tello_command_port", _TELLO_DEFAULT_COMMAND_PORT)
                )
            )
            self._video_port = int(
                str(camera_config.get("tello_video_port", _TELLO_DEFAULT_VIDEO_PORT))
            )
        except (TypeError, ValueError):
            self._command_port = _TELLO_DEFAULT_COMMAND_PORT
            self._video_port = _TELLO_DEFAULT_VIDEO_PORT

        self._tello_source_label = str(camera_config.get("name", "tello"))

        self.logger = logging.getLogger(__name__)
        self._first_open_attempt = True

        if not isinstance(camera_config.get("source"), str) or not self._is_tello_url(
            camera_config.get("source")
        ):
            merged = deepcopy(
                camera_config.data
                if hasattr(camera_config, "data")
                else dict(camera_config)
            )
            merged["source"] = self._default_stream_url()
            camera_config = iSpyCameraConfig(merged)

        super().__init__(camera_config, input_size, grayscale, **kwargs)

    @staticmethod
    def _is_tello_url(source) -> bool:
        return isinstance(source, str) and source.startswith("udp://")

    def _open_capture(self, extra_backends: bool = False, prefer_dshow: bool = False):
        try:
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        except Exception as exc:
            raise ValueError(f"Tello failed to open stream: {self.source} ({exc})")
        if not self._wait_for_first_frame(cap):
            try:
                cap.release()
            except Exception:
                pass
            raise ValueError(f"Tello stream did not start: {self.source}")
        return cap

    def _send_command(self, command: str, timeout: float = _COMMAND_TIMEOUT_S) -> bool:
        try:
            with socket.create_connection(
                (self._tello_ip, self._command_port), timeout=timeout
            ) as sock:
                sock.settimeout(timeout)
                sock.sendall((command + "\r\n").encode("ascii"))
                buf = b""
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    try:
                        chunk = sock.recv(1024)
                    except socket.timeout:
                        break
                    if not chunk:
                        break
                    buf += chunk
                    if b"ok" in buf.lower():
                        return True
                self.logger.warning(
                    "Tello '%s': no 'OK' for command '%s' (got %r).",
                    self._tello_source_label,
                    command,
                    buf[:64],
                )
                return False
        except OSError as exc:
            self.logger.debug(
                "Tello '%s': command socket to %s:%s failed: %s",
                self._tello_source_label,
                self._tello_ip,
                self._command_port,
                exc,
            )
            return False

    def _ensure_stream(self, quick: bool = False) -> bool:
        retries = _QUICK_HANDSHAKE_RETRIES if quick else _HANDSHAKE_RETRIES
        timeout = _QUICK_COMMAND_TIMEOUT_S if quick else _COMMAND_TIMEOUT_S
        for attempt in range(retries):
            if self._send_command("command", timeout=timeout) and self._send_command(
                "streamon", timeout=timeout
            ):
                return True
            if quick:
                break
            if attempt + 1 < retries:
                time.sleep(_HANDSHAKE_RETRY_DELAY_S)
        self.logger.warning(
            "Tello '%s': could not start video stream after %d handshake attempts.",
            self._tello_source_label,
            retries,
        )
        return False

    def _open_camera(self):
        quick = self._first_open_attempt
        if not self._ensure_stream(quick=quick):
            raise ValueError(
                f"Tello {self._tello_source_label}: unable to start video stream "
                f"at {self._tello_ip}:{self._command_port}."
            )

        time.sleep(0.5)

        self.cap = self._open_capture()

        if not self.cap.isOpened():
            raise ValueError(f"Tello stream lost after configuration: {self.source}")

        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.logger.info(
            "Tello '%s': stream %dx%d @ %.1f FPS via %s",
            self._tello_source_label,
            actual_w,
            actual_h,
            actual_fps,
            self.source,
        )
        self._frame_processors = []
        self._first_open_attempt = False

    def _attempt_reconnect(self) -> bool:
        return super()._attempt_reconnect()
