import types
import unittest
from unittest.mock import MagicMock, patch

from iSpy.vision.Cameras import _discovery


class TestMacOSPassiveDiscovery(unittest.TestCase):
    def test_discovery_never_opens_cameras_and_matches_opencv_order(self):
        phone = MagicMock()
        phone.uniqueID.return_value = "b"
        phone.localizedName.return_value = "iPhone Camera"
        builtin = MagicMock()
        builtin.uniqueID.return_value = "a"
        builtin.localizedName.return_value = "Built-in Camera"
        api = types.SimpleNamespace(
            AVCaptureDevice=MagicMock(), AVMediaTypeVideo="video", AVMediaTypeMuxed="muxed"
        )
        api.AVCaptureDevice.devicesWithMediaType_.side_effect = lambda media: (
            [phone, builtin] if media == "video" else []
        )
        with patch.dict("sys.modules", {"AVFoundation": api}), patch.object(
            _discovery.platform, "system", return_value="Darwin"
        ), patch.object(_discovery.cv2, "VideoCapture", side_effect=AssertionError("camera opened")) as capture:
            for _ in range(5):
                devices = _discovery.probe_opencv_devices({"0"})
                self.assertEqual([d["name"] for d in devices], ["Built-in Camera", "iPhone Camera"])
                self.assertEqual([d["path"] for d in devices], ["0", "1"])
            capture.assert_not_called()

    def test_native_failure_does_not_fall_back_to_opening_cameras(self):
        with patch.dict("sys.modules", {"AVFoundation": None}), patch.object(
            _discovery.platform, "system", return_value="Darwin"
        ), patch.object(_discovery.cv2, "VideoCapture") as capture:
            self.assertEqual(_discovery.probe_opencv_devices(), [])
            capture.assert_not_called()

    @unittest.skipUnless(_discovery.platform.system() == "Darwin", "macOS only")
    def test_live_discovery_without_capture(self):
        with patch.object(_discovery.cv2, "VideoCapture", side_effect=AssertionError("camera opened")) as capture:
            devices = _discovery.probe_opencv_devices()
            self.assertIsInstance(devices, list)
            capture.assert_not_called()
            capture.assert_not_called()
