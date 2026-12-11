import threading
import unittest
from itertools import product
from types import SimpleNamespace
from collections import deque
from unittest.mock import MagicMock, patch

import cv2
from flask import Flask

from iSpy.vision.Cameras.base import CameraBase
from iSpy.vision.Cameras.capture_rate import capture_rate, preview_rate, configure_macos_rate
from iSpy.config.iSpyConfig import iSpyConfig, iSpyCameraConfig
from iSpy.web.modules.cameras import CamerasModule


class TestCaptureFPS(unittest.TestCase):
    def test_supported_modes_and_preview_pacing(self):
        for rate in (1, 30, 60, 100, 200, 240):
            self.assertEqual(capture_rate(rate), rate)
            self.assertEqual(preview_rate({'capture_fps': rate}), rate)
        self.assertEqual(preview_rate({}), 20)
        for invalid in (None, True, 0, 240.5, 241, float('nan'), float('inf'), '60'):
            with self.assertRaises(ValueError):
                capture_rate(invalid)

    def test_every_capture_backend_requests_high_fps_and_reports_camera_fallback(self):
        for platform, requested in product(('Darwin', 'Windows', 'Linux'), (60, 100, 200)):
            with self.subTest(platform=platform, requested=requested):
                camera = CameraBase.__new__(CameraBase)
                camera._is_url_source = False
                camera._cap_w, camera._cap_h = 640, 480
                camera.requested_capture_fps = requested
                camera.source = 0
                camera.logger = MagicMock()
                camera._apply_capture_controls = MagicMock()
                capture = MagicMock()
                capture.get.return_value = 30
                with patch('iSpy.vision.Cameras.base.platform.system', return_value=platform), patch('iSpy.vision.Cameras.capture_rate.configure_macos_rate', return_value=False):
                    camera._configure_capture(capture)
                capture.set.assert_any_call(cv2.CAP_PROP_FPS, requested)
                self.assertEqual(camera.negotiated_capture_fps, 30)
                camera.logger.warning.assert_called()

    def test_measured_rate_is_based_on_frames_and_reports_stale_stream_as_zero(self):
        camera = CameraBase.__new__(CameraBase)
        camera.frame_lock = threading.Lock()
        camera._capture_timestamps = deque([10 + i / 60 for i in range(61)])
        camera.requested_capture_fps = 60
        camera.negotiated_capture_fps = 30
        with patch('iSpy.vision.Cameras.base.time.perf_counter', return_value=11.01):
            rate = camera.capture_fps_status()
        self.assertEqual(rate['measured_capture_fps'], 60)
        self.assertEqual(rate['negotiated_capture_fps'], 30)
        with patch('iSpy.vision.Cameras.base.time.perf_counter', return_value=13):
            self.assertEqual(camera.capture_fps_status()['measured_capture_fps'], 0)

    def test_config_normalization_keeps_capture_mode_at_camera_level(self):
        config = iSpyConfig()
        config._update_config({'camera_configs': {'cam': {'name': 'cam', 'source': 0, 'capture_fps': 100}}})
        entry = config.config['camera_configs']['cam']
        self.assertEqual(entry['capture_fps'], 100)
        self.assertEqual(iSpyCameraConfig(entry).get('capture_fps'), 100)

    def test_camera_api_rejects_invalid_mode_before_mutating_configuration(self):
        module = CamerasModule.__new__(CamerasModule)
        module.context = {'config': MagicMock()}
        app = Flask(__name__)
        app.add_url_rule('/add', view_func=module._add_camera, methods=['POST'])
        app.add_url_rule('/update/<cam_name>', view_func=module._update_camera, methods=['PUT'])
        client = app.test_client()
        self.assertEqual(client.post('/add', json={'capture_fps': 241}).status_code, 400)
        self.assertEqual(client.put('/update/mac', json={'capture_fps': 0}).status_code, 400)
        module.context['config'].save.assert_not_called()

    def test_camera_api_saves_arbitrary_capture_rate_as_a_camera_setting(self):
        entry = {'name': 'usb', 'source': 0, 'camera_type': 'opencv',
                 'pipeline': {'name': 'object_detection', 'settings': {}}}
        cameras = {'usb': entry}
        config = MagicMock()
        module = CamerasModule.__new__(CamerasModule)
        module.context = {'config': config}
        module._find_camera_entry = MagicMock(return_value=(cameras, 'usb', entry))
        app = Flask(__name__)
        app.add_url_rule('/update/<cam_name>', view_func=module._update_camera, methods=['PUT'])
        result = app.test_client().put('/update/usb', json={'capture_fps': 200})
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json['camera']['capture_fps'], 200)
        self.assertNotIn('capture_fps', result.json['camera']['pipeline']['settings'])
        config.set.assert_called_once_with('camera_configs', cameras)
        config.save.assert_called_once()

    def test_native_macos_selects_best_supported_rate_at_or_below_request(self):
        device = MagicMock()
        device.uniqueID.return_value = 'test-device'
        fmt = MagicMock()
        fmt.videoSupportedFrameRateRanges.return_value = [SimpleNamespace(minFrameRate=lambda: 1, maxFrameRate=lambda: 120)]
        device.formats.return_value = [fmt]
        device.lockForConfiguration_.return_value = (True, None)
        av = SimpleNamespace(AVCaptureDevice=MagicMock(), AVMediaTypeVideo='video', AVMediaTypeMuxed='muxed')
        av.AVCaptureDevice.devicesWithMediaType_.side_effect = lambda kind: [device] if kind == 'video' else []
        media = SimpleNamespace(CMTimeMake=lambda a, b: (a, b), CMVideoFormatDescriptionGetDimensions=lambda d: SimpleNamespace(width=640, height=480))
        with patch.dict('sys.modules', {'AVFoundation': av, 'CoreMedia': media}):
            self.assertEqual(configure_macos_rate(0, 640, 480, 200), 120)
            device.setActiveFormat_.assert_called_once_with(fmt)
            device.setActiveVideoMinFrameDuration_.assert_called_once_with(
                (1_000_000, 120_000_000)
            )
            device.unlockForConfiguration.assert_called_once()
            device.reset_mock()
            self.assertFalse(configure_macos_rate(0, 1280, 720, 100))
            device.lockForConfiguration_.assert_not_called()

    def test_driver_rejection_keeps_default_rate_when_rate_is_unknown(self):
        camera = CameraBase.__new__(CameraBase)
        camera._is_url_source = False
        camera._cap_w, camera._cap_h = 640, 480
        camera.requested_capture_fps = 200
        camera.source = 0
        camera.logger = MagicMock()
        camera._apply_capture_controls = MagicMock()
        capture = MagicMock()
        capture.get.return_value = 0
        capture.set.return_value = False
        with patch('iSpy.vision.Cameras.base.platform.system', return_value='Linux'):
            camera._configure_capture(capture)
        self.assertIsNone(camera.negotiated_capture_fps)
        capture.set.assert_any_call(cv2.CAP_PROP_FPS, 200)
        camera.logger.warning.assert_called()

    def test_driver_rejection_restores_a_reported_default_rate(self):
        camera = CameraBase.__new__(CameraBase)
        camera._is_url_source = False
        camera._cap_w, camera._cap_h = 640, 480
        camera.requested_capture_fps = 200
        camera.source = 0
        camera.logger = MagicMock()
        camera._apply_capture_controls = MagicMock()
        capture = MagicMock()
        capture.get.return_value = 30
        capture.set.side_effect = lambda prop, value: value != 200
        with patch('iSpy.vision.Cameras.base.platform.system', return_value='Linux'):
            camera._configure_capture(capture)
        self.assertEqual(camera.negotiated_capture_fps, 30)
        capture.set.assert_any_call(cv2.CAP_PROP_FPS, 200)
        capture.set.assert_any_call(cv2.CAP_PROP_FPS, 30)

    def test_native_macos_uses_fractional_supported_rate_below_target(self):
        device = MagicMock()
        device.uniqueID.return_value = 'test-device'
        fmt = MagicMock()
        fmt.videoSupportedFrameRateRanges.return_value = [
            SimpleNamespace(minFrameRate=lambda: 29.97, maxFrameRate=lambda: 29.97)
        ]
        device.formats.return_value = [fmt]
        device.lockForConfiguration_.return_value = (True, None)
        av = SimpleNamespace(AVCaptureDevice=MagicMock(), AVMediaTypeVideo='video', AVMediaTypeMuxed='muxed')
        av.AVCaptureDevice.devicesWithMediaType_.side_effect = lambda kind: [device] if kind == 'video' else []
        media = SimpleNamespace(CMTimeMake=lambda a, b: (a, b), CMVideoFormatDescriptionGetDimensions=lambda d: SimpleNamespace(width=640, height=480))
        with patch.dict('sys.modules', {'AVFoundation': av, 'CoreMedia': media}):
            self.assertEqual(configure_macos_rate(0, 640, 480, 30), 29.97)
            device.setActiveVideoMinFrameDuration_.assert_called_once_with(
                (1_000_000, round(1_000_000 * 29.97))
            )
