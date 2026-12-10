import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from flask import Flask

from iSpy.vision.genericYolo import Box, Results
from iSpy.vision.Cameras.base import CameraBase
from iSpy.vision.label_style import label_text_scale
from iSpy.web.modules.cameras import CamerasModule, _TUNING_DEFAULTS


class TestLabelSize(unittest.TestCase):
    def test_rendering_scales_text_and_stroke(self):
        for size in (0.5, 1, 2, 4):
            frame = np.zeros((300, 500, 3), dtype=np.uint8)
            with patch('iSpy.vision.genericYolo.cv2.putText', wraps=cv2.putText) as draw:
                Results([Box([10, 80, 200, 200], 0.9, 0)], frame.shape).plot(frame, {0: 'person'}, text_scale=size)
            args = draw.call_args.args
            self.assertEqual(args[1], 'person 90%')
            self.assertAlmostEqual(args[4], 0.45 * size)
            self.assertEqual(args[6], max(1, round(size)))
            self.assertTrue(frame.any())

    def test_invalid_sizes_are_rejected_and_reset_is_default(self):
        for value in (True, -1, 0, 5, float('nan'), float('inf'), 'invalid'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                label_text_scale(value)
        self.assertEqual(label_text_scale(None), 1)

    def test_live_text_changes_never_reapply_camera_controls(self):
        camera = CameraBase.__new__(CameraBase)
        camera._apply_capture_controls = MagicMock()
        camera.get_image_adjustments = MagicMock(return_value={'label_text_scale': 2})
        camera.set_image_adjustments({'label_text_scale': 2})
        self.assertEqual(camera.label_text_scale, 2)
        camera._apply_capture_controls.assert_not_called()


class TestLabelSizeAPI(unittest.TestCase):
    def setUp(self):
        self.entry = {'name': 'mac', 'source': 0}
        self.config = MagicMock()
        self.camera = MagicMock()
        self.camera.get_image_adjustments.return_value = dict(_TUNING_DEFAULTS)
        self.camera.set_image_adjustments.side_effect = lambda values: {**_TUNING_DEFAULTS, **values}
        self.module = CamerasModule.__new__(CamerasModule)
        self.module.context = {'config': self.config}
        self.module.live_cameras = {'mac': self.camera}
        self.module._find_camera_entry = MagicMock(return_value=({'mac': self.entry}, 'mac', self.entry))
        app = Flask(__name__)
        app.add_url_rule('/tune', view_func=self.module._tuning_set, methods=['POST'], defaults={'cam_name': 'mac'})
        app.add_url_rule('/tune', endpoint='get_tuning', view_func=self.module._tuning_get, defaults={'cam_name': 'mac'})
        self.client = app.test_client()

    def test_full_slider_payload_only_applies_changed_text_setting(self):
        result = self.client.post('/tune', json={**_TUNING_DEFAULTS, 'label_text_scale': 2})
        self.assertEqual(result.status_code, 200)
        self.camera.set_image_adjustments.assert_called_once_with({'label_text_scale': 2})
        self.config.save.assert_called_once()
        self.assertEqual(self.entry['label_text_scale'], 2)
        self.assertNotIn('exposure_time', self.entry)
        self.assertEqual(self.client.get('/tune').json['values']['label_text_scale'], 2)

    def test_invalid_value_does_not_persist_or_apply(self):
        result = self.client.post('/tune', json={'label_text_scale': 100})
        self.assertEqual(result.status_code, 400)
        self.config.save.assert_not_called()
        self.camera.set_image_adjustments.assert_not_called()
        self.assertNotIn('label_text_scale', self.entry)

    def test_reset_removes_saved_override_and_applies_default(self):
        self.entry['label_text_scale'] = 3
        self.assertEqual(self.client.post('/tune', json={'label_text_scale': None}).status_code, 200)
        self.assertNotIn('label_text_scale', self.entry)
        self.camera.set_image_adjustments.assert_called_once_with({'label_text_scale': None})
