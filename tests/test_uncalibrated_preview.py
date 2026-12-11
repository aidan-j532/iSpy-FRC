import unittest
from unittest.mock import MagicMock

import numpy as np

from iSpy.vision.pipelines.object_detection import ObjectDetectionPipeline


class TestUncalibratedPreview(unittest.TestCase):
    def setUp(self):
        self.camera = ObjectDetectionPipeline.__new__(ObjectDetectionPipeline)
        self.frame = np.zeros((10, 10, 3), dtype=np.uint8)
        self.annotated = np.ones_like(self.frame)
        self.camera.get_frame = MagicMock(return_value=self.frame)
        self.camera.calibration_ready = MagicMock(return_value=False)
        self.camera._gate_uncalibrated = MagicMock(return_value=([], self.frame))
        self.camera._optimization_requested = MagicMock(return_value=False)
        self.camera.model = object()
        self.camera.config = MagicMock()
        self.camera.config.get_pipeline_setting.return_value = {}
        self.camera.get_yolo_data = MagicMock(return_value=(object(), self.annotated))
        self.camera._box_to_object = MagicMock()

    def test_uncalibrated_preview_runs_inference_without_field_positions(self):
        objects, frame = self.camera.run()
        self.camera.get_yolo_data.assert_called_once()
        self.assertIs(frame, self.annotated)
        self.assertEqual(objects, [])
        self.camera._box_to_object.assert_not_called()
        self.assertTrue(self.camera._is_processable())

    def test_unavailable_model_does_not_run_inference(self):
        self.camera.model = None
        objects, frame = self.camera.run()
        self.camera.get_yolo_data.assert_not_called()
        self.assertIs(frame, self.frame)
        self.assertEqual(objects, [])

    def test_optimizing_model_does_not_run_inference(self):
        self.camera._optimizing = True
        self.camera.run()
        self.camera.get_yolo_data.assert_not_called()
