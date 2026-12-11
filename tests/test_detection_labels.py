import unittest
from unittest.mock import patch

import cv2
import numpy as np

from iSpy.vision.genericYolo import Box, Results


class TestDetectionLabels(unittest.TestCase):
    def render(self, box, names=None):
        frame = np.zeros((150, 240, 3), dtype=np.uint8)
        with patch('iSpy.vision.genericYolo.cv2.putText', wraps=cv2.putText) as draw:
            output = Results([box], frame.shape).plot(frame, class_names=names)
        self.assertTrue(output.any())
        return draw.call_args.args

    def test_class_name_and_confidence_are_both_drawn(self):
        args = self.render(Box([20, 30, 100, 100], 0.93, 0), {0: 'person'})
        self.assertEqual(args[1], 'person 93%')

    def test_class_mapping_uses_the_actual_class_id(self):
        args = self.render(Box([20, 30, 100, 100], 0.82, 2), {0: 'person', 2: 'car'})
        self.assertEqual(args[1], 'car 82%')

    def test_missing_name_is_explicit_instead_of_invented(self):
        args = self.render(Box([20, 30, 100, 100], 0.75, 9))
        self.assertEqual(args[1], 'class_9 75%')

    def test_pose_keeps_name_and_confidence_when_rotation_is_present(self):
        args = self.render(Box([20, 30, 100, 100], 0.9, 0, rotation=(0, 0, 0)), {0: 'person'})
        self.assertEqual(args[1], 'person 90% R:0 P:0 Y:0')

    def test_top_edge_box_keeps_text_inside_frame(self):
        args = self.render(Box([0, 0, 100, 100], 0.9, 0), {0: 'person'})
        self.assertGreater(args[2][1], 0)
