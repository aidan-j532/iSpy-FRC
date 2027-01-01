import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from iSpy.iSpy import iSpy


class _Pose:
    def X(self):
        return 1.5

    def Y(self):
        return -2.0

    def rotation(self):
        return SimpleNamespace(radians=lambda: 0.25)


class _SoloCamera:
    plugin_name = "object_detection"
    _camera_config = {"name": "cam0"}

    def __init__(self, timestamp):
        self.frame_timestamp = timestamp
        self.frame_lock = None
        self.raw = np.zeros((8, 8, 3), dtype=np.uint8)
        self.vision_frame = np.full((8, 8, 3), 1, dtype=np.uint8)
        self.plotted = np.full((8, 8, 3), 2, dtype=np.uint8)
        self.final = np.full((8, 8, 3), 3, dtype=np.uint8)
        self.get_frame_calls = 0
        self.plot_calls = 0
        self.draw_calls = 0

    def get_frame_age(self):
        return 0.02

    def get_code_times(self):
        return {}

    def in_calibration_mode(self):
        return False

    def get_frame(self):
        self.get_frame_calls += 1
        return self.raw

    def plot(self, frame):
        self.plot_calls += 1
        return self.plotted

    def draw_track_predictions(self, frame, detections):
        self.draw_calls += 1
        return self.final


class _MultiCamera:
    plugin_name = "object_detection"

    def __init__(self, name, timestamp):
        self._camera_config = {"name": name}
        self.frame_timestamp = timestamp
        self.frame_lock = None

    def get_frame_age(self):
        return 0.03

    def get_code_times(self):
        return {}


class _Handler:
    def __init__(self, cameras):
        self.cameras = cameras
        self._camera_frames = {
            cam._camera_config["name"]: np.full(
                (4, 4, 3), index + 1, dtype=np.uint8
            )
            for index, cam in enumerate(cameras)
        }
        self.get_camera_frames = mock.Mock(
            side_effect=lambda: dict(self._camera_frames)
        )


def _make_solo_vision(camera):
    vision = iSpy.__new__(iSpy)
    vision.cameras = [camera]
    vision.logger = mock.Mock()
    vision.trackers = {}
    vision.transform_providers = []
    vision._raw_frames = lambda _cameras: {}
    vision._reset_frame_processor_times = lambda: None
    vision._merge_frame_processor_times = lambda _times: 0.0
    vision._get_pose = lambda _times=None: _Pose()
    vision._annotations_wanted = lambda: True
    vision._addon_breakdown_parts = lambda _plugin: {}
    vision.run_solo_vision = mock.Mock()
    return vision


def _make_multi_vision(cameras):
    vision = iSpy.__new__(iSpy)
    vision.cameras = cameras
    vision.logger = mock.Mock()
    vision.trackers = {}
    vision.transform_providers = []
    vision._raw_frames = lambda _cameras: {}
    vision._reset_frame_processor_times = lambda: None
    vision._merge_frame_processor_times = lambda _times: 0.0
    vision._get_pose = lambda _times=None: _Pose()
    vision._annotations_wanted = lambda: True
    vision._addon_breakdown_parts = lambda _plugin: {}
    vision.run_multi_vision = mock.Mock()
    return vision


class FrameDedupTests(unittest.TestCase):
    def test_solo_duplicate_reuses_annotated_result_without_processing(self):
        camera = _SoloCamera(timestamp=1.0)
        object_detection = SimpleNamespace(name="fuel", confidence=0.97)
        vision = _make_solo_vision(camera)
        vision.run_solo_vision.return_value = (
            [object_detection],
            camera.vision_frame,
        )

        first = vision._run_loop_body_solo(camera)
        self.assertIs(first["frame"], camera.final)
        self.assertEqual(first["detection_count"], 1)
        self.assertFalse(first.get("skipped", False))

        # Downstream mutations of the live tick must not leak into the cache.
        first["code_times"]["mutated"] = 1.0
        first["raw_frames"]["cam0"] = camera.raw

        duplicate = vision._run_loop_body_solo(camera)
        self.assertTrue(duplicate["skipped"])
        self.assertIs(duplicate["frame"], camera.final)
        self.assertIs(duplicate["detections"], first["detections"])
        self.assertEqual(duplicate["detection_count"], 1)
        self.assertEqual(duplicate["fps"], 0)
        self.assertEqual(duplicate["raw_frames"], {})
        self.assertEqual(duplicate["code_times"], {})
        self.assertEqual(
            duplicate["reference_pose"],
            {"x": 1.5, "y": -2.0, "heading": 0.25},
        )
        vision.run_solo_vision.assert_called_once()
        self.assertEqual(camera.plot_calls, 1)
        self.assertEqual(camera.draw_calls, 1)
        self.assertEqual(camera.get_frame_calls, 0)

    def test_solo_new_timestamp_processes_and_replaces_cached_result(self):
        camera = _SoloCamera(timestamp=1.0)
        first_detection = SimpleNamespace(name="fuel", confidence=0.97)
        vision = _make_solo_vision(camera)
        vision.run_solo_vision.return_value = (
            [first_detection],
            camera.vision_frame,
        )
        vision._run_loop_body_solo(camera)

        camera.frame_timestamp = 2.0
        camera.plotted = np.full((8, 8, 3), 4, dtype=np.uint8)
        camera.final = np.full((8, 8, 3), 5, dtype=np.uint8)
        second_detection = SimpleNamespace(name="fuel", confidence=0.96)
        vision.run_solo_vision.return_value = (
            [second_detection],
            camera.vision_frame,
        )

        fresh = vision._run_loop_body_solo(camera)
        self.assertFalse(fresh.get("skipped", False))
        self.assertIs(fresh["frame"], camera.final)
        self.assertIs(fresh["detections"][0], second_detection)
        self.assertEqual(vision.run_solo_vision.call_count, 2)

        duplicate = vision._run_loop_body_solo(camera)
        self.assertTrue(duplicate["skipped"])
        self.assertIs(duplicate["frame"], camera.final)
        self.assertIs(duplicate["detections"][0], second_detection)
        self.assertEqual(vision.run_solo_vision.call_count, 2)

    def test_multi_duplicate_reuses_annotated_and_per_camera_frames(self):
        cameras = [
            _MultiCamera("left", timestamp=10.0),
            _MultiCamera("right", timestamp=10.0),
        ]
        handler = _Handler(cameras)
        detection = SimpleNamespace(name="fuel", confidence=0.97)
        combined = np.full((4, 8, 3), 9, dtype=np.uint8)
        vision = _make_multi_vision(cameras)
        vision.run_multi_vision.return_value = ([detection], combined)

        first = vision._run_loop_body_multi(handler)
        self.assertIs(first["frame"], combined)
        self.assertEqual(set(first["camera_frames"]), {"left", "right"})

        duplicate = vision._run_loop_body_multi(handler)
        self.assertTrue(duplicate["skipped"])
        self.assertIs(duplicate["frame"], combined)
        self.assertIs(duplicate["detections"], first["detections"])
        self.assertEqual(
            set(duplicate["camera_frames"]), {"left", "right"}
        )
        for name in ("left", "right"):
            self.assertIs(
                duplicate["camera_frames"][name],
                first["camera_frames"][name],
            )
        self.assertEqual(duplicate["raw_frames"], {})
        self.assertEqual(duplicate["fps"], 0)
        vision.run_multi_vision.assert_called_once()
        handler.get_camera_frames.assert_called_once()

    def test_multi_new_frame_in_one_camera_reprocesses(self):
        cameras = [
            _MultiCamera("left", timestamp=10.0),
            _MultiCamera("right", timestamp=10.0),
        ]
        handler = _Handler(cameras)
        vision = _make_multi_vision(cameras)
        first_combined = np.full((4, 8, 3), 9, dtype=np.uint8)
        vision.run_multi_vision.return_value = ([], first_combined)
        vision._run_loop_body_multi(handler)

        cameras[1].frame_timestamp = 11.0
        second_combined = np.full((4, 8, 3), 12, dtype=np.uint8)
        vision.run_multi_vision.return_value = ([], second_combined)

        fresh = vision._run_loop_body_multi(handler)
        self.assertFalse(fresh.get("skipped", False))
        self.assertIs(fresh["frame"], second_combined)
        self.assertEqual(vision.run_multi_vision.call_count, 2)
        self.assertEqual(handler.get_camera_frames.call_count, 2)

        duplicate = vision._run_loop_body_multi(handler)
        self.assertTrue(duplicate["skipped"])
        self.assertIs(duplicate["frame"], second_combined)
        self.assertEqual(vision.run_multi_vision.call_count, 2)


if __name__ == "__main__":
    unittest.main()
