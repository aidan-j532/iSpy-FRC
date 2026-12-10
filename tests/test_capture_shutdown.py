import unittest
from unittest.mock import MagicMock, patch

from iSpy.vision.Cameras.base import CameraBase


class TestCaptureShutdown(unittest.TestCase):
    def test_destroy_never_releases_a_capture_with_a_live_reader(self):
        camera = CameraBase.__new__(CameraBase)
        camera.is_image = False
        camera.cap = MagicMock()
        camera._reader_thread = MagicMock()
        camera._reader_thread.is_alive.return_value = True
        camera.destroy()
        camera._reader_thread.join.assert_called_once_with(timeout=5.0)
        camera.cap.release.assert_not_called()
        self.assertTrue(camera.stopped)

    def test_reader_releases_only_after_reads_finish(self):
        camera = CameraBase.__new__(CameraBase)
        capture = camera.cap = MagicMock()
        def read_frames():
            capture.release.assert_not_called()
        camera._read_frames = read_frames
        camera._reader()
        capture.release.assert_called_once()
        self.assertIsNone(camera.cap)
