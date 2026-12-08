"""Tests for the FutureSeer predictive tracker and its 3D overlays."""

import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from iSpy import units
from iSpy.config.iSpyConfig import iSpyAddonConfig
from iSpy.plugins._loader import load_plugins
from iSpy.plugins.bases import TrackerBase
from iSpy.vision.Object import Object

ROOT = Path(__file__).resolve().parents[1]
PLUGIN_ROOT = ROOT / "iSpy" / "plugins"


class FakeViewer:
    def __init__(self):
        self.overlays = {}
        self.added = []
        self.removed = []

    def add_overlay(self, overlay_id, overlay):
        self.overlays[overlay_id] = overlay
        self.added.append(overlay_id)

    def remove_overlay(self, overlay_id):
        self.overlays.pop(overlay_id, None)
        self.removed.append(overlay_id)


class FutureSeerTests(unittest.TestCase):
    def _make(self, settings=None, viewer=None, unit="metric"):
        classes = load_plugins(PLUGIN_ROOT / "trackers", TrackerBase)
        cls = classes["FRC/future_seer"]
        context = {
            "config": iSpyAddonConfig(
                settings or {}, defaults=cls.default_settings()
            ),
            "global_config": {"unit": unit},
            "cameras": [],
            "flask_app": None,
            "vision_instance": None,
            "viewer3d": viewer,
        }
        return cls(context)

    def _run_motion(self, settings=None, viewer=None, unit="metric", steps=12):
        tracker = self._make(settings, viewer=viewer, unit=unit)
        clock = [0.0]
        tracked = []
        with mock.patch("time.monotonic", side_effect=lambda: clock[0]):
            for index in range(steps):
                tracked = tracker.update([Object(0.1 * index, 0.0, 0.0)])
                clock[0] += 0.1
        return tracker, tracked

    @staticmethod
    def _by_suffix(viewer, suffix):
        return {
            overlay_id: overlay
            for overlay_id, overlay in viewer.overlays.items()
            if overlay_id.endswith(suffix)
        }

    def test_plugin_is_discovered_with_inherited_and_new_settings(self):
        classes = load_plugins(PLUGIN_ROOT / "trackers", TrackerBase)
        self.assertIn("FRC/future_seer", classes)
        tracker = self._make()
        self.assertEqual(tracker.prediction_horizon_s, 1.0)
        self.assertEqual(tracker.prediction_steps, 12)
        self.assertTrue(tracker.show_prediction_path)
        self.assertTrue(tracker.show_prediction_marker)
        self.assertTrue(tracker.show_camera_overlay)
        self.assertEqual(tracker.prediction_color, "#38bdf8")
        self.assertEqual(tracker.prediction_width, 3.0)
        self.assertEqual(tracker.prediction_marker_radius_m, 0.06)
        self.assertEqual(tracker.min_speed_m_s, 0.0)
        self.assertEqual(tracker.min_track_age_s, 0.0)
        self.assertEqual(tracker.min_detection_confidence, 0.0)
        self.assertEqual(tracker.missed_prediction_timeout_s, 0.5)
        self.assertEqual(tracker.max_prediction_speed_m_s, 10.0)
        self.assertTrue(tracker.adaptive_horizon)
        # Inherited EKF settings still apply.
        self.assertEqual(tracker.process_noise, 0.5)
        self.assertEqual(tracker.measurement_noise, 0.1)
        self.assertEqual(tracker.distance_threshold, 0.5)

    def test_stationary_detection_is_predicted_immediately(self):
        viewer = FakeViewer()
        tracker = self._make(viewer=viewer)
        detection = Object(1.0, 2.0, name="Note")
        with mock.patch("time.monotonic", return_value=0.0):
            tracked = tracker.update([detection])

        self.assertEqual(len(tracked), 1)
        metadata = tracked[0].vis_meta["future_seer"]
        self.assertEqual(metadata["track_age_s"], 0.0)
        self.assertEqual(metadata["speed_m_s"], 0.0)
        self.assertEqual(len(metadata["path"]), tracker.prediction_steps + 1)
        self.assertEqual(len(self._by_suffix(viewer, ":path")), 1)
        self.assertEqual(len(self._by_suffix(viewer, ":marker")), 1)

    def test_stable_detection_ids_refresh_position_and_camera_metadata(self):
        tracker = self._make()
        first = Object(
            0.0,
            0.0,
            id=7913,
            vis_meta={"center_offset": [0.0, 0.0, 0.0], "old": True},
        )
        current = Object(
            0.3,
            0.0,
            id=7913,
            name="Coral",
            confidence=0.9,
            source_camera="front",
            vis_meta={"center_offset": [0.2, 0.0, 0.0], "current": True},
        )
        clock = [0.0]
        with mock.patch("time.monotonic", side_effect=lambda: clock[0]):
            tracker.update([first])
            clock[0] = 0.1
            tracked = tracker.update([current])

        self.assertEqual(len(tracked), 1)
        self.assertIs(tracked[0], first)
        self.assertGreater(tracked[0].vis_meta["future_seer"]["speed_m_s"], 0.0)
        self.assertEqual(tracked[0].vis_meta["center_offset"], [0.2, 0.0, 0.0])
        self.assertNotIn("old", tracked[0].vis_meta)
        self.assertEqual(tracked[0].source_camera, "front")
        self.assertEqual(tracked[0].confidence, 0.9)

    def test_noise_is_smoothed(self):
        tracker = self._make(
            {"process_noise": 0.05, "measurement_noise": 1.0}
        )
        clock = [0.0]
        tracked = []
        with mock.patch("time.monotonic", side_effect=lambda: clock[0]):
            tracker.update([Object(0.0, 0.0, 0.0)])
            clock[0] += 0.1
            for index in range(20):
                x = 0.15 if index % 2 == 0 else -0.15
                tracked = tracker.update([Object(x, 0.0, 0.0)])
                clock[0] += 0.1
        self.assertEqual(len(tracked), 1)
        # Raw measurements alternate +/-0.15; the smoothed track stays near 0.
        self.assertLess(abs(tracked[0].x), 0.05)

    def test_motion_is_predicted_and_published(self):
        viewer = FakeViewer()
        tracker, tracked = self._run_motion(viewer=viewer)
        self.assertEqual(len(tracked), 1)
        obj = tracked[0]

        meta = obj.vis_meta["future_seer"]
        self.assertGreater(meta["velocity"][0], 0.4)
        self.assertGreater(meta["speed_m_s"], 0.4)
        self.assertGreater(meta["predicted"][0], obj.x + 0.2)
        self.assertGreater(meta["horizon_s"], 0.5)
        self.assertLessEqual(meta["horizon_s"], 1.0)
        self.assertEqual(meta["unit"], "metric")

        paths = self._by_suffix(viewer, ":path")
        markers = self._by_suffix(viewer, ":marker")
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(markers), 1)

        path = next(iter(paths.values()))
        self.assertEqual(path["type"], "polyline")
        self.assertEqual(len(path["data"]["points"]), 13)
        self.assertAlmostEqual(path["data"]["points"][0][0], obj.x)
        self.assertGreater(
            path["data"]["points"][-1][0],
            path["data"]["points"][0][0] + 0.2,
        )

        marker = next(iter(markers.values()))
        self.assertEqual(marker["type"], "sphere")
        self.assertAlmostEqual(marker["x"], path["data"]["points"][-1][0])
        self.assertAlmostEqual(marker["y"], path["data"]["points"][-1][1])
        self.assertAlmostEqual(marker["z"], path["data"]["points"][-1][2])

    def test_camera_overlay_metadata_publishes_native_and_published_paths(self):
        viewer = FakeViewer()
        _, tracked = self._run_motion(viewer=viewer)
        meta = tracked[0].vis_meta["future_seer"]

        self.assertTrue(meta["camera_overlay"])
        self.assertEqual(len(meta["path"]), 13)
        self.assertEqual(len(meta["path_published"]), 13)
        self.assertEqual(meta["predicted"], meta["path_published"][-1])
        self.assertEqual(meta["width"], 3.0)
        self.assertEqual(meta["color"], "#38bdf8")
        expected = units.published_point_from_native(meta["path"][0], "metric")
        np.testing.assert_allclose(meta["path_published"][0], expected, rtol=1e-9)

    def test_path_is_anchored_on_the_detection_center(self):
        viewer = FakeViewer()
        tracker = self._make(viewer=viewer)
        clock = [0.0]
        tracked = []
        with mock.patch("time.monotonic", side_effect=lambda: clock[0]):
            for index in range(12):
                x = 0.1 * index
                obj = Object(
                    x,
                    0.0,
                    0.0,
                    vis_meta={"center_offset": [0.2, 0.0, 0.0]},
                )
                tracked = tracker.update([obj])
                clock[0] += 0.1

        meta = tracked[0].vis_meta["future_seer"]
        # Detection box centre is 0.2m to the right of the tracked feet point.
        self.assertAlmostEqual(
            meta["path"][0][0], tracked[0].x + 0.2, places=5
        )
        self.assertGreater(meta["path"][-1][0], meta["path"][0][0] + 0.2)

    def test_camera_overlay_toggle_is_independent_of_viewer_overlays(self):
        viewer = FakeViewer()
        self._run_motion(
            settings={
                "show_camera_overlay": False,
                "show_prediction_path": True,
                "show_prediction_marker": True,
            },
            viewer=viewer,
        )
        self.assertEqual(len(self._by_suffix(viewer, ":path")), 1)
        self.assertEqual(len(self._by_suffix(viewer, ":marker")), 1)

        viewer = FakeViewer()
        _, tracked = self._run_motion(
            settings={
                "show_camera_overlay": True,
                "show_prediction_path": False,
                "show_prediction_marker": False,
            },
            viewer=viewer,
        )
        self.assertEqual(viewer.overlays, {})
        self.assertTrue(tracked[0].vis_meta["future_seer"]["camera_overlay"])
        self.assertEqual(len(tracked[0].vis_meta["future_seer"]["path"]), 13)

    def test_camera_overlay_still_publishes_without_a_viewer(self):
        _, tracked = self._run_motion(
            settings={
                "show_prediction_path": False,
                "show_prediction_marker": False,
            },
            viewer=None,
        )
        meta = tracked[0].vis_meta["future_seer"]
        self.assertTrue(meta["camera_overlay"])
        self.assertEqual(len(meta["path"]), 13)

    def test_detection_confidence_gate_removes_low_confidence_tracks(self):
        viewer = FakeViewer()
        tracker = self._make(
            {"min_detection_confidence": 0.8},
            viewer=viewer,
        )
        self.assertEqual(tracker.update([Object(0.0, 0.0, 0.0, confidence=0.2)]), [])
        self.assertEqual(viewer.overlays, {})

        clock = [0.0]
        with mock.patch("time.monotonic", side_effect=lambda: clock[0]):
            tracked = tracker.update([Object(0.1, 0.0, 0.0, confidence=0.9)])
        self.assertEqual(len(tracked), 1)

    def test_metadata_reports_age_missed_time_reliability_and_uncertainty(self):
        _, tracked = self._run_motion()
        meta = tracked[0].vis_meta["future_seer"]
        self.assertIn("track_age_s", meta)
        self.assertIn("missed_s", meta)
        self.assertIn("reliability", meta)
        self.assertIn("uncertainty_m", meta)
        self.assertIn("detection_confidence", meta)
        self.assertGreaterEqual(meta["reliability"], 0.0)
        self.assertLessEqual(meta["reliability"], 1.0)
        self.assertGreaterEqual(meta["uncertainty_m"], 0.0)

    def test_max_prediction_speed_clamps_visualized_velocity(self):
        viewer = FakeViewer()
        tracker, tracked = self._run_motion(
            settings={"max_prediction_speed_m_s": 0.25},
            viewer=viewer,
        )
        meta = tracked[0].vis_meta["future_seer"]
        self.assertLessEqual(meta["speed_m_s"], 0.250001)

    def test_overlays_use_the_active_published_frame(self):
        viewer = FakeViewer()
        tracker, tracked = self._run_motion(viewer=viewer, unit="frc")
        path = next(iter(self._by_suffix(viewer, ":path").values()))
        marker = next(iter(self._by_suffix(viewer, ":marker").values()))
        first = path["data"]["points"][0]
        expected = units.published_point_from_native(
            (tracked[0].x, 0.0, 0.0), "frc"
        )
        self.assertAlmostEqual(first[0], expected[0])
        self.assertAlmostEqual(first[1], expected[1])
        self.assertAlmostEqual(first[2], expected[2])
        self.assertLess(path["data"]["points"][-1][1], -0.2)
        self.assertAlmostEqual(marker["data"]["radius"], 0.06)

    def test_horizon_marker_radius_scales_with_unit_pack(self):
        viewer = FakeViewer()
        self._run_motion(
            settings={"min_speed_m_s": 0.0},
            viewer=viewer,
            unit="imperial",
        )
        marker = next(iter(self._by_suffix(viewer, ":marker").values()))
        self.assertAlmostEqual(
            marker["data"]["radius"],
            0.06 * units.meters_to_output("imperial"),
        )

    def test_toggles_control_each_overlay_type(self):
        cases = [
            ({"show_prediction_path": False}, False, True),
            ({"show_prediction_marker": False}, True, False),
            (
                {
                    "show_prediction_path": False,
                    "show_prediction_marker": False,
                },
                False,
                False,
            ),
        ]
        for settings, want_path, want_marker in cases:
            with self.subTest(settings=settings):
                viewer = FakeViewer()
                self._run_motion(settings=settings, viewer=viewer)
                self.assertEqual(bool(self._by_suffix(viewer, ":path")), want_path)
                self.assertEqual(
                    bool(self._by_suffix(viewer, ":marker")), want_marker
                )

    def test_zero_horizon_and_slow_tracks_skip_overlays_but_keep_metadata(self):
        viewer = FakeViewer()
        _, tracked = self._run_motion(
            settings={"prediction_horizon_s": 0}, viewer=viewer
        )
        self.assertEqual(viewer.overlays, {})
        self.assertIn("future_seer", tracked[0].vis_meta)

        viewer = FakeViewer()
        _, tracked = self._run_motion(
            settings={"min_speed_m_s": 100.0}, viewer=viewer
        )
        self.assertEqual(viewer.overlays, {})
        self.assertIn("future_seer", tracked[0].vis_meta)

    def test_stale_tracks_and_stop_remove_their_overlays(self):
        viewer = FakeViewer()
        tracker, tracked = self._run_motion(viewer=viewer)
        self.assertTrue(viewer.overlays)

        tracked[0].start_time -= 10.0
        tracked[0].alive_time = 0.1
        tracker.update([])
        self.assertEqual(viewer.overlays, {})

        viewer = FakeViewer()
        tracker, _ = self._run_motion(viewer=viewer)
        self.assertTrue(viewer.overlays)
        tracker.stop()
        self.assertEqual(viewer.overlays, {})
        self.assertTrue(viewer.removed)

    def test_no_viewer_still_tracks_and_records_predictions(self):
        tracker, tracked = self._run_motion(viewer=None)
        self.assertEqual(len(tracked), 1)
        self.assertIn("future_seer", tracked[0].vis_meta)

    def test_invalid_settings_are_clamped_or_defaulted(self):
        tracker = self._make(
            {
                "prediction_horizon_s": -5,
                "prediction_steps": 0,
                "prediction_width": -2,
                "prediction_marker_radius_m": -1,
                "prediction_color": "not-a-color",
                "min_speed_m_s": -1,
            }
        )
        self.assertEqual(tracker.prediction_horizon_s, 0.0)
        self.assertEqual(tracker.prediction_steps, 1)
        self.assertEqual(tracker.prediction_width, 1.0)
        self.assertEqual(tracker.prediction_marker_radius_m, 0.005)
        self.assertEqual(tracker.prediction_color, "#38bdf8")
        self.assertEqual(tracker.min_speed_m_s, 0.0)

        tracker = self._make(
            {
                "prediction_horizon_s": 99,
                "prediction_steps": 1000,
                "prediction_width": 99,
                "prediction_marker_radius_m": 99,
                "min_speed_m_s": 99,
            }
        )
        self.assertEqual(tracker.prediction_horizon_s, 10.0)
        self.assertEqual(tracker.prediction_steps, 64)
        self.assertEqual(tracker.prediction_width, 12.0)
        self.assertEqual(tracker.prediction_marker_radius_m, 1.0)
        self.assertEqual(tracker.min_speed_m_s, 10.0)

        tracker = self._make({"prediction_color": "#0af"})
        self.assertEqual(tracker.prediction_color, "#00aaff")

        tracker = self._make({"prediction_steps": "inf"})
        self.assertEqual(tracker.prediction_steps, 12)

    def test_string_booleans_are_parsed(self):
        tracker = self._make(
            {
                "show_prediction_path": "false",
                "show_prediction_marker": "true",
                "show_camera_overlay": "false",
                "adaptive_horizon": "false",
            }
        )
        self.assertFalse(tracker.show_prediction_path)
        self.assertTrue(tracker.show_prediction_marker)
        self.assertFalse(tracker.show_camera_overlay)
        self.assertFalse(tracker.adaptive_horizon)

    def test_viewer_has_a_polyline_overlay_renderer(self):
        template = (ROOT / "iSpy" / "web" / "templates" / "viewer3d.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("polyline:", template)
        self.assertIn("const source = d.points || [];", template)
        self.assertIn("mesh.userData.pointKey", template)


if __name__ == "__main__":
    unittest.main()
