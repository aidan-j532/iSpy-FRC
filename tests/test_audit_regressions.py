import inspect
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from iSpy.boot import setup_service
from iSpy.config.iSpyConfig import iSpyConfig
from iSpy.utilities.MultipleCameraHandler import MultipleCameraHandler
from iSpy.vision.Cameras.ReplayCamera import ReplayCamera
from iSpy.vision.Object import Object
from iSpy.vision.genericYolo import GenericYolo
from iSpy.web.modules import dashboard, rollback


def write_replay_files(session: Path, camera="Left"):
    session.mkdir(parents=True, exist_ok=True)
    stem = "rollback_20261008_220000"
    (session / f"{stem}.json").write_text(
        json.dumps({"stem": stem, "session": session.name, "cams": [camera]}),
        encoding="utf-8",
    )
    clip = session / f"{stem}_{camera}.avi"
    clip.write_bytes(b"")
    return clip


class ServiceSetupRegressions(unittest.TestCase):
    def test_install_service_command_installs_services_and_mdns(self):
        with mock.patch.object(setup_service, "setup") as setup:
            self.assertEqual(setup_service.main(), 0)
        setup.assert_called_once_with("watchdog.py iSpy/boot/service_daemon.py")

    def test_dhcpcd_hostname_hint_is_updated_not_duplicated(self):
        existing = "interface eth0\n\n# iSpy hostname hint\nhostname ispy-old\n"
        updated = setup_service._update_dhcpcd_hostname(existing, "ispy")
        self.assertEqual(
            updated,
            "interface eth0\n\n# iSpy hostname hint\nhostname ispy\n",
        )

    def test_dhcpcd_hostname_hint_is_appended_when_missing(self):
        updated = setup_service._update_dhcpcd_hostname("interface eth0\n", "ispy")
        self.assertEqual(
            updated,
            "interface eth0\n\n# iSpy hostname hint\nhostname ispy\n",
        )

    @mock.patch.object(setup_service, "run")
    @mock.patch(
        "builtins.open",
        new_callable=mock.mock_open,
        read_data="interface eth0\n# iSpy hostname hint\nhostname ispy-old\n",
    )
    @mock.patch.object(setup_service.os.path, "exists", return_value=True)
    def test_system_mdns_setup_writes_dhcpcd_hint_with_sudo(
        self, _exists, _open, run
    ):
        run.return_value = SimpleNamespace(returncode=0, stdout="", stderr="")
        setup_service._configure_dhcp_hostname("ispy")
        self.assertEqual(
            run.call_args_list[0],
            mock.call(
                ["sudo", "tee", "/etc/dhcpcd.conf"],
                check=False,
                input="interface eth0\n# iSpy hostname hint\nhostname ispy\n",
            ),
        )
        self.assertEqual(
            run.call_args_list[1],
            mock.call(["sudo", "systemctl", "restart", "dhcpcd"], check=False),
        )

    @mock.patch.object(setup_service, "_service_user", return_value="robot")
    @mock.patch.object(setup_service, "_make_python", return_value="/venv/bin/python")
    @mock.patch.object(setup_service, "_systemd_is_running", return_value=False)
    @mock.patch.object(setup_service, "run")
    @mock.patch.object(
        setup_service.subprocess,
        "run",
        return_value=SimpleNamespace(returncode=0, stderr=""),
    )
    def test_service_runs_the_live_vision_cli_and_is_chroot_safe(
        self, _write, run, *_mocks
    ):
        setup_service.setup_systemd("ignored", project_root="/opt/ispy")

        unit = _write.call_args.kwargs["input"]
        self.assertIn("ExecStart=/venv/bin/python -m iSpy.cli start", unit)
        self.assertNotIn("-m iSpy.boot.boot", unit)
        self.assertEqual(run.call_args_list, [mock.call(["sudo", "systemctl", "enable", "iSpy"])])

    @mock.patch.object(setup_service, "_make_python", return_value="/venv/bin/python")
    @mock.patch.object(setup_service, "_systemd_is_running", return_value=False)
    @mock.patch.object(setup_service, "run")
    @mock.patch.object(
        setup_service.subprocess,
        "run",
        return_value=SimpleNamespace(returncode=0, stderr=""),
    )
    def test_first_boot_service_is_enabled_without_starting_in_a_chroot(
        self, _write, run, *_mocks
    ):
        setup_service.setup_first_boot_service(project_root="/opt/ispy")
        self.assertEqual(
            run.call_args_list,
            [mock.call(["sudo", "systemctl", "enable", "ispy-first-boot"])],
        )

    @mock.patch.object(setup_service, "_service_user", return_value="robot")
    @mock.patch.object(setup_service, "_make_python", return_value="/venv/bin/python")
    @mock.patch.object(setup_service, "_systemd_is_running", return_value=True)
    @mock.patch.object(setup_service, "run")
    @mock.patch.object(
        setup_service.subprocess,
        "run",
        return_value=SimpleNamespace(returncode=0, stderr=""),
    )
    def test_deferred_install_does_not_start_a_second_supervisor(
        self, _write, run, *_mocks
    ):
        with mock.patch.dict(
            os.environ, {setup_service.DEFER_SERVICE_START_ENV: "1"}
        ):
            setup_service.setup_systemd("ignored", project_root="/opt/ispy")
        self.assertEqual(
            run.call_args_list,
            [
                mock.call(["sudo", "systemctl", "enable", "iSpy"]),
                mock.call(["sudo", "systemctl", "daemon-reload"]),
            ],
        )


class TriangulationOutputUnitTests(unittest.TestCase):
    def test_triangulated_points_are_converted_from_inches_to_frc_meters(self):
        handler = MultipleCameraHandler(
            [],
            {
                "unit": "frc",
                "triangulation_match_distance": 2.0,
                "triangulation_max_residual": 0.5,
            },
        )
        a = Object(0.0, 0.0, name="fuel", ray_origin=np.zeros(3), ray_direction=np.ones(3))
        b = Object(0.0, 0.0, name="fuel", ray_origin=np.zeros(3), ray_direction=np.ones(3))
        inch_point = np.array([39.37007874, 78.74015748, 118.11023622])
        with mock.patch(
            "iSpy.utilities.MultipleCameraHandler.triangulation.closest_point_between_rays",
            return_value=(inch_point, 0.1),
        ):
            result = handler._merge_with_triangulation([[a], [b]])
        np.testing.assert_allclose(result[0].get_position(), [1.0, 2.0, 3.0], atol=1e-7)
        self.assertEqual(result[0].depth_source, "triangulated")
        handler.destroy()


class LoopTimingRegressions(unittest.TestCase):
    @staticmethod
    def _fake_pose():
        from wpimath.geometry import Pose2d

        return Pose2d()

    def test_solo_loop_time_includes_vision_before_tracker_updates(self):
        import time

        from iSpy.iSpy import iSpy

        class Camera:
            plugin_name = "test"
            _camera_config = {}

            def get_frame_age(self):
                return 0.0

            def get_code_times(self):
                return {}

            def in_calibration_mode(self):
                return False

        class Tracker:
            def update(self, detections, *_pose):
                time.sleep(0.01)
                return detections

        vision = iSpy.__new__(iSpy)
        vision.cameras = []
        vision.trackers = {"tracker": Tracker()}
        vision._raw_frames = lambda _cameras: {}
        vision._reset_frame_processor_times = lambda: None
        vision.run_solo_vision = lambda _camera: (
            time.sleep(0.04) or ([], np.zeros((4, 4, 3), dtype=np.uint8))
        )
        vision._merge_frame_processor_times = lambda _times: 0.0
        vision._get_pose = lambda _times=None: self._fake_pose()
        vision._addon_breakdown_parts = lambda _plugin: {}

        result = vision._run_loop_body_solo(Camera())
        self.assertGreaterEqual(result["loop_s"], 0.045)

    def test_multi_loop_time_includes_vision_before_tracker_updates(self):
        import time

        from iSpy.iSpy import iSpy

        class Camera:
            plugin_name = "test"

            def get_frame_age(self):
                return 0.0

            def get_code_times(self):
                return {}

        class Handler:
            cameras = [Camera()]

            @staticmethod
            def get_camera_frames():
                return {}

        class Tracker:
            def update(self, detections, *_pose):
                time.sleep(0.01)
                return detections

        vision = iSpy.__new__(iSpy)
        vision.cameras = []
        vision.trackers = {"tracker": Tracker()}
        vision._raw_frames = lambda _cameras: {}
        vision._reset_frame_processor_times = lambda: None
        vision.run_multi_vision = lambda _handler: (
            time.sleep(0.04) or ([], np.zeros((4, 4, 3), dtype=np.uint8))
        )
        vision._merge_frame_processor_times = lambda _times: 0.0
        vision._get_pose = lambda _times=None: self._fake_pose()
        vision._addon_breakdown_parts = lambda _plugin: {}

        result = vision._run_loop_body_multi(Handler())
        self.assertGreaterEqual(result["loop_s"], 0.045)


class ConsoleFpsTests(unittest.TestCase):
    def test_live_fps_tracks_processed_frames_over_rolling_window(self):
        from iSpy.iSpy import iSpy

        vision = iSpy.__new__(iSpy)
        cameras = [
            SimpleNamespace(inference_count=20),
            SimpleNamespace(inference_count=100),
        ]
        state = {}

        self.assertIsNone(
            vision._update_live_fps(
                cameras, state, fallback_fps=99.0, now=10.0
            )
        )
        cameras[0].inference_count = 25
        cameras[1].inference_count = 125
        self.assertIsNone(
            vision._update_live_fps(
                cameras, state, fallback_fps=99.0, now=10.5
            )
        )
        self.assertAlmostEqual(
            vision._update_live_fps(
                cameras, state, fallback_fps=99.0, now=11.0
            ),
            30.0,
        )

        cameras[0].inference_count = 30
        cameras[1].inference_count = 130
        self.assertAlmostEqual(
            vision._update_live_fps(
                cameras, state, fallback_fps=99.0, now=11.5
            ),
            30.0,
        )
        cameras[0].inference_count = 40
        cameras[1].inference_count = 150
        self.assertAlmostEqual(
            vision._update_live_fps(
                cameras, state, fallback_fps=99.0, now=12.0
            ),
            40.0,
        )

    def test_live_fps_falls_back_without_processed_frame_counter(self):
        from iSpy.iSpy import iSpy

        vision = iSpy.__new__(iSpy)
        state = {}
        fps = vision._update_live_fps(
            [SimpleNamespace()], state, fallback_fps=42.5, now=1.0
        )
        self.assertEqual(fps, 42.5)

    def test_console_status_shows_live_loop_inference_and_device_cap(self):
        from iSpy.iSpy import iSpy

        line = iSpy._format_console_status(30.0, 30.2, 15.8)
        self.assertIn("Live: 30.0 FPS", line)
        self.assertIn("Loop: 30.2 Hz", line)
        self.assertIn("Inf: 15.8ms", line)
        self.assertIn("Dev cap: ~63 FPS", line)

        waiting = iSpy._format_console_status(None, 12.0, 0.0)
        self.assertIn("Live: -- FPS", waiting)
        self.assertNotIn("Dev cap:", waiting)

    def test_solo_mode_prints_live_processed_fps_status(self):
        import iSpy.iSpy as ispy_mod

        camera = SimpleNamespace(inference_count=0, destroy=mock.Mock())
        vision = ispy_mod.iSpy.__new__(ispy_mod.iSpy)
        vision.logger = mock.Mock()
        vision.config = mock.Mock()
        vision.config.get.return_value = 0
        vision.shutdown_event = mock.Mock()
        vision.shutdown_event.is_set.side_effect = [False, True]
        vision.pause_event = mock.Mock()
        vision.pause_event.is_set.return_value = False
        vision.cameras = [camera]
        vision.web_app = None
        vision.run_solo_vision = mock.Mock(
            return_value=([], np.zeros((4, 4, 3), dtype=np.uint8))
        )
        vision._run_loop_body_solo = mock.Mock(
            return_value={
                "raw_frames": {},
                "fps": 30.0,
                "vision_s": 0.0158,
                "code_times": {},
            }
        )
        vision._update_utilities = mock.Mock()
        vision._update_web = mock.Mock()
        vision._stop_all_plugins = mock.Mock()

        with mock.patch.object(
            ispy_mod.performance,
            "get_profile",
            return_value=SimpleNamespace(fps_console_print=True),
        ), mock.patch.object(
            ispy_mod.iSpy, "_update_live_fps", return_value=30.0
        ), mock.patch("builtins.print") as printed:
            vision.run_solo_mode()

        lines = [call.args[0] for call in printed.call_args_list if call.args]
        self.assertTrue(
            any(
                "Live: 30.0 FPS" in line and "Inf: 15.8ms" in line
                for line in lines
            ),
            lines,
        )

    def test_multi_mode_prints_live_processed_fps_status(self):
        import iSpy.iSpy as ispy_mod

        cameras = [
            SimpleNamespace(inference_count=0),
            SimpleNamespace(inference_count=0),
        ]
        handler = SimpleNamespace(
            cameras=cameras,
            destroy=mock.Mock(),
        )
        vision = ispy_mod.iSpy.__new__(ispy_mod.iSpy)
        vision.logger = mock.Mock()
        vision.config = mock.Mock()
        vision.config.get.return_value = 0
        vision.shutdown_event = mock.Mock()
        vision.shutdown_event.is_set.side_effect = [False, True]
        vision.pause_event = mock.Mock()
        vision.pause_event.is_set.return_value = False
        vision.cameras = cameras
        vision.camera_handler = handler
        vision.web_app = None
        vision.run_multi_vision = mock.Mock(
            return_value=([], np.zeros((4, 4, 3), dtype=np.uint8))
        )
        vision._run_loop_body_multi = mock.Mock(
            return_value={
                "raw_frames": {},
                "fps": 60.0,
                "vision_s": 0.0200,
                "code_times": {},
            }
        )
        vision._update_utilities = mock.Mock()
        vision._update_web = mock.Mock()
        vision._stop_all_plugins = mock.Mock()

        with mock.patch.object(
            ispy_mod.performance,
            "get_profile",
            return_value=SimpleNamespace(fps_console_print=True),
        ), mock.patch.object(
            ispy_mod.iSpy, "_update_live_fps", return_value=60.0
        ), mock.patch("builtins.print") as printed:
            vision.run_multi_mode()

        lines = [call.args[0] for call in printed.call_args_list if call.args]
        self.assertTrue(
            any(
                "Live: 60.0 FPS" in line and "Dev cap: ~50 FPS" in line
                for line in lines
            ),
            lines,
        )


class OpenVinoOutputAlignmentTests(unittest.TestCase):
    def test_pose_output_keeps_objectness_for_single_class(self):
        model = GenericYolo.__new__(GenericYolo)
        model.output = {
            "format": "hardware_nms",
            "layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness",
            "apply_software_nms": False,
            "nms_iou": 0.45,
            "num_keypoints": 17,
            "keypoint_dims": 3,
        }
        model.task = "pose"
        model.num_classes = 1
        model.logger = logging.getLogger(__name__)
        model._align_openvino_output((1, 56, 8400))
        # 56 = 4 box + 1 class + 17 * 3 keypoints; the wider pose head must
        # not be mistaken for a multi-class detect head.
        self.assertEqual(model.output["score_mode"], "objectness")
        self.assertEqual(model.output["format"], "raw_detect")
        self.assertEqual(model._feature_width(), 56)

    def test_raw_activated_scores_are_nms_filtered(self):
        model = GenericYolo.__new__(GenericYolo)
        model.output = {
            "format": "hardware_nms",
            "layout": "anchors_first",
            "score_mode": "classwise",
            "nms_iou": 0.45,
        }
        model.logger = logging.getLogger(__name__)
        model._align_openvino_output((1, 5, 6))
        self.assertFalse(model.output["scores_are_logits"])
        self.assertTrue(model.output["apply_software_nms"])
        self.assertEqual(model.output["nms_iou"], 0.45)

        model.model_type = "openvino"
        model.task = "detect"
        model.num_classes = 1
        model.min_conf = 0.5
        model.input_size = (640, 640)
        model._feat_width = 5
        model._output_verified = True
        tensor = np.zeros((1, 5, 6), dtype=np.float32)
        tensor[0, :, 0] = [100, 100, 40, 40, 0.9]
        tensor[0, :, 1] = [100, 100, 40, 40, 0.8]
        tensor[0, :, 2] = [300, 300, 40, 40, 0.7]
        tensor[0, :, 3] = [500, 500, 30, 30, 0.1]
        result = model.postprocess([tensor], (640, 640))
        self.assertEqual(len(result.boxes), 2)
        self.assertAlmostEqual(max(box.conf for box in result.boxes), 0.9)


class SoftwareNmsClassAwarenessTests(unittest.TestCase):
    def _model(self):
        model = GenericYolo.__new__(GenericYolo)
        model.logger = logging.getLogger(__name__)
        model.min_conf = 0.25
        model.input_size = (640, 640)
        model.pnp_config = None
        model.output = {
            "format": "raw",
            "apply_software_nms": True,
            "nms_iou": 0.45,
        }
        return model

    def test_overlapping_boxes_of_different_classes_are_both_kept(self):
        model = self._model()
        boxes = np.array(
            [
                [100, 100, 200, 200],  # class 0, score 0.90
                [105, 105, 205, 205],  # class 1, score 0.95
                [102, 102, 202, 202],  # class 0 duplicate, score 0.70
            ],
            dtype=np.float32,
        )
        confs = np.array([0.90, 0.95, 0.70], dtype=np.float32)
        class_ids = np.array([0, 1, 0], dtype=np.int32)

        result = model._apply_software_nms(
            boxes, confs, class_ids, (640, 640, 3)
        )

        self.assertEqual(
            [(box.cls_id, round(box.conf, 2)) for box in result.boxes],
            [(1, 0.95), (0, 0.90)],
        )

    def test_overlapping_boxes_of_same_class_are_suppressed(self):
        model = self._model()
        boxes = np.array(
            [
                [100, 100, 200, 200],
                [102, 102, 202, 202],
            ],
            dtype=np.float32,
        )
        confs = np.array([0.90, 0.80], dtype=np.float32)
        class_ids = np.array([0, 0], dtype=np.int32)

        result = model._apply_software_nms(
            boxes, confs, class_ids, (640, 640, 3)
        )

        self.assertEqual(len(result.boxes), 1)
        self.assertAlmostEqual(result.boxes[0].conf, 0.90)


class ReplayIntegrationRegressions(unittest.TestCase):
    def test_replay_camera_uses_the_camera_base_get_frame_contract(self):
        params = inspect.signature(ReplayCamera.get_frame).parameters
        self.assertEqual(list(params), ["self"])

    def test_boot_replay_uses_recorded_camera_and_disables_robot_outputs(self):
        from iSpy.boot.boot import _configure_replay

        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp) / "session_2026-10-08_22-00-00"
            write_replay_files(session)
            (session / "session.json").write_text(
                json.dumps(
                    {
                        "cameras": {
                            "Left": {
                                "pipeline": "object_detection",
                                "x": 1,
                                "y": 2,
                                "height": 3,
                                "yaw": 4,
                                "pitch": 5,
                                "calibration": {"fov": 60},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            config = iSpyConfig()
            config.config["plugins"]["utilities"]["FRC/network_table_handler"] = {}
            _configure_replay(config, str(session), "Left", 2.0, loop=False)

            cameras = config.get("camera_configs")
            self.assertEqual(list(cameras), ["replay_Left"])
            replay = cameras["replay_Left"]
            self.assertEqual(replay["camera_type"], "replay")
            self.assertEqual(replay["replay_cam"], "Left")
            self.assertEqual(replay["replay_speed"], 2.0)
            self.assertFalse(replay["replay_loop"])
            self.assertEqual(replay["height"], 3)
            self.assertNotIn(
                "FRC/network_table_handler",
                config.get("plugins")["utilities"],
            )
            self.assertFalse(config.get("rollback")["enabled"])

    def test_rollback_api_generates_command_for_the_selected_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            session = data_dir / "session_2026-10-08_22-00-00"
            write_replay_files(session)
            module = rollback.RollbackModule(
                {"config": {"rollback": {"data_dir": str(data_dir)}}}
            )
            from flask import Flask

            app = Flask(__name__)
            module.register_routes(app)
            response = app.test_client().get(
                f"/api/rollback/{session.name}/replay?cam=Left"
            )
            payload = response.get_json()
            self.assertIn("ispy-boot --replay", payload["command"])
            self.assertIn("--replay-cam Left", payload["command"])

            with mock.patch.dict("os.environ", {"ISPY_REPLAY_MODE": "1"}):
                status = app.test_client().get("/api/rollback/status").get_json()
            self.assertTrue(status["replay_mode"])


class DashboardTemperatureUnitTests(unittest.TestCase):
    _THERMAL = {
        "device": "Test Board",
        "source": "known",
        "thermal_fps": 30.0,
        "load_temp_c": 65.0,
        "throttle_temp_c": 80.0,
    }

    def test_temperature_unit_is_returned_even_without_psutil(self):
        module = dashboard.DashboardModule.__new__(dashboard.DashboardModule)
        module.context = {"config": {"temperature_unit": "fahrenheit"}}
        module._get_hardware = lambda: []
        module._thermal_info = dict(self._THERMAL)
        with mock.patch.object(dashboard, "PSUTIL_AVAILABLE", False):
            result = module._get_system_metrics()
        self.assertEqual(result["temperature_unit"], "fahrenheit")
        self.assertEqual(result["temperature_baseline"], 149.0)
        self.assertIsNone(result["temperature_delta"])
        self.assertEqual(result["thermal_fps"], 30.0)
        self.assertEqual(result["device"], "Test Board")

    def test_temperature_unit_is_returned_with_psutil_metrics(self):
        module = dashboard.DashboardModule.__new__(dashboard.DashboardModule)
        module.context = {"config": {"temperature_unit": "fahrenheit"}}
        module._get_hardware = lambda: []
        module._thermal_info = dict(self._THERMAL)
        fake_psutil = SimpleNamespace(
            cpu_percent=lambda interval=None: 12,
            virtual_memory=lambda: SimpleNamespace(percent=50, used=1000, total=2000),
            sensors_temperatures=lambda: {
                "cpu_thermal": [SimpleNamespace(current=70.0)]
            },
        )
        with (
            mock.patch.object(dashboard, "PSUTIL_AVAILABLE", True),
            mock.patch.object(dashboard, "psutil", fake_psutil, create=True),
        ):
            result = module._get_system_metrics()
        self.assertEqual(result["temperature_unit"], "fahrenheit")
        self.assertEqual(result["temperature"], 158.0)
        self.assertEqual(result["temperature_baseline"], 149.0)
        self.assertEqual(result["temperature_delta"], 9.0)

    def test_thermal_baseline_stays_celsius_when_configured(self):
        module = dashboard.DashboardModule.__new__(dashboard.DashboardModule)
        module.context = {"config": {"temperature_unit": "celsius"}}
        module._get_hardware = lambda: []
        module._thermal_info = dict(self._THERMAL)
        with mock.patch.object(dashboard, "PSUTIL_AVAILABLE", False):
            result = module._get_system_metrics()
        self.assertEqual(result["temperature_baseline"], 65.0)


if __name__ == "__main__":
    unittest.main()
