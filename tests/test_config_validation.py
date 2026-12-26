import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from flask import Flask

from iSpy.config.iSpyConfig import iSpyConfig
from iSpy.config.schema_fields import schema_value_error
from iSpy.web.Backend.config_validation import config_problems
from iSpy.web.Backend.Settings import SettingsModule


class SchemaValueErrorTests(unittest.TestCase):
    def test_values(self):
        hue = {"type": "range", "min": 0, "max": 179}
        rows = {"type": "list", "fields": {"height_in": {"type": "number"}}}
        cases = [
            ({"type": "number"}, 1.5, True),
            ({"type": "number"}, True, False),
            ({"type": "number"}, "1", False),
            ({"type": "number"}, float("nan"), False),
            ({"type": "number", "min": 1, "max": 5}, 6, False),
            ({"type": "toggle"}, "false", False),
            ({"type": "text"}, None, False),
            ({"type": "text", "nullable": True}, None, True),
            ({"type": "select", "options": ["a"]}, "b", False),
            ({"type": "select", "options": ["a"]}, ["a"], False),
            ({"type": "select", "options": [0, 1]}, True, False),
            ({"type": "select", "options_source": "elsewhere"}, "b", True),
            ({"type": "source"}, 0, True),
            ({"type": "source"}, -1, False),
            ({"type": "model"}, "", True),
            ({"type": "model"}, "model.pt", False),
            (hue, [5, 25], True),
            (hue, [5, 400], False),
            (hue, [25, 5], False),
            ({**hue, "wrap": True}, [170, 10], True),
            (rows, [{"height_in": 3}], True),
            (rows, [{"height_in": "3"}], False),
            (rows, ["x"], False),
            ({"type": "made_up_by_an_addon"}, object(), True),
        ]
        for defn, value, valid in cases:
            with self.subTest(defn=defn, value=value):
                self.assertEqual(schema_value_error(value, defn) is None, valid)


class SettingsApiTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.json"
        with patch.object(iSpyConfig, "_configure_logging"):
            self.config = iSpyConfig(str(self.path))
        app = Flask(__name__)
        SettingsModule({"config": self.config, "cameras": []}).register_routes(app)
        self.client = app.test_client()

    def edited(self, *path_and_value):
        *path, last, value = path_and_value
        data = copy.deepcopy(self.config.config)
        target = data
        for key in path:
            target = target[key]
        target[last] = value
        return data

    def save(self, data):
        return self.client.post("/api/settings", json={"config": data})


class ConfigValidationTests(SettingsApiTestCase):
    CAM = ("camera_configs", "default_cam")

    def test_invalid_config_changes_neither_memory_nor_disk(self):
        cases = {
            "unit": ("unit", "furlongs"),
            "log_level": ("log_level", "LOUD"),
            "debug_mode": ("debug_mode", "false"),
            "max_fps": ("max_fps", None),
            "performance_level": ("performance_level", 9),
            "onboarding.completed": ("onboarding", "completed", "yes"),
            "rollback.fps": ("rollback", "fps", "fast"),
            "camera_configs": ("camera_configs", []),
            "camera_configs.default_cam": ("camera_configs", "default_cam", "oops"),
            "camera_configs.default_cam.camera_type": (*self.CAM, "camera_type", "gopro"),
            "camera_configs.default_cam.capture_fps": (*self.CAM, "capture_fps", 999),
            "camera_configs.default_cam.calibration.fov": (
                *self.CAM, "calibration", "fov", "wide",
            ),
            "camera_configs.default_cam.trackers": (*self.CAM, "trackers", "a"),
            "camera_configs.default_cam.pipeline.name": (
                *self.CAM, "pipeline", "name", "object_detecton",
            ),
            "camera_configs.default_cam.pipeline.settings.vision_model": (
                *self.CAM, "pipeline", "settings", "vision_model", "model.pt",
            ),
            "camera_configs.default_cam.pipeline.settings.vision_model.min_conf": (
                *self.CAM, "pipeline", "settings", "vision_model", "min_conf", "high",
            ),
            "plugins.trackers.nope": ("plugins", "trackers", {"nope": {}}),
            "plugins.trackers.path_planner.epsilon": (
                "plugins", "trackers", {"path_planner": {"epsilon": "big"}},
            ),
        }
        before = copy.deepcopy(self.config.config)
        on_disk = self.path.read_bytes()
        for path, change in cases.items():
            data = self.edited(*change)
            for url, body in (
                ("/api/settings", {"config": data}),
                ("/api/settings/import", data),
            ):
                with self.subTest(path=path, url=url):
                    response = self.client.post(url, json=body)
                    self.assertEqual(response.status_code, 400)
                    self.assertTrue(
                        any(p.startswith(path + " ") for p in response.json["problems"]),
                        response.json,
                    )
                    self.assertEqual(self.config.config, before)
                    self.assertEqual(self.path.read_bytes(), on_disk)
        # batch_size shares one field path for two invalid values; check both
        # values produce a "must be at least 1" problem on that path.
        for bad_batch in (0, -1):
            data = self.edited(*self.CAM, "pipeline", "settings", "batch_size", bad_batch)
            for url, body in (
                ("/api/settings", {"config": data}),
                ("/api/settings/import", data),
            ):
                with self.subTest(batch_size=bad_batch, url=url):
                    response = self.client.post(url, json=body)
                    self.assertEqual(response.status_code, 400)
                    self.assertTrue(
                        any(
                            "batch_size" in p and "must be at least 1" in p
                            for p in response.json["problems"]
                        ),
                        response.json,
                    )
                    self.assertEqual(self.config.config, before)
                    self.assertEqual(self.path.read_bytes(), on_disk)

    def test_recording_switch_keeps_other_rollback_settings(self):
        expected = {**self.config.config["rollback"], "enabled": False}
        response = self.save({"rollback": {"enabled": False}})
        self.assertTrue(response.json["needs_restart"])
        self.assertEqual(json.loads(self.path.read_text())["rollback"], expected)

    def test_non_object_config_is_rejected(self):
        for data in ([], 5, "text", None):
            with self.subTest(data=data):
                self.assertEqual(self.save(data).status_code, 400)
        self.assertEqual(self.client.post("/api/settings", json=[]).status_code, 400)

    def test_every_problem_is_reported(self):
        data = self.edited("max_fps", "x")
        data["admin"] = 1
        self.assertEqual(len(self.save(data).json["problems"]), 2)

    def test_valid_edits_are_saved(self):
        changes = [
            ("max_fps", 30),
            ("num_gpus", 2),
            ("device", "cpu"),
            ("unit", "metric"),
            ("my_own_note", {"anything": [1, None]}),
            (*self.CAM, "capture_fps", 0),
            (*self.CAM, "device_id", None),
            (*self.CAM, "source", "/dev/video2"),
            (*self.CAM, "pipeline", {"name": "", "settings": {}}),
            (*self.CAM, "pipeline", {"name": "hsv_detection",
                                     "settings": {"hue_range": [170, 10]}}),
            (*self.CAM, "pipeline", {"name": "object_detection",
                                     "settings": {"optimize": "rknn"}}),
            ("plugins", "trackers", {"path_planner": {"epsilon": 0.4}}),
            ("plugins", "trackers", {"object_tracker": {}}),
        ]
        for change in changes:
            with self.subTest(change=change):
                response = self.save(self.edited(*change))
                self.assertEqual(response.status_code, 200, response.json)
        saved = json.loads(self.path.read_text())
        self.assertEqual(saved["max_fps"], 30)

    def test_problem_already_in_the_config_does_not_block_other_edits(self):
        self.config.config["log_file"] = 7
        self.assertEqual(self.save(self.edited("max_fps", 30)).status_code, 200)
        self.assertEqual(self.save(self.edited("log_file", 8)).status_code, 400)

    def test_component_defaults_match_their_own_schemas(self):
        from iSpy.plugins._loader import load_plugins
        from iSpy.vision.Cameras import get_camera_classes
        from iSpy.vision.pipelines import get_pipeline_classes
        from iSpy.web.Backend.PluginStatus import (
            _ADDON_TYPES_FROM_PTYPE, _PLUGIN_ROOT, _TYPE_MAP,
        )

        def defaults(cls):
            return {k: d["default"] for k, d in cls.config_schema().items()
                    if "default" in d}

        cameras = {
            name: {"camera_type": name, **defaults(cls)}
            for name, cls in get_camera_classes().items()
        }
        cameras.update({
            name: {"pipeline": {"name": name, "settings": defaults(cls)}}
            for name, cls in get_pipeline_classes().items()
        })
        plugins = {
            addon_type: {
                name: defaults(cls)
                for name, cls in load_plugins(
                    _PLUGIN_ROOT / _TYPE_MAP[ptype][0], _TYPE_MAP[ptype][1]
                ).items()
            }
            for ptype, addon_type in _ADDON_TYPES_FROM_PTYPE.items()
        }
        data = {**self.config.default_config, "camera_configs": cameras, "plugins": plugins}
        self.assertEqual(config_problems(data, self.config.default_config), [])


if __name__ == "__main__":
    unittest.main()
