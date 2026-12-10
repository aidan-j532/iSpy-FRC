import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import flask
import numpy as np

from iSpy.config.iSpyConfig import iSpyConfig
from iSpy.vision.metadata import metadata_path_for, read_metadata
from iSpy.web.modules import cameras
from iSpy.web.modules.cameras import CamerasModule
from iSpy.web.modules.models import ModelsModule


class ModelMetadataRouteTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ispy_models_meta_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pytorch_dir = self.tmp / "pytorch"
        self.pytorch_dir.mkdir(parents=True, exist_ok=True)
        cfg = iSpyConfig(file_path=str(self.tmp / "config.json"))
        cfg.config["app_mode"] = False
        self.app = flask.Flask(__name__)
        self.mod = ModelsModule({"config": cfg})
        self.mod.pytorch_dir = self.pytorch_dir
        self.mod.register_routes(self.app)
        self.client = self.app.test_client()

    def _model(self, name: str) -> Path:
        path = self.pytorch_dir / name
        path.write_bytes(b"not-a-real-model")
        return path

    def test_list_and_detail_report_metadata_sidecar(self):
        with_meta = self._model("with_meta.pt")
        metadata_path_for(with_meta).write_text(
            "task: detect\nnc: 2\ninput_size: [640, 640]\n",
            encoding="utf-8",
        )
        self._model("without_meta.pt")

        payload = self.client.get("/api/models").get_json()
        by_name = {m["name"]: m for m in payload["models"]}
        self.assertTrue(by_name["with_meta.pt"]["has_metadata"])
        self.assertEqual(
            by_name["with_meta.pt"]["metadata_name"],
            "with_meta_metadata.yaml",
        )
        self.assertFalse(by_name["without_meta.pt"]["has_metadata"])
        self.assertIsNone(by_name["without_meta.pt"]["metadata_name"])

        detail = self.client.get("/api/models/with_meta.pt").get_json()
        self.assertTrue(detail["has_metadata"])
        self.assertEqual(detail["metadata_name"], "with_meta_metadata.yaml")

    def test_list_generates_and_writes_metadata_for_each_model(self):
        first = self._model("first.pt")
        second = self._model("second.pt")
        generated = {
            "task": "detect",
            "nc": 2,
            "names": {0: "alpha", 1: "beta"},
            "input_size": [640, 640],
        }

        with mock.patch(
            "iSpy.web.modules.models.metadata_from_pt", return_value=generated
        ) as generate:
            payload = self.client.get("/api/models").get_json()

        self.assertEqual(generate.call_count, 2)
        for model in (first, second):
            sidecar = metadata_path_for(model)
            self.assertTrue(sidecar.exists())
            self.assertEqual(read_metadata(model), generated)
        self.assertTrue(all(item["has_metadata"] for item in payload["models"]))

    def test_metadata_route_serves_raw_sidecar(self):
        model = self._model("with_meta.pt")
        text = "task: pose\nnc: 1\ninput_size: [320, 320]\n"
        metadata_path_for(model).write_text(text, encoding="utf-8")

        response = self.client.get("/api/models/with_meta.pt/metadata")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/plain", response.content_type)
        self.assertEqual(response.get_data(as_text=True), text)

    def test_metadata_route_reports_failure_when_generation_fails(self):
        self._model("without_meta.pt")
        with mock.patch(
            "iSpy.web.modules.models.metadata_from_pt",
            side_effect=RuntimeError("unsupported checkpoint"),
        ):
            response = self.client.get("/api/models/without_meta.pt/metadata")
        self.assertEqual(response.status_code, 422)
        self.assertIn("Could not generate metadata", response.get_json()["error"])

    def test_null_sidecar_is_healed_from_the_model(self):
        model = self._model("heal.pt")
        sidecar = metadata_path_for(model)
        sidecar.write_text("null\n...\n", encoding="utf-8")
        generated = {
            "task": "detect",
            "nc": 3,
            "names": {0: "alpha", 1: "beta", 2: "gamma"},
            "input_size": [640, 640],
        }

        with mock.patch(
            "iSpy.web.modules.models.metadata_from_pt", return_value=generated
        ):
            payload = self.client.get("/api/models").get_json()
            detail = self.client.get("/api/models/heal.pt").get_json()
            response = self.client.get("/api/models/heal.pt/metadata")

        item = {m["name"]: m for m in payload["models"]}["heal.pt"]
        self.assertTrue(item["has_metadata"])
        self.assertEqual(item["task"], "detect")
        self.assertEqual(item["nc"], 3)
        self.assertTrue(detail["has_metadata"])
        self.assertEqual(detail["task"], "detect")
        self.assertEqual(response.status_code, 200)
        body = response.get_data(as_text=True)
        self.assertIn("task: detect", body)
        self.assertNotIn("null", body)
        self.assertNotIn("null", sidecar.read_text(encoding="utf-8"))

    def test_null_sidecar_is_never_served_when_healing_fails(self):
        model = self._model("broken.pt")
        metadata_path_for(model).write_text("null\n...\n", encoding="utf-8")

        with mock.patch(
            "iSpy.web.modules.models.metadata_from_pt",
            side_effect=RuntimeError("metadata unavailable"),
        ):
            payload = self.client.get("/api/models").get_json()
            response = self.client.get("/api/models/broken.pt/metadata")

        item = {m["name"]: m for m in payload["models"]}["broken.pt"]
        self.assertFalse(item["has_metadata"])
        self.assertIsNone(item["metadata_name"])
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("null", response.get_data(as_text=True))

    def test_metadata_route_generates_a_missing_sidecar(self):
        model = self._model("missing.pt")
        generated = {
            "task": "pose",
            "nc": 1,
            "names": {0: "person"},
            "input_size": [320, 320],
        }

        with mock.patch(
            "iSpy.web.modules.models.metadata_from_pt", return_value=generated
        ):
            response = self.client.get("/api/models/missing.pt/metadata")

        self.assertEqual(response.status_code, 200)
        self.assertIn("task: pose", response.get_data(as_text=True))
        self.assertTrue(metadata_path_for(model).exists())


class _FakeCamera:
    def __init__(self, raw_frame):
        self.source = "0"
        self.config = {"name": "Front"}
        self._raw = raw_frame

    def get_raw_frame(self):
        return self._raw.copy()

    def get_frame(self):
        return np.full_like(self._raw, 255)


class CameraSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ispy_cam_features_"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        cfg = iSpyConfig(file_path=str(self.tmp / "config.json"))
        cfg.config["camera_configs"] = {
            "Front": {
                "name": "Front",
                "source": "0",
            }
        }
        self.raw = np.zeros((48, 64, 3), dtype=np.uint8)
        self.raw[8:24, 8:24] = 255
        self.module = CamerasModule({"config": cfg, "cameras": []})
        self.module.live_cameras = {"Front": _FakeCamera(self.raw)}
        self.app = flask.Flask(__name__)
        self.module.register_routes(self.app)
        self.client = self.app.test_client()

    def test_snapshot_writes_raw_frame_to_saved_images(self):
        with mock.patch.object(cameras.Path, "cwd", return_value=self.tmp):
            response = self.client.post("/api/cameras/Front/snapshot")
        self.assertEqual(response.status_code, 200, response.get_json())
        payload = response.get_json()
        self.assertTrue(payload["success"])
        self.assertEqual(payload["width"], 64)
        self.assertEqual(payload["height"], 48)

        saved_dir = self.tmp / "Outputs" / "SavedImages"
        files = sorted(saved_dir.glob("Front_*.jpg"))
        self.assertEqual(len(files), 1)
        saved = cv2.imread(str(files[0]))
        self.assertIsNotNone(saved)
        self.assertEqual(saved.shape, self.raw.shape)
        # The fake camera's annotated frame is pure white; a raw snapshot must
        # still be mostly black with only the marker square bright.
        self.assertLess(float(saved.mean()), 30.0)

    def test_snapshot_download_mode_returns_jpeg_attachment(self):
        with mock.patch.object(cameras.Path, "cwd", return_value=self.tmp):
            response = self.client.post("/api/cameras/Front/snapshot?download=1")
        self.assertEqual(response.status_code, 200)
        self.assertIn("image/jpeg", response.content_type)
        self.assertIn("attachment", response.headers["Content-Disposition"])
        filename = response.headers["X-Snapshot-Filename"]
        self.assertTrue(filename.startswith("Front_"))
        self.assertGreater(len(response.get_data()), 0)

        # The canonical copy under SavedImages is still written.
        saved_dir = self.tmp / "Outputs" / "SavedImages"
        self.assertEqual(len(list(saved_dir.glob("Front_*.jpg"))), 1)
        self.assertTrue((saved_dir / filename).exists())

    def test_snapshot_does_not_require_calibration_ready(self):
        with mock.patch.object(cameras.Path, "cwd", return_value=self.tmp):
            response = self.client.post("/api/cameras/Front/snapshot")
        self.assertEqual(response.status_code, 200, response.get_json())
        self.assertTrue(response.get_json()["success"])

    def test_discovered_camera_preview_streams_raw_frames_without_pipeline(self):
        self.module.context["config"].config["camera_configs"] = {}
        self.module._probe_devices = mock.Mock(
            return_value=[
                {"path": 0, "device_id": "usb-camera-1", "name": "USB Camera"}
            ]
        )
        preview_camera = mock.Mock()
        preview_camera.is_ready.return_value = (True, "ready")
        preview_camera.get_raw_frame.return_value = self.raw

        with mock.patch.object(
            cameras, "OpenCVCamera", return_value=preview_camera
        ) as open_camera:
            response = self.client.get(
                "/api/cameras/preview?source=0&device_id=usb-camera-1",
                buffered=False,
            )
            frame = next(response.response)
            response.close()

        self.assertIn(b"Content-Type: image/jpeg", frame)
        open_camera.assert_called_once_with(
            {"source": 0, "capture_fps": 15, "fps_cap": 15},
            input_size=(640, 480),
        )
        preview_camera.destroy.assert_called_once()

    def test_discovered_camera_preview_rejects_configured_camera(self):
        self.module._probe_devices = mock.Mock(
            return_value=[
                {"path": 0, "device_id": "usb-camera-1", "name": "USB Camera"}
            ]
        )

        with mock.patch.object(cameras, "OpenCVCamera") as open_camera:
            response = self.client.get(
                "/api/cameras/preview?source=0&device_id=usb-camera-1"
            )

        self.assertEqual(response.status_code, 409)
        open_camera.assert_not_called()

    def test_discovered_camera_preview_rejects_unknown_source(self):
        self.module._probe_devices = mock.Mock(return_value=[])

        with mock.patch.object(cameras, "OpenCVCamera") as open_camera:
            response = self.client.get("/api/cameras/preview?source=other")

        self.assertEqual(response.status_code, 404)
        open_camera.assert_not_called()


if __name__ == "__main__":
    unittest.main()
