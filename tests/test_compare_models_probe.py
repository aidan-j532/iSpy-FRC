import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from iSpy.validations.tests import compare_models as cm
from iSpy.vision.genericYolo import Box, Results


def _boxes(*specs):
    """specs: (x1, y1, x2, y2, conf) tuples."""
    return Results([Box(spec[:4], conf=spec[4], cls_id=0) for spec in specs], (48, 64, 3))


class _FakeModel:
    def __init__(self, model_type, predict_fn):
        self.model_type = model_type
        self._predict_fn = predict_fn

    def predict(self, frame, orig_shape=None):
        return self._predict_fn(frame, orig_shape)

    def release(self):
        pass


class CompareModelsProbeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = contextlib.ExitStack()
        self.root = Path(self._tmp.enter_context(tempfile.TemporaryDirectory()))
        self.images_dir = self.root / "images"
        self.images_dir.mkdir()
        self.base_path = self.root / "base.pt"
        self.opt_path = self.root / "probe.engine"
        self.base_path.write_bytes(b"pt")
        self.opt_path.write_bytes(b"engine")

        # Map each image's frame content back to its file name.
        self._name_by_marker = {}
        self._frame_by_path = {}
        self._base_specs = {}
        self._opt_specs = {}
        self._unreadable = set()

        tmp_cv2 = self

        class _FakeCv2:
            @staticmethod
            def imread(path):
                key = str(path)
                if key in tmp_cv2._unreadable:
                    return None
                return tmp_cv2._frame_by_path.get(key)

        cv2_patch = mock.patch.object(cm, "cv2", _FakeCv2)
        self._tmp.enter_context(cv2_patch)

    def tearDown(self):
        self._tmp.close()

    def _add_image(self, name, base=None, opt=None, readable=True):
        path = self.images_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"img")
        marker = len(self._name_by_marker) + 1
        self._name_by_marker[marker] = name
        key = str(path)
        if readable:
            self._frame_by_path[key] = np.full((4, 4, 3), marker, dtype=np.uint8)
        else:
            self._unreadable.add(key)
        self._base_specs[name] = list(base or [])
        self._opt_specs[name] = list(opt or [])
        return path

    def _name_for(self, frame):
        return self._name_by_marker[int(frame[0, 0, 0])]

    def _install_models(self):
        def base_predict(frame, orig_shape):
            return _boxes(*self._base_specs[self._name_for(frame)])

        def opt_predict(frame, orig_shape):
            return _boxes(*self._opt_specs[self._name_for(frame)])

        base_model = _FakeModel("yolo", base_predict)
        opt_model = _FakeModel("engine", opt_predict)

        def factory(config, core_mask=None):
            if Path(config["file_path"]).name == "base.pt":
                return base_model
            return opt_model

        self._models = {"base": base_model, "opt": opt_model}
        return mock.patch.object(cm, "GenericYolo", side_effect=factory)

    def _run(self, selected, fallback=None):
        with self._install_models():
            with contextlib.redirect_stdout(io.StringIO()):
                return cm.run_comparison(
                    str(self.base_path),
                    str(self.opt_path),
                    selected,
                    core_mask=None,
                    speed_duration=0.0,
                    iou_thresh=0.5,
                    validation_probe=True,
                    fallback_images=fallback,
                )

    def test_degenerate_sample_expands_until_base_detects(self):
        a = self._add_image("a.jpg")
        b = self._add_image("b.jpg")
        bad = self._add_image("bad.jpg", readable=False)
        c = self._add_image("c.jpg")
        d = self._add_image(
            "d.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.88)],
        )
        e = self._add_image("e.jpg")
        f = self._add_image(
            "f.jpg",
            base=[(2, 2, 22, 22, 0.8)],
            opt=[(2, 2, 22, 22, 0.79)],
        )
        g = self._add_image(
            "g.jpg",
            base=[(3, 3, 24, 24, 0.7)],
            opt=[(3, 3, 24, 24, 0.70)],
        )

        results = self._run([a, b], fallback=[bad, c, d, e, f, g])

        names = [row["image"] for row in results.per_image]
        # The two background images stay in the comparison as negatives; the
        # scan adds images with base detections until it matches sample size (2).
        self.assertEqual(names, ["a.jpg", "b.jpg", "d.jpg", "f.jpg"])
        self.assertNotIn("g.jpg", names)
        self.assertEqual(results.aggregate["total_base_boxes"], 2)
        self.assertEqual(results.aggregate["total_matched"], 2)
        self.assertEqual(results.aggregate["f1"], 1.0)
        self.assertEqual(results.overall_verdict, "READY")

    def test_near_empty_sample_expands_even_with_one_base_detection(self):
        a = self._add_image(
            "a.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.88)],
        )
        b = self._add_image("b.jpg")
        c = self._add_image(
            "c.jpg",
            base=[(2, 2, 22, 22, 0.8)],
            opt=[(2, 2, 22, 22, 0.79)],
        )
        d = self._add_image(
            "d.jpg",
            base=[(3, 3, 24, 24, 0.7)],
            opt=[(3, 3, 24, 24, 0.70)],
        )

        results = self._run([a, b], fallback=[c, d])

        # One base box across two sampled images (below one per image) is
        # near-empty, so the scan adds up to len(loaded)=2 detected images.
        self.assertEqual(
            [row["image"] for row in results.per_image],
            ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
        )
        self.assertEqual(results.aggregate["total_base_boxes"], 3)
        self.assertEqual(results.aggregate["total_matched"], 3)
        self.assertEqual(results.overall_verdict, "READY")

    def test_non_degenerate_sample_does_not_scan_fallback(self):
        a = self._add_image(
            "a.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.9)],
        )
        d = self._add_image(
            "d.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.9)],
        )

        results = self._run([a], fallback=[d])

        names = [row["image"] for row in results.per_image]
        self.assertEqual(names, ["a.jpg"])

    def test_background_false_positives_are_counted_when_expanding(self):
        a = self._add_image("a.jpg", opt=[(5, 5, 25, 25, 0.3)])
        b = self._add_image(
            "b.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.9)],
        )

        results = self._run([a], fallback=[b])

        self.assertEqual(
            [row["image"] for row in results.per_image], ["a.jpg", "b.jpg"]
        )
        self.assertEqual(results.aggregate["total_optimized_boxes"], 2)
        self.assertEqual(results.aggregate["false_positives"], 1)
        self.assertLess(results.aggregate["f1"], 1.0)

    def test_no_base_detections_anywhere_is_not_reported_ready(self):
        a = self._add_image("a.jpg")
        b = self._add_image("b.jpg")

        results = self._run([a], fallback=[b])

        self.assertEqual(results.aggregate["total_base_boxes"], 0)
        self.assertEqual(results.overall_verdict, "REVIEW RECOMMENDED")
        self.assertTrue(
            any("no detections" in reason for reason in results.verdict_reasons)
        )

    def test_optimized_false_positives_without_base_detections_not_ready(self):
        a = self._add_image("a.jpg", opt=[(5, 5, 25, 25, 0.4)])
        b = self._add_image("b.jpg")

        results = self._run([a], fallback=[b])

        self.assertEqual(results.aggregate["total_base_boxes"], 0)
        self.assertEqual(results.aggregate["false_positives"], 1)
        self.assertEqual(results.overall_verdict, "NOT READY")
        self.assertTrue(
            any("no detections" in reason for reason in results.verdict_reasons)
        )

    def test_compare_models_wires_fallback_images_from_directory(self):
        a = self._add_image("a.jpg")
        b = self._add_image(
            "b.jpg",
            base=[(1, 1, 20, 20, 0.9)],
            opt=[(1, 1, 20, 20, 0.9)],
        )
        out = self.root / "report.json"

        with self._install_models():
            with mock.patch.object(
                cm, "_find_test_images", return_value=[a]
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    results = cm.compare_models(
                        str(self.base_path),
                        str(self.opt_path),
                        self.images_dir,
                        num_images=1,
                        output=out,
                        quiet=True,
                        validation_probe=True,
                    )

        self.assertIsNotNone(results)
        self.assertEqual(
            [row["image"] for row in results.per_image], ["a.jpg", "b.jpg"]
        )
        report = json.loads(out.read_text())
        self.assertEqual(
            [row["image"] for row in report["models"][0]["per_image"]],
            ["a.jpg", "b.jpg"],
        )

    def test_collect_images_sorted_and_case_insensitive(self):
        self._add_image("b.JPG")
        self._add_image("a.jpg")
        self._add_image("sub/c.PNG")
        self._add_image("d.txt")

        collected = cm._collect_images(self.images_dir)

        self.assertEqual(
            [p.relative_to(self.images_dir).as_posix() for p in collected],
            ["a.jpg", "b.JPG", "sub/c.PNG"],
        )


if __name__ == "__main__":
    unittest.main()
