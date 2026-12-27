"""Tests for ROI frame processing, metadata-driven input size, and engine batching.

Covers:
- ROICrop frame processor: cropping, clamping, offsets, no-op defaults.
- CameraBase.get_processed_frame(): passthrough, processor application,
  offset accumulation.
- ObjectDetectionPipeline._map_results_to_full_frame(): detection
  coordinates mapped from a cropped frame back onto the full frame.
- fill_missing_config(): the model sidecar's input_size is authoritative.
- GenericYolo batching: engine max-batch resolution and stacked batched
  inference (no CUDA required - stubs the launch/fetch stages).
"""

import logging
import threading
import time
import unittest
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from iSpy.plugins.bases import FrameProcessorBase
from iSpy.plugins.frame_processors.BuiltIn.ROICrop import ROICrop
from iSpy.vision.Cameras.base import CameraBase
from iSpy.vision.genericYolo import Box, GenericYolo, Results
from iSpy.vision.ModelInspector import fill_missing_config
from iSpy.vision.pipelines.object_detection import ObjectDetectionPipeline


def _make_camera(frame=None, processors=None):
    """Build a minimal CameraBase without touching hardware or threads."""
    camera = CameraBase.__new__(CameraBase)
    camera.logger = logging.getLogger("test")
    camera.is_image = False
    camera._connected = True
    camera.frame_lock = threading.Lock()
    if frame is None:
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
    camera.frame = frame
    camera.frame_timestamp = 123.0
    camera.image = None
    camera._frame_processors = list(processors or [])
    return camera


class ROICropTests(unittest.TestCase):
    def _crop(self, **settings):
        return ROICrop({"config": settings})

    def test_pixel_crop_shape_and_offset(self):
        roi = self._crop(x=100, y=50, width=200, height=100)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = roi.process(frame.copy())
        self.assertEqual(out.shape, (100, 200, 3))
        self.assertEqual(roi.get_frame_offset(), (100, 50))

    def test_fraction_crop(self):
        roi = self._crop(x=0.25, y=0.25, width=0.5, height=0.5)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = roi.process(frame.copy())
        self.assertEqual(out.shape, (240, 320, 3))
        self.assertEqual(roi.get_frame_offset(), (160, 120))

    def test_crop_clamps_to_frame(self):
        roi = self._crop(x=600, y=400, width=500, height=500)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = roi.process(frame.copy())
        self.assertEqual(out.shape, (80, 40, 3))
        self.assertEqual(roi.get_frame_offset(), (600, 400))

    def test_default_full_frame_is_noop(self):
        roi = self._crop()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = roi.process(frame.copy())
        self.assertEqual(out.shape, (480, 640, 3))
        self.assertEqual(roi.get_frame_offset(), (0, 0))

    def test_offset_resets_when_frame_skipped(self):
        roi = self._crop(x=10, y=10, width=100, height=100)
        roi.process(np.zeros((480, 640, 3), dtype=np.uint8))
        self.assertEqual(roi.get_frame_offset(), (10, 10))
        roi.process(None)
        self.assertEqual(roi.get_frame_offset(), (0, 0))

    def test_schema_defaults_are_safe(self):
        schema = ROICrop.config_schema()
        self.assertEqual(schema["x"]["default"], 0.0)
        self.assertEqual(schema["width"]["default"], 1.0)

    def test_base_class_offset_defaults_to_zero(self):
        base = FrameProcessorBase({})
        self.assertEqual(base.get_frame_offset(), (0, 0))


class GetProcessedFrameTests(unittest.TestCase):
    def test_no_processors_passes_frame_through(self):
        camera = _make_camera()
        frame, ts, offset, full_shape = camera.get_processed_frame()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(ts, 123.0)
        self.assertEqual(offset, (0, 0))
        self.assertEqual(full_shape, (480, 640, 3))

    def test_processors_applied_with_offset(self):
        roi = ROICrop({"config": {"x": 0.5, "y": 0.5, "width": 0.5, "height": 0.5}})
        camera = _make_camera(processors=[roi])
        frame, ts, offset, full_shape = camera.get_processed_frame()
        self.assertEqual(frame.shape, (240, 320, 3))
        self.assertEqual(offset, (320, 240))
        self.assertEqual(full_shape, (480, 640, 3))

    def test_chained_offsets_accumulate(self):
        inner = ROICrop({"config": {"x": 100, "y": 100, "width": 200, "height": 200}})
        outer = ROICrop({"config": {"x": 50, "y": 25, "width": 100, "height": 100}})
        camera = _make_camera(processors=[inner, outer])
        frame, _ts, offset, full_shape = camera.get_processed_frame()
        self.assertEqual(offset, (150, 125))
        self.assertEqual(full_shape, (480, 640, 3))
        self.assertEqual(frame.shape, (100, 100, 3))

    def test_processor_error_keeps_last_good_frame(self):
        class Exploding(FrameProcessorBase):
            def process(self, frame):
                raise RuntimeError("boom")

        camera = _make_camera(processors=[Exploding({})])
        frame, _ts, offset, _full = camera.get_processed_frame()
        self.assertEqual(frame.shape, (480, 640, 3))
        self.assertEqual(offset, (0, 0))

    def test_get_frame_delegates_to_processed_frame(self):
        camera = _make_camera()
        self.assertEqual(camera.get_frame().shape, (480, 640, 3))


class MapResultsToFullFrameTests(unittest.TestCase):
    def _pipeline(self):
        return ObjectDetectionPipeline.__new__(ObjectDetectionPipeline)

    def test_boxes_shifted_and_shape_restored(self):
        pipeline = self._pipeline()
        results = Results(
            [Box([10.0, 20.0, 30.0, 40.0], 0.9, 0)],
            (240, 320),  # cropped shape
        )
        pipeline._map_results_to_full_frame(results, (320, 240), (480, 640, 3))
        self.assertEqual(results.boxes[0].xyxy, [330.0, 260.0, 350.0, 280.0])
        self.assertEqual(results.orig_shape, (480, 640, 3))

    def test_keypoints_shifted(self):
        pipeline = self._pipeline()
        kpts = np.array([[1.0, 2.0, 0.9], [3.0, 4.0, 0.8]])
        results = Results([], (240, 320), [kpts])
        pipeline._map_results_to_full_frame(results, (100, 50), (480, 640, 3))
        self.assertEqual(kpts[0][0], 101.0)
        self.assertEqual(kpts[0][1], 52.0)
        self.assertEqual(kpts[1][0], 103.0)
        self.assertEqual(kpts[1][1], 54.0)

    def test_zero_offset_is_noop(self):
        pipeline = self._pipeline()
        results = Results([Box([1.0, 2.0, 3.0, 4.0], 0.9, 0)], (480, 640, 3))
        pipeline._map_results_to_full_frame(results, (0, 0), (480, 640, 3))
        self.assertEqual(results.boxes[0].xyxy, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(results.orig_shape, (480, 640, 3))


class MetadataInputSizeTests(unittest.TestCase):
    """Phase 1: the model sidecar is the source of truth for input size."""

    def _write_model_with_sidecar(self, tmp, input_size):
        model_path = Path(tmp) / "fake_model.engine"
        model_path.write_bytes(b"\x00" * 4096)
        sidecar = Path(tmp) / "fake_model_metadata.yaml"
        sidecar.write_text(
            "task: detect\n"
            "nc: 1\n"
            f"input_size: [{input_size[0]}, {input_size[1]}]\n"
        )
        return model_path

    def test_sidecar_input_size_fills_config(self):
        with TemporaryDirectory() as tmp:
            model_path = self._write_model_with_sidecar(tmp, (416, 416))
            filled = fill_missing_config({"file_path": str(model_path)})
            self.assertEqual(filled["input_size"], [416, 416])

    def test_sidecar_input_size_overrides_config(self):
        with TemporaryDirectory() as tmp:
            model_path = self._write_model_with_sidecar(tmp, (416, 416))
            filled = fill_missing_config(
                {
                    "file_path": str(model_path),
                    "input_size": [1280, 1280],  # wrong value in user config
                }
            )
            self.assertEqual(filled["input_size"], [416, 416])


class MetadataAuthorityTests(unittest.TestCase):
    """Phase 1: model sidecar task/kpt_shape are authoritative over user config."""

    def _write_pose_model_with_sidecar(self, tmp, task, kpt_shape=None):
        model_path = Path(tmp) / "fake_pose_model.engine"
        model_path.write_bytes(b"\x00" * 4096)
        lines = [f"task: {task}", "nc: 1", "input_size: [640, 640]"]
        if kpt_shape is not None:
            lines.append(f"kpt_shape: [{kpt_shape[0]}, {kpt_shape[1]}]")
        sidecar = Path(tmp) / "fake_pose_model_metadata.yaml"
        sidecar.write_text("\n".join(lines))
        return model_path

    def test_sidecar_task_overrides_config(self):
        with TemporaryDirectory() as tmp:
            model_path = self._write_pose_model_with_sidecar(tmp, "pose")
            filled = fill_missing_config(
                {
                    "file_path": str(model_path),
                    "task": "detect",  # wrong value in user config
                }
            )
            self.assertEqual(filled["task"], "pose")

    def test_sidecar_kpt_shape_overrides_config(self):
        with TemporaryDirectory() as tmp:
            model_path = self._write_pose_model_with_sidecar(tmp, "pose", (17, 3))
            filled = fill_missing_config(
                {
                    "file_path": str(model_path),
                    "task": "pose",
                    "output": {
                        "num_keypoints": 5,  # wrong user value
                        "keypoint_dims": 2,  # wrong user value
                    },
                }
            )
            self.assertEqual(filled["output"]["num_keypoints"], 17)
            self.assertEqual(filled["output"]["keypoint_dims"], 3)

    def test_detect_model_does_not_get_kpt_fields_forced(self):
        with TemporaryDirectory() as tmp:
            model_path = self._write_pose_model_with_sidecar(tmp, "detect")
            filled = fill_missing_config(
                {"file_path": str(model_path), "task": "detect"}
            )
            out = filled.get("output", {})
            self.assertNotIn("num_keypoints", out)
            self.assertNotIn("keypoint_dims", out)


class _FakeProfileEngine:
    """Minimal TensorRT engine double for dynamic-profile resolution."""

    num_optimization_profiles = 1

    def get_tensor_profile_shape(self, name, profile):
        return ((1, 3, 640, 640), (2, 3, 640, 640), (8, 3, 640, 640))


class EngineMaxBatchTests(unittest.TestCase):
    def _model(self, input_shape, input_names=None):
        model = GenericYolo.__new__(GenericYolo)
        model._engine_input_shape = input_shape
        model._engine_input_names = input_names or ["images"]
        return model

    def test_static_batch_dimension(self):
        model = self._model((4, 3, 640, 640))
        self.assertEqual(model._resolve_engine_max_batch(None), 4)

    def test_fixed_batch_one(self):
        model = self._model((1, 3, 640, 640))
        self.assertEqual(model._resolve_engine_max_batch(None), 1)

    def test_dynamic_batch_reads_profile_max(self):
        model = self._model((-1, 3, 640, 640))
        self.assertEqual(model._resolve_engine_max_batch(_FakeProfileEngine()), 8)

    def test_unknown_shape_defaults_to_one(self):
        model = self._model(None)
        self.assertEqual(model._resolve_engine_max_batch(None), 1)


class EngineBatchInferTests(unittest.TestCase):
    def _model(self, max_batch):
        model = GenericYolo.__new__(GenericYolo)
        model.model_type = "engine"
        model.max_batch_size = max_batch
        return model

    def test_batched_launch_stacks_and_demuxes(self):
        model = self._model(max_batch=4)
        launched = []

        def stage_async(batched):
            launched.append(np.asarray(batched))
            return 7

        def fetch(seq):
            self.assertEqual(seq, 7)
            return [np.zeros((4, 1000, 6), dtype=np.float32)]

        postprocessed = []

        def postprocess(outputs, orig_shape):
            postprocessed.append((np.asarray(outputs[0]).shape, tuple(orig_shape)))
            return Results([], orig_shape)

        model._engine_stage_async = stage_async
        model._engine_fetch = fetch
        model.postprocess = postprocess

        tensors = [
            np.zeros((1, 3, 640, 640), dtype=np.float32) for _ in range(4)
        ]
        shapes = [(480, 640, 3)] * 4
        results = model._infer_engine_batch(tensors, shapes)

        self.assertEqual(len(results), 4)
        self.assertEqual(launched[0].shape, (4, 3, 640, 640))
        self.assertEqual(len(postprocessed), 4)
        for out_shape, orig_shape in postprocessed:
            self.assertEqual(out_shape, (1, 1000, 6))
            self.assertEqual(orig_shape, (480, 640, 3))

    def test_oversized_batch_falls_back_per_frame(self):
        model = self._model(max_batch=2)
        calls = []
        model._infer_engine = lambda p, s: calls.append(1) or Results([], s)
        tensors = [np.zeros((1, 3, 640, 640), dtype=np.float32) for _ in range(3)]
        results = model._infer_engine_batch(tensors, [(100, 100, 3)] * 3)
        self.assertEqual(len(results), 3)
        self.assertEqual(len(calls), 3)

    def test_single_frame_falls_back(self):
        model = self._model(max_batch=4)
        model._infer_engine = lambda p, s: Results([], s)
        results = model._infer_engine_batch(
            [np.zeros((1, 3, 640, 640), dtype=np.float32)], [(100, 100, 3)]
        )
        self.assertEqual(len(results), 1)

    def test_bad_output_shape_raises(self):
        model = self._model(max_batch=4)
        model._engine_stage_async = lambda batched: 0
        model._engine_fetch = lambda seq: [np.zeros((2, 1000, 6))]
        with self.assertRaises(RuntimeError):
            model._infer_engine_batch(
                [np.zeros((1, 3, 640, 640), dtype=np.float32) for _ in range(4)],
                [(100, 100, 3)] * 4,
            )


class _FakeTimingEvent:
    """CUDA-event double: query() is done and elapsed_time() is fixed."""

    def __init__(self, elapsed_ms):
        self._elapsed_ms = elapsed_ms

    def query(self):
        return True

    def elapsed_time(self, other):
        return self._elapsed_ms


class _FakeBuffer:
    def __init__(self, array):
        self._array = array

    def cpu(self):
        return self

    def numpy(self):
        return self._array


class EngineKernelTimingTests(unittest.TestCase):
    """True kernel timing: _engine_fetch records the GPU duration, and metrics
    prefer it over wall-clock so 'dev cap' stops swinging with thread
    scheduling and camera idle gaps."""

    def _model_with_pending(self, kernel_ms):
        model = GenericYolo.__new__(GenericYolo)
        model._engine_async_lock = threading.Lock()
        # elapsed_time() is called on kernel_start, so the fake must carry
        # the duration on the start event.
        model._engine_async_pending = {
            0: (["out"], _FakeTimingEvent(0.0),
                _FakeTimingEvent(kernel_ms), _FakeTimingEvent(0.0))
        }
        model._engine_buffers = {"out": _FakeBuffer(np.zeros((1, 1000, 6)))}
        model._last_kernel_ms = None
        return model

    def test_fetch_records_true_kernel_ms(self):
        model = self._model_with_pending(kernel_ms=4.7)
        outputs = model._engine_fetch(0)
        self.assertEqual(len(outputs), 1)
        self.assertAlmostEqual(model._last_kernel_ms, 4.7)

    def test_fetch_without_timing_events_keeps_none(self):
        model = self._model_with_pending(kernel_ms=4.7)
        # Simulate elapsed_time raising (events without timing support).
        class Broken(_FakeTimingEvent):
            def elapsed_time(self, other):
                raise RuntimeError("timing unsupported")

        model._engine_async_pending[0] = (
            ["out"], _FakeTimingEvent(0.0), Broken(4.7), Broken(0.0)
        )
        model._engine_fetch(0)
        self.assertIsNone(model._last_kernel_ms)

    def test_device_stage_ms_prefers_kernel_time(self):
        model = self._model_with_pending(kernel_ms=4.7)
        model._last_kernel_ms = 4.7
        self.assertAlmostEqual(
            ObjectDetectionPipeline._device_stage_ms(model, wall_clock_ms=33.0),
            4.7,
        )

    def test_device_stage_ms_falls_back_to_wall_clock(self):
        model = self._model_with_pending(kernel_ms=4.7)
        model._last_kernel_ms = None
        self.assertAlmostEqual(
            ObjectDetectionPipeline._device_stage_ms(model, wall_clock_ms=33.0),
            33.0,
        )


class InferenceTimeSmoothingTests(unittest.TestCase):
    """get_inference_time_s averages recent device samples so DVFS-driven
    kernel-time variance (5-25ms on an idle Orin) doesn't jump the console."""

    def _pipeline(self, samples):
        pipeline = ObjectDetectionPipeline.__new__(ObjectDetectionPipeline)
        pipeline._metrics_lock = threading.Lock()
        pipeline._last_inference_ms = samples[-1]["device"]
        pipeline._timing_samples = deque(samples, maxlen=4096)
        pipeline._timing_samples_seen = len(samples)
        return pipeline

    def test_returns_rolling_mean_of_recent_samples(self):
        # 20 samples: first 8 are 5ms, last 12 are 25ms -> mean of the last
        # 12 samples is exactly 25ms even though the raw history mixes both.
        samples = [{"device": 5.0}] * 8 + [{"device": 25.0}] * 12
        pipeline = self._pipeline(samples)
        self.assertAlmostEqual(pipeline.get_inference_time_s(), 0.025)

    def test_uses_all_samples_when_fewer_than_window(self):
        samples = [{"device": 10.0}, {"device": 20.0}]
        pipeline = self._pipeline(samples)
        self.assertAlmostEqual(pipeline.get_inference_time_s(), 0.015)

    def test_none_when_no_inference_yet(self):
        pipeline = ObjectDetectionPipeline.__new__(ObjectDetectionPipeline)
        pipeline._metrics_lock = threading.Lock()
        pipeline._last_inference_ms = None
        pipeline._timing_samples = deque(maxlen=4096)
        pipeline._timing_samples_seen = 0
        self.assertIsNone(pipeline.get_inference_time_s())


class PipelineROITests(unittest.TestCase):
    """Pipeline-level ROI: ObjectDetectionPipeline.get_yolo_data() applies
    get_processed_frame() (ROI offset) then maps results back to the full
    camera frame so published coordinates and orig_shape are full-frame."""

    def _pipeline(self):
        pipeline = ObjectDetectionPipeline.__new__(ObjectDetectionPipeline)
        pipeline._cam_name = "test_cam"
        pipeline.logger = logging.getLogger("test")
        pipeline.stopped = False
        pipeline._pipeline_timeout = 0.05
        pipeline._metrics_lock = threading.Lock()
        pipeline._last_result = None
        pipeline._last_frame = None
        pipeline._use_pipeline = False
        pipeline._tpu_pipeline = False
        pipeline.inference_count = 0
        pipeline.detections_seen = 0
        pipeline._timing_samples = []
        pipeline._timing_samples_seen = 0
        pipeline._last_inference_ms = None
        pipeline._class_names = {0: "object"}
        pipeline._record_inference = lambda *args, **kwargs: None
        # Camera-like attributes used by inherited get_processed_frame().
        pipeline.is_image = False
        pipeline._connected = True
        pipeline.frame_lock = threading.Lock()
        pipeline.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        pipeline.frame_timestamp = 123.0
        pipeline.image = None
        pipeline._frame_processors = []
        # get_yolo_data() also reads these after prediction.
        pipeline.debug_mode = False
        pipeline.last_time = time.perf_counter()
        pipeline.gui_available = False
        pipeline.label_text_scale = 1.0
        # Camera delegates get_processed_frame to a _delegate CameraBase that
        # __new__ never constructs; bind it directly to this instance so the
        # pipeline's own frame/processor attributes are used.
        pipeline.get_processed_frame = CameraBase.get_processed_frame.__get__(
            pipeline
        )
        return pipeline

    def _fake_model(self, boxes):
        class FakeModel:
            model_type = "yolo"

            def predict(self, frame, orig_shape=None):
                return Results(boxes, tuple(frame.shape))

        return FakeModel()

    def test_get_yolo_data_maps_roi_results_to_full_frame(self):
        pipeline = self._pipeline()
        roi = ROICrop({"config": {"x": 100, "y": 50, "width": 200, "height": 100}})
        pipeline._frame_processors = [roi]

        # A detection in cropped-frame coords [10, 20, 30, 40] should map to
        # full-frame coords [110, 70, 130, 90] (offset +100, +50).
        pipeline.model = self._fake_model(
            [Box([10.0, 20.0, 30.0, 40.0], 0.9, 0)]
        )

        results, annotated_frame = pipeline.get_yolo_data()

        self.assertIsNotNone(results)
        self.assertIsNotNone(annotated_frame)
        # The displayed/annotated frame is the cropped (processed) frame.
        self.assertEqual(annotated_frame.shape, (100, 200, 3))
        # Published results are mapped back onto the full camera frame.
        self.assertEqual(results.boxes[0].xyxy, [110.0, 70.0, 130.0, 90.0])
        self.assertEqual(results.orig_shape, (480, 640, 3))
        self.assertEqual(roi.get_frame_offset(), (100, 50))

    def test_get_yolo_data_no_processor_keeps_full_frame_coords(self):
        pipeline = self._pipeline()
        pipeline.model = self._fake_model(
            [Box([100.0, 200.0, 300.0, 400.0], 0.8, 0)]
        )

        results, annotated_frame = pipeline.get_yolo_data()

        self.assertEqual(results.boxes[0].xyxy, [100.0, 200.0, 300.0, 400.0])
        self.assertEqual(results.orig_shape, (480, 640, 3))
        self.assertEqual(annotated_frame.shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
