import sys
import types
import unittest
from unittest import mock


class _FakeEngine:
    def __init__(self, names):
        self._names = list(names)
        self.num_io_tensors = len(self._names)

    def get_tensor_name(self, index):
        return self._names[index]


class _FakeContext:
    def __init__(self, fail_address_for=None, execute_ok=True):
        self.addresses = {}
        self._fail = fail_address_for or set()
        self._execute_ok = execute_ok
        self.executed = False

    def set_tensor_address(self, name, ptr):
        if name in self._fail:
            return False
        self.addresses[name] = ptr
        return True

    def execute_async_v3(self, stream_handle=None):
        self.executed = True
        return self._execute_ok


class BindTensorAddressTests(unittest.TestCase):
    # execute_async_v3 relies on set_tensor_address having bound every tensor;
    # forgetting one silently reads garbage, so these are the regression guard.

    def test_binds_every_tensor(self):
        from iSpy.vision.engine_utils import bind_tensor_addresses

        engine = _FakeEngine(["images", "output0"])
        context = _FakeContext()
        bind_tensor_addresses(context, engine, {"images": 111, "output0": 222})
        self.assertEqual(context.addresses, {"images": 111, "output0": 222})

    def test_missing_address_raises(self):
        from iSpy.vision.engine_utils import bind_tensor_addresses

        engine = _FakeEngine(["images", "output0"])
        with self.assertRaises(ValueError):
            bind_tensor_addresses(
                engine=engine, context=_FakeContext(), addresses={"images": 111}
            )

    def test_false_set_tensor_address_raises(self):
        from iSpy.vision.engine_utils import bind_tensor_addresses

        engine = _FakeEngine(["images", "output0"])
        context = _FakeContext(fail_address_for={"output0"})
        with self.assertRaises(RuntimeError):
            bind_tensor_addresses(
                context, engine, {"images": 111, "output0": 222}
            )


class ExecuteBoundAsyncTests(unittest.TestCase):
    def test_false_execute_raises(self):
        from iSpy.vision.engine_utils import execute_bound_async_v3

        with self.assertRaises(RuntimeError):
            execute_bound_async_v3(_FakeContext(execute_ok=False), 0)

    def test_true_execute_passes(self):
        from iSpy.vision.engine_utils import execute_bound_async_v3

        context = _FakeContext()
        execute_bound_async_v3(context, 0)
        self.assertTrue(context.executed)


class EngineIoNamesTests(unittest.TestCase):
    def test_splits_inputs_and_outputs(self):
        from iSpy.vision.engine_utils import engine_io_names

        mode = types.SimpleNamespace(INPUT="input", OUTPUT="output")
        engine = _FakeEngine(["images", "output0"])
        engine.get_tensor_mode = (
            lambda name: mode.INPUT if name == "images" else mode.OUTPUT
        )
        fake_trt = types.ModuleType("tensorrt")
        fake_trt.TensorIOMode = mode
        with mock.patch.dict(sys.modules, {"tensorrt": fake_trt}):
            inputs, outputs = engine_io_names(engine)
        self.assertEqual(inputs, ["images"])
        self.assertEqual(outputs, ["output0"])


class TpuSyncBlockingTests(unittest.TestCase):
    # torch_xla dispatch is async; without a blocking wait the benchmark times
    # dispatch overhead, not inference. verify _tpu_sync asks for wait=True.
    #
    # GenericYolo is imported once, OUTSIDE the torch_xla patch, so that
    # mock.patch.dict's sys.modules restore doesn't evict cv2/numpy (reloading
    # numpy's C extension twice in one process blows up).

    @classmethod
    def setUpClass(cls):
        from iSpy.vision.genericYolo import GenericYolo

        cls._GenericYolo = GenericYolo

    def _wrapper(self):
        wrapper = self._GenericYolo.__new__(self._GenericYolo)
        wrapper.logger = mock.Mock()
        return wrapper

    @staticmethod
    def _fake_xla(sync=None):
        fake_xla = types.ModuleType("torch_xla")
        if sync is not None:
            fake_xla.sync = sync
        fake_core = types.ModuleType("torch_xla.core")
        fake_xm = types.ModuleType("torch_xla.core.xla_model")
        fake_core.xla_model = fake_xm
        return {
            "torch_xla": fake_xla,
            "torch_xla.core": fake_core,
            "torch_xla.core.xla_model": fake_xm,
        }, fake_xm

    def test_sync_called_with_wait_true(self):
        calls = {}

        def fake_sync(wait=True):
            calls["wait"] = wait

        mods, _ = self._fake_xla(sync=fake_sync)
        with mock.patch.dict(sys.modules, mods):
            self._wrapper()._tpu_sync()
        self.assertTrue(calls.get("wait"))

    def test_legacy_sync_without_wait_kwarg_falls_back(self):
        # old torch_xla.sync() takes no wait kwarg but still blocks
        calls = {"n": 0}

        def old_sync():
            calls["n"] += 1

        mods, _ = self._fake_xla(sync=old_sync)
        with mock.patch.dict(sys.modules, mods):
            self._wrapper()._tpu_sync()
        self.assertEqual(calls["n"], 1)

    def test_legacy_mark_step_materializes_output(self):
        # without torch_xla.sync, mark_step does not block - we force a read
        marked = {}

        def mark_step():
            marked["stepped"] = True

        mods, fake_xm = self._fake_xla(sync=None)
        fake_xm.mark_step = mark_step
        output = mock.Mock()
        with mock.patch.dict(sys.modules, mods):
            self._wrapper()._tpu_sync(output=output)
        self.assertTrue(marked.get("stepped"))
        output.cpu.assert_called_once()


class OrtGpuProviderTests(unittest.TestCase):
    def _provider(self, available):
        import iSpy.validations.benchmarking as bench

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: available
        with mock.patch.dict(sys.modules, {"onnxruntime": fake_ort}):
            return bench._ort_gpu_provider()

    def test_cuda_provider_detected(self):
        self.assertEqual(
            self._provider(["CPUExecutionProvider", "CUDAExecutionProvider"]),
            "CUDAExecutionProvider",
        )

    def test_cpu_only_returns_none(self):
        self.assertIsNone(self._provider(["CPUExecutionProvider"]))

    def test_missing_ort_returns_none(self):
        import iSpy.validations.benchmarking as bench

        with mock.patch.dict(sys.modules, {"onnxruntime": None}):
            self.assertIsNone(bench._ort_gpu_provider())


class DetectTestPlanOnnxLabelTests(unittest.TestCase):
    def _detect(self, ort_provider):
        import iSpy.validations.benchmarking as bench

        with mock.patch.object(bench, "has_rockchip_npu", return_value=False), \
            mock.patch.object(bench, "has_tpu", return_value=False), \
            mock.patch.object(bench, "has_nvidia", return_value=True), \
            mock.patch.object(bench, "has_tensorrt", return_value=False), \
            mock.patch.object(bench, "_has_openvino", return_value=False), \
            mock.patch.object(bench, "has_arm", return_value=False), \
            mock.patch.object(bench, "has_edge_tpu", return_value=False), \
            mock.patch.object(bench, "_cuda_devices", return_value=[(0, "GPU0")]), \
            mock.patch.object(bench, "_ort_gpu_provider", return_value=ort_provider):
            return bench.detect_test_plan()

    def test_onnx_skipped_without_gpu_provider(self):
        plan = self._detect(None)
        self.assertIn("pt_gpu0", plan)
        self.assertNotIn("onnx_gpu0", plan)

    def test_onnx_labelled_with_gpu_provider(self):
        plan = self._detect("CUDAExecutionProvider")
        self.assertIn("onnx_gpu0", plan)
        self.assertEqual(plan["onnx_gpu0"][2][0][1], "ONNX-GPU0")


class RecommendedBackendLabelTests(unittest.TestCase):
    def _plan(self, ort_provider):
        import iSpy.validations.benchmarking as bench

        with mock.patch.object(
            bench, "_recommended_backend_plan", wraps=bench._recommended_backend_plan
        ), mock.patch(
            "iSpy.config.AutoOpt.recommend_format", return_value="onnx"
        ), mock.patch.object(
            bench, "has_nvidia", return_value=True
        ), mock.patch.object(
            bench, "_ort_gpu_provider", return_value=ort_provider
        ), mock.patch.object(
            bench, "_cuda_devices", return_value=[(0, "GPU0")]
        ):
            return bench._recommended_backend_plan()

    def test_no_gpu_provider_labelled_cpu(self):
        plan = self._plan(None)
        fmt, dev, masks = plan["onnx"]
        self.assertEqual(dev, "cpu")
        self.assertEqual(masks[0][1], "Auto/ONNX-CPU")

    def test_gpu_provider_labelled_cuda(self):
        plan = self._plan("CUDAExecutionProvider")
        fmt, dev, masks = plan["onnx"]
        self.assertEqual(dev, 0)
        self.assertEqual(masks[0][1], "Auto/ONNX-CUDA")

class _FakeExportModel:
    """YOLO-wrapper stand-in for export-kwarg tests (no real ultralytics)."""

    def __init__(self, task="detect", one2one=False):
        head = types.SimpleNamespace(
            one2one_cv2=None, one2one_cv3=None, end2end=False
        )
        if one2one:
            head.one2one_cv2 = object()
            head.one2one_cv3 = object()
        self.model = types.SimpleNamespace(model=[head], end2end=False)
        self.task = task
        self.export_calls = []

    def export(self, **kwargs):
        from pathlib import Path

        self.export_calls.append(kwargs)
        if kwargs.get("format") == "onnx":
            target = Path(self.model.pt_path).with_suffix(".onnx")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"fp32-onnx")
            return str(target)
        return "exported-output"


class EngineQuantizeExportTests(unittest.TestCase):
    """Engine export kwargs stay FP32 by default; INT8/FP16 only when asked.

    The quantize=True path uses explicit QDQ -> TRT (FP32 ONNX export,
    onnxruntime quantize_static, then onnx2engine) instead of the broken
    implicit-calibration engine export, so model.export() is not called
    with those kwargs directly. Both head flavors are supported: one-to-one
    heads export NMS-free, standard NMS heads keep the hardware-NMS graph.
    """

    def _export(self, model, *, quantize=False, data_yaml=None, half=False):
        fake = types.ModuleType("ultralytics")
        fake.YOLO = mock.Mock(return_value=model)
        with mock.patch.dict(sys.modules, {"ultralytics": fake}):
            from iSpy.vision import optimizer as opt

            return opt._export_ultralytics(
                "m.pt",
                "engine",
                [640, 640],
                data_yaml=data_yaml,
                quantize=quantize,
                half=half,
            )

    def _fake_ultralytics(self, model):
        fake = types.ModuleType("ultralytics")
        fake.YOLO = mock.Mock(return_value=model)
        utils = types.ModuleType("ultralytics.utils")
        export = types.ModuleType("ultralytics.utils.export")
        engine_mod = types.ModuleType("ultralytics.utils.export.engine")
        engine_mod.onnx2engine = mock.Mock()
        utils.export = export
        export.engine = engine_mod
        mods = {
            "ultralytics": fake,
            "ultralytics.utils": utils,
            "ultralytics.utils.export": export,
            "ultralytics.utils.export.engine": engine_mod,
        }
        return mods, engine_mod

    def _run_quantized(self, one2one):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt = root / "m.pt"
            pt.write_bytes(b"pt")
            sibling = root / "m.onnx"
            sibling.write_bytes(b"onnx")
            engine_out = root / "engine" / "m.engine"
            engine_out.parent.mkdir()

            model = _FakeExportModel(one2one=one2one)
            seen = {}

            def fake_qdq(onnx_fp32, data_yaml, input_size=None):
                fp32 = Path(onnx_fp32)
                self.assertNotEqual(fp32, sibling)
                self.assertNotEqual(fp32.parent, root)
                self.assertTrue(fp32.is_file())
                seen["fp32"] = fp32
                qdq = fp32.with_name(f"{fp32.stem}_qdq.onnx")
                qdq.write_bytes(b"qdq")
                seen["qdq"] = qdq
                return str(qdq)

            mods, engine_mod = self._fake_ultralytics(model)
            with (
                mock.patch.dict(sys.modules, mods),
                mock.patch.object(opt, "_qdq_quantize_onnx", side_effect=fake_qdq),
                mock.patch.object(
                    opt, "_desired_output_path", return_value=engine_out
                ),
            ):
                result = opt._export_ultralytics(
                    str(pt),
                    "engine",
                    [640, 640],
                    data_yaml="/d/data.yaml",
                    quantize=True,
                )

            sibling_bytes = sibling.read_bytes()
            return result, model, seen, engine_mod, engine_out, sibling_bytes

    def _run_fp16(self, one2one):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt = root / "m.pt"
            pt.write_bytes(b"pt")
            engine_out = root / "engine" / "m.engine"
            engine_out.parent.mkdir()
            model = _FakeExportModel(one2one=one2one)

            mods, engine_mod = self._fake_ultralytics(model)
            with (
                mock.patch.dict(sys.modules, mods),
                mock.patch.object(
                    opt, "_desired_output_path", return_value=engine_out
                ),
            ):
                result = opt._export_ultralytics(
                    str(pt), "engine", [640, 640], half=True
                )

            return result, model, engine_mod, engine_out

    def test_default_engine_export_kwargs_unchanged(self):
        model = _FakeExportModel()
        out = self._export(model, quantize=False, data_yaml="/d/data.yaml")
        self.assertEqual(out, "exported-output")
        # data_yaml is deliberately ignored on the default path: the FP32
        # hardware-NMS contract must not change.
        self.assertEqual(
            model.export_calls,
            [{"format": "engine", "imgsz": [640, 640], "device": 0, "nms": True}],
        )

    def test_quantized_engine_without_dataset_raises(self):
        model = _FakeExportModel(one2one=True)
        with self.assertRaises(RuntimeError) as ctx:
            self._export(model, quantize=True, data_yaml=None)
        self.assertIn("calibration dataset", str(ctx.exception))
        self.assertEqual(model.export_calls, [])

    def test_quantized_engine_rejects_pose_task(self):
        model = _FakeExportModel(task="pose", one2one=True)
        with self.assertRaises(RuntimeError) as ctx:
            self._export(model, quantize=True, data_yaml="/d/data.yaml")
        self.assertIn("detect models only", str(ctx.exception))
        self.assertEqual(model.export_calls, [])

    def test_quantized_engine_one_to_one_uses_nms_false_and_leaves_sibling(self):
        result, model, seen, engine_mod, engine_out, sibling_bytes = (
            self._run_quantized(one2one=True)
        )
        self.assertEqual(result, str(engine_out))
        engine_mod.onnx2engine.assert_called_once_with(
            str(seen["qdq"]),
            str(engine_out),
            workspace=None,
            quantize=8,
            dynamic=False,
            shape=(1, 3, 640, 640),
            dataset=None,
            metadata=None,
            verbose=False,
        )
        self.assertEqual(
            model.export_calls,
            [
                {
                    "format": "onnx",
                    "imgsz": [640, 640],
                    "simplify": True,
                    "opset": 17,
                    "dynamic": False,
                    "nms": False,
                }
            ],
        )
        self.assertEqual(model.model.__dict__.get("pt_path"), None)
        # Existing sibling survives untouched; temp files are cleaned up.
        self.assertEqual(sibling_bytes, b"onnx")
        self.assertFalse(seen["fp32"].exists())
        self.assertFalse(seen["qdq"].exists())

    def test_quantized_engine_nms_head_keeps_hardware_nms_onnx(self):
        result, model, seen, engine_mod, engine_out, sibling_bytes = (
            self._run_quantized(one2one=False)
        )
        self.assertEqual(result, str(engine_out))
        engine_mod.onnx2engine.assert_called_once()
        self.assertEqual(engine_mod.onnx2engine.call_args.kwargs["quantize"], 8)
        self.assertEqual(
            model.export_calls,
            [
                {
                    "format": "onnx",
                    "imgsz": [640, 640],
                    "simplify": True,
                    "opset": 17,
                    "dynamic": False,
                    "nms": True,
                }
            ],
        )
        self.assertEqual(sibling_bytes, b"onnx")
        self.assertFalse(seen["fp32"].exists())
        self.assertFalse(seen["qdq"].exists())

    def test_quantize_and_half_together_rejected(self):
        model = _FakeExportModel(one2one=True)
        with self.assertRaises(ValueError) as ctx:
            self._export(model, quantize=True, half=True, data_yaml="/d/data.yaml")
        self.assertIn("cannot both be requested", str(ctx.exception))
        self.assertEqual(model.export_calls, [])

    def test_fp16_engine_standard_head_uses_hardware_nms_onnx(self):
        result, model, engine_mod, engine_out = self._run_fp16(one2one=False)
        self.assertEqual(result, str(engine_out))
        engine_mod.onnx2engine.assert_called_once()
        args, kwargs = engine_mod.onnx2engine.call_args
        self.assertTrue(args[0].endswith(".onnx"))
        self.assertEqual(args[1], str(engine_out))
        self.assertEqual(kwargs["quantize"], 16)
        self.assertEqual(kwargs["shape"], (1, 3, 640, 640))
        self.assertIsNone(kwargs["dataset"])
        self.assertEqual(
            model.export_calls,
            [
                {
                    "format": "onnx",
                    "imgsz": [640, 640],
                    "simplify": True,
                    "opset": 17,
                    "dynamic": False,
                    "nms": True,
                }
            ],
        )

    def test_fp16_engine_one_to_one_head_uses_nms_false(self):
        result, model, engine_mod, engine_out = self._run_fp16(one2one=True)
        self.assertEqual(result, str(engine_out))
        self.assertEqual(engine_mod.onnx2engine.call_args.kwargs["quantize"], 16)
        self.assertEqual(model.export_calls[0]["nms"], False)


class Int8CalibrationTests(unittest.TestCase):
    def test_qdq_excludes_non_compute_and_whole_detect_head(self):
        from iSpy.vision import optimizer as opt

        def node(name, op_type):
            return types.SimpleNamespace(name=name, op_type=op_type)

        graph = types.SimpleNamespace(
            node=[
                node("/model.0/conv/Conv", "Conv"),
                node("/model.22/m.0/MatMul", "MatMul"),
                node("/model.23/cv2.0/Conv", "Conv"),
                node("/model.23/dfl/Conv", "Conv"),
                node("/model.10/Add", "Add"),
                node("/model.23/Concat", "Concat"),
            ]
        )

        self.assertEqual(
            opt._qdq_exclude_node_names(graph),
            [
                "/model.23/cv2.0/Conv",
                "/model.23/dfl/Conv",
                "/model.10/Add",
                "/model.23/Concat",
            ],
        )

    def test_int8_calib_files_finds_nested_user_images(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested = root / "images" / "train"
            nested.mkdir(parents=True)
            (nested / "b.jpg").write_bytes(b"jpg")
            (nested / "a.png").write_bytes(b"png")
            (root / "ignore.txt").write_text("not an image")
            data_yaml = root / "data.yaml"
            data_yaml.write_text(
                f"train: {root / 'images'}\nval: {root / 'missing'}\n"
            )

            files = opt._int8_calib_files(str(data_yaml))

            self.assertEqual(
                [Path(f).name for f in files], ["a.png", "b.jpg"]
            )


class EngineQuantizeConvertTests(unittest.TestCase):
    def _setup(self, root):
        from pathlib import Path

        pt = root / "m.pt"
        pt.write_bytes(b"pt")
        images = root / "images"
        images.mkdir()
        (images / "img.jpg").write_bytes(b"jpg")
        data_yaml = root / "data.yaml"
        data_yaml.write_text(f"train: {images}\nval: {images}\nnc: 1\nnames: [x]\n")
        engine = root / "engine" / "m.engine"
        engine.parent.mkdir()
        return pt, root, engine

    def _patched_metadata(self):
        pt_meta = {
            "task": "detect",
            "nc": 1,
            "names": {0: "x"},
            "input_size": [640, 640],
            "nms_iou": 0.45,
            "quantization": "none",
            "quant_scale": 255.0,
            "output_format": "hardware_nms",
            "output_layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness",
            "apply_software_nms": False,
            "input_layout": "nchw",
            "input_dtype": "float32",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": True,
            "input_scale": 255.0,
        }
        return pt_meta

    def test_convert_model_passes_quantize_and_records_sidecar(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt
        from iSpy.vision import metadata as md

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            pt_meta = self._patched_metadata()

            def fake_export(*args, **kwargs):
                engine.write_bytes(b"engine")
                return str(engine)

            real_read = md.read_metadata

            def read_meta(path):
                return pt_meta if Path(path) == pt else real_read(path)

            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_ensure_export_deps", return_value=True),
                mock.patch.object(
                    opt, "_ensure_engine_quantize_supported"
                ) as preflight,
                mock.patch.object(
                    opt, "_resolve_calibration_dataset", return_value=(root, False)
                ),
                mock.patch.object(
                    opt,
                    "_export_ultralytics",
                    side_effect=fake_export,
                ) as export,
                mock.patch.object(md, "read_metadata", side_effect=read_meta),
                mock.patch.object(md, "metadata_from_pt", return_value=pt_meta),
                mock.patch.object(opt, "_engine_loads", return_value=True),
                mock.patch.object(opt, "_engine_usable", return_value=True),
                mock.patch.object(
                    opt, "_run_optimized_model_comparison", return_value="READY"
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.collect_trt_diagnostics",
                    return_value={},
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.format_trt_diagnostics",
                    return_value="",
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.engine_runtime_metadata",
                    return_value={},
                ),
            ):
                result = opt.convert_model(
                    str(pt), "engine", [640, 640], quantize=True, force=True
                )

            self.assertEqual(result, str(engine))
            preflight.assert_called_once_with(str(pt))
            self.assertTrue(export.call_args.kwargs["quantize"])
            sidecar = md.read_metadata(engine)
            self.assertTrue(sidecar["quantize"])
            self.assertEqual(sidecar["validation_verdict"], "READY")

    def test_convert_model_rebuilds_when_engine_quantize_mismatches(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt
        from iSpy.vision import metadata as md

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            engine.write_bytes(b"old-int8-engine")
            md.write_metadata(
                md.metadata_path_for(engine),
                {"quantize": True, "quantization": "none", "validation_verdict": "READY"},
            )
            pt_meta = self._patched_metadata()
            calls = []

            def fake_export(*args, **kwargs):
                calls.append(kwargs.get("quantize"))
                engine.write_bytes(b"new-fp32-engine")
                return str(engine)

            real_read = md.read_metadata

            def read_meta(path):
                return pt_meta if Path(path) == pt else real_read(path)

            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_ensure_export_deps", return_value=True),
                mock.patch.object(
                    opt, "_resolve_calibration_dataset", return_value=(root, False)
                ),
                mock.patch.object(
                    opt, "_export_ultralytics", side_effect=fake_export
                ),
                mock.patch.object(md, "read_metadata", side_effect=read_meta),
                mock.patch.object(md, "metadata_from_pt", return_value=pt_meta),
                mock.patch.object(opt, "_engine_loads", return_value=True),
                mock.patch.object(opt, "_engine_usable", return_value=True),
                mock.patch.object(
                    opt, "_run_optimized_model_comparison", return_value="READY"
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.collect_trt_diagnostics",
                    return_value={},
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.format_trt_diagnostics",
                    return_value="",
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.engine_runtime_metadata",
                    return_value={},
                ),
            ):
                result = opt.convert_model(
                    str(pt), "engine", [640, 640], quantize=False, force=False
                )

            self.assertEqual(result, str(engine))
            self.assertEqual(calls, [False])
            sidecar = md.read_metadata(engine)
            self.assertIs(sidecar["quantize"], False)

    def test_convert_model_preflight_failure_keeps_existing_engine(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            engine.write_bytes(b"working-fp32-engine")
            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_ensure_export_deps", return_value=True),
                mock.patch.object(
                    opt,
                    "_ensure_engine_quantize_supported",
                    side_effect=RuntimeError("no one-to-one head"),
                ),
                mock.patch.object(
                    opt, "_resolve_calibration_dataset", return_value=(root, False)
                ),
                mock.patch.object(opt, "_export_ultralytics") as export,
                mock.patch(
                    "iSpy.vision.engine_utils.collect_trt_diagnostics",
                    return_value={},
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.format_trt_diagnostics",
                    return_value="",
                ),
            ):
                result = opt.convert_model(
                    str(pt), "engine", [640, 640], quantize=True, force=True
                )

            self.assertEqual(result, str(pt))
            self.assertEqual(engine.read_bytes(), b"working-fp32-engine")
            export.assert_not_called()


    def test_convert_model_passes_half_and_records_sidecar(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt
        from iSpy.vision import metadata as md

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            pt_meta = self._patched_metadata()
            calls = []

            def fake_export(*args, **kwargs):
                calls.append(kwargs)
                engine.write_bytes(b"engine")
                return str(engine)

            real_read = md.read_metadata

            def read_meta(path):
                return pt_meta if Path(path) == pt else real_read(path)

            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_ensure_export_deps", return_value=True),
                mock.patch.object(
                    opt, "_export_ultralytics", side_effect=fake_export
                ),
                mock.patch.object(md, "read_metadata", side_effect=read_meta),
                mock.patch.object(md, "metadata_from_pt", return_value=pt_meta),
                mock.patch.object(opt, "_engine_loads", return_value=True),
                mock.patch.object(opt, "_engine_usable", return_value=True),
                mock.patch.object(
                    opt, "_run_optimized_model_comparison", return_value="READY"
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.collect_trt_diagnostics",
                    return_value={},
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.format_trt_diagnostics",
                    return_value="",
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.engine_runtime_metadata",
                    return_value={},
                ),
            ):
                result = opt.convert_model(
                    str(pt), "engine", [640, 640], quantize=False, half=True,
                    force=True,
                )

            self.assertEqual(result, str(engine))
            self.assertIs(calls[0]["half"], True)
            self.assertIs(calls[0]["quantize"], False)
            sidecar = md.read_metadata(engine)
            self.assertIs(sidecar["half"], True)
            self.assertIs(sidecar["quantize"], False)
            self.assertEqual(sidecar["validation_verdict"], "READY")

    def test_convert_model_rejects_quantize_and_half_together(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            with mock.patch.object(
                opt, "_desired_output_path", return_value=engine
            ):
                with self.assertRaises(ValueError):
                    opt.convert_model(
                        str(pt), "engine", [640, 640], quantize=True, half=True
                    )

    def test_cached_converter_artifact_checks_engine_quantize(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt
        from iSpy.vision import metadata as md

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            engine.write_bytes(b"engine")
            md.write_metadata(
                md.metadata_path_for(engine),
                {"quantize": True, "quantization": "none", "validation_verdict": "READY"},
            )
            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_engine_usable", return_value=True),
            ):
                self.assertIsNone(
                    opt._cached_converter_artifact(pt, "engine", quantize=False)
                )
                self.assertEqual(
                    opt._cached_converter_artifact(pt, "engine", quantize=True),
                    engine,
                )

    def test_cached_converter_artifact_checks_engine_half(self):
        import tempfile
        from pathlib import Path

        from iSpy.vision import optimizer as opt
        from iSpy.vision import metadata as md

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pt, root, engine = self._setup(root)
            engine.write_bytes(b"engine")
            md.write_metadata(
                md.metadata_path_for(engine),
                {"quantize": False, "half": True, "quantization": "none",
                 "validation_verdict": "READY"},
            )
            with (
                mock.patch.object(opt, "_desired_output_path", return_value=engine),
                mock.patch.object(opt, "_engine_usable", return_value=True),
            ):
                self.assertIsNone(
                    opt._cached_converter_artifact(pt, "engine", quantize=False)
                )
                self.assertEqual(
                    opt._cached_converter_artifact(
                        pt, "engine", quantize=False, half=True
                    ),
                    engine,
                )


if __name__ == "__main__":
    unittest.main()
