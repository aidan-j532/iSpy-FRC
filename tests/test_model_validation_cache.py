import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock


class _FakeTRTLogger:
    ERROR = 0

    def __init__(self, level):
        self.level = level


class ModelValidationCacheTests(unittest.TestCase):
    """Engine/metadata validation is checked every frame; cache by file identity."""

    def test_engine_loads_caches_until_engine_or_sidecar_changes(self):
        from iSpy.vision import optimizer as opt

        deserializations = []
        plan_reads = []

        class _FakeRuntime:
            def __init__(self, logger):
                self.logger = logger

            def deserialize_cuda_engine(self, data):
                deserializations.append(data)
                return object()

        fake_trt = types.ModuleType("tensorrt")
        fake_trt.Logger = _FakeTRTLogger
        fake_trt.Runtime = _FakeRuntime

        def read_plan(path):
            plan_reads.append(path)
            return b"plan"

        with tempfile.TemporaryDirectory() as td:
            engine = Path(td) / "model.engine"
            sidecar = Path(td) / "model_metadata.yaml"
            engine.write_bytes(b"engine-v1")

            with (
                mock.patch.dict(sys.modules, {"tensorrt": fake_trt}),
                mock.patch(
                    "iSpy.vision.engine_utils.collect_trt_diagnostics",
                    return_value={},
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.engine_metadata_mismatch",
                    return_value=None,
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.format_trt_diagnostics",
                    return_value="",
                ),
                mock.patch(
                    "iSpy.vision.engine_utils.read_engine_plan",
                    side_effect=read_plan,
                ),
            ):
                self.assertTrue(opt._engine_loads(engine))
                self.assertTrue(opt._engine_loads(engine))
                self.assertEqual(len(plan_reads), 1)
                self.assertEqual(len(deserializations), 1)

                engine.write_bytes(b"engine-v2-different-size")
                self.assertTrue(opt._engine_loads(engine))
                self.assertEqual(len(plan_reads), 2)

                sidecar.write_text("quantize: true\n", encoding="utf-8")
                self.assertTrue(opt._engine_loads(engine))
                self.assertEqual(len(plan_reads), 3)


class MetadataCacheTests(unittest.TestCase):
    def test_read_metadata_caches_and_invalidates_on_write(self):
        import ruamel.yaml

        from iSpy.vision import metadata as md

        real_yaml = ruamel.yaml.YAML
        load_count = {"n": 0}

        class _CountingYAML:
            def __init__(self, *args, **kwargs):
                self._inner = real_yaml(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def load(self, *args, **kwargs):
                load_count["n"] += 1
                return self._inner.load(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td:
            model = Path(td) / "model.engine"
            model.write_bytes(b"engine")
            sidecar = md.metadata_path_for(model)
            md.write_metadata(
                sidecar, {"quantize": True, "validation_verdict": "READY"}
            )

            with mock.patch.object(ruamel.yaml, "YAML", _CountingYAML):
                first = md.read_metadata(model)
                second = md.read_metadata(model)

            self.assertEqual(load_count["n"], 1)
            self.assertTrue(first["quantize"])
            self.assertTrue(second["quantize"])

            # Callers may mutate the returned metadata without corrupting cache.
            first["quantize"] = False
            self.assertTrue(md.read_metadata(model)["quantize"])

            md.write_metadata(
                sidecar, {"quantize": False, "validation_verdict": "READY"}
            )
            with mock.patch.object(ruamel.yaml, "YAML", _CountingYAML):
                updated = md.read_metadata(model)
            self.assertEqual(load_count["n"], 2)
            self.assertFalse(updated["quantize"])


if __name__ == "__main__":
    unittest.main()
