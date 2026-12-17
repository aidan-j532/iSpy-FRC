import unittest
from unittest import mock

from iSpy.core import network_policy
from iSpy.validations import validate_system


class _LikeBootUnitTests(unittest.TestCase):
    """Stands in for iSpy/validations/unit_tests.py: assumes it starts online
    and, like several real tests there, switches offline mode off when done."""

    __test__ = False  # only run through run_unit_tests(), not collected by pytest

    def tearDown(self):
        network_policy.set_offline(False)

    def test_starts_online(self):
        self.assertFalse(network_policy.is_offline())


class BootUnitTestsWithOfflineModeTests(unittest.TestCase):
    """Boot runs the built-in unit tests in-process after offline mode is armed."""

    def setUp(self):
        # The real boot suite is not run here: in-process it leaks state into
        # the rest of the pytest session.
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(_LikeBootUnitTests)
        patcher = mock.patch.object(unittest.TestLoader, "discover", return_value=suite)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        network_policy.set_offline(False)

    def test_offline_mode_from_config_does_not_fail_boot_tests(self):
        network_policy.set_offline(True, "config")

        self.assertTrue(validate_system.run_unit_tests())

    def test_offline_mode_is_restored_after_the_tests(self):
        network_policy.set_offline(True, "config")

        validate_system.run_unit_tests()

        self.assertTrue(network_policy.is_offline())
        self.assertEqual(network_policy.offline_reason(), "config")

    def test_online_stays_online(self):
        network_policy.set_offline(False)

        self.assertTrue(validate_system.run_unit_tests())
        self.assertFalse(network_policy.is_offline())


class _FailingNonCriticalTests(unittest.TestCase):
    __test__ = False

    def test_broken_optional_feature(self):
        self.assertEqual(1, 2, "non-critical failure detail")


class _FailingCriticalTests(unittest.TestCase):
    __test__ = False

    critical = True

    def test_broken_core_path(self):
        self.assertEqual(1, 2, "critical failure detail")


class BootCriticalClassificationTests(unittest.TestCase):
    """Boot stops only on critical unit-test failures; the rest is logged."""

    def tearDown(self):
        network_policy.set_offline(False)

    def _run_with(self, case_cls):
        import unittest as _ut

        suite = _ut.defaultTestLoader.loadTestsFromTestCase(case_cls)
        with mock.patch.object(
            unittest.TestLoader, "discover", return_value=suite
        ):
            return validate_system.run_unit_tests()

    def test_non_critical_failure_is_logged_and_boot_continues(self):
        self.assertTrue(self._run_with(_FailingNonCriticalTests))

    def test_critical_failure_fails_the_run(self):
        self.assertFalse(self._run_with(_FailingCriticalTests))

    def test_is_critical_test_classifies_cases(self):
        non_critical = _FailingNonCriticalTests(
            "test_broken_optional_feature"
        )
        critical = _FailingCriticalTests("test_broken_core_path")
        self.assertFalse(validate_system.is_critical_test(non_critical))
        self.assertTrue(validate_system.is_critical_test(critical))
        self.assertTrue(validate_system.is_critical_test(object()))

    def test_quantization_dataset_issues_do_not_fail_boot_validation(self):
        with mock.patch.object(validate_system, "validate_model_files"):
            with mock.patch.object(validate_system, "validate_config_files"):
                with mock.patch.object(
                    validate_system,
                    "validate_quantization_dataset_wrapper",
                    return_value=False,
                ):
                    with mock.patch.object(
                        validate_system, "run_unit_tests", return_value=True
                    ) as run_tests:
                        with self.assertLogs(validate_system.logger, "WARNING") as logs:
                            self.assertTrue(validate_system.validate_system())
        run_tests.assert_called_once_with()
        self.assertTrue(
            any(
                "Quantization dataset validation failed" in line
                for line in logs.output
            )
        )

    def test_critical_unit_test_failure_still_fails_validation(self):
        with mock.patch.object(validate_system, "validate_model_files"):
            with mock.patch.object(validate_system, "validate_config_files"):
                with mock.patch.object(
                    validate_system,
                    "validate_quantization_dataset_wrapper",
                    return_value=True,
                ):
                    with mock.patch.object(
                        validate_system, "run_unit_tests", return_value=False
                    ):
                        self.assertFalse(validate_system.validate_system())

    def test_boot_generates_missing_dataset_metadata_with_warning(self):
        import tempfile
        from pathlib import Path

        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "QuantizeDataset"
            ds = root / "fresh"
            ds.mkdir(parents=True)
            Image.new("RGB", (64, 64), (10, 20, 30)).save(ds / "a.jpg")

            with self.assertLogs(validate_system.logger, "WARNING") as logs:
                self.assertTrue(
                    validate_system.validate_quantization_dataset_wrapper(str(root))
                )

            self.assertEqual((ds / "dataset.txt").read_text().splitlines(), ["a.jpg"])
            self.assertTrue((ds / "data.yaml").exists())
            joined = "\n".join(logs.output)
            self.assertIn("fresh", joined)
            self.assertIn("dataset.txt", joined)
            self.assertIn("data.yaml", joined)
            self.assertIn("generated it automatically", joined)

            # Existing files are not rewritten or warned about again.
            with self.assertNoLogs(validate_system.logger, "WARNING"):
                self.assertTrue(
                    validate_system.validate_quantization_dataset_wrapper(str(root))
                )


if __name__ == "__main__":
    unittest.main()
