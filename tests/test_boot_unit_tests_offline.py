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


if __name__ == "__main__":
    unittest.main()
