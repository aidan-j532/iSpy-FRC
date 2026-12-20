"""Regression guard: the test suite must not mutate live workspace runtime state."""

from __future__ import annotations

import itertools
import logging
import shutil
import tempfile
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_FILES = (
    _REPO_ROOT / "Config" / "config.json",
    _REPO_ROOT / ".ispy-run" / "child_state.json",
    _REPO_ROOT / ".ispy-run" / "supervisor_state.json",
    _REPO_ROOT / "Outputs" / "service_state.json",
    _REPO_ROOT / "Outputs" / "log.txt",
)

_TEST_LOG_DIR: Path | None = None
_REAL_CONFIGURE_LOGGING = None


def pytest_configure(config):
    """Redirect workspace-relative log files into a temporary directory.

    ``iSpyConfig._configure_logging`` resolves relative log paths against the
    repository, so one test config otherwise makes the rest of the test run
    append to the real ``Outputs/log.txt``. Absolute and empty ``log_file``
    values still behave normally.
    """
    global _TEST_LOG_DIR, _REAL_CONFIGURE_LOGGING
    from iSpy.config.iSpyConfig import iSpyConfig

    _TEST_LOG_DIR = Path(tempfile.mkdtemp(prefix="ispy_test_logs_"))
    _REAL_CONFIGURE_LOGGING = iSpyConfig._configure_logging
    counter = itertools.count()

    def isolated_configure_logging(self):
        log_file = self.config.get("log_file")
        if isinstance(log_file, str) and log_file:
            if not Path(log_file).is_absolute():
                self.config["log_file"] = str(
                    _TEST_LOG_DIR / f"log-{next(counter)}.log"
                )
                try:
                    return _REAL_CONFIGURE_LOGGING(self)
                finally:
                    self.config["log_file"] = log_file
        return _REAL_CONFIGURE_LOGGING(self)

    iSpyConfig._configure_logging = isolated_configure_logging


def pytest_unconfigure(config):
    global _TEST_LOG_DIR, _REAL_CONFIGURE_LOGGING
    from iSpy.config.iSpyConfig import iSpyConfig

    if _REAL_CONFIGURE_LOGGING is not None:
        iSpyConfig._configure_logging = _REAL_CONFIGURE_LOGGING
        _REAL_CONFIGURE_LOGGING = None
    log_dir = _TEST_LOG_DIR
    _TEST_LOG_DIR = None
    if log_dir is None:
        return
    root = logging.getLogger()
    for handler in list(root.handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        try:
            filename = Path(handler.baseFilename).resolve()
        except Exception:
            continue
        if log_dir.resolve() in filename.parents:
            root.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
    shutil.rmtree(log_dir, ignore_errors=True)


def _snapshot(path):
    try:
        return path.read_bytes(), path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


@pytest.fixture(scope="session", autouse=True)
def _preserve_workspace_runtime_files():
    before = {path: _snapshot(path) for path in _RUNTIME_FILES}
    yield
    changed = [
        str(path.relative_to(_REPO_ROOT))
        for path in _RUNTIME_FILES
        if _snapshot(path) != before[path]
    ]
    assert not changed, (
        "pytest modified real workspace runtime files: "
        + ", ".join(changed)
        + ". Isolate tests with a temporary config path or cwd."
    )
