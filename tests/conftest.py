"""Regression guard: the test suite must not mutate live workspace runtime state."""

from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNTIME_FILES = (
    _REPO_ROOT / "Config" / "config.json",
    _REPO_ROOT / ".ispy-run" / "child_state.json",
    _REPO_ROOT / ".ispy-run" / "supervisor_state.json",
    _REPO_ROOT / "Outputs" / "service_state.json",
)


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
