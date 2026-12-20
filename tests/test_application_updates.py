import io
import json
import tempfile
import tarfile
import unittest
from pathlib import Path
from iSpy.core.application_updates import UpdateStore

SHA = "a" * 40
PROJECT = '[project]\nname="test"\nversion="1"\ndependencies=[]\n'


def archive(extra=None):
    files = {"pyproject.toml": PROJECT.replace('version="1"', 'version="2"'),
             "iSpy/core/application_updates.py": "UPDATE_PROTOCOL = 1\n",
             "iSpy/core/__init__.py": "",
             "iSpy/__init__.py": "", "iSpy/core/game_loop.py": "value = 2\n"}
    files.update(extra or {})
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as bundle:
        for name, text in files.items():
            data = text.encode()
            member = tarfile.TarInfo("iSpy-FRC-" + SHA + "/" + name)
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
    return output.getvalue()


class TestUpdateTransactions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "iSpy/core").mkdir(parents=True)
        (self.root / "iSpy/core/game_loop.py").write_text("value = 1\n")
        (self.root / "pyproject.toml").write_text(PROJECT)
        self.store = UpdateStore(self.root)

    def test_stage_does_not_change_live_files_then_activate_and_confirm(self):
        self.store.stage(SHA, archive())
        self.assertIn("1", (self.root / "iSpy/core/game_loop.py").read_text())
        self.assertTrue(self.store.activate())
        self.assertIn("2", (self.root / "iSpy/core/game_loop.py").read_text())
        self.store.confirm()
        self.assertEqual(self.store.state()["status"], "applied")

    def test_failed_startup_restores_code_and_preserves_all_user_data(self):
        for directory in ("Config", "YoloModels", "Outputs", "VideoRecordings"):
            (self.root / directory).mkdir()
            (self.root / directory / "keep").write_text("personal data")
        self.store.stage(SHA, archive({"Config/config.json": "untrusted settings"}))
        self.store.activate()
        self.store.rollback("startup failed")
        self.assertIn("1", (self.root / "iSpy/core/game_loop.py").read_text())
        for directory in ("Config", "YoloModels", "Outputs", "VideoRecordings"):
            self.assertEqual((self.root / directory / "keep").read_text(), "personal data")
        self.assertFalse((self.root / "Config/config.json").exists())

    def test_restarting_supervisor_recovers_unacknowledged_trial(self):
        self.store.stage(SHA, archive())
        self.store.activate()
        restarted = UpdateStore(self.root)
        self.assertFalse(restarted.activate())
        self.assertEqual(restarted.state()["status"], "rolled_back")
        self.assertIn("1", (self.root / "iSpy/core/game_loop.py").read_text())

    def test_partial_swap_failure_restores_original_code_and_metadata(self):
        import os
        from unittest.mock import patch
        state = self.store.stage(SHA, archive())
        source = self.store.directory / state["folder"] / "source/pyproject.toml"
        replace = os.replace

        def fail_metadata_swap(original, target):
            if original == source:
                raise OSError("simulated interrupted swap")
            return replace(original, target)

        with patch("iSpy.core.application_updates.os.replace", side_effect=fail_metadata_swap):
            with self.assertRaises(OSError):
                self.store.activate()
        self.assertEqual(self.store.state()["status"], "rolled_back")
        self.assertEqual((self.root / "pyproject.toml").read_text(), PROJECT)
        self.assertEqual((self.root / "iSpy/core/game_loop.py").read_text(), "value = 1\n")

    def test_tampered_stage_is_never_activated(self):
        state = self.store.stage(SHA, archive())
        stage = self.store.directory / state["folder"] / "source"
        (stage / "iSpy/extra.py").write_text("tampered = True")
        self.assertFalse(self.store.activate())
        self.assertEqual(self.store.state()["status"], "rolled_back")
        self.assertIn("rejected before activation", self.store.state()["message"])
        self.assertFalse(self.store.activate())
        self.assertIn("1", (self.root / "iSpy/core/game_loop.py").read_text())

    def test_dependency_changes_and_invalid_code_do_not_become_pending(self):
        for extra in ({"pyproject.toml": PROJECT.replace("dependencies=[]", 'dependencies=["new-package"]')},
                      {"iSpy/core/game_loop.py": "invalid syntax !!!"},
                      {"../escape": "attack"}):
            with self.assertRaises((ValueError, SyntaxError)):
                self.store.stage(SHA, archive(extra))
            self.assertEqual(self.store.state()["status"], "idle")
        self.assertFalse((self.root / "escape").exists())

    def test_stage_hashes_use_posix_paths_and_backslash_keys_are_rejected(self):
        state = self.store.stage(SHA, archive())
        self.assertIn("iSpy/core/game_loop.py", state["hashes"])
        tampered = json.loads(self.store.file.read_text())
        tampered["hashes"] = {name.replace("/", "\\"): digest
                              for name, digest in tampered["hashes"].items()}
        self.store.file.write_text(json.dumps(tampered))
        self.assertFalse(self.store.activate())
        self.assertEqual(self.store.state()["status"], "rolled_back")
        self.assertIn("rejected before activation", self.store.state()["message"])
        self.assertIn("1", (self.root / "iSpy/core/game_loop.py").read_text())

    def test_second_apply_is_rejected_while_pending(self):
        self.store.stage(SHA, archive())
        with self.assertRaises(ValueError):
            self.store.stage(SHA, archive())

    def test_archive_link_is_rejected_without_live_changes(self):
        output = io.BytesIO()
        with tarfile.open(fileobj=output, mode="w:gz") as bundle:
            member = tarfile.TarInfo("iSpy-FRC-" + SHA + "/iSpy/link")
            member.type = tarfile.SYMTYPE
            member.linkname = "../../Config"
            bundle.addfile(member)
        with self.assertRaises(ValueError):
            self.store.stage(SHA, output.getvalue())
        self.assertEqual(self.store.state()["status"], "idle")

    def test_real_failed_child_is_rolled_back_and_old_child_restarts(self):
        import os
        import sys
        import time
        from unittest.mock import Mock
        from iSpy.supervisor.process import Supervisor
        old = 'from pathlib import Path\nimport time\nPath("old-started").write_text("ok")\ntime.sleep(60)\n'
        (self.root / "iSpy/__init__.py").write_text("")
        (self.root / "iSpy/core/__init__.py").write_text("")
        (self.root / "iSpy/core/game_loop.py").write_text(old)
        self.store.stage(SHA, archive({"iSpy/core/game_loop.py": "raise SystemExit(7)\n"}))
        previous = os.getcwd()
        os.chdir(self.root)
        supervisor = Supervisor(python=sys.executable, restart_delay=0.05, stop_timeout=0.1,
                                status_server=Mock(serving=True))
        try:
            supervisor._start_worker()
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not (self.root / "old-started").exists():
                time.sleep(0.05)
            self.assertTrue((self.root / "old-started").exists())
            self.assertEqual(self.store.state()["status"], "rolled_back")
            self.assertEqual((self.root / "iSpy/core/game_loop.py").read_text(), old)
        finally:
            supervisor.shutdown()
            os.chdir(previous)

    def test_real_healthy_child_is_confirmed_after_startup(self):
        import os
        import sys
        import time
        from unittest.mock import Mock
        from iSpy.supervisor.process import Supervisor
        from iSpy.core.control_channel import child_state_file_path
        path = str(child_state_file_path().relative_to(Path.cwd()))
        new = ('import os, json, time\nfrom pathlib import Path\n'
               f'p=Path({path!r})\np.parent.mkdir(parents=True,exist_ok=True)\n'
               'p.write_text(json.dumps({"status":"running","pid":os.getpid()}))\ntime.sleep(60)\n')
        self.store.stage(SHA, archive({"iSpy/core/game_loop.py": new}))
        previous = os.getcwd()
        os.chdir(self.root)
        supervisor = Supervisor(python=sys.executable, stop_timeout=0.1, status_server=Mock(serving=True))
        try:
            supervisor._start_worker()
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline and self.store.state()["status"] != "applied":
                time.sleep(0.05)
            self.assertEqual(self.store.state()["status"], "applied")
            self.assertIsNone(supervisor.proc.poll())
        finally:
            supervisor.shutdown()
            os.chdir(previous)
