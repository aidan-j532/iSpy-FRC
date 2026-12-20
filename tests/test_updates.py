import unittest
import tempfile
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from flask import Flask
from iSpy.web.modules.updates import UpdatesModule, find_candidate
from iSpy.core.application_updates import UpdateStore


class TestManualUpdateDiscovery(unittest.TestCase):
    def test_release_is_preferred_and_pinned_to_commit(self):
        read = Mock(side_effect=[{"tag_name": "v3.0"}, {"sha": "a" * 40}])
        result = find_candidate(read_json=read)
        self.assertEqual(result["kind"], "release")
        self.assertEqual(result["commit"], "a" * 40)
        self.assertEqual(read.call_args_list[1].args, ("/commits/v3.0",))
        self.assertFalse(result["apply_supported"])

    def test_no_release_requires_selection_not_main(self):
        read = Mock(side_effect=HTTPError("unused", 404, "not found", {}, None))
        self.assertTrue(find_candidate(read_json=read)["selection_required"])
        read.assert_called_once_with("/releases/latest")

    def test_explicit_ref_does_not_check_release(self):
        read = Mock(return_value={"sha": "b" * 40})
        self.assertEqual(find_candidate("feature/local", read)["kind"], "selected_ref")
        read.assert_called_once_with("/commits/feature%2Flocal")

    def test_invalid_refs_and_commit_responses_are_rejected(self):
        for ref in ("", "../main", "https://outside.test/code", 123):
            read = Mock()
            with self.assertRaises(ValueError):
                find_candidate(ref, read)
            read.assert_not_called()
        with self.assertRaises(ValueError):
            find_candidate("main", Mock(return_value={"sha": "bad"}))


class TestManualUpdateRoutes(unittest.TestCase):
    def setUp(self):
        self.app = Flask(__name__)
        self.check = patch("iSpy.web.modules.updates.find_candidate").start()
        self.addCleanup(patch.stopall)
        self.mode = patch("iSpy.web.modules.updates.performance.effective_app_mode", return_value=True).start()
        self.offline = patch("iSpy.web.modules.updates.network_policy.is_offline", return_value=False).start()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.module = UpdatesModule({})
        self.module.store = UpdateStore(self.temp.name)
        self.module.register_routes(self.app)
        self.client = self.app.test_client()

    def test_registering_routes_and_get_do_not_check_updates(self):
        self.assertEqual(self.client.get("/api/updates/check").status_code, 405)
        self.check.assert_not_called()

    def test_local_test_selection_is_opt_in_and_never_contacts_github(self):
        directory = Path(self.temp.name)
        archive = directory / "test.tar.gz"
        archive.write_bytes(b"test archive")
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"commit": "c" * 40, "archive": archive.name,
                                       "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}))
        with patch.dict("os.environ", {"ISPY_TEST_UPDATE_MANIFEST": str(manifest)}), \
             patch("iSpy.web.modules.updates.supervisor_running", return_value=True), \
             patch("iSpy.web.modules.updates.send_supervisor_command", return_value=(True, "")) as restart:
            result = self.client.post("/api/updates/check", json={"ref": "local-test"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.json["kind"], "local_test")
            self.assertTrue(result.json["apply_supported"])
            self.assertNotIn(str(directory), result.get_data(as_text=True))
            self.check.assert_not_called()
            self.module.store.stage = Mock()
            self.module._stage("c" * 40, self.module._local_archive)
            self.module.store.stage.assert_called_once_with("c" * 40, b"test archive")
            restart.assert_called_once_with("RESTART")
            self.module.store.stage.reset_mock()
            restart.reset_mock()
            archive.write_bytes(b"changed after selection")
            self.module._stage("c" * 40, self.module._local_archive)
            self.module.store.stage.assert_not_called()
            restart.assert_not_called()
            self.assertIn("changed", self.module._error)

    def test_local_test_requires_configuration_and_rejects_archive_traversal(self):
        manifest = Path(self.temp.name) / "manifest.json"
        manifest.write_text(json.dumps({"commit": "c" * 40, "archive": "../test.tar.gz", "sha256": "d" * 64}))
        with patch.dict("os.environ", {"ISPY_TEST_UPDATE_MANIFEST": ""}):
            self.assertEqual(self.client.post("/api/updates/check", json={"ref": "local-test"}).status_code, 400)
        with patch.dict("os.environ", {"ISPY_TEST_UPDATE_MANIFEST": str(manifest)}):
            self.assertEqual(self.client.post("/api/updates/check", json={"ref": "local-test"}).status_code, 400)
        self.check.assert_not_called()

    def test_explicit_local_post_checks_only(self):
        self.check.return_value = {"ref": "v3.0", "commit": "a" * 40, "apply_supported": False}
        result = self.client.post("/api/updates/check", json={}, headers={"Origin": "http://localhost"})
        self.assertEqual(result.status_code, 200)
        self.check.assert_called_once_with(None)
        self.assertEqual(self.client.post("/api/updates/apply", json={}).status_code, 409)

    def test_cross_origin_remote_and_game_mode_never_contact_github(self):
        self.assertEqual(self.client.post("/api/updates/check", json={}, headers={"Origin": "https://outside.test"}).status_code, 403)
        self.assertEqual(self.client.post("/api/updates/check", json={}, environ_overrides={"REMOTE_ADDR": "8.8.8.8"}).status_code, 403)
        self.mode.return_value = False
        self.assertEqual(self.client.post("/api/updates/check", json={}).status_code, 404)
        self.check.assert_not_called()

    def test_empty_selection_is_not_silently_defaulted(self):
        self.assertEqual(self.client.post("/api/updates/check", json={"ref": ""}).status_code, 400)
        self.check.assert_not_called()

    def test_offline_mode_never_contacts_github(self):
        self.offline.return_value = True
        self.assertEqual(self.client.post("/api/updates/check", json={}).status_code, 503)
        self.check.assert_not_called()

    def test_apply_requires_checked_commit_and_serializes_staging(self):
        with patch("iSpy.web.modules.updates.supervisor_running", return_value=True), \
             patch("iSpy.web.modules.updates.threading.Thread") as thread:
            self.assertEqual(self.client.post("/api/updates/apply", json={"commit": "a" * 40}).status_code, 409)
            self.check.return_value = {"ref": "v3", "commit": "a" * 40}
            self.client.post("/api/updates/check", json={})
            self.assertEqual(self.client.post("/api/updates/apply", json={"commit": "b" * 40}).status_code, 409)
            self.assertEqual(self.client.post("/api/updates/apply", json={"commit": "a" * 40}).status_code, 202)
            thread.return_value.start.assert_called_once()
            self.assertEqual(self.client.post("/api/updates/apply", json={"commit": "a" * 40}).status_code, 409)

    def test_stage_hands_off_only_after_validation_and_reports_failure(self):
        from unittest.mock import Mock
        self.module.store.stage = Mock()
        with patch("iSpy.web.modules.updates.download_archive", return_value=b"archive"), \
             patch("iSpy.web.modules.updates.send_supervisor_command", return_value=(True, "ok")) as restart:
            self.module._stage("a" * 40)
            self.module.store.stage.assert_called_once_with("a" * 40, b"archive")
            restart.assert_called_once_with("RESTART")
        self.module.store.stage.side_effect = ValueError("invalid archive")
        with patch("iSpy.web.modules.updates.download_archive", return_value=b"archive"), \
             patch("iSpy.web.modules.updates.send_supervisor_command") as restart:
            self.module._stage("a" * 40)
            restart.assert_not_called()
            self.assertEqual(self.module._error, "invalid archive")
            self.assertFalse(self.module._busy)
