import threading
import unittest
from unittest.mock import MagicMock, patch

from flask import Flask

from iSpy.web.Backend.WebApp import iSpyWebApp


class TestWebRestart(unittest.TestCase):
    def setUp(self):
        self.web = iSpyWebApp.__new__(iSpyWebApp)
        self.web._runtime_id = "before"
        self.web._restart_lock = threading.Lock()
        self.web._restart_pending = False
        self.vision = MagicMock(replay_mode=False)
        self.web.context = {"vision_instance": self.vision}
        app = Flask(__name__)
        app.add_url_rule("/api/restart", view_func=self.web._restart, methods=["POST"])
        app.add_url_rule("/api/runtime", view_func=self.web._runtime)
        self.client = app.test_client()

    def test_restart_is_acknowledged_once_before_shutdown(self):
        with patch("iSpy.web.Backend.WebApp.threading.Timer") as timer:
            for _ in range(2):
                response = self.client.post("/api/restart", json={}, headers={"Origin": "http://localhost"})
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.json["runtime_id"], "before")
            timer.assert_called_once_with(0.75, self.vision.request_restart)
            timer.return_value.start.assert_called_once()
            self.vision.request_restart.assert_not_called()

    def test_cross_origin_and_form_posts_are_rejected(self):
        for args in ({"json": {}, "headers": {"Origin": "https://foreign.example"}}, {"data": ""}):
            self.assertEqual(self.client.post("/api/restart", **args).status_code, 403)
        self.assertFalse(self.web._restart_pending)

    def test_startup_and_replay_cannot_restart(self):
        self.web.context["vision_instance"] = None
        self.assertEqual(self.client.post("/api/restart", json={}).status_code, 503)
        self.web.context["vision_instance"] = self.vision
        self.vision.replay_mode = True
        self.assertEqual(self.client.post("/api/restart", json={}).status_code, 409)

    def test_runtime_identity_is_not_cacheable(self):
        response = self.client.get("/api/runtime")
        self.assertEqual(response.json, {"runtime_id": "before", "restarting": False})
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_web_server_closes_its_listener_before_process_restart(self):
        self.web.modules = {}
        server = self.web._server = MagicMock()
        server.shutdown.side_effect = lambda: setattr(self.web, "_server", None)
        self.web.stop()
        server.shutdown.assert_called_once()
        server.server_close.assert_called_once()

    def test_default_server_binding_preserves_network_deployments(self):
        self.web.start = MagicMock()
        self.web.flask_app = MagicMock()
        with patch.dict('os.environ', {}, clear=True), patch('iSpy.web.Backend.WebApp.make_server') as make:
            self.web.run()
            make.assert_called_once_with('0.0.0.0', 5000, self.web.flask_app, threaded=True)
            make.return_value.socket.set_inheritable.assert_called_once_with(False)
            make.return_value.server_close.assert_called_once()

    def test_local_binding_can_be_overridden_without_changing_defaults(self):
        self.web.start = MagicMock()
        self.web.flask_app = MagicMock()
        with patch.dict('os.environ', {'ISPY_WEB_HOST': '127.0.0.1', 'ISPY_WEB_PORT': '5800'}), patch('iSpy.web.Backend.WebApp.make_server') as make:
            self.web.run()
            make.assert_called_once_with('127.0.0.1', 5800, self.web.flask_app, threaded=True)
