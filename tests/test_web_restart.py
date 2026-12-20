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
        self.web._stop_pending = False
        self.vision = MagicMock(replay_mode=False)
        self.web.context = {"vision_instance": self.vision}
        app = Flask(__name__)
        app.add_url_rule("/api/restart", view_func=self.web._restart, methods=["POST"])
        app.add_url_rule("/api/stop", view_func=self.web._stop, methods=["POST"])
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

    def test_stop_is_acknowledged_once_before_shutdown(self):
        with patch("iSpy.web.Backend.WebApp.threading.Timer") as timer:
            for _ in range(2):
                response = self.client.post("/api/stop", json={}, headers={"Origin": "http://localhost"})
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.json["runtime_id"], "before")
                self.assertTrue(response.json["stopping"])
            timer.assert_called_once_with(0.75, self.vision.request_stop)
            timer.return_value.start.assert_called_once()
            self.vision.request_stop.assert_not_called()

    def test_cross_origin_and_form_posts_are_rejected(self):
        for args in ({"json": {}, "headers": {"Origin": "https://foreign.example"}}, {"data": ""}):
            self.assertEqual(self.client.post("/api/restart", **args).status_code, 403)
        for args in ({"json": {}, "headers": {"Origin": "https://foreign.example"}}, {"data": ""}):
            self.assertEqual(self.client.post("/api/stop", **args).status_code, 403)
        self.assertFalse(self.web._restart_pending)
        self.assertFalse(self.web._stop_pending)

    def test_startup_and_replay_cannot_restart(self):
        self.web.context["vision_instance"] = None
        self.assertEqual(self.client.post("/api/restart", json={}, headers={"Origin": "http://localhost"}).status_code, 503)
        self.web.context["vision_instance"] = self.vision
        self.vision.replay_mode = True
        self.assertEqual(self.client.post("/api/restart", json={}, headers={"Origin": "http://localhost"}).status_code, 409)

    def test_stop_startup_and_replay_are_rejected(self):
        self.web.context["vision_instance"] = None
        self.assertEqual(self.client.post("/api/stop", json={}, headers={"Origin": "http://localhost"}).status_code, 503)
        self.web.context["vision_instance"] = self.vision
        self.vision.replay_mode = True
        self.assertEqual(self.client.post("/api/stop", json={}, headers={"Origin": "http://localhost"}).status_code, 409)

    def test_supervised_process_uses_supervisor_controls_not_self_restart(self):
        with patch("iSpy.web.Backend.WebApp.supervisor_running", return_value=True):
            response = self.client.post("/api/restart", json={})
        self.assertEqual(response.status_code, 409)
        self.assertIn("Supervisor", response.json["error"])
        self.assertIn("port 5000", response.json["error"])
        self.assertFalse(self.web._restart_pending)
        self.vision.request_restart.assert_not_called()

    def test_supervised_stop_uses_supervisor_controls(self):
        with patch("iSpy.web.Backend.WebApp.supervisor_running", return_value=True):
            response = self.client.post("/api/stop", json={}, headers={"Origin": "http://localhost"})
        self.assertEqual(response.status_code, 409)
        self.assertIn("Supervisor", response.json["error"])
        self.assertIn("port 5000", response.json["error"])
        self.assertFalse(self.web._stop_pending)
        self.vision.request_stop.assert_not_called()

    def test_runtime_identity_is_not_cacheable(self):
        response = self.client.get("/api/runtime")
        self.assertEqual(response.json, {"runtime_id": "before", "restarting": False})
        self.assertEqual(response.headers["Cache-Control"], "no-store")

    def test_web_server_closes_its_listener_before_process_restart(self):
        self.web.modules = {}
        server = MagicMock()
        self.web._server = server
        self.web.stop()
        server.shutdown.assert_called_once()
        server.server_close.assert_called_once()

    def test_stop_tolerates_serve_loop_clearing_server_during_shutdown(self):
        # Regression (wizard restart crash): shutdown() lets serve_forever
        # exit, whose finally sets _server = None. stop() must close its
        # local reference instead of dereferencing the cleared attribute,
        # or the process dies before the restart execv can happen.
        self.web.modules = {}
        server = MagicMock()

        def shutdown():
            self.web._server = None

        server.shutdown.side_effect = shutdown
        self.web._server = server
        self.web.stop()
        server.shutdown.assert_called_once_with()
        server.server_close.assert_called_once_with()
        self.assertIsNone(self.web._server)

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
