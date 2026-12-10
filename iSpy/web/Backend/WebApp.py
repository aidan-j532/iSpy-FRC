import logging
import os
import threading
import uuid
from pathlib import Path
from flask import Flask, jsonify, render_template, request
from werkzeug.serving import make_server

from iSpy import __version__
from iSpy.web.modules.dashboard import DashboardModule
from iSpy.web.modules.cameras import CamerasModule
from iSpy.web.modules.models import ModelsModule
from iSpy.web.modules.datasets import DatasetsModule
from iSpy.web.modules.viewer3d import Viewer3DModule
from iSpy.web.modules.logs import LogsModule
from iSpy.web.modules.metrics import MetricsModule
from iSpy.web.modules.onboarding import OnboardingModule
from iSpy.web.modules.rollback import RollbackModule
from iSpy.web.Backend.WebModule import WebModule
from iSpy.web.Backend.Settings import SettingsModule
from iSpy.web.Backend.SetupWizard import SetupWizardModule
from iSpy.web.modules.recommendations import RecommendationsModule
from iSpy.web.Backend.PluginStatus import PluginStatusModule
from iSpy.web.modules.health import HealthModule

_WEB_ROOT = Path(__file__).resolve().parent.parent


def _get_version() -> str:
    # The version actually running on this board. Deliberately offline: boards
    # sit on an isolated field LAN, so reaching out to PyPI here would just
    # stall the request until it times out - and it answered the wrong question
    # anyway (latest published release, not what this process is running).
    return __version__


class iSpyWebApp:
    def __init__(self, cameras, config):
        self.logger = logging.getLogger(__name__)
        self.config = config
        self._runtime_id = uuid.uuid4().hex
        self._restart_lock = threading.Lock()
        self._restart_pending = False
        self._server = None

        self.flask_app = Flask(
            __name__,
            template_folder=str(_WEB_ROOT / "templates"),
            static_folder=str(_WEB_ROOT / "static"),
        )
        # Bound upload/request bodies so an oversized payload (model, dataset
        # images, plugin) can't be buffered unboundedly into process memory.
        # Model weights (.pt) can approach 1 GB, hence the generous ceiling.
        self.flask_app.config["MAX_CONTENT_LENGTH"] = 1024 * 1024 * 1024
        context = {
            "config": config,
            "cameras": cameras or [],
            "flask_app": self.flask_app,
            "vision_instance": None,  # set later via set_vision_instance()
        }

        self.context = context
        self.flask_app.add_url_rule("/api/runtime", "runtime", self._runtime)
        self.flask_app.add_url_rule("/api/restart", "restart", self._restart, methods=["POST"])

        self.modules: dict[str, WebModule] = {
            "cameras": CamerasModule(context),
            "models": ModelsModule(context),
            "datasets": DatasetsModule(context),
            "viewer3d": Viewer3DModule(context),
            "dashboard": DashboardModule(context),
            "health": HealthModule(context),
            "logs": LogsModule(context),
            "metrics": MetricsModule(context),
            "rollback": RollbackModule(context),
            "settings": SettingsModule(context),
            "onboarding": OnboardingModule(context),
            "setup_wizard": SetupWizardModule(context),
            "recommendations": RecommendationsModule(context),
            "plugin_status": PluginStatusModule(context),
        }

        for name, mod in self.modules.items():
            try:
                mod.register_routes(self.flask_app)
            except Exception:
                self.logger.exception(
                    "Failed to register routes for web module '%s'", name
                )

        self.context["dashboard_module"] = self.modules.get("dashboard")
        self.flask_app.add_url_rule(
            "/", "root", lambda: render_template("dashboard.html")
        )
        self.flask_app.add_url_rule(
            "/api/version", "api_version", lambda: jsonify(version=_get_version())
        )

    def _runtime(self):
        response = jsonify(runtime_id=self._runtime_id, restarting=self._restart_pending)
        response.headers["Cache-Control"] = "no-store"
        return response

    def _restart(self):
        # JSON plus same-origin validation prevents a foreign page from
        # triggering a local restart through a form or cross-origin fetch.
        origin = request.headers.get("Origin")
        if not request.is_json or (origin and origin.rstrip("/") != request.host_url.rstrip("/")):
            return jsonify(error="Restart requires a same-origin JSON request"), 403
        vision = self.context.get("vision_instance")
        if vision is None:
            return jsonify(error="iSpy is still starting"), 503
        if vision.replay_mode:
            return jsonify(error="Stop replay before restarting iSpy"), 409
        with self._restart_lock:
            if not self._restart_pending:
                self._restart_pending = True
                timer = threading.Timer(0.75, vision.request_restart)
                timer.daemon = True
                timer.start()
        return jsonify(success=True, runtime_id=self._runtime_id, restarting=True), 202

    def update(self, frame_data: dict):
        for name, mod in self.modules.items():
            try:
                mod.update(frame_data)
            except Exception:
                self.logger.exception("Web module '%s' update failed", name)

    def set_vision_instance(self, vision):
        self.context["vision_instance"] = vision

    def set_cameras(self, cameras):
        self.context["cameras"] = cameras
        for name, mod in self.modules.items():
            if hasattr(mod, "set_cameras"):
                try:
                    mod.set_cameras(cameras)
                except Exception:
                    self.logger.exception("Web module '%s' set_cameras failed", name)

    def run(self, host="0.0.0.0", port=5000):
        self.start()
        host = os.environ.get("ISPY_WEB_HOST", host)
        port = int(os.environ.get("ISPY_WEB_PORT", port))
        server = make_server(host, port, self.flask_app, threaded=True)
        server.socket.set_inheritable(False)
        self._server = server
        try:
            server.serve_forever()
        finally:
            server.server_close()
            self._server = None

    def start(self):
        for name, mod in self.modules.items():
            if hasattr(mod, "start"):
                try:
                    mod.start()
                except Exception:
                    self.logger.exception("Failed to start web module '%s'", name)

    def stop(self):
        for mod in self.modules.values():
            try:
                mod.stop()
            except Exception:
                self.logger.exception("Error stopping web module")
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


def create_app(cameras, config) -> iSpyWebApp:
    return iSpyWebApp(cameras, config)
