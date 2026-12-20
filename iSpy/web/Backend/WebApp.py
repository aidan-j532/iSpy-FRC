import base64
import logging
import os
import threading
import uuid
import time
from pathlib import Path
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.serving import make_server

from iSpy import __version__
from iSpy.core import performance
from iSpy.core.control_channel import send_supervisor_command, update_service_state
from iSpy.core.request_auth import remote_denied_message, restart_allowed
from iSpy.supervisor.child import serve_flask, supervisor_enabled, supervisor_running
from iSpy.supervisor.config import allow_remote_restart
from iSpy.supervisor.state import child_snapshot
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
from iSpy.web.modules.updates import UpdatesModule
from iSpy.web.modules.editor import EditorModule
from iSpy.web.modules.support import SupportModule

_WEB_ROOT = Path(__file__).resolve().parent.parent
_LOADING_ICON_PATH = _WEB_ROOT / "static" / "loading.svg"
_LOADING_ICON_SRC: str | None = None

# Prebuilt Docusaurus output committed under static/, so a git pull updates it
# with the rest of the code. Only the two highest performance levels serve it.
_OFFLINE_DOCS_ROOT = _WEB_ROOT / "static" / "offline_docs"
_OFFLINE_DOCS_LEVELS = (3, 4)

_ALWAYS_UPDATE = {"health", "rollback"}


def _loading_icon_src() -> str:
    """Return the loading eye as an inline data URI instead of a static URL.

    The connection-lost overlay is created at the moment the vision process is
    unreachable, so a request for /static/loading.svg can fail (the supervisor
    does not serve static files).  Inlining the bytes keeps the icon available
    even after the server that produced the page is gone.
    """
    global _LOADING_ICON_SRC
    if _LOADING_ICON_SRC is None:
        try:
            raw = _LOADING_ICON_PATH.read_bytes()
        except OSError:
            _LOADING_ICON_SRC = "/static/loading.svg"
        else:
            _LOADING_ICON_SRC = (
                "data:image/svg+xml;base64," + base64.b64encode(raw).decode("ascii")
            )
    return _LOADING_ICON_SRC


def _get_version() -> str:
    return __version__

class iSpyWebApp:
    def __init__(self, cameras, config):
        self.logger = logging.getLogger(__name__)
        self.config = config
        self._runtime_id = uuid.uuid4().hex
        self._restart_lock = threading.Lock()
        self._restart_pending = False
        self._stop_pending = False
        self._server = None

        self.flask_app = Flask(
            __name__,
            template_folder=str(_WEB_ROOT / "templates"),
            static_folder=str(_WEB_ROOT / "static"),
        )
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
        self.flask_app.add_url_rule("/api/stop", "stop", self._stop, methods=["POST"])

        self.flask_app.context_processor(self._template_context)

        self.modules: dict[str, WebModule] = {
            "cameras": CamerasModule(context),
            "editor": EditorModule(context),
            "support": SupportModule(context),
            "models": ModelsModule(context),
            "datasets": DatasetsModule(context),
            "viewer3d": Viewer3DModule(context),
            "dashboard": DashboardModule(context),
            "health": HealthModule(context),
            "logs": LogsModule(context),
            "metrics": MetricsModule(context),
            "rollback": RollbackModule(context),
            "settings": SettingsModule(context),
            "updates": UpdatesModule(context),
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
        self._last_update: dict[str, float] = {}
        self.flask_app.add_url_rule(
            "/", "root", lambda: render_template("dashboard.html")
        )
        self.flask_app.add_url_rule(
            "/api/version", "api_version", lambda: jsonify(version=_get_version())
        )
        self.flask_app.add_url_rule(
            "/offline-docs", "offline_docs_index", self._offline_docs_index
        )
        self.flask_app.add_url_rule(
            "/offline-docs/<path:filename>",
            "offline_docs_file",
            self._offline_docs_file,
        )
        self.flask_app.add_url_rule(
            "/api/supervisor/state",
            "api_supervisor_state",
            self._supervisor_state,
            methods=["GET"],
        )
        self.flask_app.add_url_rule(
            "/api/supervisor/detect",
            "api_supervisor_detect",
            self._supervisor_detect,
            methods=["GET"],
        )
        for action in ("start", "stop", "restart"):
            self.flask_app.add_url_rule(
                f"/api/supervisor/{action}",
                f"api_supervisor_{action}",
                lambda action=action: self._supervisor_action(action),
                methods=["POST"],
            )

    def _supervisor_action_allowed(self) -> bool:
        config = self.context.get("config")
        return restart_allowed(
            request.remote_addr,
            request.headers,
            allow_remote=allow_remote_restart(config) if config is not None else True,
        )

    def _supervisor_state(self):
        return jsonify(child_snapshot())

    def _supervisor_detect(self):
        state = child_snapshot()
        state["detected"] = bool(state.get("managed")) and supervisor_running()
        response = jsonify(state)
        response.headers["Cache-Control"] = "no-store"
        return response

    def _supervisor_action(self, action: str):
        if not self._supervisor_action_allowed():
            config = self.context.get("config")
            return (
                jsonify(
                    ok=False,
                    error=remote_denied_message(allow_remote_restart(config)),
                ),
                403,
            )
        ok, detail = send_supervisor_command(action.upper())
        if not ok:
            return (
                jsonify(
                    ok=False,
                    error=(
                        "iSpy is not running under the process supervisor. "
                        "Start it with 'ispy start' to use restart controls."
                        if detail == "supervisor not running"
                        else detail
                    ),
                ),
                503,
            )
        return jsonify(ok=True)

    def _runtime(self):
        response = jsonify(runtime_id=self._runtime_id, restarting=self._restart_pending)
        response.headers["Cache-Control"] = "no-store"
        return response

    def _json_same_origin(self) -> bool:
        # JSON plus same-origin validation prevents a foreign page from
        # triggering a local restart or stop through a form or cross-origin fetch.
        origin = request.headers.get("Origin")
        return request.is_json and (
            not origin or origin.rstrip("/") == request.host_url.rstrip("/")
        )

    def _restart(self):
        if not self._json_same_origin():
            return jsonify(error="Restart requires a same-origin JSON request"), 403
        if supervisor_running():
            return (
                jsonify(
                    error=(
                        "iSpy is managed by the process supervisor. "
                        "Use the Supervisor control page on port 5000."
                    )
                ),
                409,
            )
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

    def _stop(self):
        if not self._json_same_origin():
            return jsonify(error="Stop requires a same-origin JSON request"), 403
        if supervisor_running():
            return (
                jsonify(
                    error=(
                        "iSpy is managed by the process supervisor. "
                        "Use the Supervisor control page on port 5000."
                    )
                ),
                409,
            )
        vision = self.context.get("vision_instance")
        if vision is None:
            return jsonify(error="iSpy is still starting"), 503
        if vision.replay_mode:
            return jsonify(error="Stop replay before stopping iSpy"), 409
        with self._restart_lock:
            if not self._stop_pending:
                self._stop_pending = True
                timer = threading.Timer(0.75, vision.request_stop)
                timer.daemon = True
                timer.start()
        return jsonify(success=True, runtime_id=self._runtime_id, stopping=True), 202

    def update(self, frame_data: dict):
        profile = performance.get_profile()
        interval = (1.0 / profile.web_update_hz) if profile.web_update_hz > 0 else 0.0
        now = time.perf_counter()
        for name, mod in self.modules.items():
            if interval and name not in _ALWAYS_UPDATE:
                last = self._last_update.get(name)
                if last is not None and (now - last) < interval:
                    continue
            self._last_update[name] = now
            try:
                mod.update(frame_data)
            except Exception:
                self.logger.exception("Web module '%s' update failed", name)

    def anyone_watching(self) -> bool:
        now = time.monotonic()
        for mod in self.modules.values():
            checker = getattr(mod, "has_viewers", None)
            if not callable(checker):
                continue
            try:
                if checker(now):
                    return True
            except Exception:
                return True
        return False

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
        # Detect (don't just trust the ISPY_SUPERVISOR env marker, which can
        # be stale in an unsupervised ispy-run shell): only hand the port
        # over when a supervisor actually answers PING on the control
        # channel. A dead supervisor falls back to binding directly.
        if supervisor_running():
            update_service_state(phase="serving web UI", web_enabled=True)
            serve_flask(self.flask_app, host=host, port=port)
            return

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
        # Keep a local reference: shutdown() lets the serve loop exit, and
        # run()'s finally then clears self._server - dereferencing the
        # attribute afterwards would crash on None during a restart.
        server = self._server
        if server is not None:
            try:
                server.shutdown()
            finally:
                server.server_close()

    @staticmethod
    def _offline_docs_available() -> bool:
        from iSpy.core import performance

        try:
            return (
                performance.get_level() in _OFFLINE_DOCS_LEVELS
                and (_OFFLINE_DOCS_ROOT / "index.html").is_file()
            )
        except Exception:
            return False

    def _offline_docs_index(self):
        if not self._offline_docs_available():
            abort(404)
        return send_from_directory(str(_OFFLINE_DOCS_ROOT), "index.html")

    def _offline_docs_file(self, filename):
        if not self._offline_docs_available():
            abort(404)
        # Docusaurus uses extensionless URLs (e.g. /docs/intro -> intro.html).
        candidate = _OFFLINE_DOCS_ROOT / filename
        if not candidate.suffix and (_OFFLINE_DOCS_ROOT / f"{filename}.html").is_file():
            filename = f"{filename}.html"
        elif candidate.is_dir() and (candidate / "index.html").is_file():
            filename = f"{filename.rstrip('/')}/index.html"
        return send_from_directory(str(_OFFLINE_DOCS_ROOT), filename)

    def _template_context(self):
        config = self.context.get("config", self.config)
        try:
            admin = bool(config.get("admin")) if config is not None else False
        except Exception:
            admin = False
        return {
            "admin": admin,
            "is_admin": admin,
            "supervisor_enabled": supervisor_enabled(),
            "loading_icon_src": _loading_icon_src(),
            "offline_docs_available": self._offline_docs_available(),
        }

def create_app(cameras, config) -> iSpyWebApp:
    return iSpyWebApp(cameras, config)
