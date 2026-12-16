"""Explicit update selection and staging; activation belongs to the supervisor.

Construction and status reads never check GitHub or download application code.
"""

import json
import hashlib
import os
from pathlib import Path
import re
import threading
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from flask import abort, jsonify, request

from iSpy.core import performance, network_policy
from iSpy.core.request_auth import restart_allowed
from iSpy.web.Backend.WebModule import WebModule
from iSpy.core.application_updates import LIMIT, UpdateStore, download_archive
from iSpy.core.control_channel import send_supervisor_command
from iSpy.supervisor.child import supervisor_running

_API = "https://api.github.com/repos/aidan-j532/iSpy-FRC"
_MAX_RESPONSE = 1024 * 1024


def local_test_candidate():
    """Read only the test feed explicitly configured by this installation."""
    configured = os.environ.get("ISPY_TEST_UPDATE_MANIFEST")
    if not configured:
        raise ValueError("No local test update configured")
    manifest = Path(configured)
    if manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_size > 65536:
        raise ValueError("Invalid local test update manifest")
    data = json.loads(manifest.read_text())
    if (not isinstance(data, dict)
            or not re.fullmatch(r"[a-f0-9]{40}", str(data.get("commit", "")))
            or not re.fullmatch(r"[a-f0-9]{64}", str(data.get("sha256", "")))
            or not re.fullmatch(r"[A-Za-z0-9_-]+\.tar\.gz", str(data.get("archive", "")))):
        raise ValueError("Invalid local test update manifest")
    candidate = {"ref": "local-test", "commit": data["commit"], "kind": "local_test"}
    source = (manifest.parent / data["archive"], data["sha256"])
    return candidate, source


def read_test_archive(source):
    path, expected = source
    if path.is_symlink() or not path.is_file() or path.stat().st_size > LIMIT:
        raise ValueError("Invalid local test archive")
    with path.open("rb") as stream:
        archive = stream.read(LIMIT + 1)
    if len(archive) > LIMIT or hashlib.sha256(archive).hexdigest() != expected:
        raise ValueError("Local test archive changed. Check for updates again.")
    return archive


def _github_json(path):
    req = Request(_API + path, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "iSpy-FRC-manual-updates",
    })
    with urlopen(req, timeout=8) as response:
        body = response.read(_MAX_RESPONSE + 1)
    if len(body) > _MAX_RESPONSE:
        raise ValueError("GitHub response is too large")
    result = json.loads(body)
    if not isinstance(result, dict):
        raise ValueError("Unexpected GitHub response")
    return result


def find_candidate(ref=None, read_json=None):
    """Resolve an explicit ref or latest stable release to an immutable commit."""
    read_json = read_json or _github_json
    release = None
    if ref is not None:
        if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,199}", ref) or ".." in ref:
            raise ValueError("Choose a valid release tag, branch, or commit")
    else:
        try:
            release = read_json("/releases/latest")
        except HTTPError as exc:
            if exc.code != 404:
                raise
            return {"selection_required": True, "message": "No release found. Select a ref explicitly; main is not selected automatically."}
        ref = release.get("tag_name")
        if not isinstance(ref, str) or not ref:
            raise ValueError("GitHub release has no tag")
    commit = read_json("/commits/" + quote(ref, safe=""))
    sha = commit.get("sha")
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("GitHub returned an invalid commit")
    return {"ref": ref, "commit": sha, "kind": "release" if release else "selected_ref", "apply_supported": False}


class UpdatesModule(WebModule):
    plugin_name = "updates"

    def __init__(self, context):
        super().__init__(context)
        self._selection = None
        self._local_archive = None
        self._lock = threading.Lock()
        self._busy = False
        self._error = None
        self.store = UpdateStore()

    def register_routes(self, app):
        app.add_url_rule("/api/updates/check", "updates_check", self._check, methods=["POST"])
        app.add_url_rule("/api/updates/apply", "updates_apply", self._apply, methods=["POST"])
        app.add_url_rule("/api/updates/status", "updates_status", self._status)

    def _authorize(self):
        if not performance.effective_app_mode(self.context.get("config")):
            abort(404)
        if network_policy.is_offline():
            return jsonify(error="Update checks are unavailable while offline mode is enabled"), 503
        origin = request.headers.get("Origin")
        if (not request.is_json or (origin and origin != request.host_url.rstrip("/"))
                or not restart_allowed(request.remote_addr, request.headers, allow_remote=False)):
            return jsonify(error="Update checks require a local or administrator, same-origin JSON request"), 403

    def _check(self):
        denied = self._authorize()
        if denied is not None:
            return denied
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify(error="Expected an update selection object"), 400
        if "ref" in body and (not isinstance(body["ref"], str) or not body["ref"]):
            return jsonify(error="Choose a nonempty ref or omit it to check releases"), 400
        try:
            if body.get("ref") == "local-test":
                candidate, local_archive = local_test_candidate()
            else:
                candidate, local_archive = find_candidate(body.get("ref")), None
            candidate["apply_supported"] = supervisor_running()
            with self._lock:
                if self._busy:
                    return jsonify(error="An update is being staged"), 409
                self._selection = candidate if candidate.get("commit") else None
                self._local_archive = local_archive
            return jsonify(candidate)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
        except (HTTPError, URLError, TimeoutError, OSError):
            return jsonify(error="GitHub could not be reached or the selected ref was not found. No files were changed."), 502

    def _status(self):
        if not performance.effective_app_mode(self.context.get("config")):
            abort(404)
        if not restart_allowed(request.remote_addr, request.headers, allow_remote=False):
            abort(403)
        state = self.store.state()
        return jsonify(status=state["status"], commit=state.get("commit"),
                       message=self._error or state.get("message"), busy=self._busy)

    def _apply(self):
        denied = self._authorize()
        if denied is not None:
            return denied
        if not supervisor_running():
            return jsonify(error="Start iSpy through its supervisor before applying an update"), 409
        body = request.get_json(silent=True)
        with self._lock:
            if self._busy or self.store.state()["status"] in ("pending", "activating", "trial"):
                return jsonify(error="An update is already pending"), 409
            if not isinstance(body, dict) or not self._selection or body.get("commit") != self._selection["commit"]:
                return jsonify(error="Check and explicitly select an update before applying it"), 409
            commit = body["commit"]
            local_archive = self._local_archive
            self._busy, self._error = True, None
        threading.Thread(target=self._stage, args=(commit, local_archive), name="ispy-update-stage", daemon=True).start()
        return jsonify(staging=True, commit=commit), 202

    def _stage(self, commit, local_archive=None):
        try:
            archive = read_test_archive(local_archive) if local_archive else download_archive(commit)
            self.store.stage(commit, archive)
            ok, detail = send_supervisor_command("RESTART")
            if not ok:
                raise RuntimeError("Update staged; supervisor restart failed: " + detail)
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._busy = False
