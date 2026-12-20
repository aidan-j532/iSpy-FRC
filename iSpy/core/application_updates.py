"""Staged application-code transactions, owned by the process supervisor.

Writable data and the Python environment are never swapped. Updates requiring
different dependencies are refused rather than damaging the existing environment.
"""
import ast
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile
from urllib.request import Request, urlopen

ROOTS = ("iSpy", "pyproject.toml", "readme.md", "LICENSE", "THIRD_PARTY_LICENSES.md")
LIMIT = 128 * 1024 * 1024
UPDATE_PROTOCOL = 1


class UpdateStore:
    def __init__(self, root=None):
        self.root = Path(root or Path.cwd()).resolve()
        self.directory = self.root / ".ispy-run" / "updates"
        self.file = self.directory / "state.json"

    def state(self):
        if not self.file.exists():
            return {"status": "idle"}
        value = json.loads(self.file.read_text())
        if value.get("status") not in ("pending", "activating", "trial", "applied", "rolled_back"):
            raise ValueError("Invalid update state; retain the update backup for recovery")
        if not re.fullmatch(r"[a-f0-9]{40}", value.get("commit", "")):
            raise ValueError("Invalid update commit")
        if not re.fullmatch(r"update-[a-zA-Z0-9_-]+", value.get("folder", "")):
            raise ValueError("Invalid update folder")
        return value

    def _write(self, state):
        self.directory.mkdir(parents=True, exist_ok=True)
        temporary = self.file.with_suffix(".tmp")
        with temporary.open("w") as stream:
            json.dump(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.file)

    def stage(self, commit, archive):
        if not re.fullmatch(r"[a-f0-9]{40}", commit):
            raise ValueError("An immutable commit is required")
        if self.state()["status"] in ("pending", "activating", "trial"):
            raise ValueError("An update is already pending or being verified")
        if len(archive) > LIMIT:
            raise ValueError("Update archive is too large")
        if any((self.root / name).is_symlink() for name in ROOTS):
            raise ValueError("Linked application roots require a manual update")
        self.directory.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="update-", dir=self.directory))
        staged = folder / "source"
        staged.mkdir()
        try:
            total = 0
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
                for item in bundle:
                    parts = PurePosixPath(item.name).parts
                    if not parts or parts[0] != "iSpy-FRC-" + commit:
                        raise ValueError("Archive revision mismatch")
                    if ".." in parts or "\\" in item.name or ":" in item.name:
                        raise ValueError("Unsafe archive path")
                    if item.isdir():
                        continue
                    if not item.isfile():
                        raise ValueError("Archive links and special files are not permitted")
                    relative = parts[1:]
                    if not relative or relative[0] not in ROOTS:
                        continue
                    if relative[0] != "iSpy" and len(relative) != 1:
                        raise ValueError("Invalid application root")
                    total += item.size
                    if total > LIMIT:
                        raise ValueError("Expanded application exceeds size limit")
                    target = staged.joinpath(*relative)
                    if target.exists():
                        raise ValueError("Duplicate archive file")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.extractfile(item) as source, target.open("wb") as output:
                        shutil.copyfileobj(source, output)
            for name in ("iSpy/__init__.py", "iSpy/core/game_loop.py", "pyproject.toml", "iSpy/core/application_updates.py"):
                if not (staged / name).is_file():
                    raise ValueError("Update lacks required application files")
            protocol = ast.parse((staged / "iSpy/core/application_updates.py").read_bytes())
            if not any(isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "UPDATE_PROTOCOL" for target in node.targets)
                       and isinstance(node.value, ast.Constant) and node.value.value == UPDATE_PROTOCOL for node in protocol.body):
                raise ValueError("Release does not support this manual update protocol; install it manually")
            for file in (staged / "iSpy").rglob("*.py"):
                ast.parse(file.read_bytes(), filename=str(file.relative_to(staged)))
            self._check_dependencies(staged)
            hashes = {p.relative_to(staged).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in staged.rglob("*") if p.is_file()}
            state = {"status": "pending", "commit": commit, "folder": folder.name, "hashes": hashes}
            self._write(state)
            return state
        except Exception:
            shutil.rmtree(folder)
            raise

    def _check_dependencies(self, staged):
        try:
            import tomllib
        except ImportError as exc:
            raise ValueError("Manual source updates require Python 3.11 or newer") from exc
        old = tomllib.loads((self.root / "pyproject.toml").read_text())
        new = tomllib.loads((staged / "pyproject.toml").read_text())
        for key in ("dependencies", "optional-dependencies", "requires-python", "scripts"):
            if old.get("project", {}).get(key) != new.get("project", {}).get(key):
                raise ValueError("This update changes Python requirements or entry points; use a manual installation instead")
        if old.get("build-system") != new.get("build-system"):
            raise ValueError("This update changes the Python build environment; use a manual installation instead")

    def activate(self):
        state = self.state()
        if state["status"] in ("activating", "trial"):
            self.rollback("Previous update did not complete startup verification")
            return False
        if state["status"] != "pending":
            return False
        folder = self.directory / state["folder"]
        staged, backup = folder / "source", folder / "backup"
        try:
            self._validate_stage(staged, state)
        except (ValueError, OSError) as exc:
            state.update(status="rolled_back", message="Update rejected before activation: " + str(exc))
            self._write(state)
            return False
        state.update(status="activating", original=[name for name in ROOTS if (self.root / name).exists()])
        backup.mkdir()
        self._write(state)
        try:
            for name in ROOTS:
                if (self.root / name).exists():
                    os.replace(self.root / name, backup / name)
                if (staged / name).exists():
                    os.replace(staged / name, self.root / name)
            state["status"] = "trial"
            self._write(state)
        except Exception:
            self.rollback("Update activation failed")
            raise
        return True

    def _validate_stage(self, staged, state):
        paths = list(staged.rglob("*"))
        if any(path.is_symlink() for path in paths):
            raise ValueError("Staged links are not permitted")
        actual = {path.relative_to(staged).as_posix() for path in paths if path.is_file()}
        expected = {}
        for name, digest in state["hashes"].items():
            path = PurePosixPath(name)
            if (not path.parts or "\\" in name or path.is_absolute()
                    or ".." in path.parts or path.parts[0] not in ROOTS):
                raise ValueError("Invalid staged path")
            expected[path.as_posix()] = digest
        if actual != set(expected):
            raise ValueError("Staged file set changed after validation")
        for name, digest in expected.items():
            if hashlib.sha256((staged / name).read_bytes()).hexdigest() != digest:
                raise ValueError("Staged update changed after validation")
    def rollback(self, reason):
        state = self.state()
        if state["status"] not in ("activating", "trial"):
            return False
        backup = self.directory / state["folder"] / "backup"
        for name in ROOTS:
            if (backup / name).exists():
                target = self.root / name
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
                os.replace(backup / name, target)
            elif name not in state["original"]:
                target = self.root / name
                if target.is_dir():
                    shutil.rmtree(target)
                elif target.exists():
                    target.unlink()
        state.update(status="rolled_back", message=reason)
        self._write(state)
        return True

    def confirm(self):
        state = self.state()
        if state["status"] == "trial":
            state["status"] = "applied"
            self._write(state)


def download_archive(commit):
    if not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("Invalid commit")
    req = Request("https://codeload.github.com/aidan-j532/iSpy-FRC/tar.gz/" + commit,
                  headers={"User-Agent": "iSpy-FRC-manual-updates"})
    with urlopen(req, timeout=30) as response:
        data = response.read(LIMIT + 1)
    if len(data) > LIMIT:
        raise ValueError("Download exceeds size limit")
    return data
