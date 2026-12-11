"""Build the Docusaurus site into the iSpy web app's static docs folder.

The output is committed to git, so a normal `git pull` updates the offline
docs along with the code. Run this script after changing anything in
`iSpy-Docs/` and commit the regenerated `iSpy/web/static/docs/` files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "iSpy-Docs"
BUILD = DOCS / "build"
DEST = ROOT / "iSpy" / "web" / "static" / "offline_docs"


def main() -> int:
    if not (DOCS / "package.json").is_file():
        print(f"Could not find the docs project at {DOCS}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    # Keep the published GitHub Pages site at /iSpy-FRC/ while the copy served
    # by the iSpy web app lives at /offline-docs/. A separate prefix avoids
    # colliding with Docusaurus' own /docs/ route.
    env["ISPY_DOCS_BASE_URL"] = "/offline-docs/"
    npm = "npm.cmd" if os.name == "nt" else "npm"

    if not (DOCS / "node_modules").is_dir():
        print("Installing docs dependencies (npm ci)…")
        subprocess.run([npm, "ci"], cwd=str(DOCS), env=env, check=True)

    if BUILD.exists():
        shutil.rmtree(BUILD)
    print("Building offline docs…")
    subprocess.run([npm, "run", "build"], cwd=str(DOCS), env=env, check=True)

    if not (BUILD / "index.html").is_file():
        print(f"Build did not produce {BUILD / 'index.html'}", file=sys.stderr)
        return 1

    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(BUILD, DEST)
    print(f"Offline docs written to {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
