# iSpy FRC desktop launcher

The Windows EXE and Apple Silicon Mac app contain the application source and uv.
On first launch, a basic setup window asks for the dashboard port and shows
progress while Python, dependencies, and models download. Later launches use
the saved installation. The launcher is an installer/starter, not an updater:
opening, reopening, and restarting never check GitHub or replace an existing
application source tree. Installing a newer launcher also leaves existing code
and dependencies in place. First-time setup can be retried if it did not finish.

Local code edits are preserved automatically; no update opt-out setting is needed.
If source files are missing from an existing installation, startup reports the
problem rather than overwriting the working copy. Application updates are outside
the launcher's scope; Settings → Updates checks and applies updates explicitly.

While iSpy runs, its native control window stays in the taskbar or Dock.
Minimizing or closing the window keeps iSpy running. Opening the launcher again
restores the existing control window. Open Dashboard opens the web interface.
The launcher starts the Python supervisor on the saved port. Restart replaces
the vision runtime while keeping the supervisor running; Stop shuts down both
and exits the launcher. The supervisor also activates pending web-UI updates and
restores the previous code if startup fails.

Settings and models are stored in `%LOCALAPPDATA%/iSpy FRC` on Windows and
`~/Library/Application Support/iSpy FRC` on macOS, outside the app bundle.
The saved dashboard port is in `launcher-settings.json`. Setup diagnostics are
in `launcher.log`. Windows uses the system WebView2 runtime for its native window.

## GitHub releases

For unpublished update testing, explicitly set `ISPY_TEST_UPDATE_MANIFEST` to a
local JSON manifest and enter `local-test` in Settings → Updates. The manifest
contains a 40-character hexadecimal `commit` identity, a sibling `.tar.gz`
`archive` filename, and its SHA256 `sha256`. Apply pins that checksum and uses
the normal validation, supervisor activation, and rollback flow. This feed is
disabled by default; it neither publishes files nor contacts GitHub.

Open **Actions → Release → Run workflow**, choose the branch, and enter a new tag
such as `v3.0.0`. The workflow builds the Windows EXE, Apple Silicon DMG and
(unless unticked) the Orange Pi image from that branch's latest commit. When every
build succeeds, it creates the tag and a **draft** release with all the files and
`checksums.json` (which covers the two installers) attached. Review the draft on
the Releases page, then click **Publish release**. No local build or signing
secrets are required (the Mac app remains ad hoc signed).

If a build fails, no tag or release is created; fix the error and run it again.
To redo a finished draft, delete both the draft and its tag first.

For a build without a release, open **Actions → Desktop installers → Run workflow**.
The same files are available in the completed run's **desktop-installers** artifact
for 14 days.

## Build locally on macOS

```sh
bun install --cwd desktop
bun desktop/build.ts
```

Set `ISPY_BUILD_OUTPUT` to choose the artifact directory. The build produces an
Apple Silicon DMG, an x64 Windows GUI executable, and SHA256 checksums. It checks
download integrity and embeds only the tracked public application source.
macOS builds use an ad hoc signature; distribution signing/notarization needs
the maintainer's signing identity.

```sh
bun test ./desktop/core.test.ts ./desktop/runtime.test.ts ./desktop/environment.test.ts
```

For isolated runtime verification, `--self-test` checks embedded assets, and
`--smoke-test --data-dir <temporary-directory> --port <unused-port>` runs a
camera-free startup/shutdown. `--headless-control --static-camera` supports
automated lifecycle checks through the launcher's loopback control endpoint.
Use those flags only with disposable test data. Normal use requires no terminal.
