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
the launcher's scope; a manual web-UI update flow is a separate future feature.

While iSpy runs, its native control window stays in the taskbar or Dock.
Minimizing or closing the window keeps iSpy running. Opening the launcher again
restores the existing control window. Open Dashboard opens the web interface;
Restart stops the current runtime before starting another; Stop releases the
runtime and exits the launcher completely.

Settings and models are stored in `%LOCALAPPDATA%/iSpy FRC` on Windows and
`~/Library/Application Support/iSpy FRC` on macOS, outside the app bundle.
The saved dashboard port is in `launcher-settings.json`. Setup diagnostics are
in `launcher.log`. Windows uses the system WebView2 runtime for its native window.

## Automatic GitHub releases

After this workflow is merged, create and publish a GitHub release using a tag
that includes the launcher changes. The **Desktop installers** workflow builds
the Windows EXE and Apple Silicon DMG from that tag, verifies them, then attaches
both files and `checksums.json` to the release. Published prereleases work too.
No local build or signing secrets are required (the Mac app remains ad hoc signed).

For a build without publishing, open **Actions → Desktop installers → Run workflow**.
The same files are available in the completed run's **desktop-installers** artifact
for 14 days. Relevant pushes and pull requests also build artifacts, but cannot
upload release assets. Fork pull requests may need maintainer approval to run.
If a release build fails, fix the error and rerun the release workflow; successful
reruns replace assets with the same names. A release must allow asset uploads;
immutable releases need a separate draft-before-publish release process.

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
