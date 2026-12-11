# iSpy FRC desktop launcher

The Windows EXE and Apple Silicon Mac app contain the application source and uv.
On first launch, a basic setup window asks for the dashboard port and shows
progress while Python, dependencies, and models download. Later launches use
the saved installation.

While iSpy runs, its native control window stays in the taskbar or Dock.
Minimizing or closing the window keeps iSpy running. Opening the launcher again
restores the existing control window. Open Dashboard opens the web interface;
Restart stops the current runtime before starting another; Stop releases the
runtime and exits the launcher completely.

Settings and models are stored in `%LOCALAPPDATA%/iSpy FRC` on Windows and
`~/Library/Application Support/iSpy FRC` on macOS, outside the app bundle.
The saved dashboard port is in `launcher-settings.json`. Setup diagnostics are
in `launcher.log`. Windows uses the system WebView2 runtime for its native window.

## Build on macOS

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
