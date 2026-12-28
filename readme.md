# iSpy

> FRC vision pipeline for object detection and field mapping. Supports Orange Pi boards with a compatible Rockchip NPU stack, plus RKNN, ONNX, OpenVINO, TFLite, TensorRT, and CoreML backends.

iSpy is a plug-and-play computer vision system for FRC robots. Point a camera at the field, it detects game pieces, converts pixel positions into field-relative coordinates, and publishes them to your robot over NetworkTables.

## Features

- YOLO object detection (any size/format)
- Camera calibration to real-world coordinates
- Object tracking (EMA smoothing, DBSCAN clustering)
- NetworkTables publishing
- Live annotated video over a local web server
- Auto-selects the fastest model format for your hardware
- Process supervisor for crash recovery
- Plugin system (trackers, utilities, frame processors)
- Unit packs and bundles for measurement/output conventions and presets
- Application-agnostic core (FRC specifics live in plugins)

## Quick Start

Install a Linux image for your exact board using its vendor's instructions, then follow the [device setup guide](iSpy-Docs/docs/device-setup.mdx). The repository's image scripts are not a validated image for every board and revision.

For a Linux/macOS development computer or a manually prepared Linux board:

```bash
git clone https://github.com/aidan-j532/iSpy-FRC
cd iSpy-FRC
python -m venv .venv && source .venv/bin/activate
pip install -e .
ispy setup
ispy start
```

`ispy setup` is a destructive, one-time fresh setup. For later runs, use `ispy start`. To install auto-start on Linux without wiping an existing config, use `ispy-install-service`. See [Installation](iSpy-Docs/docs/installation.mdx) for platform details.

## Manual application updates

In Settings → Updates, click **Check** to select the latest stable GitHub release,
or enter a specific tag, branch, or commit. Checking resolves the selection to a
fixed commit; it does not download or install application code. Click **Apply and
restart** separately to download and validate it. Opening Settings, starting the
launcher, and restarting iSpy do not check GitHub automatically. With the web UI
disabled in Game Mode, update routes are unavailable.

Apply requires the process supervisor (`ispy start`) and Python 3.11 or newer.
The supervisor activates staged code before launching the next runtime. A runtime
must report running with its matching process ID for three seconds within a
90-second startup window; otherwise the previous code is restored and started.
The dashboard uses its existing runtime-ID reconnection flow.

Only application code and project metadata are replaced. Settings, models,
recordings, output folders, and the Python environment remain in place. Updates
that change Python requirements, build configuration, or entry points require a
manual installation. Target releases must include the compatible manual-update
protocol; older releases without it are rejected. Update state and successful
installation backups remain under `.ispy-run/updates` for recovery. Native
launcher binaries remain installer-updated.

## Documentation

Full documentation lives in [`iSpy-Docs/`](iSpy-Docs/) and is published on the [project site](https://aidan-j532.github.io/iSpy-FRC/). 
Topics:

- [Getting started](iSpy-Docs/docs/getting-started.mdx)
- [Installation](iSpy-Docs/docs/installation.mdx)
- [Device-specific setup](iSpy-Docs/docs/device-setup.mdx)
- [Configuration](iSpy-Docs/docs/configuration.mdx)
- [Coordinates and units](iSpy-Docs/docs/coordinates-and-distance.mdx)
- [Camera calibration](iSpy-Docs/docs/calibration.mdx)
- [Vision pipelines](iSpy-Docs/docs/vision-pipelines.mdx)
- [Tracking and targeting](iSpy-Docs/docs/tracking-and-targeting.mdx)
- [Robot integration (NetworkTables)](iSpy-Docs/docs/robot-integration.mdx)
- [Web UI and networking](iSpy-Docs/docs/web-ui-and-networking.mdx)
- [Performance and hardware](iSpy-Docs/docs/performance-and-hardware.mdx)
- [CLI reference](iSpy-Docs/docs/cli-reference.mdx)
- [Troubleshooting](iSpy-Docs/docs/troubleshooting.mdx)
- [Development and advanced config](iSpy-Docs/docs/development-and-advanced-config.mdx)

## Hardware

Recommended: an Orange Pi 5 family board with a compatible Rockchip NPU driver and RKNN runtime. Also runs on Raspberry Pi, Jetson, x86 Linux, Intel and Apple Silicon Macs (macOS 13+), and Windows. macOS PyTorch setup requires Python 3.10-3.12 on Intel or Python 3.10-3.13 on Apple Silicon. On Apple Silicon, auto optimization can use TFLite with Python 3.10-3.12; other Mac setups use ONNX. Current Mac inference uses the CPU.

## License

The original iSpy-FRC software is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE).

Copyright 2026 Aidan Jensen.

Third-party components and contributor-owned material may be subject to separate licensing terms. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

Commercial licensing inquiries welcome.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Community plugins: [iSpy-FRC-Plugins](https://github.com/iSpy-Community/iSpy-FRC-Plugins).
