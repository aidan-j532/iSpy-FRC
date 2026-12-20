import argparse
import copy
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import time as _time
import cv2
from pathlib import Path

from PIL import Image

from iSpy.boot.args import add_boot_arguments, runtime_child_arguments
from iSpy.config.iSpyConfig import get_pipeline_name, iSpyConfig
from iSpy.dataset.dataset import get_active_dataset_dir
from iSpy.validations.validate_system import validate_system
from iSpy.vision.metadata import (
    metadata_from_pt,
    metadata_path_for,
    read_metadata,
    write_metadata,
)
from iSpy.vision.pipelines import get_pipeline_classes

logger = logging.getLogger("iSpy.boot.boot")
logging.getLogger().setLevel(logging.INFO)

_BOOT_DIR = Path(__file__).resolve().parent
_PACKAGE_ROOT = Path(__file__).resolve().parent
_PROJECT_ROOT = Path.cwd().resolve()

_READINESS_POLL_S = 2.0
_READINESS_WAIT_TIMEOUT_S = 1200

# grab real stdout/stderr before anything swaps sys.stdout so silencing 3rd-party
# libs cant kill my logging
_REAL_STDOUT_FD = os.dup(1)
_REAL_STDERR_FD = os.dup(2)
# Log messages can contain characters outside the legacy locale encoding
# (device format strings, arrows, ellipses, ...). A stream bound to that encoding
# with strict errors makes StreamHandler.emit raise, and logging then prints
# the "--- Logging error ---" block for every such record. Bind UTF-8 with
# replacement instead; the UTF-8 file handler keeps the original characters.
_REAL_STDOUT = os.fdopen(
    _REAL_STDOUT_FD, "w", buffering=1, closefd=False,
    encoding="utf-8", errors="replace",
)
_REAL_STDERR = os.fdopen(
    _REAL_STDERR_FD, "w", buffering=1, closefd=False,
    encoding="utf-8", errors="replace",
)

def _remove_path_for_cleanup(path: Path) -> None:
    def onerror(func, p, exc_info):
        try:
            os.chmod(p, 0o777)
            func(p)
        except OSError:
            pass

    shutil.rmtree(str(path), onerror=onerror)

def _coerce_camera_source(path):
    # OpenCV treats string sources as filenames, so a discovered index such as
    # "0" must become an int before it can be opened as a camera.
    if isinstance(path, str) and path.isdigit():
        return int(path)
    return path

def _probe_capture_backends() -> list[int]:
    from iSpy.vision.Cameras.base import CameraBase

    backends = list(CameraBase._get_capture_backend_candidates())
    if sys.platform == "win32":
        # Runtime capture prefers DirectShow on Windows; keep that preference
        # here and fall back to the shared backend list.
        backends = [cv2.CAP_DSHOW] + [
            backend for backend in backends if backend != cv2.CAP_DSHOW
        ]
    return backends

def _is_placeholder_camera(name, cam) -> bool:
    # A fresh config ships one "default_cam" with source 0. That is a
    # placeholder, not a user choice, so first boot should probe and replace it.
    return (
        name == "default_cam"
        and isinstance(cam, dict)
        and cam.get("source") in (None, "", 0, "0")
        and not cam.get("device_id")
    )

def _bootstrap_default_camera(config: iSpyConfig):
    from iSpy.web.modules.cameras import CamerasModule
    from iSpy.vision.Cameras import _discovery
    from iSpy.vision.Cameras.OpenCVCamera import OpenCVCamera

    cams = config.get("camera_configs", {})
    if cams and any(
        not _is_placeholder_camera(name, cam) for name, cam in cams.items()
    ):
        return  # already has something real

    devices = _discovery.probe_opencv_devices()
    if not devices:
        logger.warning(
            "No cameras detected at first boot - leaving default placeholder config."
        )
        return

    # option A: rank cameras by fps and pick the best one
    best_dev = None
    best_fps = 0
    backends = _probe_capture_backends()

    for dev in devices:
        source = _coerce_camera_source(dev.get("path"))
        name = dev.get("name", f"Camera {source}")
        cap = None
        for backend in backends:
            try:
                candidate = cv2.VideoCapture(source, backend)
            except Exception as exc:
                logger.debug(
                    "Camera probe backend %s failed for %s: %s",
                    backend,
                    source,
                    exc,
                )
                continue
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()
        if cap is None:
            continue
        for _ in range(3):
            cap.read()
        start = time.perf_counter()
        frames = 0
        for _ in range(20):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                frames += 1
            else:
                break
        cap.release()
        elapsed = time.perf_counter() - start
        if elapsed > 0:
            fps = frames / elapsed
        else:
            fps = 0

        if fps > best_fps:
            best_fps = fps
            best_dev = dev

    # fallback to option B if no camera could be opened
    if best_dev is None:
        logger.warning(
            "No cameras accessible at first boot - proceeding without default camera. "
            "Add a camera via the web UI."
        )
        return

    dev = best_dev
    source = _coerce_camera_source(dev.get("path"))
    name = "camera_1"
    default_cam = config.default_config["camera_configs"]["default_cam"]
    cam_cfg = json.loads(json.dumps(default_cam))
    cam_cfg["name"] = name
    cam_cfg["source"] = source
    cam_cfg["device_id"] = dev.get("device_id")
    config.set("camera_configs", {name: cam_cfg})
    config.save()
    logger.info(
        "First boot: auto-configured camera '%s' -> %s (pipeline=%s, FPS=%.1f)",
        name,
        source,
        get_pipeline_name(cam_cfg),
        best_fps,
    )

_USB_ID_RE = re.compile(r"VID_[0-9A-F]+&PID_[0-9A-F]+(?:&MI_\d+)?", re.IGNORECASE)
_IMAGE_SOURCE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")

def _usb_signature(device_id) -> str | None:
    if not isinstance(device_id, str):
        return None
    m = _USB_ID_RE.search(device_id.upper())
    return m.group(0) if m else None

def _is_non_device_source(source) -> bool:
    # network streams and image files arent pluggable hardware, dont report a
    # camera just because no local capture device matches them
    if not isinstance(source, str):
        return False
    return "://" in source or source.lower().endswith(_IMAGE_SOURCE_EXTS)

def _camera_present(
    cam_cfg: dict, probed_ids: set, probed_paths: set, probed_sigs: set
) -> bool:
    device_id = cam_cfg.get("device_id")
    source = cam_cfg.get("source")
    if _is_non_device_source(source):
        return True
    if device_id:
        if str(device_id) in probed_ids:
            return True
        sig = _usb_signature(device_id)
        if sig and sig in probed_sigs:
            return True  # same physical cam, different usb port
    src_str = str(source)
    if src_str in probed_paths:
        return True
    if isinstance(source, str) and ("/" in source or "\\" in source):
        # path-like sources (/dev/video0) are more are stable ids
        return os.path.exists(source)
    return not device_id

def cleanup_missing_cameras(config: iSpyConfig) -> None:
    cams = {
        k: v
        for k, v in (config.get("camera_configs") or {}).items()
        if isinstance(v, dict)
    }
    if len(cams) <= 1:
        return

    try:
        from iSpy.web.modules.cameras import (
            CamerasModule,
        )  # same probing the web ui uses

        devices = CamerasModule({})._probe_devices()
    except Exception as exc:
        logger.warning("Boot camera cleanup skipped - device probe failed: %s", exc)
        return
    if not devices:
        logger.info(
            "Boot camera cleanup skipped - no capture devices detected, "
            "probe results not trustworthy."
        )
        return

    probed_ids = {str(d.get("device_id")) for d in devices if d.get("device_id")}
    probed_paths = {str(d.get("path")) for d in devices if d.get("path")}
    probed_sigs = {s for s in (_usb_signature(i) for i in probed_ids) if s}

    missing = [
        name
        for name, cfg in cams.items()
        if not _camera_present(cfg, probed_ids, probed_paths, probed_sigs)
    ]
    if not missing:
        return

    # never retire everythin, validate_system and the vision core both need at
    # least one configured camera to boot
    if len(missing) >= len(cams):
        kept = next(iter(cams))
        missing = [name for name in missing if name != kept]
        logger.warning(
            "Every configured camera is missing from the system - keeping "
            "'%s' anyway so the boot still has something to run. ",
            kept,
        )

    from iSpy.web.Backend.save_store import read, write

    profiles = read("camera_profiles", {}) or {}
    for name in missing:
        entry = cams.pop(name)
        device_id = entry.get("device_id")
        if device_id:
            profiles[device_id] = entry
        logger.info(
            "Boot camera cleanup: camera '%s' (%s) is gone from the system - "
            "removed from config, settings saved%s.",
            name,
            entry.get("source"),
            " under its device profile" if device_id else "",
        )
    config.set("camera_configs", cams)
    write("camera_profiles", profiles)
    config.save()

def _arm_offline_mode_early() -> None:
    # read offline_mode straight off disk before setup_files pulls the default
    # models (that runs before the full ispyconfig exists); failures fall
    # through
    from iSpy.core import network_policy

    if network_policy.is_offline():
        return
    try:
        config_path = search_for_config()
        if not config_path:
            return
        with open(config_path, "r", encoding="utf-8-sig") as fh:
            data = json.load(fh)
        if isinstance(data, dict) and data.get("offline_mode"):
            network_policy.set_offline(True, "config")
    except Exception:
        return

def _apply_offline_mode(config: iSpyConfig) -> None:
    # arm the policy from the loaded config. game mode (or an inherited
    # ISPY_OFFLINE) may have turned it on already - never downgrade that
    from iSpy.core import network_policy

    if network_policy.is_offline():
        return
    if config.get("offline_mode", False):
        network_policy.set_offline(True, "config")

def _consume_game_mode_web_off(config: iSpyConfig) -> None:
    # this is the one time turn off web mode for gaem
    backup = config.get("game_mode_app_mode_backup")
    if backup is not None:
        config.config["app_mode"] = backup
        config.set("game_mode_app_mode_backup", None)
        config.save(quiet=True)
        logger.warning(
            "Game Mode: restoring app_mode=%r - web UI back on for this run.",
            backup,
        )
        return

    if not config.get("game_mode_web_off_next_run", False):
        return

    logger.warning("Game Mode: web UI disabled for this run only.")
    # offline is forced for the run, in-memory only - a crash mid-run must
    # never leave offline_mode stuck on in config.json
    from iSpy.core import network_policy

    network_policy.set_offline(True, "game_mode")
    config.set("game_mode_app_mode_backup", config.get("app_mode", True))
    config.config["app_mode"] = False
    config.set("game_mode_web_off_next_run", False)
    config.save(quiet=True)

def _close_logging_handlers() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        try:
            root.removeHandler(handler)
            handler.flush()
            handler.close()
        except Exception:
            pass

def _configure_quiet_logging() -> None:
    _close_logging_handlers()

    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.propagate = False

    class _iSpyLogFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            name = record.name or ""
            return name == "root" or name == "__main__" or name.startswith("iSpy")

    formatter = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    # bind to the real stdout captured before sys.stdout gets swapped, so
    # silencing 3rd-party libs cant kill my logging
    stream_handler = logging.StreamHandler(_REAL_STDOUT)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(_iSpyLogFilter())
    root.addHandler(stream_handler)

    log_path = Path.cwd() / "Outputs" / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_iSpyLogFilter())
    root.addHandler(file_handler)

    logging.getLogger("iSpy").setLevel(logging.INFO)
    for name in list(logging.Logger.manager.loggerDict):
        if name != "__main__" and not name.startswith("iSpy"):
            logging.getLogger(name).setLevel(logging.WARNING)

def search_for_config():
    config_dir = _PROJECT_ROOT / "Config"
    if not config_dir.exists():
        return None
    config_files = sorted(config_dir.rglob("*.json"))
    if not config_files:
        return None
    non_default = [f for f in config_files if f.name != "config.json"]
    chosen = non_default[0] if non_default else config_files[0]
    logger.info("Found config: %s -> using %s", len(config_files), chosen)
    return str(chosen)

def setup_files(fresh: bool = False):
    yolo_dir = _PROJECT_ROOT / "YoloModels"
    config_dir = _PROJECT_ROOT / "Config"
    outputs_dir = _PROJECT_ROOT / "Outputs"
    dataset_dir = get_active_dataset_dir()

    removed = []
    if fresh:
        # Release the boot log before Outputs/ is deleted: Windows refuses to
        # remove an open file, and macOS would keep writing to an unlinked
        # inode instead of the recreated log.
        _close_logging_handlers()
        for d in [yolo_dir, config_dir, outputs_dir, dataset_dir]:
            if d.exists():
                _remove_path_for_cleanup(d)
                removed.append(d)

    yolo_dir.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    for fmt in ["pytorch", "onnx", "tflite", "rknn", "openvino", "coreml", "engine"]:
        (yolo_dir / fmt).mkdir(parents=True, exist_ok=True)

    if fresh:
        _configure_quiet_logging()
        for d in removed:
            logger.info("boot -f: deleted generated %s", d)

    # default models (detect, pose, v26 fuel) are no longer bundled in the repo
    from iSpy.boot.default_models import (
        download_default_models,
        write_default_models_license,
    )

    download_default_models(fresh=fresh)
    write_default_models_license()

def _ensure_model_metadata() -> None:
    # .pt sidecars are generated with torch, so this must run after runtime
    # dependency provisioning - on a fresh install torch is not there yet
    # when setup_files() downloads the default models.
    pytorch_dir = _PROJECT_ROOT / "YoloModels" / "pytorch"
    for pt_file in pytorch_dir.glob("*.pt"):
        meta_path = metadata_path_for(pt_file)
        try:
            meta = read_metadata(pt_file)
            if not meta:
                logger.info("Generating metadata for %s", pt_file.name)
                meta = metadata_from_pt(pt_file)

            write_metadata(meta_path, meta)
            logger.info("Wrote metadata %s", meta_path.name)

        except Exception as e:
            logger.warning("Could not generate metadata for %s: %s", pt_file.name, e)

def _wait_for_pipeline_ready(
    config: iSpyConfig, pipeline_classes: dict[str, type]
) -> None:
    from iSpy.config.iSpyConfig import iSpyCameraConfig

    cams = {
        k: v
        for k, v in config.config.get("camera_configs", {}).items()
        if isinstance(v, dict)
    }
    if not cams:
        raise RuntimeError("No cameras configured - nothing to boot.")

    default_pipeline = get_pipeline_name(
        config.default_config.get("camera_configs", {}).get("default_cam", {})
    )
    instances: dict[str, object] = {}
    try:
        for name, cam_cfg in cams.items():
            pipeline = (
                get_pipeline_name(cam_cfg)
                if isinstance(cam_cfg, dict)
                else default_pipeline
            )
            cls = pipeline_classes.get(pipeline)
            if cls is None:
                raise RuntimeError(
                    f"Camera '{name}' uses unknown pipeline '{pipeline}' - cannot boot."
                )
            try:
                inst = cls(iSpyCameraConfig(cam_cfg), config, None)
            except Exception as e:
                raise RuntimeError(
                    f"Camera '{name}' pipeline '{pipeline}' failed to construct: {e}"
                ) from e
            instances[name] = inst

        if not instances:
            raise RuntimeError("No loadable pipelines to boot - aborting.")

        deadline = _time.monotonic() + _READINESS_WAIT_TIMEOUT_S
        logger.info(
            "Waiting for %d camera pipeline(s) to become ready (background "
            "preparation may still be running)...",
            len(instances),
        )
        pending = set(instances)
        last_status: dict[str, str] = {n: "" for n in instances}
        while pending and _time.monotonic() < deadline:
            for name in tuple(pending):
                inst = instances[name]
                try:
                    ready, status = inst.is_ready()
                except Exception as e:
                    ready, status = False, f"error: {e}"
                if status != last_status[name]:
                    logger.info("  camera %-16s -> %s", name, status)
                    last_status[name] = status
                if "error:" in status and not ready:
                    raise RuntimeError(
                        f"Camera '{name}' pipeline entered an unrecoverable error "
                        f"state: {status}"
                    )
                if ready:
                    pending.discard(name)
            if pending:
                _time.sleep(_READINESS_POLL_S)

        if pending:
            detail = "; ".join(
                f"camera '{name}' -> {instances[name].is_ready()[1]}"
                for name in sorted(pending)
            )
            raise RuntimeError(
                f"Timed out waiting for pipeline readiness after "
                f"{_READINESS_WAIT_TIMEOUT_S}s: {detail}"
            )
        logger.info("All camera pipelines ready.")
    finally:
        for name, inst in instances.items():
            destroy = getattr(inst, "destroy", None)
            if callable(destroy):
                try:
                    destroy()
                except Exception:
                    logger.warning(
                        "Could not destroy readiness probe for camera '%s'.",
                        name,
                        exc_info=True,
                    )

def _recorded_cameras(session_path: str | Path) -> list[str]:
    from iSpy.core.rollback import _iter_segments

    path = Path(session_path).expanduser().resolve()
    if path.is_file() and path.suffix.lower() in (".avi", ".mp4"):
        return [path.stem]
    cameras = []
    for segment in _iter_segments(path):
        for name in segment.get("cams") or []:
            if name not in cameras:
                cameras.append(name)
    return cameras

def build_replay_camera_configs(
    config: iSpyConfig,
    session_path: str | Path,
    speed: float = 1.0,
    loop: bool = True,
    camera: str = "",
) -> dict[str, dict]:
    import copy

    from iSpy.vision.Cameras.ReplayCamera import ReplayCamera

    replay_path = Path(session_path).expanduser().resolve()
    if not replay_path.exists():
        raise FileNotFoundError(f"Replay session or clip not found: {replay_path}")
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("--replay-speed must be greater than zero.")

    available_cameras = _recorded_cameras(replay_path)
    if not available_cameras:
        raise RuntimeError(f"No recorded cameras found in {replay_path}.")
    selected_cameras = available_cameras
    if camera:
        matched = next(
            (
                name
                for name in available_cameras
                if str(name).casefold() == str(camera).casefold()
            ),
            None,
        )
        if matched is None:
            raise ValueError(
                f"Camera {camera!r} is not recorded in {replay_path}; "
                f"available cameras: {', '.join(available_cameras)}"
            )
        selected_cameras = [matched]

    camera_configs = config.get("camera_configs", {})
    template = next(
        (value for value in camera_configs.values() if isinstance(value, dict)), None
    )
    if template is None:
        template = config.default_config["camera_configs"]["default_cam"]

    built = {}
    session_meta_path = replay_path / "session.json" if replay_path.is_dir() else None
    session_meta = {}
    if session_meta_path is not None and session_meta_path.is_file():
        try:
            session_meta = json.loads(session_meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Could not read replay session metadata: {exc}") from exc

    for selected_camera in selected_cameras:
        clips = ReplayCamera._resolve_clips(
            {"source": str(replay_path), "replay_cam": selected_camera}
        )
        replay_config = copy.deepcopy(template)
        replay_config.update(
            name=f"replay_{selected_camera}",
            camera_type="replay",
            source=str(replay_path),
            replay_cam=selected_camera,
            replay_speed=speed,
            replay_loop=loop,
            loop=loop,
        )
        recorded = (session_meta.get("cameras") or {}).get(selected_camera, {})
        if isinstance(recorded, dict):
            for key in ("x", "y", "height", "yaw", "pitch", "calibration"):
                if key in recorded:
                    replay_config[key] = copy.deepcopy(recorded[key])
            pipeline_name = recorded.get("pipeline")
            if (
                isinstance(pipeline_name, str)
                and pipeline_name
                and isinstance(replay_config.get("pipeline"), dict)
            ):
                pipeline = replay_config.get("pipeline")
                pipeline = copy.deepcopy(pipeline)
                pipeline["name"] = pipeline_name
                replay_config["pipeline"] = pipeline
        if clips:
            replay_config["replay_clips"] = [str(path) for path in clips]
        built[f"replay_{selected_camera}"] = replay_config

    return built

def _configure_replay(
    config: iSpyConfig,
    source: str,
    camera_name: str | None,
    speed: float,
    loop: bool,
) -> None:
    replay_cameras = build_replay_camera_configs(
        config, source, speed, loop, camera_name or ""
    )
    config.set("camera_configs", replay_cameras)

    plugins = copy.deepcopy(config.get("plugins", {}))
    utilities = plugins.get("utilities", {})
    if isinstance(utilities, dict):
        # drop utilities that declare themselves disabled in replay mode
        # (e.g. the network table handler) without hard-coding their names.
        # discovery is best-effort; fall back to the well-known name
        to_drop = []
        try:
            from iSpy.plugins._loader import load_plugins
            from iSpy.plugins.bases import UtilityBase

            plugin_root = _PROJECT_ROOT / "plugins"
            utility_classes = load_plugins(plugin_root / "utilities", UtilityBase)
            to_drop = [
                name
                for name in list(utilities)
                if getattr(utility_classes.get(name), "disabled_in_replay", False)
            ]
        except Exception:
            pass
        if not to_drop and "FRC/network_table_handler" in utilities:
            to_drop = ["FRC/network_table_handler"]
        for name in to_drop:
            utilities.pop(name, None)
        plugins["utilities"] = utilities
    config.set("plugins", plugins)

    rollback = copy.deepcopy(config.get("rollback", {}))
    if isinstance(rollback, dict):
        rollback["enabled"] = False
        config.set("rollback", rollback)

    os.environ["ISPY_REPLAY_MODE"] = "1"
    clip_count = sum(len(entry.get("replay_clips", [])) for entry in replay_cameras.values())
    logger.info(
        "Replay mode: %d clip(s), cameras=%s, speed=%.2fx, loop=%s",
        clip_count,
        ", ".join(replay_cameras),
        speed,
        loop,
    )

def cleanup_broken_images(config: iSpyConfig) -> None:
    # delte/move broken images
    dataset_dir = get_active_dataset_dir()
    trash_dir = dataset_dir / "Trash"
    trash_dir.mkdir(parents=True, exist_ok=True)

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for file in dataset_dir.rglob("*"):
        if not file.is_file():
            continue
        if file.suffix.lower() not in image_extensions:
            continue
        if trash_dir in file.parents:
            continue

        try:
            with Image.open(file) as img:
                img.verify()

            with Image.open(file) as img:
                img.load()

        except Exception as exc:
            logger.warning(
                "Broken image, moving to Trash: %s -> %s",
                file,
                exc,
            )

            destination = trash_dir / file.name

            if destination.exists():
                stem = destination.stem
                suffix = destination.suffix
                counter = 1

                while destination.exists():
                    destination = trash_dir / f"{stem}_{counter}{suffix}"
                    counter += 1

            shutil.move(str(file), str(destination))

def _runtime_dependency_backends(config) -> list[str]:

    from iSpy.boot.backend_deps import backends_for_config

    data = getattr(config, "config", None)
    if not isinstance(data, dict):
        data = {}
    backends = backends_for_config(data)
    if not backends:
        # no model-backed camera (or a config we couldnt inspect): keep the
        # documented .pt baseline usable rather than silently leaving torch out
        backends = ["pytorch"]
    return backends

def _provision_runtime_dependencies(config, *, fresh: bool):

    from iSpy.boot import backend_deps
    from iSpy.core import network_policy

    online = not network_policy.is_offline()
    auto_install = bool(fresh and online)
    if fresh:
        # on a fresh install, provision inference runtimes for every backend so
        # all backends tested by ispy-bench --all-backends work out of the box.
        # the registry's resolvers already handle platform compatibility
        # (unsupported/manual backends are skipped, not errors)
        backends = backend_deps.all_backend_names()
        logger.info(
            "Fresh install: provisioning inference runtimes for all backends: %s",
            ", ".join(backends),
        )
    else:
        backends = _runtime_dependency_backends(config)
        logger.info("Runtime backend dependencies: %s", ", ".join(backends))
    report = backend_deps.ensure_backends(
        backends,
        auto_install=auto_install,
    )
    for line in report.lines():
        logger.info("%s", line)

    for result in report.manual_requirements:
        if result.status == "unsupported":
            logger.warning(
                "Backend %s is not supported on this platform: %s",
                result.backend,
                result.detail,
            )
        else:
            logger.warning(
                "Backend %s needs manual installation: %s",
                result.backend,
                result.detail,
            )

    if fresh and online:
        backend_deps.raise_for_actionable_failures(report)
    elif fresh and not online and not report.ok:
        logger.warning(
            "Offline mode: missing runtime dependencies were not installed. "
            "Reconnect and rerun 'ispy-boot -f'."
        )
    elif report.actionable_failures:
        logger.error(
            "Missing runtime dependencies for: %s. Run 'ispy-boot -f' to "
            "install/repair them.",
            ", ".join(item.backend for item in report.actionable_failures),
        )
    return report

def on_boot(
    install_service: bool = False,
    fresh: bool = False,
    wait: bool = False,
    force_web: bool = False,
):
    _configure_quiet_logging()
    logger.info("ispy-boot python: executable=%r prefix=%r", sys.executable, sys.prefix)

    # level 0 turns the web off, so force it on for this run only (not saved)
    # while the settings slider has to stay reachable
    if force_web:
        os.environ["ISPY_FORCE_WEB"] = "1"
        logger.warning(
            "ISPY_FORCE_WEB: forcing the web UI on for this run only "
            "(nothing is saved)."
        )

    # offline mode must be known before setup_files downloads default models
    # (a full ispyconfig does not exist yet at that point)
    _arm_offline_mode_early()

    if fresh:
        logger.info("boot -f: forcefully fresh installation state")
        setup_files(fresh=True)
        config_path = str(_PROJECT_ROOT / "Config" / "config.json")
        config = iSpyConfig(config_path, create=True)
        _bootstrap_default_camera(config)

        # the unified setup/repair path. mandatory/actionable failures raise
        # DependencyProvisionError instead of being logged and forgotten
        logger.info("First-boot dependency provisioning starting...")
        _provision_runtime_dependencies(config, fresh=True)
    else:
        setup_files(fresh=False)
        config_path = search_for_config()
        if not config_path:
            raise RuntimeError(
                "No configuration found. First-run initialization is only "
                "performed by 'boot -f' (forcefully fresh) - run that first."
            )
        logger.info("Using existing config: %s", config_path)
        config = iSpyConfig(config_path, create=False)
        # verify (do not install) on ordinary boots; -f is the repair entry
        _provision_runtime_dependencies(config, fresh=False)

    # needs torch from the provisioning above (a fresh install has none yet)
    _ensure_model_metadata()

    _consume_game_mode_web_off(config)
    _apply_offline_mode(config)

    # resolve the performance profile once, in memory - the web-on/off decision,
    # the vision loop and every web module read this one value
    from iSpy.core import performance

    performance.arm_from_config(config)

    # Check internet_connection after the full config is loaded.
    # If the user requested internet connection monitoring and the probe fails,
    # set an offline reason (but never downgrade an explicit config/game_mode
    # /environment reason that is already active).
    from iSpy.core import network_policy
    if config.get("internet_connection", False):
        if not network_policy.is_offline():
            network_policy.set_offline(
                True,
                "internet_connection",
            )
        else:
            # there is already an explicit reason; do not downgrade it
            pass

    cleanup_missing_cameras(config)
    cleanup_broken_images(config)

    if not validate_system():
        raise RuntimeError("System validation failed. Aborting boot.")

    pipeline_classes = get_pipeline_classes()
    if wait:
        _wait_for_pipeline_ready(config, pipeline_classes)
    config.save(quiet=True)
    logger.info("Boot sequence complete.")

    # start udp announce beacon so tools/find_ispy.py can locate this board
    try:
        from iSpy.boot.announce import start_announcer

        start_announcer(daemon=True)
        logger.info("UDP announce beacon started.")
    except Exception as exc:
        logger.warning("Could not start UDP announcer (non-fatal): %s", exc)

    if install_service:
        install_script = str(_BOOT_DIR / "install.py")
        try:
            subprocess.run(
                [sys.executable, install_script], check=True, cwd=str(_PROJECT_ROOT)
            )
        except subprocess.CalledProcessError as e:
            logger.error("Failed to run install.py: %s", e)
            raise RuntimeError("Boot failed during service installation.")
    else:
        logger.info("Skipping service installation. Run with -s to install.")

    return config

def _run_game_loop_inline(config, args) -> None:
    """Run the runtime loop inline (supervisor disabled: CI/chroot/tests)."""
    if getattr(args, "replay", ""):
        _configure_replay(
            config,
            args.replay,
            args.replay_cam,
            args.replay_speed,
            loop=not args.replay_no_loop,
        )
    from iSpy.core.game_loop import main as game_loop_main

    game_loop_main(config, dry=getattr(args, "dry", False))


def _run_after_boot(config, args) -> int:
    """Start the supervisor, or run the loop inline when supervision is off.

    Shared by the normal boot path and ``ispy setup --first-time``, which has
    already completed the fresh boot sequence before calling this.
    """
    from iSpy.supervisor.config import supervisor_disabled

    if supervisor_disabled():
        _run_game_loop_inline(config, args)
        return 0

    from iSpy.supervisor.process import run_supervisor

    return run_supervisor(runtime_child_arguments(args), autostart=True)


def _boot_then_run(args, *, fresh: bool = False) -> int:
    """Run the boot sequence, then hand off to the supervisor / runtime.

    ``ispy-boot`` (and ``ispy start``, which delegates here) owns setup,
    validation and the boot unit tests. Only when boot succeeds does it
    start the process supervisor, which spawns the runtime vision process
    (``ispy-run``, ``iSpy.core.game_loop``) as its child. A fresh-only
    boot (``-f`` with no replay/dry) is setup-only and exits - installers
    and image builders depend on that. When the supervisor is disabled
    (CI/chroot/``ISPY_NO_SUPERVISOR``) the runtime runs inline instead.
    """
    fresh_only = bool(
        fresh and not getattr(args, "replay", "") and not getattr(args, "dry", False)
    )
    install_service = bool(getattr(args, "service", False))
    # Installing the service while we are about to run in the foreground
    # would start a second supervisor fighting for port 5000. Enable the
    # unit for the next boot, but defer its start (setup-only boots with
    # -s have no foreground run, so the service may start immediately).
    defer_key = None
    if install_service and not fresh_only:
        from iSpy.boot.setup_service import DEFER_SERVICE_START_ENV

        defer_key = DEFER_SERVICE_START_ENV
        os.environ[defer_key] = "1"
    try:
        try:
            from iSpy.core.control_channel import update_service_state

            update_service_state(
                status="booting",
                phase="running boot sequence",
                pid=os.getpid(),
            )
        except Exception:
            pass
        try:
            config = on_boot(
                install_service=install_service,
                fresh=fresh,
                wait=getattr(args, "wait", False) and not getattr(args, "replay", ""),
                force_web=getattr(args, "web", False),
            )
        except Exception as exc:
            from iSpy.boot.backend_deps import DependencyProvisionError

            if isinstance(exc, DependencyProvisionError):
                logger.error("%s", exc)
                logger.error(
                    "Fix the failure above and rerun 'ispy-boot -f'. Nothing was "
                    "reported as installed that is not importable."
                )
            else:
                logger.error("Boot failed: %s", exc)
            return 1
    finally:
        if defer_key is not None:
            os.environ.pop(defer_key, None)

    if fresh_only:
        return 0

    return _run_after_boot(config, args)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="iSpy boot sequence")
    parser = add_boot_arguments(parser)
    parser.add_argument(
        "-f",
        "--fresh",
        action="store_true",
        help="Forcefully wipe generated state (Config, Outputs, "
        "YoloModels, QuantizeDataset) and create a fresh "
        "default setup",
    )
    args = parser.parse_args(argv)
    return _boot_then_run(args, fresh=args.fresh)


if __name__ == "__main__":
    _exit_code = main()
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    # flush everything and hard-exit to avoid segfualt stuff
    os._exit(_exit_code)
