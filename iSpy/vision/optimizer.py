import contextlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time as _time
import warnings
from pathlib import Path

logger = logging.getLogger(__name__)

from iSpy.boot.converter_envs import exporter_supported, needs_env

_PROJECT_ROOT = Path.cwd().resolve()
_PACKAGE_ROOT = Path(__file__).resolve().parent

_REAL_STDOUT_FD = os.dup(1)
_REAL_STDERR_FD = os.dup(2)
_REAL_STDOUT = os.fdopen(_REAL_STDOUT_FD, "w", buffering=1, closefd=False)
_REAL_STDERR = os.fdopen(_REAL_STDERR_FD, "w", buffering=1, closefd=False)

class _NullWriter(io.TextIOBase):
    def write(self, s):
        return len(s)

    def flush(self):
        pass

@contextlib.contextmanager
def _progress_spinner(label: str):
    stop = threading.Event()

    def _spin():
        frames = "|/-\\"
        i = 0
        start = _time.time()
        while not stop.is_set():
            elapsed = _time.time() - start
            print(
                f"\r  {label} {frames[i % 4]} ({elapsed:.0f}s)",
                end="",
                file=_REAL_STDOUT,
                flush=True,
            )
            i += 1
            stop.wait(0.2)
        print(
            f"\r  {label} done ({_time.time() - start:.0f}s)" + " " * 10,
            file=_REAL_STDOUT,
        )

    t = threading.Thread(target=_spin, daemon=True)
    t.start()
    try:
        yield
    finally:
        stop.set()
        t.join()

@contextlib.contextmanager
def _silence_third_party():
    devnull = "nul" if os.name == "nt" else "/dev/null"
    fd = os.open(devnull, os.O_WRONLY)
    old_out_fd = os.dup(1)
    old_err_fd = os.dup(2)
    os.dup2(fd, 1)
    os.dup2(fd, 2)
    os.close(fd)

    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = _NullWriter()
    sys.stderr = _NullWriter()

    _muted_loggers = ("ultralytics", "nncf")
    _saved_levels, _saved_disabled = {}, {}
    for name in _muted_loggers:
        lg = logging.getLogger(name)
        _saved_levels[name] = lg.level
        _saved_disabled[name] = lg.disabled
        lg.setLevel(logging.CRITICAL + 1)
        lg.disabled = True

    try:
        yield
    finally:
        sys.stdout, sys.stderr = old_out, old_err
        os.dup2(old_out_fd, 1)
        os.dup2(old_err_fd, 2)
        os.close(old_out_fd)
        os.close(old_err_fd)
        for name in _muted_loggers:
            lg = logging.getLogger(name)
            lg.setLevel(_saved_levels[name])
            lg.disabled = _saved_disabled[name]

_RKNN_QUANTIZE = True
_RKNN_KNOWN_CHIPS = (
    "rk3588",
    "rk3576",
    "rk3399",
    "rk3568",
    "rk3566",
    "rk3562",
    "rk3528",
    "rv1103",
    "rv1106",
)

_MANUAL_POSTPROCESS_FORMATS = {"onnx", "tflite"}

_ARCH = platform.machine().lower()
_IS_AARCH64 = "aarch64" in _ARCH or "arm64" in _ARCH
_PY_TAG = f"cp{sys.version_info.major}{sys.version_info.minor}"

def _model_supports_end2end(model: object) -> bool:
    model_impl = getattr(model, "model", None)
    return bool(getattr(model_impl, "end2end", False))


def _one_to_one_capable(model: object) -> bool:
    """True when the detect head has a native one-to-one (NMS-free) branch.

    One-to-one heads export NMS-free (nms=False) and already produce a
    (N, 6) detection output via their native TopK decode. Standard NMS heads
    export with nms=True so the ONNX graph keeps the hardware-NMS decode.
    Accepts a YOLO wrapper, a DetectionModel, or the head module itself;
    all reach the head via ``.model`` / ``[-1]``.
    """
    candidates = [model]
    impl = getattr(model, "model", None)
    if impl is not None:
        candidates.append(impl)
        try:
            candidates.append(impl[-1])
        except Exception:
            pass
        seq = getattr(impl, "model", None)
        if seq is not None:
            candidates.append(seq)
            try:
                candidates.append(seq[-1])
            except Exception:
                pass
    for cand in candidates:
        if any(
            getattr(cand, attr, None) is not None
            for attr in ("one2one_cv2", "one2one_cv3")
        ):
            return True
    for cand in candidates:
        if bool(getattr(cand, "end2end", False)):
            return True
    return False


def _check_engine_quantize_support(model: object, model_file) -> None:
    """Raise when the model cannot be exported as an INT8 TensorRT engine.

    Detect models are supported with either head flavor: one-to-one heads
    export NMS-free (their native TopK decode already yields (N, 6)) while
    standard NMS heads keep the hardware-NMS graph. Both flavors go through
    explicit QDQ quantization, so TensorRT's implicit calibrator - which
    fails when the NMS graph is present - never runs.
    """
    task = str(getattr(model, "task", None) or "detect").lower()
    if task != "detect":
        raise RuntimeError(
            f"INT8 TensorRT engine export supports detect models only - "
            f"{Path(model_file).name} is task {task!r}. Quantized engine "
            "export for pose/segmentation is not validated; disable "
            "quantize for this model."
        )


_SHIM_MODULE_NAMES = (
    "ultralytics",
    "ultralytics.nn",
    "ultralytics.nn.modules",
    "ultralytics.nn.modules.conv",
    "ultralytics.nn.modules.block",
    "ultralytics.nn.modules.head",
    "ultralytics.nn.tasks",
)


def _ensure_engine_quantize_supported(pt_file: str) -> None:
    """Preflight INT8 engine support before any existing artifact is removed.

    convert_model deletes the stale engine before rebuilding it; this check
    runs first so a clear configuration error (e.g. quantize=true on a pose
    model) never destroys a working FP32 engine.
    """
    from iSpy.vision.genericYolo import torch_load

    try:
        # Loading the .pt registers the dependency-free runtime shim in
        # sys.modules, which would shadow the real Ultralytics package that
        # _export_ultralytics imports later in this process. Save/restore the
        # module table so preflight has no side effect on the export path.
        saved_modules = {
            name: sys.modules.get(name) for name in _SHIM_MODULE_NAMES
        }
        try:
            ckpt = torch_load(Path(pt_file))
        finally:
            for name, module in saved_modules.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {Path(pt_file).name} to check INT8 TensorRT "
            f"export support: {exc}"
        ) from exc
    model = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    _check_engine_quantize_support(model, pt_file)

def _find_lite_wheel_dir() -> Path:
    pkg_dir = _PACKAGE_ROOT.parent / "rknn_wheels"
    if pkg_dir.exists():
        return pkg_dir
    try:
        spec = importlib.util.find_spec("iSpy")
        if spec and spec.origin:
            pkg = Path(spec.origin).parent / "rknn_wheels"
            if pkg.exists():
                return pkg
    except Exception:
        pass
    return _PACKAGE_ROOT.parent.parent / "rknn_wheels"

_RKNN_LITE_DIR = _find_lite_wheel_dir()

_RKNN_FULL_BASE = (
    "https://github.com/aidan-j532/iSpy-FRC/releases/download/RKNN_Wheels"
).rstrip("/")

_RKNN_FULL_WHEELS: dict[tuple[str, str], str] = {
    (
        "aarch64",
        "cp310",
    ): "rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    (
        "aarch64",
        "cp311",
    ): "rknn_toolkit2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    (
        "aarch64",
        "cp312",
    ): "rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    (
        "x86_64",
        "cp310",
    ): "rknn_toolkit2-2.3.2-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    (
        "x86_64",
        "cp311",
    ): "rknn_toolkit2-2.3.2-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    (
        "x86_64",
        "cp312",
    ): "rknn_toolkit2-2.3.2-cp312-cp312-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
}

_RKNN_LITE_FILENAMES: dict[tuple[str, str], str] = {
    (
        "aarch64",
        "cp310",
    ): "rknn_toolkit_lite2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    (
        "aarch64",
        "cp311",
    ): "rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
    (
        "aarch64",
        "cp312",
    ): "rknn_toolkit_lite2-2.3.2-cp312-cp312-manylinux_2_17_aarch64.manylinux2014_aarch64.whl",
}

def _detect_rknn_target_platform() -> str | None:
    override = os.environ.get("ISPY_RKNN_TARGET_PLATFORM", "").strip().lower()
    if override:
        logger.info(
            "RKNN target_platform override (ISPY_RKNN_TARGET_PLATFORM): %s",
            override,
        )
        return override

    for path in (
        "/proc/device-tree/compatible",
        "/proc/device-tree/model",
        "/sys/firmware/devicetree/base/model",
    ):
        try:
            content = open(path, "rb").read().decode(errors="ignore").lower()
            for chip in _RKNN_KNOWN_CHIPS:
                if chip in content:
                    logger.info(
                        "Detected RKNN target_platform: %s (from %s)", chip, path
                    )
                    return chip
        except Exception:
            continue

    try:
        cpuinfo = open("/proc/cpuinfo").read().lower()
        for chip in _RKNN_KNOWN_CHIPS:
            if chip in cpuinfo:
                logger.info(
                    "Detected RKNN target_platform: %s (from /proc/cpuinfo)", chip
                )
                return chip
    except Exception:
        pass

    logger.warning(
        "Could not detect Rockchip SoC from device-tree or /proc/cpuinfo - "
        "RKNN target_platform is unknown on this host."
    )
    return None

def _resolve_rknn_target_platform() -> tuple[str, bool]:
    target = _detect_rknn_target_platform()
    if target:
        return target, True

    message = (
        "\n"
        "WARNING: could not detect the Rockchip SoC for RKNN conversion.\n"
        "Defaulting target_platform to 'rk3588' - this is a GUESS.\n"
        "Wrong target = rknn-toolkit2 build errors or a silently broken "
        "artifact.\n"
        "Fix: set ISPY_RKNN_TARGET_PLATFORM=<chip> (rk3588/rk3566/rk3576/...)\n"
        "     or run boot.py directly on the target board.\n"
    )
    print(message, file=_REAL_STDOUT)
    logger.warning(message.strip())
    return "rk3588", False

_CALIB_DOWNSCALE_SIZE = 320

def _downscale_calib_images(
    dataset_path: Path, calib_size: int = _CALIB_DOWNSCALE_SIZE
) -> Path:
    import cv2

    orig_txt = dataset_path / "dataset.txt"
    if not orig_txt.exists():
        return dataset_path

    lines = [l.strip() for l in orig_txt.read_text().splitlines() if l.strip()]
    if not lines:
        return dataset_path

    tmp_dir = Path(tempfile.mkdtemp(prefix="ispy_rknn_calib_"))
    resized_dir = tmp_dir / "images"
    resized_dir.mkdir(parents=True, exist_ok=True)

    resized_lines = []
    resized_count = 0
    for line in lines:
        img_path = dataset_path / line if not Path(line).is_absolute() else Path(line)
        if not img_path.exists():
            continue
        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            if h == calib_size and w == calib_size:
                dest = resized_dir / img_path.name
                shutil.copy2(str(img_path), str(dest))
            else:
                resized = cv2.resize(
                    img, (calib_size, calib_size), interpolation=cv2.INTER_LINEAR
                )
                dest = resized_dir / f"{img_path.stem}_{calib_size}.jpg"
                cv2.imwrite(str(dest), resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
            resized_lines.append(f"images/{dest.name}")
            resized_count += 1
        except Exception:
            continue

    if resized_count == 0:
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        return dataset_path

    (tmp_dir / "dataset.txt").write_text("\n".join(resized_lines) + "\n")
    logger.info(
        "Downscaled %d calibration images from original to %dx%d (saves ~4x RAM during RKNN build)",
        resized_count,
        calib_size,
        calib_size,
    )
    return tmp_dir

def _rknn_wheel_targets(report_missing: bool = True) -> list[tuple[str, str]]:
    key = ("aarch64" if _IS_AARCH64 else "x86_64", _PY_TAG)
    targets: list[tuple[str, str]] = []

    lite_fn = _RKNN_LITE_FILENAMES.get(key)
    if lite_fn:
        local_lite = _RKNN_LITE_DIR / lite_fn
        if local_lite.exists():
            targets.append(("rknnlite", str(local_lite)))
        else:
            logger.warning("Lite wheel not found in package: %s", local_lite)

    if not targets and report_missing:
        supported = sorted(f"{a} {v}" for (a, v) in _RKNN_FULL_WHEELS if a == key[0])
        logger.error(
            "No RKNN wheel for %s (Python %s). Supported: %s",
            key[0],
            _PY_TAG,
            ", ".join(supported),
        )
    return targets

_BACKEND_DEPS_CACHE: dict[str, list[tuple]] | None = None

def _backend_dependencies() -> dict[str, list[tuple]]:

    global _BACKEND_DEPS_CACHE
    if _BACKEND_DEPS_CACHE is None:
        from iSpy.boot.backend_deps import legacy_dependencies

        _BACKEND_DEPS_CACHE = legacy_dependencies()
    return _BACKEND_DEPS_CACHE

def __getattr__(name: str):
    if name == "BACKEND_DEPENDENCIES":
        return _backend_dependencies()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

def _ensure_cuda_torch() -> bool:
    from iSpy.boot.backend_deps import ensure_backend

    return ensure_backend("pytorch", auto_install=True).ok

def _install_tensorrt() -> bool:
    from iSpy.boot.backend_deps import ensure_backend

    return ensure_backend("engine", auto_install=True).ok

_rknn_converter_env: object | None = None
_converter_envs: object | None = None

def _converter_env_module():
    global _rknn_converter_env
    if _rknn_converter_env is None:
        from iSpy.boot import _rknn_converter_env as _env

        _rknn_converter_env = _env
    return _rknn_converter_env

def _generic_converter_env_module():
    global _converter_envs
    if _converter_envs is None:
        from iSpy.boot import converter_envs as _env

        _converter_envs = _env
    return _converter_envs

def _converter_env_for(target_format: str):
    if target_format == "rknn":
        return _converter_env_module()
    return _generic_converter_env_module()

def _in_converter_env() -> bool:

    if os.environ.get("ISPY_CONVERTER_ENV"):
        return True
    try:
        from iSpy.boot import converter_envs

        prefix = Path(sys.prefix).resolve()
        for fmt in ("rknn", "tflite"):
            spec = converter_envs.get_env_spec(fmt)
            if spec is None:
                continue
            root = converter_envs._env_root(spec).resolve()
            if root == prefix or root in prefix.parents:
                return True
    except Exception:
        pass
    return False

def _is_installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None

def _get_installed_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except Exception:
        return None

def _run_optimized_model_comparison(pt_file: str, converted_result: str) -> str | None:
    converted_path = Path(converted_result)
    if converted_path == Path(pt_file) or converted_path.suffix.lower() == ".pt":
        logger.info(
            "Skipping optimized-model comparison for %s - conversion fell back "
            "to the source .pt (no optimized artifact was produced).",
            Path(pt_file).name,
        )
        return None

    valid_dir = default_quantization_dataset_dir() / "valid"
    if not valid_dir.exists():
        logger.warning(
            "Skipping optimized-model comparison for %s - no %s found. "
            "The artifact has NOT been quality-validated.",
            converted_path.name,
            valid_dir,
        )
        return None

    logger.info("Running optimized-model comparison for %s...", converted_path.name)

    try:
        from iSpy.validations.tests.compare_models import (
            compare_models,
        )  # lazy: heavy import chain

        results = compare_models(
            base_path=str(pt_file),
            optimized_path=str(converted_path),
            images_dir=str(valid_dir),
            quiet=False,
            validation_probe=True,
        )
    except (Exception, SystemExit) as e:
        logger.warning(
            "Optimized-model comparison failed for %s: %s. "
            "Validation could not complete; treating the artifact as not ready.",
            converted_path.name,
            e,
        )
        return "VALIDATION FAILED"

    if results is None:
        logger.warning(
            "Optimized-model comparison produced no result for %s "
            "(compare_models failed or had no usable test images). "
            "Treating the artifact as not validated.",
            converted_path.name,
        )
        return "VALIDATION FAILED"

    verdict = results.overall_verdict
    if verdict == "NOT READY":
        logger.warning(
            "Optimized model %s scored NOT READY vs its base .pt: %s. "
            "The artifact will not be activated - review "
            "Outputs/optimized_model_report.json.",
            converted_path.name,
            "; ".join(results.verdict_reasons),
        )
    elif verdict == "REVIEW RECOMMENDED":
        logger.info(
            "Optimized model %s: REVIEW RECOMMENDED (%s). See Outputs/optimized_model_report.json.",
            converted_path.name,
            "; ".join(results.verdict_reasons),
        )
    else:
        logger.info("Optimized model %s: READY.", converted_path.name)
    return verdict

def _purge_pip_cache() -> bool:
    from iSpy.boot.backend_deps import purge_pip_cache

    return purge_pip_cache()

def _looks_out_of_space(text: str) -> bool:
    from iSpy.boot.backend_deps import looks_out_of_space

    return looks_out_of_space(text)

def _pip_install(
    install_target: str,
    force_reinstall: bool = False,
    extra_args: list[str] | None = None,
) -> bool:

    from iSpy.boot.backend_deps import pip_install

    return pip_install(
        install_target,
        force_reinstall=force_reinstall,
        extra_args=extra_args,
    )

def _ensure_onnxruntime_variant() -> bool:

    from iSpy.boot.backend_deps import ensure_backend

    return ensure_backend("onnx", auto_install=True).ok

def install_special_dependencies(
    auto_install: bool = False, backend: str | None = None
):

    from iSpy.boot.backend_deps import ensure_backends
    from iSpy.config.AutoOpt import recommend_format

    selected = backend or recommend_format(ignore_dependencies=True)
    logger.info("Recommended backend: %s", selected)
    report = ensure_backends([selected], auto_install=auto_install)
    for line in report.lines():
        logger.info("%s", line)
    for result in report.results:
        if result.status in ("missing", "failed", "offline", "disk"):
            logger.error(
                "Dependency provisioning for %s did not complete: %s",
                result.backend,
                result.detail or result.status,
            )
    return report

_EXPORT_DEPS = (
    ("ultralytics", "ultralytics>=8.3.0"),
    ("onnxslim", "onnxslim>=0.1.87"),
    ("onnx", "onnx>=1.16.0,<1.17"),
)

def _missing_build_modules(backend: str | None = None) -> list[str]:
    missing = [mod for mod, _ in _EXPORT_DEPS if not _is_installed(mod)]
    if backend:
        deps = globals().get("BACKEND_DEPENDENCIES")
        if deps is None:
            deps = _backend_dependencies()
        for entry in deps.get(backend, ()):
            mod = entry[0]
            if mod not in missing and not _is_installed(mod):
                missing.append(mod)
    return missing

def _ensure_export_deps() -> bool:
    missing = [mod for mod, _ in _EXPORT_DEPS if not _is_installed(mod)]
    if not missing:
        return True
    if _in_converter_env():
        logger.error(
            "Converter environment %s is missing build-time export "
            "dependencies (%s). Refusing to pip-install into the pinned "
            "conversion environment - rebuild it with 'ispy env rebuild "
            "<format>' and retry.",
            sys.prefix,
            ", ".join(missing),
        )
        return False
    from iSpy.core import network_policy

    if network_policy.is_offline():
        logger.warning(
            "Offline mode: missing build-time export dependencies (%s) - "
            "model export/optimization is unavailable until they are "
            "installed; the .pt keeps running.",
            ", ".join(missing),
        )
        return False
    logger.warning(
        "Missing build-time export dependencies (%s). Auto-installing "
        "ultralytics (AGPL-3.0) + onnx + onnxslim - these are only used to "
        "produce optimized artifacts, never for runtime inference.",
        ", ".join(missing),
    )
    for mod, target in _EXPORT_DEPS:
        if _is_installed(mod):
            continue
        if not _pip_install(target):
            logger.error(
                "Failed to install %s (required for model export). Run "
                "'pip install \".[optimizer]\"' manually and retry.",
                target,
            )
            return False
    return True


def _qdq_exclude_node_names(graph) -> list:
    """Node names to exclude from QDQ quantization.

    Quantizes only Conv/Gemm/MatMul nodes outside the detect head module so
    backbone/neck layers run in INT8 while the decode, TopK, and confidence
    head stay float32. Keeping the whole head float32 preserves the
    one-to-one (N, 6) output contract and avoids the confidence/recall drop
    seen when head output layers were quantized.
    """
    keep_types = {"Conv", "Gemm", "MatMul"}
    head_indices = [
        int(match.group(1))
        for node in graph.node
        if (match := re.search(r"/model\.(\d+)/", node.name))
    ]
    head_prefix = f"/model.{max(head_indices)}/" if head_indices else None
    exclude = []
    for node in graph.node:
        if node.op_type not in keep_types:
            exclude.append(node.name)
        elif head_prefix and head_prefix in node.name:
            exclude.append(node.name)
    return exclude


def _int8_calib_files(data_yaml: str) -> list:
    """Collect calibration image paths from a data.yaml's train/val dirs."""
    import yaml

    from iSpy.dataset.dataset import _find_images

    base = Path(data_yaml).parent
    with open(data_yaml) as fh:
        cfg = yaml.safe_load(fh) or {}
    seen: set[str] = set()
    files: list[str] = []
    for key in ("train", "val"):
        d = cfg.get(key)
        if not d:
            continue
        p = Path(d)
        if not p.is_absolute():
            p = base / p
        if not p.is_dir():
            continue
        for f in _find_images(p):
            s = str(f)
            if s not in seen:
                seen.add(s)
                files.append(s)
    return files


def _int8_calib_image(path: str, size=640, pad_value=114) -> "np.ndarray":
    """Load one calibration image as an RGB letterboxed NCHW float32 /255."""
    import cv2
    import numpy as np

    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"unreadable calibration image: {path}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(
        rgb, (nw, nh), interpolation=cv2.INTER_LINEAR
    )
    arr = np.transpose(canvas, (2, 0, 1))[None].astype(np.float32) / 255.0
    return arr


def _int8_cal_reader(
    files: list, size: int = 640, pad_value: int = 114, input_name: str = "images"
):
    """Build an onnxruntime CalibrationDataReader over dataset image paths."""
    from onnxruntime.quantization import CalibrationDataReader

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self.idx = 0

        def get_next(self):
            if self.idx >= len(files):
                return None
            arr = _int8_calib_image(files[self.idx], size, pad_value)
            self.idx += 1
            return {input_name: arr}

        def rewind(self):
            self.idx = 0

    return _Reader()


def _qdq_quantize_onnx(onnx_fp32: str, data_yaml: str, input_size=None) -> str:
    """Quantize an FP32 ONNX to symmetric QDQ INT8.

    Uses per-channel symmetric weights, per-tensor symmetric activations,
    and real calibration images from data.yaml. Non-quantizable op types and
    the detect head are excluded so the decode/output contract stays
    float32. Returns the path to the QDQ ONNX file.
    """
    import onnx
    from onnxruntime.quantization import (
        quantize_static,
        QuantFormat,
        QuantType,
    )

    model = onnx.load(onnx_fp32)
    graph = model.graph
    exclude = _qdq_exclude_node_names(graph)
    src = Path(onnx_fp32)
    out_path = str(src.with_name(f"{src.stem}_qdq.onnx"))
    files = _int8_calib_files(data_yaml)
    if not files:
        raise RuntimeError(f"No calibration images found for data.yaml {data_yaml}")
    if isinstance(input_size, int):
        calib_size = int(input_size)
    elif input_size:
        calib_size = int(input_size[0])
    else:
        calib_size = 640
    input_name = graph.input[0].name if graph.input else "images"
    try:
        quantize_static(
            onnx_fp32,
            out_path,
            _int8_cal_reader(files, calib_size, input_name=input_name),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            nodes_to_exclude=exclude,
            extra_options={
                "ActivationSymmetric": True,
                "WeightSymmetric": True,
                "QuantizeBias": False,
            },
        )
    except Exception:
        if Path(out_path).exists():
            _remove_path_for_cleanup(out_path)
        raise
    return out_path


def _export_ultralytics_fp32_onnx(
    model, model_file, input_size, output_dir, dynamic: bool = False,
    nms: bool = False,
) -> str:
    """Export a fresh FP32 ONNX into ``output_dir``.

    The source .pt may have a stale sibling .onnx, so always export into a
    temporary directory without touching the sibling. ``nms=False`` (the
    default) produces the NMS-free one-to-one output contract used by INT8
    runs on one-to-one heads; ``nms=True`` produces the hardware-NMS graph
    (output (1, max_dets, 6)) used by INT8 runs on standard NMS heads and
    by FP16 builds.
    """
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    temp_pt = str(out_dir / Path(model_file).name)
    impl = getattr(model, "model", None)
    if impl is None:
        raise RuntimeError(
            "Cannot redirect FP32 ONNX export to a temporary directory: "
            "model has no inner module carrying pt_path."
        )
    had_pt_path = hasattr(impl, "pt_path")
    previous_pt_path = getattr(impl, "pt_path", None)
    try:
        impl.pt_path = temp_pt
    except Exception as exc:
        raise RuntimeError(
            "Cannot redirect FP32 ONNX export to a temporary directory: "
            f"{exc}"
        ) from exc
    try:
        with _silence_third_party():
            exported = model.export(
                format="onnx",
                imgsz=input_size,
                simplify=True,
                opset=17,
                dynamic=bool(dynamic),
                nms=bool(nms),
            )
    finally:
        if had_pt_path:
            impl.pt_path = previous_pt_path
        else:
            try:
                del impl.pt_path
            except Exception:
                pass
    if exported is None:
        raise RuntimeError("FP32 ONNX export produced no output path")
    exported_path = Path(exported).resolve()
    if exported_path.parent != out_dir:
        raise RuntimeError(
            f"FP32 ONNX export escaped temporary directory: {exported_path}"
        )
    if not exported_path.is_file():
        raise RuntimeError(
            f"FP32 ONNX export did not produce {exported_path.name}"
        )
    return str(exported_path)


def _export_ultralytics(
    model_file,
    target_format,
    input_size,
    data_yaml=None,
    device=0,
    quantize=False,
    batch_size: int = 1,
    half: bool = False,
):
    batch = max(1, int(batch_size or 1))
    try:
        import ultralytics  # optional dev-only dependency (AGPL) - build-time only
    except ImportError:
        raise ImportError(
            "Model export requires Ultralytics (AGPL) which is an optional, "
            "build-time tool. Install the 'optimizer' extra (pip install "
            "ispy-frc[optimizer]) in a build environment, or pre-export the "
            "model elsewhere. Ultralytics is never needed for runtime inference."
        ) from None

    try:
        model = ultralytics.YOLO(model_file, weights_only=True)
    except TypeError:
        model = ultralytics.YOLO(model_file)
    has_e2e = _model_supports_end2end(model)
    task = getattr(model, "task", None) or "detect"

    native_kwargs = {
        "onnx": {
            "format": "onnx",
            "imgsz": input_size,
            "simplify": True,
            "opset": 17,
            "dynamic": False,
        },
        "tflite": dict(format="tflite", imgsz=input_size, int8=True),
        "openvino": dict(format="openvino", imgsz=input_size, half=True),
        "coreml": dict(format="coreml", imgsz=input_size, nms=True),
        "engine": dict(
            format="engine",
            imgsz=input_size,
            device=device,
            nms=True,
            **({"batch": batch} if batch > 1 else {}),
        ),
    }

    kwargs = native_kwargs.get(target_format)
    if not kwargs:
        raise ValueError(f"Unsupported native format: {target_format}")

    if has_e2e and target_format in _MANUAL_POSTPROCESS_FORMATS:
        kwargs["end2end"] = False
        logger.info(
            "%s has an end-to-end (dual-head) architecture - forcing "
            "end2end=False for %s export so the raw-tensor parser gets "
            "the traditional (1, nc+4, N) output instead of (1, 300, 6).",
            Path(model_file).name,
            target_format,
        )
    elif has_e2e:
        logger.info(
            "%s has an end-to-end architecture; leaving the default head for "
            "%s export (Ultralytics decodes it natively at runtime - no "
            "speed reason to disable it here).",
            Path(model_file).name,
            target_format,
        )

    if target_format == "engine":
        if quantize and half:
            raise ValueError(
                "INT8 (quantize) and FP16 (half) cannot both be requested "
                "for the same engine build"
            )
        if quantize:
            # INT8 TensorRT export using explicit QDQ quantization.
            # The implicit-calibration path (model.export with quantize=8, data=yaml)
            # is broken on this model/TRT (see _convert_engine_int8); instead:
            #   1. Export a fresh FP32 ONNX into a temp dir. One-to-one heads
            #      export NMS-free (nms=False: their native TopK decode
            #      yields (1, N, 6)); standard NMS heads keep the
            #      hardware-NMS graph (nms=True: output (1, max_dets, 6)).
            #      Explicit QDQ never runs TRT's implicit calibrator, which
            #      is the part that fails with the NMS graph present.
            #   2. Quantize to symmetric QDQ INT8 with per-channel weights
            #      and the detect head + NMS decode excluded (float32).
            #   3. Build the TRT engine from the QDQ ONNX (onnx2engine skips
            #      calibration when QDQ ranges are baked in).
            #   4. Return the engine path; convert_model writes the sidecar
            #      and runs the quality validation gate.
            _check_engine_quantize_support(model, model_file)
            if not data_yaml:
                raise RuntimeError(
                    "INT8 TensorRT export needs a calibration dataset, but "
                    "none was resolved. Add real images to "
                    "QuantizeDataset/default/valid, set "
                    "vision_model.quantization_dataset, or disable quantize."
                )

            one_to_one = _one_to_one_capable(model)
            with tempfile.TemporaryDirectory(prefix="ispy_int8_") as tmp_dir:
                onnx_fp32 = _export_ultralytics_fp32_onnx(
                    model, model_file, input_size, tmp_dir,
                    dynamic=(batch > 1), nms=not one_to_one,
                )
                onnx_qdq = None
                try:
                    onnx_qdq = _qdq_quantize_onnx(onnx_fp32, data_yaml, input_size)
                    engine_out = _desired_output_path(Path(model_file), "engine")
                    # Resolve the static input shape (batch, channel, h, w).
                    if isinstance(input_size, int):
                        in_h = in_w = int(input_size)
                    else:
                        in_h = int(input_size[0]) if len(input_size) > 0 else 640
                        in_w = int(input_size[1]) if len(input_size) > 1 else 640
                    from ultralytics.utils.export.engine import onnx2engine

                    onnx2engine(
                        str(onnx_qdq),
                        str(engine_out),
                        workspace=None,
                        quantize=8,
                        dynamic=False,
                        shape=(batch, 3, in_h, in_w),
                        dataset=None,
                        metadata=None,
                        verbose=False,
                    )
                except Exception:
                    if onnx_qdq:
                        _remove_path_for_cleanup(onnx_qdq)
                    raise

                # TemporaryDirectory cleans up the fresh FP32 ONNX and QDQ
                # files when the block exits; a repo sibling ONNX is untouched.
                _remove_path_for_cleanup(onnx_qdq)

            logger.info(
                "INT8 TensorRT engine with QDQ quantization built (%s head): %s",
                "NMS-free one-to-one" if one_to_one else "hardware-NMS",
                engine_out,
            )
            return str(engine_out)

        if half:
            # FP16 half-precision engine: export a fresh FP32 ONNX (same
            # head-flavor contract as INT8: one-to-one heads stay NMS-free,
            # standard heads keep the hardware-NMS graph) and build with
            # TensorRT's FP16 builder flag (the TRT 7-10 path in onnx2engine -
            # no ModelOpt, no calibrator). FP16 needs no calibration data and
            # outputs float32 bindings in the same (N, 6) contract the
            # runtime sidecar expects.
            one_to_one = _one_to_one_capable(model)
            with tempfile.TemporaryDirectory(prefix="ispy_fp16_") as tmp_dir:
                onnx_fp32 = _export_ultralytics_fp32_onnx(
                    model, model_file, input_size, tmp_dir,
                    dynamic=(batch > 1), nms=not one_to_one,
                )
                engine_out = _desired_output_path(Path(model_file), "engine")
                # Resolve the static input shape (batch, channel, h, w).
                if isinstance(input_size, int):
                    in_h = in_w = int(input_size)
                else:
                    in_h = int(input_size[0]) if len(input_size) > 0 else 640
                    in_w = int(input_size[1]) if len(input_size) > 1 else 640
                from ultralytics.utils.export.engine import onnx2engine

                onnx2engine(
                    str(onnx_fp32),
                    str(engine_out),
                    workspace=None,
                    quantize=16,
                    dynamic=False,
                    shape=(batch, 3, in_h, in_w),
                    dataset=None,
                    metadata=None,
                    verbose=False,
                )

            logger.info(
                "FP16 TensorRT engine built (%s head): %s",
                "NMS-free one-to-one" if one_to_one else "hardware-NMS",
                engine_out,
            )
            return str(engine_out)

        else:
            # Hard-wired to the FP32 hardware-NMS contract (default path):
            # dataset-aware int8 / ModelOpt export drops nms=True (raw output)
            # while the sidecar/runtime expect (N, 6) hardware-NMS detections.
            if data_yaml:
                logger.warning(
                    "TensorRT engine export uses FP32 hardware-NMS (nms=True) "
                    "and ignores int8/calibration dataset settings (%s).",
                    data_yaml,
                )
        logger.info("Exporting %s -> engine with kwargs: %s", model_file, kwargs)
        with _silence_third_party():
            return model.export(**kwargs)

    if data_yaml and target_format in ("tflite", "openvino"):
        effective_data_yaml = data_yaml
        if task == "pose":
            try:
                kpt_shape = model.model.model[-1].kpt_shape
            except Exception:
                kpt_shape = [17, 3]
            pose_yaml = Path(data_yaml).parent / "data_pose.yaml"
            try:
                base = Path(data_yaml).read_text()
            except OSError:
                base = "train: images\nval: valid/images\nnc: 1\nnames: ['object']\n"
            if not base.strip():
                base = "train: images\nval: valid/images\nnc: 1\nnames: ['object']\n"
            pose_yaml.write_text(base.rstrip() + f"\nkpt_shape: {list(kpt_shape)}\n")
            effective_data_yaml = str(pose_yaml)
            logger.info(
                "Pose task detected - using kpt_shape-aware data.yaml: %s", pose_yaml
            )

        kwargs = dict(
            format=target_format, imgsz=input_size, int8=True, data=effective_data_yaml
        )
        if has_e2e and target_format in _MANUAL_POSTPROCESS_FORMATS:
            kwargs["end2end"] = False

        logger.info(
            "Dataset-aware %s quantization enabled (data=%s)",
            target_format,
            effective_data_yaml,
        )

    logger.info("Exporting %s -> %s with kwargs: %s", model_file, target_format, kwargs)
    with _silence_third_party():
        return model.export(**kwargs)

def default_quantization_dataset_dir() -> Path:
    return _PROJECT_ROOT / "QuantizeDataset" / "default"

def _export_rknn_metadata(
    pt_file: str,
    rknn_output,
    input_size=None,
    *,
    output_format=None,
    output_layout=None,
    box_format=None,
    quantize=None,
    box_coord_scale=None,
    kpt_coord_scale=None,
    target_platform=None,
    target_platform_detected=None,
) -> None:
    from iSpy.vision.metadata import (
        derive_format_metadata,
        metadata_from_pt,
        metadata_path_for,
        read_metadata,
        write_metadata,
    )

    try:
        pt_path = Path(pt_file)
        rknn_path = Path(rknn_output)
        pt_meta = read_metadata(pt_path) or metadata_from_pt(pt_path)
        meta = derive_format_metadata(pt_meta, "rknn")

        if output_format is not None:
            meta["output_format"] = output_format
        if output_layout is not None:
            meta["output_layout"] = output_layout
        if box_format is not None:
            meta["box_format"] = box_format
        if quantize is not None:
            meta["quantization"] = "int8" if quantize else "none"
            meta["quant_scale"] = 255.0 if quantize else 1.0
            meta["input_dtype"] = "uint8" if quantize else "float32"
            meta["quantize"] = quantize
        if box_coord_scale is not None:
            meta["box_coord_scale"] = float(box_coord_scale)
        if kpt_coord_scale is not None:
            meta["kpt_coord_scale"] = float(kpt_coord_scale)
        if input_size is not None:
            if hasattr(input_size, "__iter__"):
                meta["input_size"] = [int(x) for x in input_size]
            else:
                meta["input_size"] = [int(input_size), int(input_size)]

        if target_platform:
            meta["target_platform"] = target_platform
        meta["target_platform_detected"] = bool(target_platform_detected)
        if not target_platform_detected:
            meta["warning"] = (
                "RKNN target_platform was NOT detected on the converting "
                f"host - artifact built for '{target_platform or 'rk3588'}' "
                "by default. Set ISPY_RKNN_TARGET_PLATFORM=<chip> or convert "
                "on the target board if this is wrong."
            )

        meta_path = metadata_path_for(rknn_path)
        write_metadata(meta_path, meta)
        logger.info("Exported RKNN metadata: %s", meta_path)
    except Exception as e:
        logger.warning("Failed to export RKNN metadata: %s", e)

def _yolo_models_dir() -> Path:
    return _PROJECT_ROOT / "YoloModels"

def _export_backend_metadata(
    pt_file: str,
    artifact_output,
    target_format: str,
    input_size=None,
    *,
    quantize=None,
    overrides: dict | None = None,
) -> None:
    from iSpy.vision.metadata import (
        derive_format_metadata,
        metadata_from_pt,
        metadata_path_for,
        read_metadata,
        write_metadata,
    )

    try:
        pt_path = Path(pt_file)
        artifact_path = Path(artifact_output)
        pt_meta = read_metadata(pt_path) or metadata_from_pt(pt_path)
        meta = derive_format_metadata(pt_meta, target_format)
        if overrides:
            meta.update(overrides)
        if input_size is not None:
            if hasattr(input_size, "__iter__"):
                meta["input_size"] = [int(x) for x in input_size]
            else:
                meta["input_size"] = [int(input_size), int(input_size)]
        if quantize is not None:
            meta["quantization"] = "int8" if quantize else "none"
            meta["quant_scale"] = 255.0 if quantize else 1.0
            meta["quantize"] = quantize

        meta_path = metadata_path_for(artifact_path)
        write_metadata(meta_path, meta)
        logger.info(
            "Exported %s metadata: %s", target_format, meta_path
        )
    except Exception as e:
        logger.warning("Failed to export %s metadata: %s", target_format, e)

def _format_output_dir(target_format: str) -> Path:
    if target_format == "pytorch":
        return _yolo_models_dir() / "pytorch"
    return _yolo_models_dir() / target_format

def _artifact_name(pt_path: Path, target_format: str) -> str:
    stem = pt_path.stem
    if target_format == "rknn":
        return f"{stem}.rknn"
    if target_format == "onnx":
        return f"{stem}.onnx"
    if target_format == "hailo":
        return f"{stem}.hef"
    if target_format == "qnn":
        return f"{stem}.onnx"
    if target_format == "openvino":
        return f"{stem}_openvino_model"
    if target_format == "coreml":
        return f"{stem}.mlpackage"
    if target_format == "engine":
        return f"{stem}.engine"
    if target_format == "tflite":
        return f"{stem}.tflite"
    return f"{stem}.{target_format}"

def _desired_output_path(pt_path: Path, target_format: str) -> Path:
    out_dir = _format_output_dir(target_format)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / _artifact_name(pt_path, target_format)

_ENGINE_LOAD_CACHE: dict[str, tuple[tuple, bool]] = {}
_ENGINE_LOAD_CACHE_LOCK = threading.Lock()


def _file_identity(path: Path | None):
    if path is None:
        return None
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _engine_loads(path: Path) -> bool:
    """Return True only when path deserializes on the current TRT runtime.

    The result is cached by engine and sidecar file identity: this check is
    consulted on every processed frame to decide whether the optimized model
    is active, and deserializing the plan each time cost ~100 ms/frame on Orin.
    """
    path = Path(path)
    try:
        from iSpy.vision.metadata import metadata_path_for

        sidecar = metadata_path_for(path)
    except Exception:
        sidecar = None
    identity = (_file_identity(path), _file_identity(sidecar))
    key = os.path.abspath(str(path))
    with _ENGINE_LOAD_CACHE_LOCK:
        cached = _ENGINE_LOAD_CACHE.get(key)
        if cached is not None and cached[0] == identity:
            return cached[1]
    result = _probe_engine_loads(path)
    with _ENGINE_LOAD_CACHE_LOCK:
        _ENGINE_LOAD_CACHE[key] = (identity, result)
    return result


def _probe_engine_loads(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False
    from iSpy.vision.engine_utils import (
        collect_trt_diagnostics,
        engine_metadata_mismatch,
        format_trt_diagnostics,
        read_engine_plan,
    )

    diagnostics = collect_trt_diagnostics()
    try:
        import tensorrt as trt

        mismatch = engine_metadata_mismatch(path, diagnostics)
        if mismatch:
            logger.warning(
                "TensorRT engine %s does not match the current runtime (%s). "
                "Refusing to reuse it; rebuild it with the installed TensorRT. "
                "Current runtime: %s",
                path.name,
                mismatch,
                format_trt_diagnostics(diagnostics),
            )
            return False

        data = read_engine_plan(path)
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        engine = runtime.deserialize_cuda_engine(data)
    except Exception as exc:
        logger.warning(
            "TensorRT engine %s failed to load (%s: %s) - it was likely "
            "built with a different TensorRT version or for different "
            "hardware/libraries. Rebuilding. Current runtime: %s",
            path.name,
            type(exc).__name__,
            exc,
            format_trt_diagnostics(diagnostics),
        )
        return False
    if engine is None:
        logger.warning(
            "TensorRT could not deserialize %s: deserialize_cuda_engine "
            "returned None (serialization version / library / hardware "
            "mismatch). The cached engine will not be reused. "
            "Current runtime: %s",
            path.name,
            format_trt_diagnostics(diagnostics),
        )
        return False
    return True


def _engine_usable(path: Path) -> bool:
    """Return True when an engine loads and has a passing quality verdict."""
    if not _engine_loads(path):
        return False
    try:
        from iSpy.vision.metadata import read_metadata

        meta = read_metadata(path) or {}
    except Exception:
        meta = {}
    verdict = meta.get("validation_verdict")
    if verdict == "NOT_TESTED":
        # Engine was built but not quality-validated (e.g., no dataset).
        # Allow it to be used for inference with a clear warning, so the
        # user can re-validate when a dataset becomes available.
        logger.warning(
            "TensorRT engine %s has NOT_TESTED validation verdict "
            "(not quality validated - no validation dataset was available). "
            "The engine will be used for inference; re-validate when "
            "possible.",
            path.name,
        )
        return True
    if verdict not in ("READY", "REVIEW RECOMMENDED"):
        logger.warning(
            "TensorRT engine %s has no passing quality validation verdict "
            "(recorded=%r); refusing to reuse it. Rebuild and re-validate.",
            path.name,
            verdict,
        )
        return False
    return True


def _stored_engine_quantize(path: Path) -> bool | None:
    """Read the quantize provenance from an engine sidecar.

    Returns True/False when recorded; None when the sidecar has no flag
    (legacy FP32 engines predate the INT8 path).
    """
    from iSpy.vision.metadata import read_metadata

    try:
        meta = read_metadata(path) or {}
    except Exception:
        return None
    stored = meta.get("quantize")
    if stored is None:
        quantization = meta.get("quantization")
        stored = (quantization != "none") if quantization is not None else None
    return bool(stored) if stored is not None else None


def _stored_engine_half(path: Path) -> bool | None:
    """Read the FP16 (half) provenance from an engine sidecar.

    Returns True/False when recorded; None when the sidecar has no flag
    (legacy engines predate the FP16 path and are treated as FP32).
    """
    from iSpy.vision.metadata import read_metadata

    try:
        meta = read_metadata(path) or {}
    except Exception:
        return None
    stored = meta.get("half")
    return bool(stored) if stored is not None else None


def _stored_engine_batch_size(path: Path) -> int | None:
    """Read the built batch size from an engine sidecar, if recorded."""
    from iSpy.vision.metadata import read_metadata

    try:
        meta = read_metadata(path) or {}
    except Exception:
        return None
    raw = meta.get("batch_size")
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


def _remove_engine_artifact(path: Path) -> None:
    """Remove an engine and its sidecar metadata so it can't be reused."""
    try:
        from iSpy.vision.metadata import metadata_path_for

        meta_path = metadata_path_for(path)
    except Exception:
        meta_path = None
    for target in (path, meta_path):
        if target is None:
            continue
        try:
            _remove_path_for_cleanup(target)
        except Exception as exc:
            logger.warning("Could not remove invalid engine artifact %s: %s", target, exc)

_ARTIFACT_FORMATS = (
    "onnx",
    "rknn",
    "tflite",
    "openvino",
    "engine",
    "coreml",
    "hailo",
    "qnn",
)

def existing_artifact_for(
    source_pt: Path | str | None, target_format: str | None = None
) -> str | None:
    if not source_pt:
        return None
    source_pt = Path(source_pt)
    if source_pt.suffix.lower() != ".pt":
        return None
    requested = str(target_format or "").strip().lower()
    formats = [requested] if requested and requested != "auto" else []
    formats += [f for f in _ARTIFACT_FORMATS if f not in formats]
    for fmt in formats:
        out = _format_output_dir(fmt) / _artifact_name(source_pt, fmt)
        if not out.exists():
            continue
        if fmt == "engine" and not _engine_usable(out):
            logger.warning(
                "Ignoring unusable TensorRT engine %s while resolving artifacts "
                "for %s - trying fallback formats.",
                out,
                source_pt.name,
            )
            continue
        try:
            return out.resolve().relative_to(_PROJECT_ROOT).as_posix()
        except ValueError:
            return str(out)
    return None

from pathlib import Path

def _remove_path_for_cleanup(path) -> None:
    from pathlib import Path as _P

    path = _P(path)
    if not path.exists():
        return
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()

def _find_tflite_artifact(saved_path: Path) -> Path | None:
    if saved_path.is_file() and saved_path.suffix == ".tflite":
        return saved_path
    if saved_path.is_dir():
        candidates = list(saved_path.rglob("*.tflite"))
        return candidates[0] if candidates else None
    return None

def _merge_rknn_build_outputs(outputs: list) -> object:
    import numpy as np

    if not outputs:
        return np.empty((0,), dtype=np.float32)
    if len(outputs) == 1:
        return outputs[0]

    parts: list[np.ndarray] = []
    for raw in outputs:
        t = raw[0] if raw.ndim == 3 else raw
        if t.ndim != 2:
            return outputs[0]
        if t.shape[0] > t.shape[1]:
            t = t.T
        parts.append(t)

    box_parts = [p for p in parts if p.shape[0] == 4]
    other_parts = [p for p in parts if p.shape[0] != 4]
    ordered = (box_parts + other_parts) if len(box_parts) == 1 else parts
    merged = np.concatenate(ordered, axis=0)
    return merged[np.newaxis, ...]

def _fold_scale_into_constant_input(graph, node, divisor, node_by_output):
    import numpy as np
    import onnx
    import onnx.numpy_helper

    initializer_map = {init.name: init for init in graph.initializer}
    const_name = None
    const_node = None
    for inp in node.input:
        if inp in initializer_map:
            const_name = inp
            break
    if const_name is None:
        for inp in node.input:
            producer = node_by_output.get(inp)
            if producer is not None and producer.op_type == "Constant":
                const_node = producer
                const_name = inp
                break
    if const_name is None:
        raise RuntimeError(
            f"Node '{node.name}' ({node.op_type}) has no constant input among "
            f"{list(node.input)} - cannot fold a scale factor into it. "
            "Ultralytics export structure may have changed - inspect manually."
        )

    if const_node is None:
        arr = onnx.numpy_helper.to_array(initializer_map[const_name])
    else:
        value_attr = next((a for a in const_node.attribute if a.name == "value"), None)
        if value_attr is None or value_attr.t is None:
            raise RuntimeError(
                f"Constant node '{const_node.name}' has no 'value' tensor "
                "attribute - cannot fold a scale factor into it."
            )
        arr = onnx.numpy_helper.to_array(value_attr.t)

    other_consumers = [n for n in graph.node if n is not node and const_name in n.input]
    new_name = f"{const_name}_iSpy_scaled"
    scaled = onnx.numpy_helper.from_array(
        arr.astype(np.float32) / float(divisor), name=new_name
    )
    graph.initializer.append(scaled)
    for idx, inp in enumerate(node.input):
        if inp == const_name:
            node.input[idx] = new_name
    logger.info(
        "Cloned constant '%s' -> '%s' (scaled by 1/%.1f) so only node '%s' is "
        "affected (%d other consumer(s) left untouched).",
        const_name,
        new_name,
        divisor,
        node.name,
        len(other_consumers),
    )
    return new_name

def _normalize_box_coords_for_quantization(
    onnx_path: str, output_path: str, input_size
) -> tuple[float, float | None]:
    import onnx
    import onnx.numpy_helper

    model = onnx.load(onnx_path)
    graph = model.graph

    output_names = {output.name for output in graph.output}
    concat_node = None
    for node in graph.node:
        if node.op_type == "Concat" and any(
            out_name in output_names for out_name in node.output
        ):
            concat_node = node
            break
    if concat_node is None:
        raise RuntimeError(
            f"No Concat node feeding a graph output found in {onnx_path}."
        )

    inputs = list(concat_node.input)
    if len(inputs) < 2:
        raise RuntimeError(
            f"Output Concat '{concat_node.name}' has {len(inputs)} input(s), "
            "expected at least 2 (boxes, scores[, keypoints]) - "
            "Ultralytics export structure may have changed."
        )

    node_by_output = {out: n for n in graph.node for out in n.output}

    box_input_name = inputs[0]
    box_producer = node_by_output.get(box_input_name)
    if box_producer is None or box_producer.op_type != "Mul":
        raise RuntimeError(
            f"Expected box tensor '{box_input_name}' (Concat input 0) to be "
            f"produced by a Mul node (stride scaling), got "
            f"{box_producer.op_type if box_producer else 'unknown producer'}. "
            "Ultralytics export structure may have changed - inspect the ONNX "
            "graph manually before trusting this conversion."
        )

    if hasattr(input_size, "__iter__"):
        divisor = float(input_size[0] if len(input_size) > 0 else 640)
    else:
        divisor = float(input_size)

    _fold_scale_into_constant_input(graph, box_producer, divisor, node_by_output)
    logger.info(
        "Box-coordinate normalization applied: folded /%.1f into the existing "
        "stride constant feeding '%s' (Mul producing the box tensor) - no new "
        "nodes inserted, graph topology unchanged from an unmodified export.",
        divisor,
        box_producer.name,
    )

    kpt_coord_scale = None
    if len(inputs) > 2:
        kpt_input_name = inputs[2]
        kpt_reshape = node_by_output.get(kpt_input_name)
        if kpt_reshape is None or kpt_reshape.op_type != "Reshape":
            raise RuntimeError(
                f"Expected keypoint tensor '{kpt_input_name}' (Concat input 2) to "
                f"be produced by a Reshape node, got "
                f"{kpt_reshape.op_type if kpt_reshape else 'unknown'}. "
                "Ultralytics export structure may have changed - inspect manually."
            )

        kpt_concat_input = kpt_reshape.input[0]
        kpt_concat = node_by_output.get(kpt_concat_input)
        if (
            kpt_concat is None
            or kpt_concat.op_type != "Concat"
            or len(kpt_concat.input) < 2
        ):
            raise RuntimeError(
                f"Expected '{kpt_concat_input}' (feeding the keypoint Reshape) to "
                f"be produced by a Concat node with >=2 inputs (xy, confidence), "
                f"got {kpt_concat.op_type if kpt_concat else 'unknown'}."
            )

        xy_tensor_name = kpt_concat.input[0]  # [xy, confidence] order
        xy_producer = node_by_output.get(xy_tensor_name)
        if xy_producer is None or xy_producer.op_type != "Mul":
            raise RuntimeError(
                f"Expected keypoint xy tensor '{xy_tensor_name}' (inner Concat "
                f"input 0) to be produced by a Mul node (stride scaling), got "
                f"{xy_producer.op_type if xy_producer else 'unknown'}. "
                "Ultralytics export structure may have changed - inspect manually."
            )

        _fold_scale_into_constant_input(graph, xy_producer, divisor, node_by_output)
        kpt_coord_scale = divisor
        conf_input = kpt_concat.input[1] if len(kpt_concat.input) > 1 else "?"
        logger.info(
            "Keypoint-coordinate normalization applied: folded /%.1f into the "
            "existing stride constant feeding '%s' (Mul producing keypoint x/y) "
            "- confidence branch ('%s') left untouched, no new nodes inserted.",
            divisor,
            xy_producer.name,
            conf_input,
        )
    else:
        logger.debug(
            "Output Concat '%s' has no third input - assuming detect-only model.",
            concat_node.name,
        )

    onnx.checker.check_model(model)
    onnx.save(model, output_path)
    return divisor, kpt_coord_scale

def _find_pose_output_tensors(graph, concat_node):
    node_by_output = {out: n for n in graph.node for out in n.output}
    inputs = list(concat_node.input)

    box_name = inputs[0]  # always first: decoded+stride-scaled boxes
    conf_name = inputs[1]  # always second: sigmoid'd confidence/class scores
    kpt_name = inputs[2] if len(inputs) > 2 else None  # pose only

    box_producer = node_by_output.get(box_name)
    if box_producer is None or box_producer.op_type != "Mul":
        raise RuntimeError(
            f"Expected box tensor '{box_name}' to be produced by a Mul node "
            f"(stride scaling), got {box_producer.op_type if box_producer else 'unknown'}. "
            "Ultralytics export structure may have changed - verify manually."
        )
    return box_name, conf_name, kpt_name

def _prepare_user_calibration_dataset(user_ds: Path) -> Path:
    from iSpy.dataset.dataset import _find_images as _find_ds_images

    dataset_txt = user_ds / "dataset.txt"
    stale = True
    if dataset_txt.exists():
        lines = [l for l in dataset_txt.read_text().splitlines() if l.strip()]
        stale = not all(
            (Path(l) if Path(l).is_absolute() else user_ds / l).exists() for l in lines
        )
    if not stale:
        return dataset_txt
    imgs = _find_ds_images(user_ds)
    if not imgs:
        raise FileNotFoundError(
            f"User quantization dataset contains no images: {user_ds}"
        )
    dataset_txt.write_text("\n".join(str(p.resolve()) for p in imgs) + "\n")
    logger.info(
        "Calibration dataset from user path %s (%d images)",
        user_ds,
        len(imgs),
    )
    return dataset_txt

def _user_calibration_data_yaml(pt_file, user_ds: Path) -> str:
    from iSpy.vision.metadata import read_metadata

    pt_meta = read_metadata(Path(pt_file)) or {}
    try:
        nc = max(1, int(pt_meta.get("nc") or pt_meta.get("num_classes") or 1))
    except (TypeError, ValueError):
        nc = 1
    names_meta = pt_meta.get("names") or {}
    if not names_meta:
        names = ["object"] if nc == 1 else [f"class_{i}" for i in range(nc)]
    else:
        names = [
            names_meta.get(i, names_meta.get(str(i), f"class_{i}")) for i in range(nc)
        ]
    if not names:
        names = ["object"]
    data_yaml = user_ds / "data.yaml"
    data_yaml.write_text(
        f"train: {user_ds}\nval: {user_ds}\nnc: {nc}\nnames: {json.dumps(names)}\n"
    )
    logger.info("Calibration data.yaml written (nc=%d) at %s", nc, data_yaml)
    return str(data_yaml)

def _resolve_calibration_dataset(dataset_path, count) -> tuple:
    from iSpy.dataset.dataset import prepare_quantization_dataset

    if dataset_path:
        user_ds = Path(dataset_path).resolve()
        try:
            _prepare_user_calibration_dataset(user_ds)
            return user_ds, True
        except FileNotFoundError:
            logger.warning(
                "User calibration dataset %s has no images - falling back to "
                "synthetic calibration images",
                user_ds,
            )
    ds_dir = default_quantization_dataset_dir()
    prepare_quantization_dataset(str(ds_dir), count=count)
    return ds_dir, False

def _convert_rknn(
    pt_file, input_size, dataset_path=None, task="detect", quantize=None
):
    from iSpy.dataset.dataset import (
        calib_count_for_format,
    )
    from iSpy.vision.metadata import (
        derive_format_metadata,
        metadata_from_pt,
        metadata_path_for,
        read_metadata,
        write_metadata,
    )

    if quantize is None:
        quantize = _RKNN_QUANTIZE
    pt_path = Path(pt_file)

    if not _ensure_export_deps():
        if _in_converter_env():
            raise ImportError(
                "The RKNN converter environment is missing its pinned "
                "build-time export dependencies (ultralytics/onnx/onnxslim). "
                "Rebuild it with 'ispy env rebuild rknn' and retry."
            )
        raise RuntimeError(
            "Unable to install the build-time export dependencies required to "
            "produce the intermediate ONNX artifact for RKNN conversion."
        )
    raw_onnx = Path(_export_ultralytics(str(pt_path), "onnx", input_size))
    if not raw_onnx.exists():
        raise RuntimeError(f"Intermediate ONNX export failed: {raw_onnx}")

    onnx_path = _desired_output_path(pt_path, "onnx")
    try:
        if raw_onnx != onnx_path:
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            if onnx_path.exists():
                _remove_path_for_cleanup(onnx_path)
            shutil.move(str(raw_onnx), str(onnx_path))
        pt_meta = read_metadata(pt_path) or metadata_from_pt(pt_path)
        format_meta = derive_format_metadata(pt_meta, "onnx")
        format_meta["input_size"] = (
            list(input_size)
            if hasattr(input_size, "__iter__")
            else [int(input_size), int(input_size)]
        )
        write_metadata(metadata_path_for(onnx_path), format_meta)
        logger.info("Intermediate ONNX routed to %s with sidecar", onnx_path)
    except Exception as e:
        logger.warning("Could not route intermediate ONNX: %s", e)
        if not onnx_path.exists():
            if raw_onnx != onnx_path and raw_onnx.exists():
                shutil.move(str(raw_onnx), str(onnx_path))
            else:
                onnx_path = raw_onnx

    try:
        from iSpy.vision._safe_imports import repair_standard_log_levels

        repair_standard_log_levels()
        from rknn.api import RKNN

        repair_standard_log_levels()
        warnings.filterwarnings("ignore", category=UserWarning, module="rknnlite")
    except ImportError as exc:
        raise ImportError(
            f"Failed to import RKNN Toolkit: {exc}. "
            "The converter environment may have been built with an "
            "incompatible dependency set (needs numpy 1.26.4, scipy<1.15, "
            "onnx 1.16.1, protobuf 4.25.4, setuptools<82). Rebuild it with "
            "'ispy env rebuild rknn' and retrying once."
        ) from exc

    count = calib_count_for_format("rknn")
    ds_path, _ = _resolve_calibration_dataset(dataset_path, count)
    dataset_txt = ds_path / "dataset.txt"
    if not dataset_txt.exists() or not dataset_txt.read_text().strip():
        raise FileNotFoundError(
            f"RKNN calibration dataset could not be prepared at: {dataset_txt}"
        )

    calib_dir = _downscale_calib_images(ds_path)
    calib_txt = calib_dir / "dataset.txt" if calib_dir != ds_path else dataset_txt

    rknn_output = _desired_output_path(pt_path, "rknn")
    logger.info("Converting ONNX -> RKNN with dataset=%s", calib_txt)

    box_coord_scale = None
    kpt_coord_scale = None
    onnx_path_for_build = onnx_path
    surgery_path = onnx_path.parent / f"{onnx_path.stem}_rknn_ready.onnx"
    try:
        box_coord_scale, kpt_coord_scale = _normalize_box_coords_for_quantization(
            str(onnx_path), str(surgery_path), input_size
        )
        onnx_path_for_build = surgery_path
    except Exception as exc:
        logger.warning(
            "Box/keypoint-coordinate normalization for RKNN quantization failed: %s. "
            "Proceeding without it; confidence may collapse to zero.",
            exc,
            exc_info=True,
        )

    try:
        with _progress_spinner("RKNN build"):
            with _silence_third_party():
                rknn = RKNN(
                    verbose=False,
                )
            detected_format = None
            detected_layout = None
            detected_box_format = None
            target_platform, target_platform_detected = _resolve_rknn_target_platform()
            try:
                config_kwargs = dict(
                    mean_values=[[0, 0, 0]],
                    std_values=[[255, 255, 255]],
                    target_platform=target_platform,
                    disable_rules=[
                        "fuse_exmatmul_add_mul_exsoftmax13_exmatmul_to_sdpa"
                    ],
                )

                if quantize:
                    config_kwargs["quantized_dtype"] = "asymmetric_quantized-8"
                    config_kwargs["quantized_algorithm"] = "kl_divergence"

                rknn.config(**config_kwargs)
                ret = rknn.load_onnx(model=str(onnx_path_for_build))
                if ret != 0:
                    raise RuntimeError(f"RKNN load_onnx failed with code {ret}")
                ret = rknn.build(do_quantization=quantize, dataset=str(calib_txt))
                if ret != 0:
                    raise RuntimeError(f"RKNN build failed with code {ret}")
                ret = rknn.export_rknn(str(rknn_output))
                if ret != 0:
                    raise RuntimeError(f"RKNN export failed with code {ret}")

                try:
                    import numpy as np

                    rknn.init_runtime()
                    if isinstance(input_size, int):
                        h = w = input_size
                    elif isinstance(input_size, (list, tuple)):
                        h, w = (
                            int(input_size[0]),
                            int(input_size[1])
                            if len(input_size) > 1
                            else int(input_size[0]),
                        )
                    else:
                        h = w = 640
                    dummy = np.zeros((1, h, w, 3), dtype=np.uint8)
                    outputs = rknn.inference(inputs=[dummy])
                    if outputs and len(outputs) > 0:
                        tensor = _merge_rknn_build_outputs(outputs)
                        if len(outputs) > 1:
                            logger.info(
                                "RKNN build returned %d split output(s) %s -> merged shape %s",
                                len(outputs),
                                [o.shape for o in outputs],
                                tensor.shape,
                            )
                        t = tensor[0] if tensor.ndim == 3 else tensor
                        smaller = min(t.shape[0], t.shape[-1])
                        larger = max(t.shape[0], t.shape[-1])
                        is_nms = smaller == 6 and larger < 1000
                        detected_format = "hardware_nms" if is_nms else "raw"
                        detected_layout = (
                            "anchors_first" if is_nms else "features_first"
                        )
                        detected_box_format = "xyxy" if is_nms else "cxcywh"
                        logger.info(
                            "RKNN output shape %s -> detected format: %s",
                            tensor.shape,
                            detected_format,
                        )
                except Exception as e:
                    logger.debug("RKNN inference for format detection failed: %s", e)
            finally:
                rknn.release()
    finally:
        if calib_dir != ds_path:
            shutil.rmtree(str(calib_dir), ignore_errors=True)
        if surgery_path.exists():
            surgery_path.unlink()

    logger.info("RKNN conversion successful: %s", rknn_output)
    _export_rknn_metadata(
        pt_file,
        rknn_output,
        input_size=input_size,
        output_format=detected_format,
        output_layout=detected_layout,
        box_format=detected_box_format,
        quantize=quantize,
        box_coord_scale=box_coord_scale,
        kpt_coord_scale=kpt_coord_scale,
        target_platform=target_platform,
        target_platform_detected=target_platform_detected,
    )
    return str(rknn_output)

def _hailo_end_node_names(onnx_path: str) -> list[str]:
    import re

    import onnx

    model = onnx.load(onnx_path)
    pattern = re.compile(r"/cv[23]\.\d/cv[23]\.\d\.2/Conv")
    names: list[str] = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        if not pattern.search(node.name):
            continue
        if node.output:
            names.append(node.output[0])
    if not names:
        raise RuntimeError(
            f"No detection-head cv<2/3>.<n>.2/Conv end nodes found in "
            f"{onnx_path} - the Ultralytics export structure may have changed. "
            "Hailo compile needs explicit --end-node-names to cut the graph at "
            "the raw box/class tensors."
        )
    logger.info("Derived %d Hailo end-node names: %s", len(names), names)
    return names

def _convert_hailo(
    pt_file,
    input_size,
    dataset_path=None,
    task="detect",
    quantize=None,
    arch: str | None = None,
):
    from iSpy.dataset.dataset import calib_count_for_format
    from iSpy.vision.metadata import (
        read_metadata,
    )

    if task != "detect":
        raise RuntimeError(
            f"Hailo compile currently supports the detect task only (got "
            f"{task!r}). Pose/Seg/OBB need Hailo model-zoo yaml variants."
        )

    # Hailo compile is always int8, but only if explicitly requested;
    # default to False to avoid silently quantizing unsupported targets.
    if quantize is None:
        quantize = False

    if isinstance(input_size, int):
        h, w = input_size, input_size
    elif isinstance(input_size, (list, tuple)) and len(input_size) > 1:
        h, w = int(input_size[0]), int(input_size[1])
    elif isinstance(input_size, (list, tuple)) and len(input_size) == 1:
        h = w = int(input_size[0])
    else:
        h = w = 640
    if (h, w) != (640, 640):
        raise RuntimeError(
            f"Hailo compile is hard-wired to 640x640 (the model-zoo "
            f"yolov8.yaml preprocessing) but input_size is {h}x{w}. Pick 640 "
            "or disable Hailo for this model."
        )

    pt_path = Path(pt_file)

    raw_onnx = Path(_export_ultralytics(str(pt_path), "onnx", input_size))
    if not raw_onnx.exists():
        raise RuntimeError(f"Intermediate ONNX export failed: {raw_onnx}")

    onnx_path = _desired_output_path(pt_path, "onnx")
    try:
        if raw_onnx != onnx_path:
            onnx_path.parent.mkdir(parents=True, exist_ok=True)
            if onnx_path.exists():
                _remove_path_for_cleanup(onnx_path)
            shutil.move(str(raw_onnx), str(onnx_path))
        from iSpy.vision.metadata import (
            derive_format_metadata,
            metadata_from_pt,
            metadata_path_for,
            write_metadata,
        )

        pt_meta = read_metadata(pt_path) or metadata_from_pt(pt_path)
        format_meta = derive_format_metadata(pt_meta, "onnx")
        format_meta["input_size"] = (
            list(input_size)
            if hasattr(input_size, "__iter__")
            else [int(input_size), int(input_size)]
        )
        write_metadata(metadata_path_for(onnx_path), format_meta)
        logger.info("Intermediate ONNX routed to %s with sidecar", onnx_path)
    except Exception as e:
        logger.warning("Could not route intermediate ONNX: %s", e)
        if not onnx_path.exists():
            if raw_onnx != onnx_path and raw_onnx.exists():
                shutil.move(str(raw_onnx), str(onnx_path))
            else:
                onnx_path = raw_onnx

    end_nodes = _hailo_end_node_names(str(onnx_path))

    pt_meta = read_metadata(pt_path)
    from iSpy.vision.metadata import metadata_from_pt

    pt_meta = pt_meta or metadata_from_pt(pt_path)
    nc = int(pt_meta.get("nc", 80))

    count = calib_count_for_format("hailo")
    ds_path, _ = _resolve_calibration_dataset(dataset_path, count)

    arch = arch or os.environ.get("ISPY_HAILO_ARCH", "hailo8")
    hailo_path = _desired_output_path(pt_path, "hailo")

    if shutil.which("hailomz") is None:
        raise RuntimeError(
            "hailomz not found on PATH. Hailo compilation needs the Hailo "
            "Dataflow Compiler + model-zoo from the Hailo Software Suite - they "
            "don't ship on PyPI. Install them, or pre-compile the .hef on a "
            "host with the toolchain."
        )

    cmd = [
        "hailomz",
        "compile",
        "yolov8",
        "--ckpt",
        str(onnx_path),
        "--calib-path",
        str(ds_path),
        "--hw-arch",
        arch,
        "--classes",
        str(nc),
        "--end-node-names",
        *end_nodes,
    ]
    logger.info("Running hailomz compile: %s", " ".join(cmd))

    workdir = Path(tempfile.mkdtemp(prefix="ispy_hailo_compile_"))
    try:
        with _progress_spinner("Hailo compile"):
            with _silence_third_party():
                result = subprocess.run(
                    cmd,
                    cwd=str(workdir),
                    capture_output=True,
                    text=True,
                )
        if result.returncode != 0:
            tail = "\n".join(
                (result.stderr or result.stdout or "").strip().splitlines()[-25:]
            )
            raise RuntimeError(
                f"hailomz compile failed (exit {result.returncode}).\n{tail}"
            )

        hefs = list(workdir.rglob("*.hef"))
        if not hefs:
            raise RuntimeError(
                "hailomz compile succeeded but produced no .hef under "
                f"{workdir}. Check the toolchain output."
            )
        produced = hefs[0]
        hailo_path.parent.mkdir(parents=True, exist_ok=True)
        if hailo_path.exists():
            _remove_path_for_cleanup(hailo_path)
        shutil.move(str(produced), str(hailo_path))
    finally:
        shutil.rmtree(str(workdir), ignore_errors=True)

    logger.info("Hailo conversion successful: %s", hailo_path)
    _export_backend_metadata(
        pt_file,
        hailo_path,
        "hailo",
        input_size=[640, 640],
        quantize=quantize,
        overrides={"arch": arch},
    )
    return str(hailo_path)

def _convert_qnn(
    pt_file,
    input_size,
    dataset_path=None,
    task="detect",
    quantize=None,
):
    if quantize is None:
        quantize = False
    if task != "detect":
        raise RuntimeError(
            f"QNN conversion currently supports the detect task only (got "
            f"{task!r})."
        )

    pt_path = Path(pt_file)
    raw_onnx = Path(_export_ultralytics(str(pt_path), "onnx", input_size))
    if not raw_onnx.exists():
        raise RuntimeError(f"Intermediate ONNX export failed: {raw_onnx}")

    qnn_path = _desired_output_path(pt_path, "qnn")
    if qnn_path.exists():
        _remove_path_for_cleanup(qnn_path)
    qnn_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(raw_onnx), str(qnn_path))

    logger.info("QNN conversion successful: %s", qnn_path)
    _export_backend_metadata(
        pt_file,
        qnn_path,
        "qnn",
        input_size=input_size,
        overrides={"quantize": quantize},
    )
    return str(qnn_path)

def convert_model(
    model_file,
    target_format,
    input_size,
    quantize=None,
    force=False,
    dataset_path=None,
    batch_size=None,
    half: bool = False,
):
    effective_batch = max(1, int(batch_size or 1))
    from iSpy.dataset.dataset import calib_count_for_format
    from iSpy.vision.metadata import (
        derive_format_metadata,
        metadata_from_pt,
        metadata_path_for,
        read_metadata,
        write_metadata,
    )

    if not os.path.exists(model_file):
        logger.warning("Model file %s is missing. Skipping conversion.", model_file)
        return model_file
    if Path(model_file).suffix.lower() != ".pt":
        logger.warning(
            "Model file %s is not a .pt file. Skipping conversion.", model_file
        )
        return model_file

    if target_format == "tpu":
        logger.info(
            "TPU backend uses the .pt directly via torch_xla at runtime - "
            "no export/conversion step needed for %s.",
            Path(model_file).name,
        )
        return model_file

    pt_path = Path(model_file)
    stem = pt_path.stem

    if target_format == "rknn":
        if quantize is None:
            quantize = _RKNN_QUANTIZE
        rknn_path = _desired_output_path(pt_path, "rknn")
        if rknn_path.exists() and not force:
            meta_path = metadata_path_for(rknn_path)
            if not meta_path.exists():
                _export_rknn_metadata(model_file, rknn_path, quantize=quantize)
            else:
                old_meta = read_metadata(rknn_path) or {}
                stored_quantize = old_meta.get("quantize")
                if stored_quantize is None:
                    q = old_meta.get("quantization")
                    stored_quantize = q != "none" if q is not None else None
                if stored_quantize is not None and stored_quantize != quantize:
                    logger.info(
                        "Cached rknn model %s has quantize=%s but config says %s. Re-converting.",
                        rknn_path.name,
                        stored_quantize,
                        quantize,
                    )
                    _remove_path_for_cleanup(rknn_path)
                    _remove_path_for_cleanup(meta_path)
                    rknn_result = _convert_rknn(
                        pt_file=model_file,
                        input_size=input_size,
                        quantize=quantize,
                        dataset_path=dataset_path,
                    )
                    _run_optimized_model_comparison(model_file, rknn_result)
                    return rknn_result
            logger.info("Cached rknn model found: %s", rknn_path)
            return str(rknn_path)
        if force and rknn_path.exists():
            logger.info("Fresh conversion forced for %s", rknn_path.name)
            _remove_path_for_cleanup(rknn_path)
            meta = metadata_path_for(rknn_path)
            if meta.exists():
                _remove_path_for_cleanup(meta)
        return _convert_rknn(
            pt_file=model_file,
            input_size=input_size,
            quantize=quantize,
            dataset_path=dataset_path,
        )

    if target_format == "hailo":
        hailo_path = _desired_output_path(pt_path, "hailo")
        if hailo_path.exists() and not force:
            logger.info("Cached hailo model found: %s", hailo_path)
            return str(hailo_path)
        if force and hailo_path.exists():
            logger.info("Fresh conversion forced for %s", hailo_path.name)
            _remove_path_for_cleanup(hailo_path)
            meta = metadata_path_for(hailo_path)
            if meta.exists():
                _remove_path_for_cleanup(meta)
        hailo_result = _convert_hailo(
            pt_file=model_file,
            input_size=input_size,
            quantize=quantize,
            dataset_path=dataset_path,
        )
        _run_optimized_model_comparison(model_file, hailo_result)
        return hailo_result

    if target_format == "qnn":
        qnn_path = _desired_output_path(pt_path, "qnn")
        if qnn_path.exists() and not force:
            logger.info("Cached qnn model found: %s", qnn_path)
            return str(qnn_path)
        if force and qnn_path.exists():
            logger.info("Fresh conversion forced for %s", qnn_path.name)
            _remove_path_for_cleanup(qnn_path)
            meta = metadata_path_for(qnn_path)
            if meta.exists():
                _remove_path_for_cleanup(meta)
        qnn_result = _convert_qnn(
            pt_file=model_file,
            input_size=input_size,
            quantize=quantize,
            dataset_path=dataset_path,
        )
        _run_optimized_model_comparison(model_file, qnn_result)
        return qnn_result

    desired = _desired_output_path(pt_path, target_format)
    if not force:
        if target_format == "tflite":
            if desired.exists():
                logger.info("Cached tflite model found: %s", desired)
                return str(desired)
        elif target_format == "engine":
            if desired.exists() and _engine_usable(desired):
                stored_quantize = _stored_engine_quantize(desired)
                if stored_quantize is None:
                    stored_quantize = False
                stored_half = _stored_engine_half(desired)
                if stored_half is None:
                    stored_half = False
                stored_batch = _stored_engine_batch_size(desired) or 1
                batch_ok = batch_size is None or stored_batch == effective_batch
                if (
                    stored_quantize == bool(quantize)
                    and stored_half == bool(half)
                    and batch_ok
                ):
                    logger.info("Cached engine model found: %s", desired)
                    return str(desired)
                if stored_quantize != bool(quantize):
                    logger.info(
                        "Cached TensorRT engine %s has quantize=%s but %s was "
                        "requested - rebuilding it.",
                        desired,
                        stored_quantize,
                        bool(quantize),
                    )
                elif stored_half != bool(half):
                    logger.info(
                        "Cached TensorRT engine %s has half=%s but %s was "
                        "requested - rebuilding it.",
                        desired,
                        stored_half,
                        bool(half),
                    )
                else:
                    logger.info(
                        "Cached TensorRT engine %s has batch_size=%d but %d "
                        "was requested - rebuilding it.",
                        desired,
                        stored_batch,
                        effective_batch,
                    )
            elif desired.exists():
                logger.warning(
                    "Cached TensorRT engine %s is incompatible, unvalidated, or "
                    "failed quality validation - deleting it and rebuilding.",
                    desired,
                )
                _remove_engine_artifact(desired)
        else:
            if desired.exists():
                logger.info("Cached %s model found: %s", target_format, desired)
                return str(desired)

    if target_format == "tflite" and not exporter_supported(target_format):
        logger.error(
            "TFLite export is not supported on %s/%s: Ultralytics uses the "
            "LiteRT exporter, which runs on Linux x86_64 or macOS arm64 with "
            "Python 3.10-3.12. "
            "Use an existing .tflite, convert on a supported machine, or pick "
            "another format. Falling back to .pt.",
            platform.system() or sys.platform,
            platform.machine(),
        )
        return model_file

    dataset_root = str(_PROJECT_ROOT / "QuantizeDataset")
    data_yaml = None
    if quantize and half:
        raise ValueError(
            "INT8 (quantize) and FP16 (half) cannot both be requested for "
            "the same conversion"
        )
    if quantize:
        ds_dir, used_user_ds = _resolve_calibration_dataset(
            dataset_path, calib_count_for_format(target_format)
        )
        if used_user_ds:
            data_yaml = _user_calibration_data_yaml(model_file, ds_dir)
            logger.info(
                "Calibration dataset from user path %s (data.yaml=%s)",
                ds_dir,
                data_yaml,
            )
        else:
            data_yaml = str(ds_dir / "data.yaml")
    else:
        Path(dataset_root).mkdir(parents=True, exist_ok=True)

    engine_diagnostics = None
    if target_format == "engine":
        from iSpy.vision.engine_utils import (
            collect_trt_diagnostics,
            format_trt_diagnostics,
        )

        engine_diagnostics = collect_trt_diagnostics()
        logger.info(
            "TensorRT conversion runtime: %s",
            format_trt_diagnostics(engine_diagnostics),
        )

    try:
        if not _ensure_export_deps():
            logger.error(
                "Cannot convert to %s - missing build-time export "
                "dependencies. Falling back to .pt.",
                target_format,
            )
            return model_file
        if target_format == "engine" and quantize:
            # Preflight before removing a stale engine so a configuration
            # error never destroys a working FP32 artifact.
            _ensure_engine_quantize_supported(model_file)
            if not data_yaml or not _int8_calib_files(data_yaml):
                raise RuntimeError(
                    "INT8 TensorRT export needs a calibration dataset with "
                    "real images, but none was found. Add images to "
                    "QuantizeDataset/default/valid, set "
                    "vision_model.quantization_dataset, or disable quantize."
                )
        if target_format == "engine":
            stale_engine = _desired_output_path(pt_path, "engine")
            if stale_engine.exists():
                logger.info(
                    "Removing existing TensorRT engine %s (and metadata) "
                    "before rebuilding it.",
                    stale_engine,
                )
                _remove_engine_artifact(stale_engine)
        result = _export_ultralytics(
            model_file,
            target_format,
            input_size,
            data_yaml,
            quantize=quantize,
            batch_size=effective_batch,
            half=bool(half),
        )
    except AttributeError as e:
        if "EXPLICIT_BATCH" in str(e):
            logger.error(
                "TensorRT 10+/11 no longer supports the EXPLICIT_BATCH "
                "NetworkDefinitionCreationFlag; the exporter must branch on "
                "tensorrt.__version__. Skipping engine conversion. "
                "TensorRT runtime: %s",
                (
                    format_trt_diagnostics(engine_diagnostics)
                    if engine_diagnostics is not None
                    else "<unavailable>"
                ),
            )
        else:
            logger.error("Conversion to %s failed: %s", target_format, e, exc_info=True)
        return model_file
    except ImportError as e:
        logger.error("Conversion to %s failed: %s", target_format, e)
        return model_file
    except Exception as e:
        logger.error("Conversion to %s failed: %s", target_format, e, exc_info=True)
        return model_file

    if result is not None:
        result_path = Path(result)
        desired_path = _desired_output_path(pt_path, target_format)
        if result_path.exists():
            if target_format == "tflite":
                if result_path.is_dir():
                    tflite_artifact = _find_tflite_artifact(result_path)
                    if tflite_artifact:
                        result_path = tflite_artifact
                if not result_path.exists() or result_path.suffix != ".tflite":
                    logger.warning(
                        "TFLite export did not produce a .tflite artifact at %s",
                        result,
                    )
                else:
                    if result_path.parent != desired_path.parent:
                        desired_path = desired_path
                        desired_path.parent.mkdir(parents=True, exist_ok=True)
                        if desired_path.exists():
                            _remove_path_for_cleanup(desired_path)
                        shutil.move(str(result_path), str(desired_path))
                        result_path = desired_path
            else:
                if result_path != desired_path:
                    if desired_path.exists():
                        _remove_path_for_cleanup(desired_path)
                    shutil.move(str(result_path), str(desired_path))
                    result_path = desired_path

            logger.info("%s export successful: %s", target_format, result_path)
            if target_format == "engine":
                from iSpy.vision.engine_utils import (
                    collect_trt_diagnostics,
                    format_trt_diagnostics,
                )

                # The engine is built in this process; refresh diagnostics now
                # so the stored fingerprint reflects the runtime after export.
                engine_diagnostics = collect_trt_diagnostics()
                logger.info(
                    "TensorRT runtime after engine export: %s",
                    format_trt_diagnostics(engine_diagnostics),
                )
            format_meta = None
            metadata_written = False
            meta_path = metadata_path_for(result_path)
            try:
                pt_meta = read_metadata(pt_path) or metadata_from_pt(pt_path)
                format_meta = derive_format_metadata(pt_meta, target_format)
                format_meta["input_size"] = (
                    list(input_size)
                    if hasattr(input_size, "__iter__")
                    else [int(input_size), int(input_size)]
                )
                if target_format == "engine":
                    from iSpy.vision.engine_utils import (
                        engine_runtime_metadata,
                        format_trt_diagnostics,
                    )

                    format_meta.update(engine_runtime_metadata(engine_diagnostics))
                    format_meta["quantize"] = bool(quantize)
                    format_meta["half"] = bool(half)
                    format_meta["batch_size"] = effective_batch
                    format_meta["validation_verdict"] = "PENDING"
                write_metadata(meta_path, format_meta)
                metadata_written = True
                logger.info("Wrote metadata for converted %s", result_path.name)
            except Exception as e:
                logger.warning(
                    "Could not write metadata for converted %s: %s", result_path.name, e
                )

            if target_format == "engine":
                from iSpy.vision.engine_utils import format_trt_diagnostics

                diag_text = format_trt_diagnostics(engine_diagnostics)
                if format_meta is None or not metadata_written:
                    logger.error(
                        "TensorRT engine %s has no readable metadata sidecar "
                        "(could not derive/write the output contract) - "
                        "discarding it and keeping the source .pt active.",
                        result_path,
                    )
                    _remove_engine_artifact(result_path)
                    return model_file
                if not _engine_loads(result_path):
                    logger.error(
                        "TensorRT engine %s was produced but cannot be "
                        "deserialized by this runtime - discarding it and "
                        "keeping the source .pt active. Runtime: %s",
                        result_path,
                        diag_text,
                    )
                    _remove_engine_artifact(result_path)
                    return model_file

                verdict = _run_optimized_model_comparison(model_file, str(result_path))
                if verdict is None:
                    # Validation was skipped (e.g., no validation dataset available).
                    # Log clearly and keep the engine active, but do not mark it
                    # validated. The engine will be used for inference with a
                    # "not tested" status; re-run conversion with a valid dataset
                    # when available to obtain a proper verdict.
                    logger.info(
                        "TensorRT engine %s was not quality validated "
                        "(validation dataset not available). Running engine "
                        "inference without quality verdict.",
                        result_path,
                    )
                    # Set verdict to NOT_TESTED so downstream checks know
                    # this was intentionally not validated, rather than a
                    # failure. The engine sidecar will be updated below.
                    verdict = "NOT_TESTED"
                if verdict not in ("READY", "REVIEW RECOMMENDED") and verdict != "NOT_TESTED":
                    logger.error(
                        "TensorRT engine %s failed quality validation (%s) - "
                        "removing the engine and keeping the source .pt / "
                        "existing ONNX model active. Review "
                        "Outputs/optimized_model_report.json. Runtime: %s",
                        result_path,
                        verdict or "skipped/unvalidated",
                        diag_text,
                    )
                    _remove_engine_artifact(result_path)
                    return model_file
                try:
                    format_meta["validation_verdict"] = verdict
                    format_meta["validation_report"] = (
                        "Outputs/optimized_model_report.json"
                    )
                    write_metadata(meta_path, format_meta)
                    recorded = read_metadata(result_path) or {}
                    if recorded.get("validation_verdict") != verdict:
                        raise RuntimeError(
                            "validation verdict was not persisted in the metadata "
                            "sidecar"
                        )
                except Exception as e:
                    logger.warning(
                        "Could not record validation verdict for %s: %s - "
                        "discarding the engine.",
                        result_path.name,
                        e,
                    )
                    _remove_engine_artifact(result_path)
                    return model_file
                if not _engine_usable(result_path):
                    logger.error(
                        "TensorRT engine %s is not usable after metadata "
                        "writeback - discarding it and keeping the source .pt "
                        "active. Runtime: %s",
                        result_path,
                        diag_text,
                    )
                    _remove_engine_artifact(result_path)
                    return model_file
                logger.info(
                    "TensorRT engine validated (%s) and ready: %s",
                    verdict,
                    result_path,
                )
                return str(result_path)

            _run_optimized_model_comparison(model_file, str(result_path))
            return str(result_path)

    logger.warning("Conversion to %s failed, falling back to .pt", target_format)
    return model_file

def _is_protobuf_onnx_mismatch(error: str | None) -> bool:
    lowered = (error or "").lower()
    return "has no attribute 'label'" in lowered and (
        "fielddescriptor" in lowered or "strip_doc_string" in lowered
    )

def _classify_worker_failure(
    returncode: int | None,
    error: str,
    error_type: str | None = None,
) -> str:
    if returncode is not None and returncode < 0:
        return "terminated"
    lowered = (error or "").lower()
    if _is_protobuf_onnx_mismatch(error):
        return "dependency"
    if error_type in ("ImportError", "ModuleNotFoundError") or any(
        needle in lowered
        for needle in (
            "cannot import name",
            "no module named",
            "failed to import",
            "pkg_resources",
        )
    ):
        return "dependency"
    if error_type == "MemoryError" or "memoryerror" in lowered or any(
        needle in lowered
        for needle in ("cannot allocate memory", "not enough memory", "enomem")
    ):
        return "resource"
    return "conversion"

def _cached_rknn_artifact(
    pt_path: Path,
    quantize: bool | None = None,
    force: bool = False,
) -> Path | None:
    if force:
        return None
    if quantize is None:
        quantize = _RKNN_QUANTIZE
    rknn_path = _desired_output_path(pt_path, "rknn")
    if not rknn_path.exists() or not rknn_path.is_file():
        return None
    try:
        from iSpy.vision.metadata import metadata_path_for, read_metadata
    except Exception:
        metadata_path_for = read_metadata = None  # type: ignore[assignment]
    if metadata_path_for is not None:
        meta_path = metadata_path_for(rknn_path)
        if meta_path.exists():
            meta = read_metadata(rknn_path) or {}
            stored_quantize = meta.get("quantize")
            if stored_quantize is None:
                q = meta.get("quantization")
                stored_quantize = q != "none" if q is not None else None
            if stored_quantize is not None and stored_quantize != quantize:
                logger.info(
                    "Cached rknn model %s has quantize=%s but config says %s. "
                    "Re-converting.",
                    rknn_path.name,
                    stored_quantize,
                    quantize,
                )
                return None
    logger.info("Cached rknn model found: %s", rknn_path)
    return rknn_path

def _cached_converter_artifact(
    pt_path: Path,
    target_format: str,
    quantize: bool | None = None,
    force: bool = False,
    half: bool = False,
) -> Path | None:
    if force:
        return None
    if target_format == "rknn":
        return _cached_rknn_artifact(pt_path, quantize, force=force)

    desired = _desired_output_path(pt_path, target_format)
    if target_format == "engine":
        # Verify cached engines against this runtime and recorded quality
        # validation before treating them as up to date.
        if desired.exists():
            if not _engine_usable(desired):
                logger.warning(
                    "Ignoring cached TensorRT engine %s - it is incompatible with "
                    "this runtime, failed validation, or was never validated.",
                    desired,
                )
                return None
            stored_quantize = _stored_engine_quantize(desired)
            if stored_quantize is None:
                stored_quantize = False
            if stored_quantize != bool(quantize):
                logger.info(
                    "Cached TensorRT engine %s has quantize=%s but %s was "
                    "requested - rebuilding it.",
                    desired,
                    stored_quantize,
                    bool(quantize),
                )
                return None
            stored_half = _stored_engine_half(desired)
            if stored_half is None:
                stored_half = False
            if stored_half != bool(half):
                logger.info(
                    "Cached TensorRT engine %s has half=%s but %s was "
                    "requested - rebuilding it.",
                    desired,
                    stored_half,
                    bool(half),
                )
                return None
    if target_format == "tflite":
        artifact = _find_tflite_artifact(desired)
    else:
        artifact = desired if desired.is_file() else None
    if artifact is None:
        return None
    logger.info("Cached %s model found: %s", target_format, artifact)
    return artifact

def _convert_model_subprocess_report(
    model_file,
    target_format,
    input_size,
    quantize=None,
    force=False,
    dataset_path=None,
    batch_size=None,
    half: bool = False,
) -> tuple[Path, dict | None]:
    outputs_dir = _PROJECT_ROOT / "Outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    args = {
        "model_file": str(model_file),
        "target_format": target_format,
        "input_size": list(input_size)
        if hasattr(input_size, "__iter__")
        else [int(input_size), int(input_size)],
        "quantize": quantize,
        "force": force,
    }
    if half:
        args["half"] = True
    if dataset_path:
        args["dataset_path"] = str(dataset_path)
    if batch_size is not None:
        args["batch_size"] = max(1, int(batch_size))

    uses_converter_env = needs_env(target_format)

    if uses_converter_env:
        cached = _cached_converter_artifact(
            Path(model_file), target_format, quantize, force=force,
            half=bool(half),
        )
        if cached is not None:
            return cached, None

    if uses_converter_env and not exporter_supported(target_format):
        report = {
            "status": "dependency",
            "error": (
                f"{target_format} export is not supported on "
                f"{platform.system() or sys.platform}/{platform.machine()}: "
                "Ultralytics uses the LiteRT exporter, which only runs on "
                "Linux x86_64 or macOS arm64 with Python 3.10-3.12."
            ),
            "category": "platform",
        }
        logger.error(
            "%s conversion of %s cannot run on this platform - %s",
            target_format.upper(),
            Path(model_file).name,
            report["error"],
        )
        return Path(model_file), report

    worker_python = sys.executable
    worker_env = None
    if uses_converter_env:
        try:
            env_mod = _converter_env_for(target_format)
            worker_python = str(
                env_mod.converter_python()
                if target_format == "rknn"
                else env_mod.converter_python(target_format)
            )
            worker_env = os.environ.copy()
            worker_env["PYTHONPATH"] = str(env_mod.ispy_source_root())
            worker_env["PYTHONNOUSERSITE"] = "1"
            worker_env["ISPY_CONVERTER_ENV"] = target_format
            worker_env["YOLO_AUTOINSTALL"] = "false"
        except Exception as exc:
            report = {
                "status": "dependency",
                "error": f"converter environment unavailable: {exc}",
                "category": "provision",
            }
            logger.error(
                "%s conversion of %s cannot run - converter environment "
                "unavailable: %s",
                target_format.upper(),
                Path(model_file).name,
                exc,
            )
            return Path(model_file), report

    last_code = None
    env_rebuilt = False

    def _rebuild_broken_env(report: dict | None) -> bool:
        nonlocal env_rebuilt, worker_python
        if env_rebuilt or not uses_converter_env or report is None:
            return False
        if target_format not in ("rknn", "tflite"):
            return False
        if not _is_protobuf_onnx_mismatch(report.get("error")):
            return False
        env_rebuilt = True
        logger.warning(
            "The %s converter environment has an onnx/protobuf mismatch "
            "(onnx 1.16 needs protobuf 4.25.x). Rebuilding it once and "
            "retrying the conversion.",
            target_format,
        )
        try:
            worker_python = str(
                _generic_converter_env_module().rebuild_env(target_format)
            )
        except Exception as exc:
            logger.error(
                "Could not rebuild the %s converter environment: %s",
                target_format,
                exc,
            )
            return False
        return True

    def _run_once(quantize, log_failure=True) -> tuple[Path | None, dict | None]:
        nonlocal last_code
        args["quantize"] = quantize

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, dir=str(outputs_dir)
        ) as f:
            args_path = f.name
            json.dump(args, f)

        result_path = args_path + ".result.json"
        try:
            proc = subprocess.run(
                [worker_python, "-m", "iSpy.boot._convert_worker", args_path],
                cwd=str(_PROJECT_ROOT),
                capture_output=True,
                text=True,
                env=worker_env,
            )
            last_code = proc.returncode

            if proc.stdout:
                print(proc.stdout, file=_REAL_STDOUT, end="")
            if proc.stderr:
                print(proc.stderr, file=_REAL_STDERR, end="")

            if proc.returncode != 0 or not os.path.exists(result_path):
                error_text, error_type = "", None
                error_diag = None
                if os.path.exists(result_path):
                    try:
                        with open(result_path) as rf:
                            err = json.load(rf)
                        error_text = err.get("error", "")
                        error_type = err.get("error_type")
                        error_diag = err.get("diagnostics")
                    except (OSError, ValueError):
                        error_text = ""
                if target_format == "engine" and error_diag:
                    try:
                        from iSpy.vision.engine_utils import format_trt_diagnostics

                        logger.error(
                            "TensorRT converter worker diagnostics: %s",
                            format_trt_diagnostics(error_diag),
                        )
                    except Exception:
                        pass
                classification = _classify_worker_failure(
                    proc.returncode, error_text, error_type
                )
                report = {
                    "status": classification,
                    "error": error_text
                    or f"conversion worker exited with code {proc.returncode}",
                    "exit_code": proc.returncode,
                    "error_type": error_type,
                }
                if error_diag:
                    report["diagnostics"] = error_diag
                if log_failure:
                    logger.error(
                        "Conversion subprocess for %s -> %s failed: %s",
                        Path(model_file).name,
                        target_format,
                        report["error"],
                    )
                return None, report

            with open(result_path) as f:
                result_data = json.load(f)
            if target_format == "engine" and result_data.get("diagnostics"):
                try:
                    from iSpy.vision.engine_utils import format_trt_diagnostics

                    logger.info(
                        "TensorRT converter worker runtime: %s",
                        format_trt_diagnostics(result_data["diagnostics"]),
                    )
                except Exception:
                    pass
            result_out = Path(result_data["result"])
            if result_out == Path(model_file):
                report = {
                    "status": "conversion",
                    "error": (
                        f"conversion worker fell back to the source model "
                        f"({result_out.name})"
                    ),
                    "exit_code": 0,
                }
                if log_failure:
                    logger.error(
                        "Conversion subprocess for %s -> %s failed: %s",
                        Path(model_file).name,
                        target_format,
                        report["error"],
                    )
                return None, report
            if target_format == "engine" and result_out.suffix.lower() == ".engine":
                # The worker validated the engine in its own interpreter. Verify
                # the parent/inference runtime can also load it and accept its
                # sidecar before exposing it - otherwise the converter and
                # runtime are using incompatible TensorRT installs/hardware.
                if not result_out.exists() or not _engine_usable(result_out):
                    try:
                        from iSpy.vision.engine_utils import (
                            collect_trt_diagnostics,
                            format_trt_diagnostics,
                        )

                        parent_diag = collect_trt_diagnostics()
                        diag_text = format_trt_diagnostics(parent_diag)
                    except Exception:
                        parent_diag = None
                        diag_text = "<unavailable>"
                    report = {
                        "status": "conversion",
                        "error": (
                            f"TensorRT engine {result_out} built by the converter "
                            "worker is not loadable/usable in the parent runtime "
                            f"(runtime/hardware mismatch or failed validation). "
                            f"Parent runtime: {diag_text}"
                        ),
                        "exit_code": 0,
                    }
                    if parent_diag is not None:
                        report["diagnostics"] = parent_diag
                    logger.error(
                        "Discarding TensorRT engine %s - the parent/runtime "
                        "process cannot use it (converter and runtime TensorRT "
                        "or hardware differ, or validation was not recorded). "
                        "Parent runtime: %s",
                        result_out,
                        diag_text,
                    )
                    if result_out.exists():
                        _remove_engine_artifact(result_out)
                    return None, report
            return result_out, None
        finally:
            for p in (args_path, result_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    if quantize:
        result, report = _run_once(quantize, log_failure=False)
        if result is None and _rebuild_broken_env(report):
            result, report = _run_once(quantize, log_failure=False)
        if result is not None:
            return result, None
        if report is not None and report["status"] in ("terminated", "resource"):
            logger.warning(
                "Quantized conversion of %s -> %s failed (%s) - the int8 "
                "calibration phase was likely killed by the OS. Retrying "
                "without quantization so an artifact is still produced.",
                Path(model_file).name,
                target_format,
                report["status"],
            )
            result, report = _run_once(False, log_failure=False)
            if result is not None:
                logger.info("Unquantized retry succeeded: %s", result)
                return result, None
        else:
            logger.error(
                "Quantized conversion of %s -> %s failed (%s) - not retrying "
                "without quantization.",
                Path(model_file).name,
                target_format,
                report["status"] if report is not None else "unknown",
            )
    else:
        result, report = _run_once(quantize, log_failure=True)
        if result is None and _rebuild_broken_env(report):
            result, report = _run_once(quantize, log_failure=True)
        if result is not None:
            return result, None

    if report is None:
        report = {
            "status": "conversion",
            "error": f"conversion to {target_format} produced no artifact",
        }
    logger.error(
        "Conversion subprocess for %s -> %s failed. Falling back to .pt.",
        Path(model_file).name,
        target_format,
    )
    return Path(model_file), report

def _convert_model_subprocess(
    model_file,
    target_format,
    input_size,
    quantize=None,
    force=False,
    dataset_path=None,
    batch_size=None,
    half: bool = False,
) -> Path:
    result, _ = _convert_model_subprocess_report(
        model_file,
        target_format,
        input_size,
        quantize=quantize,
        force=force,
        dataset_path=dataset_path,
        batch_size=batch_size,
        half=half,
    )
    return result
