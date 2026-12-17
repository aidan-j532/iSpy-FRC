import os
import re
import sys
import logging
from pathlib import Path
from iSpy.dataset.dataset import validate_quantization_dataset

logger = logging.getLogger(__name__)

_MODEL_PATTERN = re.compile(
    r"^YoloModels/"
    r"(?:(?:pytorch|onnx|tflite|rknn|openvino|coreml|engine)/)?"
    r"[a-zA-Z0-9_\-]+.*\.(pt|onnx|tflite|rknn|bin|xml|yaml|engine)$"
)

def is_valid_model_path(path: str) -> bool:
    return bool(_MODEL_PATTERN.match(path.replace("\\", "/")))

def validate_model_files() -> None:
    model_dir = Path("YoloModels")
    if not model_dir.exists():
        logger.warning(
            "YoloModels directory not found - skipping model path validation."
        )
        return

    for root, dirs, files in os.walk(model_dir):
        dirs[:] = [
            d
            for d in dirs
            if not (d.endswith(".mlpackage") or d.endswith("_openvino_model"))
        ]
        for file in files:
            full_path = os.path.join(root, file)
            if not is_valid_model_path(full_path) and not full_path.endswith(".txt"):
                raise ValueError(f"Invalid model file path: {full_path}")

    logger.info("All model file paths are valid.")

def validate_config_files() -> None:
    config_dir = Path("Config")
    if not config_dir.exists():
        logger.warning("Config directory not found - skipping Config file validation.")
        return

    for root, _, files in os.walk(config_dir):
        for file in files:
            if not file.endswith(".json"):
                raise ValueError(
                    f"Invalid config file: {file}. Only .json files are allowed."
                )

    logger.info("All config files are valid.")

_unit_tests_running = False


def is_critical_test(case) -> bool:
    """Classify a unit-test failure as boot-critical or non-critical.

    Tests opt in to being critical with a ``critical = True`` attribute on the
    test class (or test method). Discovery/loader failures and fixture-level
    errors (``setUpClass``/``tearDownClass``) are always critical because the
    suite could not run as intended. Everything else is logged and allowed to
    continue so a broken optional feature never blocks vision from starting.
    """
    import unittest

    cls = type(case)
    if cls.__name__ == "_FailedTest" or not isinstance(case, unittest.TestCase):
        return True
    if getattr(case, "critical", False):
        return True
    method = getattr(case, getattr(case, "_testMethodName", ""), None)
    return bool(getattr(method, "critical", False))


def run_unit_tests() -> bool:
    """Run the built-in boot tests.

    Returns False only for critical failures (or a test-runner/discovery
    failure). Non-critical failures are logged with their details and do not
    stop boot validation.
    """
    global _unit_tests_running
    if _unit_tests_running:
        logger.debug("run_unit_tests re-entered - skipping nested run.")
        return True

    _unit_tests_running = True
    logger.info("Running unit tests...")

    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import logging
    import traceback
    import unittest

    from iSpy.core import network_policy

    # The tests run inside the booting process and assume they start online;
    # several also switch offline mode off when they finish. Run them from a
    # clean state and put back what the config (or Game Mode) armed, so
    # offline_mode: true neither fails boot nor gets silently dropped.
    was_offline = network_policy.is_offline()
    offline_reason = network_policy.offline_reason()

    logging.disable(logging.ERROR)
    network_policy.set_offline(False)
    result = None
    discovery_error = None
    try:
        try:
            loader = unittest.TestLoader()
            suite = loader.discover(
                start_dir=str(Path(__file__).parent),
                pattern="unit_tests.py",
            )
            with open(os.devnull, "w") as devnull:
                runner = unittest.TextTestRunner(verbosity=0, stream=devnull)
                result = runner.run(suite)
        except Exception:
            discovery_error = traceback.format_exc()
    finally:
        network_policy.set_offline(False)
        if was_offline:
            network_policy.set_offline(True, offline_reason)
        logging.disable(logging.NOTSET)
        _unit_tests_running = False

    if discovery_error is not None:
        logger.error(
            "Critical unit test discovery/runner failure - boot cannot continue:\n%s",
            discovery_error,
        )
        return False

    failures = list(result.failures) + list(result.errors)
    critical_failures = []
    noncritical_failures = []
    for case, detail in failures:
        if is_critical_test(case):
            critical_failures.append((case, detail))
        else:
            noncritical_failures.append((case, detail))

    failed = len(failures)
    skipped = len(result.skipped)
    passed = result.testsRun - failed - skipped
    logger.info(
        "Unit tests: %d passed, %d failed (%d critical, %d non-critical)%s.",
        passed,
        failed,
        len(critical_failures),
        len(noncritical_failures),
        f", {skipped} skipped" if skipped else "",
    )
    for case, detail in noncritical_failures:
        logger.warning(
            "Non-critical unit test failed (continuing boot): %s\n%s",
            case.id(),
            detail.rstrip(),
        )
    for case, detail in critical_failures:
        logger.error(
            "Critical unit test failed (stopping boot): %s\n%s",
            case.id(),
            detail.rstrip(),
        )
    return not critical_failures

def get_addon_setting(
    config: dict, addon_type: str, addon_name: str, key: str, default=None
):
    try:
        entry = config["plugins"][addon_type][addon_name]
    except (KeyError, TypeError):
        return default
    if not isinstance(entry, dict):
        return default
    return entry.get(key, default)

def validate_config_required_fields(config_path: str = "Config/config.json") -> None:
    import json
    from pathlib import Path

    config_file = Path(config_path)
    if not config_file.exists():
        logger.warning(f"Config file not found: {config_path}")
        return

    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file) as f:
        data = json.load(f)

    config = data.get("config", data)

    required_fields = ["unit", "camera_configs"]
    for field in required_fields:
        if field not in config:
            raise ValueError(f"Missing required config field: {field}")

    from iSpy.units import list_unit_packs, resolve_unit_pack

    if resolve_unit_pack(config.get("unit", "")) is None:
        valid_units = sorted(pack["key"] for pack in list_unit_packs())
        raise ValueError(
            f"Invalid unit: {config.get('unit')}. Must be one of: {valid_units}"
        )

    camera_configs = config.get("camera_configs", {})
    if not camera_configs:
        raise ValueError("camera_configs cannot be empty")

    model_cameras = 0
    needs_model = False
    for cam_name, cam_config in camera_configs.items():
        cam_required = ["name", "source", "pipeline"]
        for field in cam_required:
            if field not in cam_config:
                raise ValueError(f"Camera '{cam_name}' missing required field: {field}")

        calib = cam_config.get("calibration", {})
        if calib:
            calib_required = ["size", "distance", "game_piece_size", "fov"]
            for field in calib_required:
                if field not in calib:
                    raise ValueError(
                        f"Camera '{cam_name}' calibration missing: {field}"
                    )

        pipeline = cam_config.get("pipeline")
        if isinstance(pipeline, dict):
            pipeline_name = pipeline.get("name")
            settings = pipeline.get("settings") or {}
        else:
            pipeline_name = pipeline
            settings = {
                k: v
                for k, v in cam_config.items()
                if k not in ("name", "source", "pipeline", "calibration")
            }
        if not pipeline_name:
            raise ValueError(f"Camera '{cam_name}' pipeline must have a name")

        from iSpy.config.iSpyConfig import is_model_backed_pipeline

        if is_model_backed_pipeline(pipeline_name):
            needs_model = True

        vision_model = settings.get("vision_model")
        if isinstance(vision_model, dict):
            model_cameras += 1
            if "file_path" not in vision_model:
                raise ValueError(
                    f"Camera '{cam_name}' vision_model must have 'file_path'"
                )
            if "input_size" not in vision_model:
                raise ValueError(
                    f"Camera '{cam_name}' vision_model must have 'input_size'"
                )

    if needs_model and model_cameras == 0:
        raise ValueError("No camera has a vision_model configured")

    logger.info("Config validation passed.")

def get_recommendations(config_path: str = "Config/config.json") -> str:
    import json
    from pathlib import Path

    config_file = Path(config_path)
    if not config_file.exists():
        return "Config file not found. Cannot generate recommendations."

    with open(config_file) as f:
        data = json.load(f)

    config = data.get("config", data)
    recommendations = []

    dbscan_epsilon = get_addon_setting(config, "trackers", "path_planner", "epsilon")
    dbscan_min_samples = get_addon_setting(
        config, "trackers", "path_planner", "min_samples"
    )
    epsilon = dbscan_epsilon if dbscan_epsilon is not None else 0
    min_samples = dbscan_min_samples if dbscan_min_samples is not None else 0

    if dbscan_epsilon is None:
        recommendations.append(
            "PathPlanner tracker is not enabled - no clustering configured."
        )
    elif epsilon == 0:
        recommendations.append(
            "DBSCAN epsilon is 0 - clustering is disabled. "
            "Set 'dbscan.epsilon' to a positive value (e.g., 0.3 for meters) to enable clustering."
        )
    elif epsilon < 0.1:
        recommendations.append(
            f"DBSCAN epsilon is very small ({epsilon}). "
            "This may not cluster nearby detections. Consider increasing (e.g., 0.3-0.5)."
        )
    elif epsilon > 2.0:
        recommendations.append(
            f"DBSCAN epsilon is large ({epsilon}). "
            "Distant detections may be grouped together. Consider reducing."
        )

    if min_samples == 0:
        recommendations.append(
            "DBSCAN min_samples is 0 - noise filtering disabled. "
            "Set to at least 2 to filter out single-point clusters."
        )
    elif min_samples > 3:
        recommendations.append(
            f"DBSCAN min_samples is high ({min_samples}). "
            "Only dense clusters will be kept. May miss sparse detections."
        )

    dist_threshold = get_addon_setting(
        config, "trackers", "FRC/object_tracker", "distance_threshold"
    )
    if dist_threshold is None:
        recommendations.append(
            "FRC/object_tracker tracker is not enabled - no object merging configured. "
            "Enable it and verify distance_threshold (default 0.5m) for your game pieces."
        )
    elif dist_threshold < 0:
        recommendations.append(
            "distance_threshold is negative/unset - using default 0.5m. "
            "Verify this merge distance works for your game pieces."
        )
    elif dist_threshold < 0.1:
        recommendations.append(
            f"distance_threshold is very small ({dist_threshold}m). "
            "Detections may not merge properly. Consider 0.3-0.5m."
        )
    elif dist_threshold > 1.5:
        recommendations.append(
            f"distance_threshold is large ({dist_threshold}m). "
            "Different game pieces may incorrectly merge. Consider 0.3-0.5m."
        )

    camera_configs = config.get("camera_configs", {})
    for cam_name, cam_cfg in camera_configs.items():
        calib = cam_cfg.get("calibration", {})

        if calib.get("size", 0) == 0 and calib.get("distance", 0) == 0:
            recommendations.append(
                f"Camera '{cam_name}' calibration is zero - distance estimates will be inaccurate. "
                "Run camera calibration and set calibration.size, calibration.distance, "
                "calibration.game_piece_size, and calibration.fov."
            )

        if cam_cfg.get("x", 0) == 0 and cam_cfg.get("y", 0) == 0:
            recommendations.append(
                f"Camera '{cam_name}' position is (0,0) - is this intentional? "
                "Set camera x, y for accurate field-relative positioning."
            )

        if cam_cfg.get("height", 0) == 0:
            recommendations.append(
                f"Camera '{cam_name}' height is 0 - distance calculations may be wrong. "
                "Set camera height for accurate distance estimation."
            )

        fps_cap = cam_cfg.get("fps_cap", -1)
        if fps_cap == -1:
            recommendations.append(
                f"Camera '{cam_name}' has no FPS cap (unlimited). "
                "Consider setting fps_cap (e.g., 30) to reduce CPU load."
            )

    seen_paths = set()
    for cam_name, cam_cfg in camera_configs.items():
        pipeline = cam_cfg.get("pipeline")
        if isinstance(pipeline, dict):
            settings = pipeline.get("settings") or {}
        else:
            settings = {
                k: v
                for k, v in cam_cfg.items()
                if k not in ("name", "source", "pipeline", "calibration")
            }
        vision_model = settings.get("vision_model")
        if not isinstance(vision_model, dict):
            continue
        model_path = vision_model.get("file_path", "model.pt")
        if model_path in seen_paths:
            continue
        seen_paths.add(model_path)
        if not Path(model_path).exists():
            recommendations.append(
                f"Model file not found: {model_path} (camera '{cam_name}'). "
                "Verify the path exists or update the camera's pipeline vision_model."
            )

        input_size = vision_model.get("input_size", [640, 640])
        if input_size[0] != input_size[1]:
            recommendations.append(
                f"Vision model input_size is non-square {input_size} (camera '{cam_name}'). "
                "Most models expect square input. This may cause issues."
            )

    stale = config.get("health_stale_threshold")
    if stale is None:
        stale = 1.0
    if stale > 3.0:
        recommendations.append(
            f"stale_threshold is high ({stale}s). "
            "Old detections may persist too long. Consider 1.0-2.0s."
        )
    elif stale < 0.5:
        recommendations.append(
            f"stale_threshold is low ({stale}s). "
            "Detections may disappear too quickly. Consider 1.0-2.0s."
        )

    if not recommendations:
        return "All config parameters look good! No critical issues found."

    output = "=" * 60 + "\n"
    output += "PRE-DEPLOYMENT RECOMMENDATIONS\n"
    output += "=" * 60 + "\n\n"
    output += "Review these items before deploying:\n\n"
    for i, rec in enumerate(recommendations, 1):
        output += f"{i}. {rec}\n\n"
    output += "=" * 60 + "\n"
    output += "Run validate_system() for full validation.\n"

    return output

def validate_quantization_dataset_wrapper(
    dataset_path: str = "QuantizeDataset",
) -> bool:
    root = Path(dataset_path)

    from iSpy.dataset.dataset import (
        ensure_quantization_dataset_files,
        validate_quantization_dataset,
    )

    if not root.is_dir():
        logger.info("No quantization datasets found.")
        return True

    img_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

    def _dataset_images(d: Path) -> list[Path]:
        return [
            p
            for p in d.rglob("*")
            if p.is_file()
            and p.suffix.lower() in img_exts
            and "valid" not in p.relative_to(d).parts
            and "Trash" not in p.relative_to(d).parts
        ]

    def _log_result(result: dict, label: str) -> None:
        if result["valid"]:
            logger.info(
                "Quantization dataset valid%s: %d images, rknn=%s, yolo_data=%s",
                f" for {label}" if label else "",
                result["image_count"],
                result["rknn_ready"],
                result["yolo_data_ready"],
            )
        else:
            logger.warning("Quantization dataset issues (%s):", label or dataset_path)
            for issue in result["issues"]:
                logger.warning("  - %s", issue)

    # Datasets live in top-level folders (QuantizeDataset/<name>). Generate
    # missing dataset.txt / data.yaml before validating so uploaded or copied
    # datasets are ready without manual setup.
    dataset_dirs = [
        child
        for child in sorted(root.iterdir())
        if child.is_dir()
        and child.name not in ("valid", "Trash")
        and (_dataset_images(child) or (child / "dataset.txt").exists())
    ]

    if not dataset_dirs:
        # Legacy layout: images directly under QuantizeDataset/.
        if not _dataset_images(root):
            logger.info("No quantization datasets found.")
            return True
        created = ensure_quantization_dataset_files(root)
        for filename in created:
            logger.warning(
                "Quantization dataset '%s' is missing %s - generated it automatically.",
                root.name,
                filename,
            )
        result = validate_quantization_dataset(str(root))
        _log_result(result, "")
        return result["valid"]

    logger.info("Quantization dataset(s) found: %d", len(dataset_dirs))

    all_valid = True
    for model_dir in dataset_dirs:
        created = ensure_quantization_dataset_files(model_dir)
        for filename in created:
            logger.warning(
                "Quantization dataset '%s' is missing %s - generated it automatically.",
                model_dir.name,
                filename,
            )
        result = validate_quantization_dataset(str(model_dir))
        _log_result(result, model_dir.name)
        if not result["valid"]:
            all_valid = False

    return all_valid

def validate_system() -> bool:
    try:
        validate_model_files()
        validate_config_files()

        if not validate_quantization_dataset_wrapper():
            # Quantization datasets are optional calibration inputs. An
            # incomplete or invalid dataset should not prevent vision from
            # booting; the converter can reject it later if quantization is
            # actually requested.
            logger.warning(
                "Quantization dataset validation failed - continuing boot "
                "(datasets remain usable only after their issues are fixed)."
            )

        if not run_unit_tests():
            raise RuntimeError("Unit tests failed during boot validation.")
        logger.info("System validation successful.")
        return True

    except Exception as e:
        logger.error("System validation failed: %s", e)
        return False

