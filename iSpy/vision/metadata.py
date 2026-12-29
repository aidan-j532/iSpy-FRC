import copy
import os
import threading
from pathlib import Path
from typing import Any

_METADATA_CACHE: dict[str, tuple[tuple[int, ...], dict[str, Any] | None]] = {}
_METADATA_CACHE_LOCK = threading.Lock()

METADATA_SCHEMA = {
    "task": str,
    "nc": int,
    "names": dict,
    "input_size": list,
    # Compiled artifact batch capacity (engine sidecars). Omitted on .pt
    # source sidecars because PyTorch/TPU support dynamic runtime batching and
    # checkpoint train_args["batch"] is the training batch size, not inference.
    "batch_size": int,
    "kpt_shape": list,
    "output_format": str,
    "output_layout": str,
    "box_format": str,
    "score_mode": str,
    "scores_are_logits": bool,
    "apply_software_nms": bool,
    "nms_iou": float,
    "quantization": str,
    "quant_scale": float,
    # Internal build-precision provenance (engine/rknn sidecars); NOT the
    # runtime I/O dtype - 'quantization' above stays the I/O contract.
    "quantize": bool,
    "half": bool,
    "box_coord_scale": float,
    "kpt_coord_scale": float,
    "input_layout": str,
    "input_dtype": str,
    "input_letterbox": bool,
    "input_pad_value": int,
    "input_normalize": bool,
    "input_scale": float,
    # TensorRT engine compatibility + validation provenance. Present on
    # .engine sidecars; core_metadata_from_pt does not set these.
    "tensorrt_version": str,
    "tensorrt_fingerprint": str,
    "tensorrt_library": str,
    "engine_python": str,
    "engine_python_prefix": str,
    "validation_verdict": str,
}

def metadata_path_for(model_path: Path) -> Path:
    return model_path.parent / f"{model_path.stem}_metadata.yaml"

def _metadata_identity(path: Path) -> tuple[int, ...] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

def write_metadata(path: Path, meta: dict[str, Any]) -> None:
    if not isinstance(meta, dict):
        raise TypeError("metadata must be a mapping")
    try:
        from ruamel.yaml import YAML
    except Exception:
        raise
    yaml = YAML()
    yaml.default_flow_style = False
    with open(path, "w") as f:
        yaml.dump(meta, f)
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE.pop(os.path.abspath(str(path)), None)

def read_metadata(model_path: Path) -> dict[str, Any] | None:
    mp = metadata_path_for(model_path)
    identity = _metadata_identity(mp)
    if identity is None:
        return None
    key = os.path.abspath(str(mp))
    with _METADATA_CACHE_LOCK:
        cached = _METADATA_CACHE.get(key)
    if cached is not None and cached[0] == identity:
        return copy.deepcopy(cached[1])
    try:
        from ruamel.yaml import YAML

        loaded = YAML(typ="safe").load(mp) or {}
        if not isinstance(loaded, dict):
            loaded = None
    except Exception:
        loaded = None
    with _METADATA_CACHE_LOCK:
        _METADATA_CACHE[key] = (identity, loaded)
    return copy.deepcopy(loaded)

def metadata_from_pt(pt_path: Path, trusted: bool = True) -> dict[str, Any]:
    import torch

    from iSpy.vision.genericYolo import torch_load

    ckpt = torch_load(pt_path, trusted=trusted)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model = ckpt["model"]
    elif isinstance(ckpt, torch.nn.Module):
        model = ckpt
    else:
        model = ckpt

    if hasattr(model, "eval"):
        model.eval()
    task = getattr(model, "task", "detect") or "detect"

    try:
        nc = int(getattr(model, "nc", None))
    except Exception:
        nc = None
    if not nc or nc < 1:
        try:
            nc = int(getattr(model.model[-1], "nc", 1))
        except Exception:
            nc = 1

    try:
        names = dict(getattr(model, "names", None) or {0: "object"})
    except Exception:
        names = {0: "object"}

    try:
        imgsz = 640
        if hasattr(model, "model") and hasattr(model.model, "args"):
            imgsz = model.model.args.get("imgsz", 640)
        else:
            train_args = ckpt.get("train_args") if isinstance(ckpt, dict) else None
            if isinstance(train_args, dict):
                imgsz = train_args.get("imgsz", 640)
        if isinstance(imgsz, (list, tuple)):
            imgsz = imgsz[0]
        input_size = [imgsz, imgsz] if isinstance(imgsz, int) else list(imgsz[:2])
    except Exception:
        input_size = [640, 640]

    meta: dict[str, Any] = {
        "task": task,
        "nc": nc,
        "names": names,
        "input_size": input_size,
        "scores_are_logits": False,
        "nms_iou": 0.45,
        "output_format": "hardware_nms",
        "output_layout": "anchors_first",
        "box_format": "xyxy",
        "score_mode": "objectness" if nc == 1 else "multi_class",
        "apply_software_nms": False,
        "quantization": "none",
        "quant_scale": 255.0,
        "input_layout": "nhwc",
        "input_dtype": "uint8",
        "input_letterbox": True,
        "input_pad_value": 114,
        "input_normalize": False,
    }

    if task == "pose":
        try:
            kpt = getattr(model, "kpt_shape", None)
            if kpt is None and hasattr(model, "model") and len(model.model):
                kpt = getattr(model.model[-1], "kpt_shape", None)
            if kpt is not None:
                meta["kpt_shape"] = [int(kpt[0]), int(kpt[1])]
            else:
                meta["kpt_shape"] = [17, 3]
        except Exception:
            meta["kpt_shape"] = [17, 3]

    return meta

def derive_format_metadata(
    pt_meta: dict[str, Any], target_format: str
) -> dict[str, Any]:
    base = dict(pt_meta)

    FORMAT_CONTRACTS = {
        "rknn": {
            "output_format": "raw",
            "output_layout": "features_first",
            "box_format": "cxcywh",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": True,
            "quantization": "int8",
            "quant_scale": 255.0,
            "input_layout": "nhwc",
            "input_dtype": "uint8",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": False,
        },
        "onnx": {
            "output_format": "raw",
            "output_layout": "features_first",
            "box_format": "cxcywh",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": True,
            "quantization": "none",
            "input_layout": "nchw",
            "input_dtype": "float32",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": True,
            "input_scale": 255.0,
        },
        "tflite": {
            "output_format": "raw",
            "output_layout": "anchors_first",
            "box_format": "cxcywh",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": True,
            "quantization": "int8",
            "quant_scale": 255.0,
            "input_layout": "nhwc",
            "input_dtype": "uint8",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": False,
        },
        "openvino": {
            "output_format": "hardware_nms",
            "output_layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": False,
            "quantization": "none",
            "input_layout": "nhwc",
            "input_dtype": "uint8",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": False,
        },
        "coreml": {
            "output_format": "hardware_nms",
            "output_layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness",
            "scores_are_logits": False,
            "apply_software_nms": False,
            "quantization": "none",
            "input_layout": "nhwc",
            "input_dtype": "float32",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": True,
            "input_scale": 255.0,
        },
        "engine": {
            "output_format": "hardware_nms",
            "output_layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness",
            "scores_are_logits": False,
            "apply_software_nms": False,
            "quantization": "none",
            "input_layout": "nchw",
            "input_dtype": "float32",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": True,
            "input_scale": 255.0,
        },
        "hailo": {
            "output_format": "hardware_nms",
            "output_layout": "anchors_first",
            "box_format": "xyxy",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": False,
            "quantization": "int8",
            "quant_scale": 255.0,
            "input_layout": "nhwc",
            "input_dtype": "uint8",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": False,
        },
        "qnn": {
            "output_format": "raw",
            "output_layout": "features_first",
            "box_format": "cxcywh",
            "score_mode": "objectness" if pt_meta.get("nc", 1) == 1 else "multi_class",
            "scores_are_logits": False,
            "apply_software_nms": True,
            "quantization": "none",
            "input_layout": "nchw",
            "input_dtype": "float32",
            "input_letterbox": True,
            "input_pad_value": 114,
            "input_normalize": True,
            "input_scale": 255.0,
        },
    }

    contract = FORMAT_CONTRACTS.get(target_format, {})
    base.update(contract)
    return base
