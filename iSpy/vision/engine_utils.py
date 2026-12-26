import hashlib
import json
import os
import platform
import sys
from pathlib import Path


def _loaded_trt_libraries() -> list[str]:
    """Return core TensorRT runtime libraries mapped into this process.

    Only the core ``libnvinfer.so`` runtime is fingerprinted. Optional
    libraries such as ``libnvinfer_plugin`` / ``libnvonnxparser`` are loaded
    on demand and differ between the export and inference processes even for
    the same TensorRT install, which would cause spurious cache invalidations.
    """
    libraries: set[str] = set()
    try:
        maps = Path("/proc/self/maps").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        maps = ""
    for line in maps.splitlines():
        if "libnvinfer" not in line:
            continue
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        path = fields[5].strip()
        if not path.startswith("/"):
            continue
        stripped = path[: -len(" (deleted)")] if path.endswith(" (deleted)") else path
        if not os.path.basename(stripped).startswith("libnvinfer.so"):
            continue
        libraries.add(os.path.realpath(stripped))
    if not libraries:
        # Non-Linux or /proc unavailable: fall back to the installed package dir.
        try:
            import tensorrt as trt

            package_dir = Path(trt.__file__).resolve().parent
            for file_path in package_dir.rglob("libnvinfer.so*"):
                if file_path.is_file():
                    libraries.add(os.path.realpath(str(file_path)))
        except Exception:
            pass
    return sorted(libraries)


def collect_trt_diagnostics(device=None) -> dict:
    """Collect interpreter, TensorRT library and hardware runtime diagnostics."""
    diag = {
        "python_executable": sys.executable,
        "python_prefix": sys.prefix,
        "python_version": platform.python_version(),
        "platform": f"{platform.system()}/{platform.machine()}",
        "tensorrt_version": None,
        "tensorrt_file": None,
        "tensorrt_libraries": [],
        "cuda_device": None,
        "cuda_capability": None,
        "cuda_version": None,
    }
    try:
        import tensorrt as trt

        diag["tensorrt_version"] = getattr(trt, "__version__", None)
        diag["tensorrt_file"] = getattr(trt, "__file__", None)
    except Exception as exc:
        diag["tensorrt_import_error"] = f"{type(exc).__name__}: {exc}"
    diag["tensorrt_libraries"] = _loaded_trt_libraries()
    try:
        import torch

        diag["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            index = 0 if device is None else int(device)
            if 0 <= index < torch.cuda.device_count():
                diag["cuda_device"] = torch.cuda.get_device_name(index)
                diag["cuda_capability"] = ".".join(
                    str(part) for part in torch.cuda.get_device_capability(index)
                )
    except Exception:
        pass
    return diag


def tensorrt_fingerprint(diagnostics: dict | None = None) -> str:
    """Fingerprint of the TensorRT libraries and hardware an engine runs on."""
    diag = diagnostics if diagnostics is not None else collect_trt_diagnostics()
    identity = {
        "tensorrt_version": diag.get("tensorrt_version"),
        "tensorrt_file": diag.get("tensorrt_file"),
        "tensorrt_libraries": list(diag.get("tensorrt_libraries") or []),
        "platform": diag.get("platform"),
        "cuda_device": diag.get("cuda_device"),
        "cuda_capability": diag.get("cuda_capability"),
        "cuda_version": diag.get("cuda_version"),
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def format_trt_diagnostics(diagnostics: dict | None = None) -> str:
    diag = diagnostics if diagnostics is not None else collect_trt_diagnostics()
    libs = ", ".join(diag.get("tensorrt_libraries") or []) or "<none found>"
    return (
        f"python={diag.get('python_executable')} "
        f"prefix={diag.get('python_prefix')} "
        f"tensorrt={diag.get('tensorrt_version')} "
        f"tensorrt_file={diag.get('tensorrt_file')} "
        f"libraries=[{libs}] "
        f"fingerprint={tensorrt_fingerprint(diag)} "
        f"hardware={diag.get('platform')} "
        f"cuda_device={diag.get('cuda_device')} "
        f"cuda_capability={diag.get('cuda_capability')} "
        f"cuda={diag.get('cuda_version')}"
    )


def engine_runtime_metadata(diagnostics: dict | None = None) -> dict:
    """Sidecar fields that pin an .engine to its build-time runtime."""
    diag = diagnostics if diagnostics is not None else collect_trt_diagnostics()
    libraries = diag.get("tensorrt_libraries") or []
    return {
        "tensorrt_version": diag.get("tensorrt_version"),
        "tensorrt_fingerprint": tensorrt_fingerprint(diag),
        "tensorrt_library": libraries[0] if libraries else None,
        "engine_python": diag.get("python_executable"),
        "engine_python_prefix": diag.get("python_prefix"),
    }


def engine_metadata_mismatch(
    path: Path, diagnostics: dict | None = None
) -> str | None:
    """Return a reason when engine sidecar metadata doesn't match this runtime."""
    from iSpy.vision.metadata import read_metadata

    meta = read_metadata(Path(path)) or {}
    diag = diagnostics if diagnostics is not None else collect_trt_diagnostics()
    current_version = diag.get("tensorrt_version")
    current_fingerprint = tensorrt_fingerprint(diag)
    stored_version = meta.get("tensorrt_version")
    stored_fingerprint = meta.get("tensorrt_fingerprint")
    reasons = []
    if stored_version is not None and str(stored_version) != str(current_version):
        reasons.append(
            f"engine was built with TensorRT {stored_version}, "
            f"current runtime has {current_version}"
        )
    if stored_fingerprint is not None and str(stored_fingerprint) != current_fingerprint:
        reasons.append(
            f"engine fingerprint {stored_fingerprint} does not match "
            f"current runtime fingerprint {current_fingerprint}"
        )
    return "; ".join(reasons) or None


def read_engine_plan(path: Path) -> bytes:
    data = path.read_bytes()
    if len(data) < 5:
        return data

    header_size = int.from_bytes(data[:4], "little")
    header_end = 4 + header_size
    if header_size < 1 or header_end >= len(data):
        return data
    try:
        header = json.loads(data[4:header_end])
    except (UnicodeDecodeError, json.JSONDecodeError):
        return data
    if not isinstance(header, dict):
        return data
    return data[header_end:]

def execute_engine(engine, context, inputs: dict[str, object], device=0) -> list:
    import numpy as np
    import tensorrt as trt
    import torch

    try:
        device_index = int(device)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"TensorRT inference requires a CUDA device, got {device!r}"
        ) from exc
    if not torch.cuda.is_available() or device_index < 0:
        raise RuntimeError(
            f"TensorRT inference requires an available CUDA device, got {device!r}"
        )
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device {device_index} is unavailable "
            f"(device count: {torch.cuda.device_count()})"
        )

    buffers = []
    output_buffers = []
    bindings = []
    cuda_device = torch.device(f"cuda:{device_index}")
    with torch.cuda.device(device_index):
        for idx in range(engine.num_io_tensors):
            name = engine.get_tensor_name(idx)
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if name not in inputs:
                    raise ValueError(
                        f"No input data supplied for TensorRT input {name!r}"
                    )
                array = np.ascontiguousarray(inputs[name], dtype=dtype)
                buffer = torch.from_numpy(array).to(device=cuda_device)
                buffers.append(buffer)
                bindings.append(buffer.data_ptr())
            else:
                shape = tuple(context.get_tensor_shape(name))
                if any(size < 0 for size in shape):
                    raise RuntimeError(
                        f"TensorRT output {name!r} has unresolved shape {shape}"
                    )
                torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
                buffer = torch.empty(shape, dtype=torch_dtype, device=cuda_device)
                buffers.append(buffer)
                bindings.append(buffer.data_ptr())
                output_buffers.append(buffer)

        if not context.execute_v2(bindings):
            raise RuntimeError("TensorRT execute_v2 returned false")

        return [buffer.cpu().numpy() for buffer in output_buffers]

def engine_io_names(engine) -> tuple[list[str], list[str]]:
    import tensorrt as trt

    inputs, outputs = [], []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            inputs.append(name)
        else:
            outputs.append(name)
    return inputs, outputs

def bind_tensor_addresses(context, engine, addresses: dict) -> None:
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        if name not in addresses:
            raise ValueError(
                f"No device address prepared for TensorRT tensor {name!r}"
            )
        if not context.set_tensor_address(name, addresses[name]):
            raise RuntimeError(
                f"TensorRT set_tensor_address returned false for {name!r}"
            )

def _buffer_on_device(buffer, cuda_device) -> bool:
    buffer_device = getattr(buffer, "device", None)
    if buffer_device is None:
        # Test doubles / lightweight tensor wrappers may not expose .device.
        return True
    if isinstance(buffer_device, int):
        return buffer_device == getattr(cuda_device, "index", 0)
    return (
        getattr(buffer_device, "type", None) == getattr(cuda_device, "type", "cuda")
        and getattr(buffer_device, "index", None)
        == getattr(cuda_device, "index", None)
    )


def bind_engine_io(
    engine, context, inputs: dict, buffers: dict, device=0
) -> list[str]:
    import numpy as np
    import tensorrt as trt
    import torch

    try:
        device_index = int(device)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"TensorRT inference requires a CUDA device, got {device!r}"
        ) from exc
    if not torch.cuda.is_available() or device_index < 0:
        raise RuntimeError(
            f"TensorRT inference requires an available CUDA device, got {device!r}"
        )
    if device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"CUDA device {device_index} is unavailable "
            f"(device count: {torch.cuda.device_count()})"
        )

    cuda_device = torch.device(f"cuda:{device_index}")
    output_names = []
    tensor_names = []
    with torch.cuda.device(device_index):
        for index in range(engine.num_io_tensors):
            name = engine.get_tensor_name(index)
            tensor_names.append(name)
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if name not in inputs:
                    raise ValueError(
                        f"No input data supplied for TensorRT input {name!r}"
                    )
                array = np.ascontiguousarray(inputs[name], dtype=dtype)
                torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
                buffer = buffers.get(name)
                if (
                    buffer is None
                    or tuple(buffer.shape) != array.shape
                    or buffer.dtype != torch_dtype
                    or not _buffer_on_device(buffer, cuda_device)
                ):
                    buffer = torch.empty(
                        array.shape, dtype=torch_dtype, device=cuda_device
                    )
                    buffers[name] = buffer
                # Pinned (page-locked) CPU memory enables faster, non-blocking
                # host-to-device transfers. Detect pinned sources via
                # torch.from_numpy(...).is_pinned() and use non_blocking copies
                # so the GPU can overlap the H2D with other stream work.
                torch_cpu = torch.from_numpy(array)
                use_non_blocking = torch_cpu.is_pinned()
                torch_cuda = torch_cpu.to(
                    device=cuda_device, non_blocking=use_non_blocking
                )
                buffer.copy_(torch_cuda, non_blocking=use_non_blocking)
                if not context.set_input_shape(name, array.shape):
                    raise RuntimeError(
                        f"TensorRT rejected input shape {array.shape} for "
                        f"tensor {name!r}"
                    )
            else:
                output_names.append(name)

        for name in output_names:
            shape = tuple(context.get_tensor_shape(name))
            if any(size < 0 for size in shape):
                raise RuntimeError(
                    f"TensorRT output {name!r} has unresolved shape {shape}"
                )
            dtype = np.dtype(trt.nptype(engine.get_tensor_dtype(name)))
            torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
            buffer = buffers.get(name)
            if (
                buffer is None
                or tuple(buffer.shape) != shape
                or buffer.dtype != torch_dtype
                or not _buffer_on_device(buffer, cuda_device)
            ):
                buffers[name] = torch.empty(
                    shape, dtype=torch_dtype, device=cuda_device
                )

        bind_tensor_addresses(
            context,
            engine,
            {name: buffers[name].data_ptr() for name in tensor_names},
        )

    return output_names

def execute_bound_async_v3(context, stream_handle) -> None:
    if not context.execute_async_v3(stream_handle=stream_handle):
        raise RuntimeError("TensorRT execute_async_v3 returned false")