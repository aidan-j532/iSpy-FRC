def validate_onnx_settings(config):
    threads = config.get("onnx_cpu_threads", 0)
    if isinstance(threads, bool) or not isinstance(threads, int) or not 0 <= threads <= 256:
        raise ValueError("ONNX CPU threads must be an integer from 0 to 256 (0 = automatic).")
    backend = config.get("onnx_backend", "auto")
    if backend not in ("auto", "cpu", "coreml"):
        raise ValueError("ONNX backend must be auto, cpu, or coreml.")
    return threads, backend


def onnx_runtime_options(config, available, device_id, cpu_count):
    threads, backend = validate_onnx_settings(config)
    threads = threads or max(1, cpu_count - 1)
    if backend == "cpu":
        return threads, ["CPUExecutionProvider"]
    if backend == "coreml":
        providers = []
        if "CoreMLExecutionProvider" in available:
            providers.append(("CoreMLExecutionProvider", {
                "ModelFormat": "MLProgram", "MLComputeUnits": "ALL",
                "RequireStaticInputShapes": "0", "EnableOnSubgraphs": "0",
            }))
        return threads, providers + ["CPUExecutionProvider"]
    candidates = [
        ("QNNExecutionProvider", {"backend_type": "QNN", "device_id": device_id}),
        ("TensorrtExecutionProvider", {"device_id": device_id}),
        ("CUDAExecutionProvider", {"device_id": device_id}),
        ("ROCMExecutionProvider", {"device_id": device_id}),
        ("DmlExecutionProvider", {"device_id": device_id}),
    ]
    return threads, [(name, options) for name, options in candidates if name in available] + ["CPUExecutionProvider"]
