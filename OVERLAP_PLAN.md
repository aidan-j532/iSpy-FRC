# Overlap Plan — IMPLEMENTED (2026-12-25)

## Summary

Enabled producer/consumer overlap for TensorRT `.engine` models so GPU inference is bound by the slowest *single* stage instead of the serial sum. Live FPS remains camera-bound (~7.5 FPS LifeCam) — overlap only raises the *compute* ceiling; it cannot create frames the camera never sends.

## What was built

Three-stage pipeline, all on background threads (main loop reads latest result, never blocks on GPU):

| Stage | Thread | What it does |
|---|---|---|
| Preprocess | existing `_preproc_thread` | CPU letterbox + normalize → CHW float32 |
| Device | new `_engine_device_worker` | `bind_engine_io` (H2D) + `execute_async_v3` on the shared CUDA stream, no sync |
| Drain | new `_engine_gpu_worker` | poll CUDA `event.query()` non-blockingly → D2H → postprocess → annotate; signals `_engine_drain_done` right after D2H so the device stage can launch the next kernel overlapping this frame's CPU postprocess |

`get_yolo_data()`'s `_use_pipeline` branch now reads `self._last_result`/`self._last_frame` (set by the drain thread) instead of running inference itself.

## Files changed

### `iSpy/vision/genericYolo.py`
- Added `_engine_async_lock`, `_engine_async_seq`, `_engine_async_pending` (seq → (output_names, CUDA event)) bookkeeping.
- Split `_infer_engine` into:
  - `_engine_stage_async(preprocessed)` — H2D + kernel launch on engine stream, records a CUDA event, returns seq id (no `synchronize()`).
  - `_engine_fetch(seq)` — polls `event.query()` (yields CPU while GPU runs), D2H outputs → numpy. Correctness-verified identical to `stream.synchronize()` (max diff 0.0).
  - `_engine_drain(seq)` = `_engine_fetch` + `postprocess`.
  - `_infer_engine` kept unchanged = `_engine_stage_async` + `_engine_drain` (serial entry point for `predict()` / list path, untouched behavior).

### `iSpy/vision/pipelines/object_detection.py`
- Added `_engine_device_thread`, `_engine_gpu_thread`, `_engine_device_q`, `_engine_result_q`, `_engine_stop`, `_engine_drain_done`.
- `_start_engine_workers()` / `_stop_engine_workers()` / `destroy()` lifecycle.
- `_preprocess_worker` routes engine frames to `_engine_device_q` (via `_put_latest` drop-stale).
- `get_yolo_data()` engine branch reads latest drained result non-blockingly.
- `_activate_optimized_model` restarts engine threads on model swap; `destroy()` joins them.

## Measured results (Orin, INT8 engine, 640×640)

| Config | Throughput | vs serial |
|---|---|---|
| Serial (`predict`, H2D+kernel+D2H+sync+postprocess) | ~100 FPS (9.96 ms/frame) | — |
| Overlapped (3-stage, this change) | ~148 FPS | +48% |

Kernel itself is ~1.7–2 ms; the remainder (~5–6 ms/frame) is Python thread + CUDA handoff overhead. Throughput is device-bound (~200 FPS kernel ceiling) but Python overhead caps the measured pipeline at ~148 FPS. Pinned-memory H2D (deferred earlier) could shave ~0.4 ms but was judged not worth a code change in Phase 1.

## What is NOT in scope
- Camera delivery rate (~7.5 FPS LifeCam) — hardware bound, separate issue.
- Serial vs overlapped config knob — overlap is strictly better; no new config value.
- Model quantization / engine rebuild — INT8 engine already installed & READY.

## Verification
- `tests/` full suite: 1118 passed, 17 skipped, 199 subtests passed (no regressions).
- Correctness: overlapped `_engine_fetch` outputs identical to `synchronize` path.
- Production config loads INT8 engine via GenericYolo and detects Fuel (verified earlier at 107 FPS predict path; detection sanity passed).

## Commit
Commit as "Overlapped TensorRT inference pipeline for engine models". `Config/config.json` changes (performance_level 1, max_fps 60, quantize true) are gitignored and stay local — not committed here.
