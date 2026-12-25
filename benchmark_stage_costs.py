#!/usr/bin/env python3
"""
Real per-stage cost benchmark for the iSpy vision pipeline (memory-safe).

Measures, on real validation images and the real INT8 engine:
  1. frame decode        (cv2.imdecode from in-memory JPEG buffer)
  2. preprocessing       (letterbox + pad + /255 + NCHW + contiguous)
  3. host-to-device copy (numpy -> GPU tensor, pageable + pinned)
  4. TensorRT inference  (execute_async_v3, CUDA events, input pre-staged)
  5. device-to-host copy (GPU output -> CPU numpy)
  6. NMS-style parse     ((1,1000,6) -> boxes/scores/conf, numpy only)
  7. MJPEG preview encode(cv2.imencode q60 + 960px downscale)
  8. end-to-end chain    (all stages in sequence, wall clock)

Memory safety on the 7.2 GB no-swap Orin:
  - one engine loaded at a time, deleted + cuda.empty_cache() after use
  - small fixed buffers (640x640 float32 in, 1x1000x6 out)
  - no engine builds, no training, nothing that ever touched swap before
"""

import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import psutil
import tensorrt as trt
import torch

from iSpy.vision.engine_utils import bind_tensor_addresses

ENGINE_PATH = "YoloModels/engine/_int8_eval.engine"
VALID_DIR = Path("QuantizeDataset/default/valid")
N_RUNS = 200
WARMUP = 20
INPUT_SHAPE = (1, 3, 640, 640)
OUTPUT_SHAPE = (1, 1000, 6)


def mem_status():
    ram = psutil.virtual_memory()
    gpu_free, gpu_total = torch.cuda.mem_get_info()
    return (
        f"RAM {ram.used // (1024 * 1024)}/{ram.total // (1024 * 1024)} MB "
        f"({ram.percent}%) | GPU {gpu_free // (1024 * 1024)}/{gpu_total // (1024 * 1024)} MB free"
    )


def stats_ms(samples):
    a = np.asarray(samples, dtype=np.float64) * 1000.0
    return {
        "avg_ms": round(float(np.mean(a)), 3),
        "median_ms": round(float(np.median(a)), 3),
        "p95_ms": round(float(np.percentile(a, 95)), 3),
        "min_ms": round(float(np.min(a)), 3),
        "max_ms": round(float(np.max(a)), 3),
        "runs": len(a),
    }


def letterbox_preprocess(frame):
    """iSpy-style preprocess: letterbox to 640x640, pad 114, /255, NCHW."""
    h, w = frame.shape[:2]
    r = min(640 / h, 640 / w)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = 640 - new_unpad[0], 640 - new_unpad[1]
    dw, dh = dw / 2, dh / 2
    if (w, h) != new_unpad:
        frame = cv2.resize(frame, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    frame = cv2.copyMakeBorder(
        frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    frame = frame.astype(np.float32) / 255.0
    frame = np.ascontiguousarray(frame.transpose(2, 0, 1)[None])  # NCHW
    return frame


def parse_hardware_nms_numpy(output, orig_shape, conf_thres=0.25):
    """Representative (1,1000,6) hardware-NMS parse: score filter + box extract."""
    det = output[0]  # (1000, 6): x1,y1,x2,y2,score,class (iSpy hardware-NMS layout)
    keep = det[:, 4] > conf_thres
    boxes = det[keep, :4]
    scores = det[keep, 4]
    classes = det[keep, 5]
    oh, ow = orig_shape[:2]
    # scale letterboxed coords back to original frame
    r = min(640 / oh, 640 / ow)
    pad_x = (640 - ow * r) / 2
    pad_y = (640 - oh * r) / 2
    boxes = (boxes - [pad_x, pad_y, pad_x, pad_y]) / r
    return boxes, scores, classes


def main():
    print(f"Start: {mem_status()}")
    results = {}

    images = sorted(VALID_DIR.glob("*.jpg"))[:20]
    if not images:
        raise RuntimeError(f"no validation images under {VALID_DIR}")
    raw_jpegs = [p.read_bytes() for p in images]
    print(f"Loaded {len(raw_jpegs)} JPEG buffers "
          f"({sum(len(b) for b in raw_jpegs) // 1024} KB total)")

    # ------------------------------------------------------------------ engine
    logger = trt.Logger(trt.Logger.WARNING)
    with trt.Runtime(logger) as runtime:
        with open(ENGINE_PATH, "rb") as f:
            engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise RuntimeError(f"failed to deserialize {ENGINE_PATH}")
    context = engine.create_execution_context()

    input_gpu = torch.empty(INPUT_SHAPE, dtype=torch.float32, device="cuda")
    output_gpu = torch.empty(OUTPUT_SHAPE, dtype=torch.float32, device="cuda")
    bind_tensor_addresses(
        context, engine,
        {"images": input_gpu.data_ptr(), "output0": output_gpu.data_ptr()},
    )
    stream = torch.cuda.Stream()

    # ------------------------------------------------- 1. frame decode (JPEG)
    samples = []
    for i in range(N_RUNS):
        buf = np.frombuffer(raw_jpegs[i % len(raw_jpegs)], dtype=np.uint8)
        t0 = time.perf_counter()
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        samples.append(time.perf_counter() - t0)
    results["1_frame_decode_jpeg"] = stats_ms(samples)
    frame = cv2.imdecode(np.frombuffer(raw_jpegs[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    print(f"1. decode: {results['1_frame_decode_jpeg']['avg_ms']:.3f} ms avg "
          f"(frame {frame.shape[1]}x{frame.shape[0]})")

    # ------------------------------------------------- 2. preprocessing
    samples = []
    prepped = None
    for i in range(N_RUNS):
        src = cv2.imdecode(
            np.frombuffer(raw_jpegs[i % len(raw_jpegs)], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        t0 = time.perf_counter()
        prepped = letterbox_preprocess(src)
        samples.append(time.perf_counter() - t0)
    results["2_preprocess_letterbox"] = stats_ms(samples)
    print(f"2. preprocess: {results['2_preprocess_letterbox']['avg_ms']:.3f} ms avg "
          f"-> {prepped.shape} {prepped.dtype}")

    # ------------------------------------------------- 3. H2D copy (pageable)
    cpu_arr = prepped  # (1,3,640,640) float32, regular pageable memory
    samples = []
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(WARMUP):
        input_gpu.copy_(torch.from_numpy(cpu_arr), non_blocking=False)
    torch.cuda.synchronize()
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        input_gpu.copy_(torch.from_numpy(cpu_arr), non_blocking=False)
        torch.cuda.synchronize()
        samples.append(time.perf_counter() - t0)
    results["3a_h2d_copy_pageable"] = stats_ms(samples)

    # ------------------------------------------------- 3b. H2D copy (pinned)
    pinned = torch.empty(INPUT_SHAPE, dtype=torch.float32, pin_memory=True)
    pinned.copy_(torch.from_numpy(cpu_arr))
    samples = []
    for _ in range(WARMUP):
        input_gpu.copy_(pinned, non_blocking=True)
    torch.cuda.synchronize()
    for _ in range(N_RUNS):
        ev0.record(stream)
        with torch.cuda.stream(stream):
            input_gpu.copy_(pinned, non_blocking=True)
        ev1.record(stream)
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1) / 1000.0)
    results["3b_h2d_copy_pinned"] = stats_ms(samples)
    print(f"3. H2D pageable: {results['3a_h2d_copy_pageable']['avg_ms']:.3f} ms | "
          f"pinned: {results['3b_h2d_copy_pinned']['avg_ms']:.3f} ms")

    # ------------------------------------------------- 4. TensorRT inference
    samples = []
    for _ in range(WARMUP):
        context.execute_async_v3(stream_handle=stream.native_handle)
        stream.synchronize()
    for _ in range(N_RUNS):
        ev0.record(stream)
        context.execute_async_v3(stream_handle=stream.native_handle)
        ev1.record(stream)
        torch.cuda.synchronize()
        samples.append(ev0.elapsed_time(ev1) / 1000.0)
    results["4_trt_int8_inference"] = stats_ms(samples)
    print(f"4. TRT inference: {results['4_trt_int8_inference']['avg_ms']:.3f} ms avg "
          f"(median {results['4_trt_int8_inference']['median_ms']:.3f}, "
          f"p95 {results['4_trt_int8_inference']['p95_ms']:.3f})")

    # ------------------------------------------------- 5. D2H copy (output)
    samples = []
    for _ in range(WARMUP):
        output_gpu.cpu()
    torch.cuda.synchronize()
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        out_cpu = output_gpu.cpu()
        samples.append(time.perf_counter() - t0)
    results["5_d2h_copy_output"] = stats_ms(samples)
    print(f"5. D2H output: {results['5_d2h_copy_output']['avg_ms']:.3f} ms "
          f"({OUTPUT_SHAPE} float32 = {np.prod(OUTPUT_SHAPE) * 4 / 1024:.0f} KB)")

    # ------------------------------------------------- 6. NMS parse
    output_np = out_cpu.numpy()
    samples = []
    for _ in range(WARMUP):
        parse_hardware_nms_numpy(output_np, frame.shape)
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        parse_hardware_nms_numpy(output_np, frame.shape)
        samples.append(time.perf_counter() - t0)
    results["6_nms_parse"] = stats_ms(samples)
    print(f"6. NMS parse: {results['6_nms_parse']['avg_ms']:.3f} ms")

    # ------------------------------------------------- 7. MJPEG preview encode
    samples = []
    for _ in range(WARMUP):
        cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
    for i in range(N_RUNS):
        src = cv2.imdecode(
            np.frombuffer(raw_jpegs[i % len(raw_jpegs)], dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        t0 = time.perf_counter()
        if src.shape[1] > 960:
            scale = 960 / src.shape[1]
            src = cv2.resize(src, (960, int(src.shape[0] * scale)))
        cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 60])
        samples.append(time.perf_counter() - t0)
    results["7_mjpeg_encode_q60"] = stats_ms(samples)
    print(f"7. MJPEG encode: {results['7_mjpeg_encode_q60']['avg_ms']:.3f} ms")

    # ------------------------------------------------- 8. end-to-end chain
    samples = []
    for i in range(N_RUNS):
        buf = np.frombuffer(raw_jpegs[i % len(raw_jpegs)], dtype=np.uint8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        x = letterbox_preprocess(fr)
        input_gpu.copy_(torch.from_numpy(x))
        context.execute_async_v3(stream_handle=stream.native_handle)
        stream.synchronize()
        y = output_gpu.cpu().numpy()
        parse_hardware_nms_numpy(y, fr.shape)
        cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 60])
        samples.append(time.perf_counter() - t0)
    results["8_end_to_end_chain"] = stats_ms(samples)
    e2e = results["8_end_to_end_chain"]
    print(f"8. end-to-end: {e2e['avg_ms']:.3f} ms avg => {1000.0 / e2e['avg_ms']:.1f} FPS")

    # ------------------------------------------------- cleanup
    del context, engine, input_gpu, output_gpu, pinned, out_cpu, output_np
    gc.collect()
    torch.cuda.empty_cache()
    print(f"After cleanup: {mem_status()}")

    # ------------------------------------------------- derived numbers
    stage_sum = (
        results["1_frame_decode_jpeg"]["avg_ms"]
        + results["2_preprocess_letterbox"]["avg_ms"]
        + results["3a_h2d_copy_pageable"]["avg_ms"]
        + results["4_trt_int8_inference"]["avg_ms"]
        + results["5_d2h_copy_output"]["avg_ms"]
        + results["6_nms_parse"]["avg_ms"]
        + results["7_mjpeg_encode_q60"]["avg_ms"]
    )
    results["derived"] = {
        "stage_sum_ms": round(stage_sum, 3),
        "stage_sum_fps": round(1000.0 / stage_sum, 1),
        "inference_share_of_e2e_pct": round(
            results["4_trt_int8_inference"]["avg_ms"] / e2e["avg_ms"] * 100, 1
        ),
        "gpu_compute_ceiling_fps": round(
            1000.0 / results["4_trt_int8_inference"]["avg_ms"], 1
        ),
        "non_inference_overhead_ms": round(
            e2e["avg_ms"] - results["4_trt_int8_inference"]["avg_ms"], 3
        ),
    }
    print(f"\nStage sum: {stage_sum:.3f} ms ({1000.0 / stage_sum:.1f} FPS)")
    print(f"End-to-end: {e2e['avg_ms']:.3f} ms ({1000.0 / e2e['avg_ms']:.1f} FPS)")
    print(f"Inference share of end-to-end: "
          f"{results['derived']['inference_share_of_e2e_pct']}%")

    with open("pipeline_stage_costs_measured.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nWritten: pipeline_stage_costs_measured.json")


if __name__ == "__main__":
    main()
