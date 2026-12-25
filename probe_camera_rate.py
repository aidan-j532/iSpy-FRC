#!/usr/bin/env python3
"""
Phase 0 probe: measure the actual frame delivery rate of the configured camera.

Opens the same source iSpy uses (/dev/video0), reports the negotiated format,
then measures achieved read FPS over several seconds. A USB camera can only
be opened by one process at a time — make sure iSpy is not running.
"""

import time

import cv2

SOURCE = "/dev/video0"
WARMUP_FRAMES = 10
MEASURE_SECONDS = 5.0

cap = cv2.VideoCapture(SOURCE)
if not cap.isOpened():
    raise SystemExit(f"could not open {SOURCE}")

width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
reported_fps = cap.get(cv2.CAP_PROP_FPS)
fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
fourcc_str = "".join(chr((fourcc >> (8 * i)) & 0xFF) for i in range(4))

print(f"negotiated format: {int(width)}x{int(height)} @ {reported_fps:.1f} FPS "
      f"(fourcc {fourcc_str})")

# Warm up so the driver's first-frame latency doesn't skew the measurement.
for _ in range(WARMUP_FRAMES):
    cap.read()

n = 0
t0 = time.perf_counter()
while time.perf_counter() - t0 < MEASURE_SECONDS:
    ok, frame = cap.read()
    if not ok:
        print("read() failed mid-probe")
        break
    n += 1
elapsed = time.perf_counter() - t0

cap.release()

achieved = n / elapsed
print(f"achieved: {n} frames in {elapsed:.2f}s => {achieved:.1f} FPS "
      f"({1000.0 / achieved:.1f} ms/frame)")
print(f"VERDICT: camera delivers ~{achieved:.1f} FPS — live loop can never exceed this")
