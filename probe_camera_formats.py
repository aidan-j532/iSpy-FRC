#!/usr/bin/env python3
"""
Phase 0 probe #2: test whether requesting MJPG (compressed) unlocks 30 FPS
on the same camera that only delivers 7.5 FPS with default YUYV.
"""

import time

import cv2

SOURCE = "/dev/video0"
MEASURE_SECONDS = 5.0


def measure(label, fourcc=None, width=640, height=480, fps=30):
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        print(f"{label}: could not open camera")
        return
    if fourcc is not None:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    # Warm up (also lets the driver finish re-negotiating the format).
    got = 0
    for _ in range(15):
        if cap.read()[0]:
            got += 1
    if got == 0:
        print(f"{label}: no frames after open")
        cap.release()
        return

    actual_fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc_str = "".join(chr((actual_fourcc >> (8 * i)) & 0xFF) for i in range(4))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    n = 0
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < MEASURE_SECONDS:
        if not cap.read()[0]:
            break
        n += 1
    elapsed = time.perf_counter() - t0
    cap.release()

    rate = n / elapsed
    print(f"{label}: {w}x{h} fourcc={fourcc_str} => {n} frames / {elapsed:.2f}s = "
          f"{rate:.1f} FPS ({1000.0 / rate:.1f} ms/frame)")


measure("default (no properties set)")
measure("MJPEG requested", fourcc="MJPG", fps=30)
