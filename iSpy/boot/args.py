
"""boot/CLI argument definitions, kept free of the vision stack.

``ispy-boot`` / ``ispy start`` own the boot flags, while ``ispy-run`` owns the
runtime flags. Both import this light module so the two entry points can never
drift on replay/web/dry options.
"""

from __future__ import annotations

import argparse


def add_runtime_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Options consumed by the runtime vision process (``ispy-run``)."""
    parser.add_argument(
        "--web",
        action="store_true",
        help=(
            "Force the web UI on for this run (recovery from performance "
            "level 0). Nothing is saved - the configured level is unchanged."
        ),
    )
    parser.add_argument(
        "--replay",
        metavar="SESSION_OR_CLIP",
        default="",
        help="Replay a rollback session directory or a recorded video clip",
    )
    parser.add_argument(
        "--replay-speed",
        type=float,
        default=1.0,
        help="Playback speed multiplier (default: 1.0)",
    )
    parser.add_argument(
        "--replay-cam",
        default="",
        help="Recorded camera name to replay (defaults to the first camera)",
    )
    parser.add_argument(
        "--replay-no-loop",
        action="store_true",
        help="Stop vision when the replay reaches its end",
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Run with no vision pipelines - web UI only, for testing the web UI.",
    )
    return parser


def add_boot_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Boot-time options; includes runtime options so they can be forwarded."""
    parser.add_argument(
        "-s",
        "--service",
        action="store_true",
        help="Install and start the watchdog service",
    )
    parser.add_argument(
        "-w",
        "--wait",
        action="store_true",
        help="Wait for all pipelines to be ready before starting the supervisor",
    )
    return add_runtime_arguments(parser)


def runtime_child_arguments(args) -> list[str]:
    """Rebuild only the runtime flags passed to the supervisor's ``ispy-run`` child.

    Boot-only flags (``-s``/``-w``) are handled by ``ispy-boot`` before the
    supervisor starts and must not be forwarded to the vision process.
    """
    argv: list[str] = []
    if getattr(args, "web", False):
        argv.append("--web")
    if getattr(args, "dry", False):
        argv.append("--dry")
    replay = getattr(args, "replay", "") or ""
    if replay:
        argv.extend(["--replay", replay])
        if getattr(args, "replay_cam", ""):
            argv.extend(["--replay-cam", str(args.replay_cam)])
        speed = getattr(args, "replay_speed", 1.0)
        if speed != 1.0:
            argv.extend(["--replay-speed", str(speed)])
        if getattr(args, "replay_no_loop", False):
            argv.append("--replay-no-loop")
    return argv
