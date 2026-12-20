from pathlib import Path
import argparse
import logging
import sys
import os

from iSpy.boot.args import add_runtime_arguments, runtime_child_arguments

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")


def _ensure_utf8_stdio() -> None:
    # When the child's output is redirected, sys.stdout is bound to the
    # legacy locale encoding with strict errors; log records holding
    # characters outside that encoding would raise in StreamHandler.emit.
    # Reconfigure stdio to UTF-8 with replacement so console logging
    # cannot fail.
    for stream in (sys.stdout, sys.stderr):
        try:
            if getattr(stream, "encoding", None) not in (None, "utf-8"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


_ensure_utf8_stdio()

def _configure_quiet_logging() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    root.setLevel(logging.INFO)
    root.propagate = False

    class _iSpyLogFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            name = record.name or ""
            return name == "root" or name == "__main__" or name.startswith("iSpy")

    formatter = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s")
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(_iSpyLogFilter())
    root.addHandler(stream_handler)

    log_path = Path.cwd() / "Outputs" / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    file_handler.addFilter(_iSpyLogFilter())
    root.addHandler(file_handler)

    logging.getLogger("iSpy").setLevel(logging.INFO)
    for name in list(logging.Logger.manager.loggerDict):
        if name != "__main__" and not name.startswith("iSpy"):
            logging.getLogger(name).setLevel(logging.WARNING)

_configure_quiet_logging()

from iSpy.iSpy import iSpy
from iSpy.config.iSpyConfig import iSpyConfig

logger = logging.getLogger("iSpy.core.game_loop")

def _init_offline_mode(config) -> None:
    from iSpy.core import network_policy

    if network_policy.is_offline():
        return
    try:
        enabled = bool(config.get("offline_mode", False))
    except Exception:
        enabled = False
    if enabled:
        network_policy.set_offline(True, "config")

def _init_performance_level(config) -> None:
    try:
        from iSpy.core import performance

        performance.arm_from_config(config)
    except Exception:
        logger.exception(
            "Could not resolve the performance profile - running at Full Features."
        )


def _web_off_reason(config) -> str:
    try:
        from iSpy.core import performance

        if performance.web_forced_on():
            return ""
        app_mode = config.get("app_mode", True)
        if isinstance(app_mode, str):
            if app_mode.strip().lower() in ("", "false", "0", "no", "off", "none"):
                return "app_mode is disabled in the config"
        elif app_mode is False:
            return "app_mode is disabled in the config"
        if not performance.get_profile().web_enabled:
            profile = performance.get_profile()
            return f"performance level {profile.level} ({profile.label}) has the web UI off"
    except Exception:
        pass
    return "the web UI is disabled for this run"


def _apply_runtime_options(
    config,
    *,
    dry: bool,
    web: bool,
    replay: str,
    replay_cam: str,
    replay_speed: float,
    replay_loop: bool,
) -> None:
    if web or dry:
        os.environ["ISPY_FORCE_WEB"] = "1"
    if replay:
        # Runtime replay is applied in-memory to the loaded config so it can
        # never overwrite the real camera setup; boot already validated the
        # saved config before handing off to the supervisor.
        from iSpy.boot.boot import _configure_replay

        _configure_replay(
            config,
            replay,
            replay_cam,
            replay_speed,
            loop=replay_loop,
        )
    _init_offline_mode(config)
    _init_performance_level(config)


def _report_runtime_start(config) -> None:
    """Publish the runtime's booting phase/web state for the supervisor page."""
    try:
        from iSpy.core import performance
        from iSpy.core.control_channel import update_service_state

        web_enabled = bool(performance.effective_app_mode(config))
        update_service_state(
            status="booting",
            phase="loading vision pipelines",
            pid=os.getpid(),
            web_enabled=web_enabled,
            web_off_reason="" if web_enabled else _web_off_reason(config),
        )
    except Exception:
        logger.debug("Could not publish runtime startup state", exc_info=True)


def main(
    config=None,
    dry=False,
    *,
    web=False,
    replay="",
    replay_cam="",
    replay_speed=1.0,
    replay_loop=True,
    argv=None,
):
    """Run the vision loop (``ispy-run``).

    This is the runtime entry point only: boot checks and unit tests are the
    job of ``ispy-boot`` (or ``ispy start``), not this process.
    """
    # The argv a self-restart must re-exec with. When invoked as `ispy-run`
    # (or as the supervisor's child) this is exactly the runtime flags we
    # were started with; when boot handed us a config inline, sys.argv
    # belongs to `ispy-boot`/`ispy start` (boot flags the runtime parser
    # would reject), so rebuild the runtime flags from our kwargs instead.
    restart_argv = list(argv) if argv is not None else None
    if config is None:
        parser = argparse.ArgumentParser(
            prog="ispy-run", description="iSpy runtime vision loop"
        )
        add_runtime_arguments(parser)
        args = parser.parse_args(argv)
        dry = dry or args.dry
        web = web or args.web
        if args.replay:
            replay = args.replay
            replay_cam = args.replay_cam
            replay_speed = args.replay_speed
            replay_loop = not args.replay_no_loop
        if restart_argv is None:
            restart_argv = runtime_child_arguments(args)

        config_path = Path.cwd() / "Config" / "config.json"
        logger.info(f"Using config file: {config_path}")

        config = iSpyConfig(str(config_path))
    elif restart_argv is None:
        restart_argv = []
        if web:
            restart_argv.append("--web")
        if dry:
            restart_argv.append("--dry")
        if replay:
            restart_argv.extend(["--replay", replay])
            if replay_cam:
                restart_argv.extend(["--replay-cam", replay_cam])
            if replay_speed != 1.0:
                restart_argv.extend(["--replay-speed", str(replay_speed)])
            if not replay_loop:
                restart_argv.append("--replay-no-loop")

    _apply_runtime_options(
        config,
        dry=dry,
        web=web,
        replay=replay,
        replay_cam=replay_cam,
        replay_speed=replay_speed,
        replay_loop=replay_loop,
    )
    _report_runtime_start(config)
    vision = iSpy(config, dry=dry)
    vision.run()
    if vision.restart_requested is True:
        from iSpy.supervisor.child import supervisor_running

        if supervisor_running():
            # The supervisor owns restarts of a managed child. Ask it to
            # respawn us instead of replacing this process behind its back.
            from iSpy.core.control_channel import send_supervisor_command

            ok, _detail = send_supervisor_command("RESTART")
            if ok:
                return
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(
            sys.executable,
            [sys.executable, "-m", "iSpy.core.game_loop", *restart_argv],
        )

if __name__ == "__main__":
    main()
