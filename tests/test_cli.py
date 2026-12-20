"""Tests for `ispy` (iSpy/cli.py) - the wrapper the install scripts tell people
to run.

`ispy start` is boot-first: it runs the ispy-boot sequence (setup checks,
validation, boot unit tests) via iSpy.boot.boot._boot_then_run, and only
then starts the supervisor with runtime-only child arguments. The
supervisor spawns `ispy-run` (iSpy.core.game_loop) as the vision child.
"""

import contextlib
import io
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from iSpy import cli


class StartLaunchesSupervisorTests(unittest.TestCase):
    def _start(self, argv, *, disabled=False, boot_side_effect=None):
        loop = types.ModuleType("iSpy.core.game_loop")
        calls = []
        loop.main = lambda config=None, dry=False: calls.append((config, dry))
        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=disabled
        ):
            with mock.patch(
                "iSpy.boot.boot.on_boot", return_value="CONFIG",
                side_effect=boot_side_effect,
            ) as boot_step:
                with mock.patch(
                    "iSpy.supervisor.process.run_supervisor", return_value=0
                ) as supervisor:
                    with mock.patch(
                        "iSpy.core.control_channel.update_service_state"
                    ):
                        with mock.patch.dict(
                            sys.modules, {"iSpy.core.game_loop": loop}
                        ):
                            result = cli.main(argv)
        return result, boot_step, supervisor, calls

    def test_start_boots_first_then_launches_the_supervisor_not_the_loop(self):
        result, boot_step, supervisor, calls = self._start(["start"])
        self.assertEqual(result, 0)
        boot_step.assert_called_once()
        self.assertFalse(boot_step.call_args.kwargs["fresh"])
        supervisor.assert_called_once_with([], autostart=True)
        self.assertEqual(calls, [], "inline loop must not run when supervised")

    def test_service_flag_is_a_boot_flag_not_forwarded_to_the_child(self):
        # -s is consumed by the boot sequence (service install, deferred
        # while the foreground supervisor owns port 5000); the runtime
        # child only gets runtime flags.
        _, boot_step, supervisor, _ = self._start(["start", "--service"])
        self.assertTrue(boot_step.call_args.kwargs["install_service"])
        supervisor.assert_called_once_with([], autostart=True)

    def test_replay_flags_are_passed_to_the_runtime_child(self):
        _, _, supervisor, _ = self._start(
            ["start", "--replay", "session", "--replay-speed", "2.0"]
        )
        supervisor.assert_called_once_with(
            ["--replay", "session", "--replay-speed", "2.0"], autostart=True
        )

    def test_dry_flag_is_passed_to_the_runtime_child(self):
        _, _, supervisor, _ = self._start(["start", "--dry"])
        supervisor.assert_called_once_with(["--dry"], autostart=True)

    def test_no_supervisor_falls_back_to_the_inline_runtime_after_boot(self):
        result, boot_step, supervisor, calls = self._start(
            ["start"], disabled=True
        )
        self.assertEqual(result, 0)
        self.assertTrue(boot_step.called)
        supervisor.assert_not_called()
        self.assertEqual(calls, [("CONFIG", False)])

    def test_critical_boot_failure_stops_before_the_supervisor_starts(self):
        result, _, supervisor, calls = self._start(
            ["start"],
            boot_side_effect=RuntimeError("System validation failed. Aborting boot."),
        )
        self.assertEqual(result, 1)
        supervisor.assert_not_called()
        self.assertEqual(calls, [])

    def test_service_install_defers_the_systemd_start_during_boot(self):
        loop = types.ModuleType("iSpy.core.game_loop")
        loop.main = lambda config=None, dry=False: None
        seen = []

        def fake_boot(**kwargs):
            seen.append(os.environ.get("ISPY_DEFER_SERVICE_START"))
            return "CONFIG"

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ISPY_DEFER_SERVICE_START", None)
            with mock.patch(
                "iSpy.supervisor.config.supervisor_disabled", return_value=True
            ):
                with mock.patch(
                    "iSpy.boot.boot.on_boot", side_effect=fake_boot
                ):
                    with mock.patch(
                        "iSpy.core.control_channel.update_service_state"
                    ):
                        with mock.patch.dict(
                            sys.modules, {"iSpy.core.game_loop": loop}
                        ):
                            cli.main(["start", "--service"])
            self.assertNotIn("ISPY_DEFER_SERVICE_START", os.environ)
        self.assertEqual(seen, ["1"])


class BootMainTests(unittest.TestCase):
    """`ispy-boot` (iSpy/boot/boot.py:main) owns boot -> supervisor -> ispy-run."""

    def _boot_main(self, argv):
        from iSpy.boot import boot as boot_module

        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=False
        ):
            with mock.patch(
                "iSpy.boot.boot.on_boot", return_value="CONFIG"
            ) as boot_step:
                with mock.patch(
                    "iSpy.supervisor.process.run_supervisor", return_value=0
                ) as supervisor:
                    with mock.patch(
                        "iSpy.core.control_channel.update_service_state"
                    ):
                        result = boot_module.main(argv)
        return result, boot_step, supervisor

    def test_plain_boot_starts_the_supervisor_after_boot(self):
        result, boot_step, supervisor = self._boot_main([])
        self.assertEqual(result, 0)
        self.assertFalse(boot_step.call_args.kwargs["fresh"])
        supervisor.assert_called_once_with([], autostart=True)

    def test_fresh_boot_is_setup_only_and_starts_no_supervisor(self):
        # Installers/image builders run `ispy-boot -f` inline and expect it
        # to finish setup and exit.
        result, boot_step, supervisor = self._boot_main(["-f"])
        self.assertEqual(result, 0)
        self.assertTrue(boot_step.call_args.kwargs["fresh"])
        supervisor.assert_not_called()

    def test_boot_forwards_only_runtime_flags_to_the_child(self):
        _, _, supervisor = self._boot_main(
            ["--replay", "session", "--dry", "-w"]
        )
        supervisor.assert_called_once_with(
            ["--dry", "--replay", "session"], autostart=True
        )


class SetupTests(unittest.TestCase):
    def test_setup_does_not_run_the_vision_loop_and_never_binds_a_port(self):
        # install.sh and image chroots call `ispy setup` inline. With
        # ISPY_NO_SUPERVISOR/CI/chroot we must not even create the status
        # server, and setup must still finish installing.
        exited = []
        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=True
        ):
            with mock.patch(
                "iSpy.supervisor.status_server.StatusServer"
            ) as server_cls:
                with mock.patch(
                    "iSpy.boot.boot.on_boot", return_value="CONFIG"
                ) as boot_step:
                    with mock.patch.object(
                        cli.os, "_exit", side_effect=exited.append
                    ):
                        cli.main(["setup"])
        server_cls.assert_not_called()
        self.assertTrue(boot_step.call_args.kwargs["fresh"])
        self.assertEqual(exited, [0])

    def test_setup_serves_fresh_boot_page_when_enabled(self):
        server = mock.Mock()
        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=False
        ):
            with mock.patch(
                "iSpy.supervisor.status_server.StatusServer", return_value=server
            ) as server_cls:
                with mock.patch(
                    "iSpy.core.control_channel.update_supervisor_state"
                ):
                    with mock.patch(
                        "iSpy.supervisor.state.mark_supervisor_exit"
                    ):
                        with mock.patch(
                            "iSpy.boot.boot.on_boot", return_value="CONFIG"
                        ):
                            with mock.patch.object(cli.os, "_exit"):
                                cli.main(["setup"])
        server_cls.assert_called_once()
        server.start.assert_called_once()
        server.stop.assert_called_once()

    def test_setup_service_does_not_hold_port_while_installing(self):
        # The systemd unit starts at the end of setup -s. Holding 5000 for a
        # fresh-boot page would make the new supervisor fail to bind.
        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=False
        ):
            with mock.patch(
                "iSpy.supervisor.status_server.StatusServer"
            ) as server_cls:
                with mock.patch(
                    "iSpy.boot.boot.on_boot", return_value="CONFIG"
                ):
                    with mock.patch.object(cli.os, "_exit"):
                        cli.main(["setup", "--service"])
        server_cls.assert_not_called()


class FirstTimeSetupTests(unittest.TestCase):
    def _run(self, argv, *, disabled=False):
        events = []
        server = mock.Mock()
        server.stop.side_effect = lambda: events.append("server.stop")

        def fake_supervisor(*args, **kwargs):
            events.append(("supervisor", args, kwargs))
            return 0

        exited = []
        with mock.patch(
            "iSpy.supervisor.config.supervisor_disabled", return_value=disabled
        ):
            with mock.patch(
                "iSpy.supervisor.status_server.StatusServer", return_value=server
            ) as server_cls:
                with mock.patch(
                    "iSpy.core.control_channel.update_supervisor_state"
                ):
                    with mock.patch(
                        "iSpy.supervisor.state.mark_supervisor_exit"
                    ):
                        with mock.patch(
                            "iSpy.boot.boot.on_boot", return_value="CONFIG"
                        ) as boot_step:
                            with mock.patch(
                                "iSpy.supervisor.process.run_supervisor",
                                side_effect=fake_supervisor,
                            ) as supervisor:
                                with mock.patch.object(
                                    cli.os, "_exit", side_effect=exited.append
                                ):
                                    result = cli.main(argv)
        return result, boot_step, supervisor, server_cls, events, exited

    def test_first_time_setup_starts_supervisor_after_stopping_fresh_boot_page(self):
        result, boot_step, supervisor, _, events, exited = self._run(
            ["setup", "--first-time"]
        )
        self.assertEqual(result, 0)
        self.assertTrue(boot_step.call_args.kwargs["fresh"])
        self.assertFalse(boot_step.call_args.kwargs["install_service"])
        supervisor.assert_called_once_with([], autostart=True)
        self.assertEqual(
            events,
            [
                "server.stop",
                ("supervisor", ([],), {"autostart": True}),
            ],
        )
        self.assertEqual(exited, [])

    def test_first_time_setup_forwards_runtime_flags_to_the_child(self):
        _, _, supervisor, _, _, exited = self._run(
            ["setup", "--first-time", "--web", "--dry"]
        )
        supervisor.assert_called_once_with(["--web", "--dry"], autostart=True)
        self.assertEqual(exited, [])

    def test_first_time_setup_with_service_leaves_supervisor_to_the_service(self):
        result, boot_step, supervisor, server_cls, _, exited = self._run(
            ["setup", "--first-time", "--service"]
        )
        self.assertEqual(result, 0)
        self.assertTrue(boot_step.call_args.kwargs["install_service"])
        supervisor.assert_not_called()
        server_cls.assert_not_called()
        self.assertEqual(exited, [0])

    def test_first_time_setup_with_supervisor_disabled_runs_inline(self):
        with mock.patch("iSpy.boot.boot._run_game_loop_inline") as inline:
            result, boot_step, supervisor, server_cls, _, exited = self._run(
                ["setup", "--first-time"], disabled=True
            )
        self.assertEqual(result, 0)
        self.assertTrue(boot_step.call_args.kwargs["fresh"])
        inline.assert_called_once()
        supervisor.assert_not_called()
        server_cls.assert_not_called()
        self.assertEqual(exited, [])

    def test_first_time_setup_with_replay_runs_foreground_instead_of_service(self):
        result, boot_step, supervisor, _, _, exited = self._run(
            ["setup", "--first-time", "--service", "--replay", "session"]
        )
        self.assertEqual(result, 0)
        self.assertFalse(boot_step.call_args.kwargs["install_service"])
        supervisor.assert_called_once_with(["--replay", "session"], autostart=True)
        self.assertEqual(exited, [])

    def test_first_time_service_warns_that_runtime_flags_are_not_forwarded(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self._run(["setup", "--first-time", "--service", "--dry", "--web"])
        message = stderr.getvalue()
        self.assertIn("--web", message)
        self.assertIn("--dry", message)
        self.assertIn("not passed to the installed service", message)


class ParserTests(unittest.TestCase):
    def test_a_command_is_required(self):
        with self.assertRaises(SystemExit):
            cli._build_parser().parse_args([])

    def test_start_does_not_pass_fresh(self):
        args = cli._build_parser().parse_args(["start"])
        self.assertFalse(args.command == "setup")
        self.assertFalse(args.wait)

    def test_setup_first_time_flag_defaults_off(self):
        parser = cli._build_parser()
        self.assertFalse(parser.parse_args(["setup"]).first_time)
        self.assertTrue(parser.parse_args(["setup", "--first-time"]).first_time)

    def test_vision_child_command_is_gone(self):
        # The supervisor now spawns `ispy-run` (iSpy.core.game_loop)
        # directly; there is no hidden boot+run child subcommand.
        with self.assertRaises(SystemExit):
            cli._build_parser().parse_args(["_vision"])

    def test_game_loop_is_not_imported_by_the_cli(self):
        # importing iSpy.core.game_loop configures logging and pulls in the
        # whole vision stack, which the `ispy` control surface must keep
        # out of the boot/supervisor process. `ispy start` delegates to
        # iSpy.boot.boot._boot_then_run instead.
        import ast

        source = Path(cli.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        module_level = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                module_level.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module_level.append(node.module or "")
        self.assertNotIn("iSpy.core.game_loop", module_level)
        self.assertNotIn("from iSpy.core.game_loop import", source)


if __name__ == "__main__":
    unittest.main()
