import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

DEPLOY_DIR = Path(__file__).resolve().parents[1] / "deploy" / "jetson-orin-nano"


@unittest.skipUnless(os.name == "posix" and shutil.which("bash"), "requires bash")
class PvControlScriptTests(unittest.TestCase):
    def _run_script(self, script_name):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            log_path = tmp_path / "systemctl.log"

            fake_id = tmp_path / "id"
            fake_id.write_text("#!/bin/sh\necho 0\n")
            fake_id.chmod(0o755)

            fake_systemctl = tmp_path / "systemctl"
            fake_systemctl.write_text(
                "#!/bin/sh\n"
                'printf "%s\\n" "$*" >> "$SYSTEMCTL_LOG"\n'
                'if [ "$1" = "is-active" ]; then\n'
                "  echo active\n"
                "fi\n"
                "exit 0\n"
            )
            fake_systemctl.chmod(0o755)

            env = os.environ.copy()
            env["PATH"] = f"{tmp_path}{os.pathsep}{env.get('PATH', '')}"
            env["SYSTEMCTL_LOG"] = str(log_path)

            result = subprocess.run(
                ["bash", str(DEPLOY_DIR / script_name)],
                capture_output=True,
                text=True,
                env=env,
            )
            calls = log_path.read_text().splitlines() if log_path.exists() else []
            return result, calls

    def test_pv_start_starts_alias_before_photonvision(self):
        result, calls = self._run_script("pv-start")

        self.assertEqual(result.returncode, 0, result.stderr)
        starts = [call for call in calls if call.startswith("start ")]
        self.assertEqual(
            starts,
            [
                "start avahi-photonvision.service",
                "start photonvision.service",
            ],
        )

    def test_pv_stop_stops_photonvision_then_alias(self):
        result, calls = self._run_script("pv-stop")

        self.assertEqual(result.returncode, 0, result.stderr)
        stops = [call for call in calls if call.startswith("stop ")]
        self.assertEqual(
            stops,
            [
                "stop photonvision.service",
                "stop avahi-photonvision.service",
            ],
        )


if __name__ == "__main__":
    unittest.main()
