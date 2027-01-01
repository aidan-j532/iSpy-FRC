import re
import unittest
from pathlib import Path

SETUP_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "deploy"
    / "jetson-orin-nano"
    / "setup_cam_mux.sh"
)

EXPECTED_LABELS = [
    "iSpy_Cam0",
    "iSpy_Cam1",
    "iSpy_Cam2",
    "iSpy_Cam3",
    "PV_Cam0",
    "PV_Cam1",
    "PV_Cam2",
    "PV_Cam3",
]


class CamMuxSetupTests(unittest.TestCase):
    def test_loopback_card_labels_are_unquoted(self):
        script = SETUP_SCRIPT.read_text()
        labels = re.findall(r"\bcard_label=(\S+)", script)

        self.assertEqual(len(labels), 2)
        for value in labels:
            self.assertNotIn('"', value)
            self.assertEqual(value.split(","), EXPECTED_LABELS)

    def test_exclusive_caps_is_enabled(self):
        script = SETUP_SCRIPT.read_text()
        configs = re.findall(r"exclusive_caps=(\S+)", script)

        self.assertEqual(configs, ["1", "1"])

    def test_mjpg_tee_uses_v4l2_streaming_output(self):
        script = SETUP_SCRIPT.read_text()
        match = re.search(
            r"cat > /tmp/mjpg-tee\.c <<'C_EOF'\n(.*?)\nC_EOF",
            script,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        source = match.group(1)

        for ioctl in (
            "VIDIOC_REQBUFS",
            "VIDIOC_QUERYBUF",
            "VIDIOC_STREAMON",
            "VIDIOC_STREAMOFF",
            "VIDIOC_DQBUF",
            "VIDIOC_QBUF",
        ):
            self.assertIn(ioctl, source)
        self.assertNotRegex(source, r"\bwrite\s*\(\s*out_fds")


if __name__ == "__main__":
    unittest.main()
