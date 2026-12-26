import numpy as np

from iSpy.plugins.bases import FrameProcessorBase


class ROICrop(FrameProcessorBase):
    """Crop every frame to a region of interest before vision pipelines run.

    Fewer pixels means cheaper preprocessing and GPU inference. Position and
    size values <= 1.0 are fractions of the full frame dimension; larger values
    are pixels. Detections are mapped back onto the full camera frame, so
    world coordinates stay correct; the displayed feed shows the cropped
    region with boxes drawn on it.
    """

    plugin_name = "roi_crop"

    @classmethod
    def config_schema(cls) -> dict:
        return {
            "x": {
                "type": "number",
                "label": "Crop Left",
                "hint": "Left edge of the crop region. <=1.0 is a fraction of "
                "the frame width; >1.0 is pixels.",
                "default": 0.0,
            },
            "y": {
                "type": "number",
                "label": "Crop Top",
                "hint": "Top edge of the crop region. <=1.0 is a fraction of "
                "the frame height; >1.0 is pixels.",
                "default": 0.0,
            },
            "width": {
                "type": "number",
                "label": "Crop Width",
                "hint": "Width of the crop region. <=1.0 is a fraction of the "
                "frame width; >1.0 is pixels.",
                "default": 1.0,
            },
            "height": {
                "type": "number",
                "label": "Crop Height",
                "hint": "Height of the crop region. <=1.0 is a fraction of the "
                "frame height; >1.0 is pixels.",
                "default": 1.0,
            },
        }

    def __init__(self, context: dict):
        super().__init__(context)
        self._offset = (0, 0)

    @staticmethod
    def _resolve(value, extent: int) -> int:
        """Resolve a fraction (<=1.0) or pixel (>1.0) value and clamp it."""
        try:
            value = float(value or 0)
        except (TypeError, ValueError):
            return 0
        if value <= 1.0:
            resolved = int(round(value * extent))
        else:
            resolved = int(value)
        return max(0, min(resolved, extent))

    def process(self, frame):
        self._offset = (0, 0)
        if frame is None or frame.size == 0:
            return frame
        frame_h, frame_w = frame.shape[:2]
        left = self._resolve(self.config.get("x", 0.0), frame_w)
        top = self._resolve(self.config.get("y", 0.0), frame_h)
        width = min(self._resolve(self.config.get("width", 1.0), frame_w), frame_w - left)
        height = min(self._resolve(self.config.get("height", 1.0), frame_h), frame_h - top)
        width = max(1, width)
        height = max(1, height)
        if left == 0 and top == 0 and width >= frame_w and height >= frame_h:
            return frame
        crop = np.ascontiguousarray(
            frame[top : top + height, left : left + width]
        )
        self._offset = (left, top)
        return crop

    def get_frame_offset(self) -> tuple[int, int]:
        return self._offset

    def stop(self):
        pass
