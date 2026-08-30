from __future__ import annotations

import cv2
import numpy as np

from bus_vision.types import Detection

_COLORS = {
    "seated": (40, 200, 40),
    "standing": (0, 140, 255),
    "aggressive": (40, 40, 220),
    "vehicle": (220, 160, 40),
    "plate": (0, 220, 255),
    "plate_text": (0, 220, 255),
}


def annotate(bgr: np.ndarray, detections: list[Detection], title: str | None = None) -> np.ndarray:
    out = bgr.copy()
    for det in detections:
        color = _COLORS.get(det.label, (200, 200, 200))
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(out, p1, p2, color, 2)
        label = det.label
        if det.track_id is not None:
            label = f"{label} #{det.track_id}"
        text = det.extras.get("text")
        if text:
            label = f"{label} {text}"
        cv2.putText(
            out,
            label,
            (p1[0], max(16, p1[1] - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )
    if title:
        cv2.putText(out, title, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    return out
