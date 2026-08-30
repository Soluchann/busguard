from __future__ import annotations

import cv2
import numpy as np

from bus_vision.process.yuv import frame_to_bgr
from bus_vision.types import Frame


def letterbox(
    bgr: np.ndarray,
    dst_w: int,
    dst_h: int,
    pad_value: int = 114,
) -> tuple[np.ndarray, float, int, int]:
    """Resize with aspect ratio preserved, pad to (dst_w, dst_h).

    Returns (image, scale, pad_x, pad_y).
    """
    h, w = bgr.shape[:2]
    scale = min(dst_w / w, dst_h / h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((dst_h, dst_w, 3), pad_value, dtype=np.uint8)
    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def to_model_tensor(
    frame: Frame,
    width: int,
    height: int,
    fmt: str = "rgb",
) -> np.ndarray:
    """Resize and reformat a captured frame for the inference backend."""
    bgr = frame_to_bgr(frame)
    boxed, _, _, _ = letterbox(bgr, width, height)
    if fmt == "bgr":
        return boxed
    if fmt == "rgb":
        return cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    if fmt == "gray":
        return cv2.cvtColor(boxed, cv2.COLOR_BGR2GRAY)
    raise ValueError(f"unknown model format {fmt}")


def thumbnail(bgr: np.ndarray, width: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    if w <= width:
        return bgr
    height = max(1, int(h * (width / w)))
    return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)


def encode_jpeg(bgr: np.ndarray, quality: int = 70) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()
