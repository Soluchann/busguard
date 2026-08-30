from __future__ import annotations

import numpy as np

from bus_vision.types import Frame, PixelFormat


def bgr_to_yuv420(bgr: np.ndarray) -> np.ndarray:
    """Planar I420 (Y, then U, then V), uint8."""
    yuv = _bgr_to_yuv_planes(bgr)
    y, u, v = yuv
    return np.concatenate([y.reshape(-1), u.reshape(-1), v.reshape(-1)])


def yuv420_to_bgr(data: np.ndarray, width: int, height: int) -> np.ndarray:
    y_size = width * height
    uv_w, uv_h = width // 2, height // 2
    uv_size = uv_w * uv_h
    y = data[:y_size].reshape(height, width).astype(np.float32)
    u = data[y_size : y_size + uv_size].reshape(uv_h, uv_w).astype(np.float32)
    v = data[y_size + uv_size : y_size + 2 * uv_size].reshape(uv_h, uv_w).astype(np.float32)
    u = u.repeat(2, axis=0).repeat(2, axis=1)
    v = v.repeat(2, axis=0).repeat(2, axis=1)
    c = y - 16.0
    d = u - 128.0
    e = v - 128.0
    r = np.clip(1.164 * c + 1.596 * e, 0, 255)
    g = np.clip(1.164 * c - 0.392 * d - 0.813 * e, 0, 255)
    b = np.clip(1.164 * c + 2.017 * d, 0, 255)
    return np.stack([b, g, r], axis=2).astype(np.uint8)


def _bgr_to_yuv_planes(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = bgr[:, :, 0].astype(np.float32)
    g = bgr[:, :, 1].astype(np.float32)
    r = bgr[:, :, 2].astype(np.float32)
    y = 0.257 * r + 0.504 * g + 0.098 * b + 16.0
    u = -0.148 * r - 0.291 * g + 0.439 * b + 128.0
    v = 0.439 * r - 0.368 * g - 0.071 * b + 128.0
    y = np.clip(y, 0, 255).astype(np.uint8)
    u = np.clip(u[::2, ::2], 0, 255).astype(np.uint8)
    v = np.clip(v[::2, ::2], 0, 255).astype(np.uint8)
    return y, u, v


def frame_to_bgr(frame: Frame) -> np.ndarray:
    if frame.fmt is PixelFormat.BGR:
        return frame.data
    if frame.fmt is PixelFormat.RGB:
        return frame.data[:, :, ::-1]
    if frame.fmt is PixelFormat.YUV420:
        return yuv420_to_bgr(frame.data, frame.width, frame.height)
    if frame.fmt is PixelFormat.GRAY:
        import cv2

        return cv2.cvtColor(frame.data, cv2.COLOR_GRAY2BGR)
    raise ValueError(f"unsupported format {frame.fmt}")
