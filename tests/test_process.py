from __future__ import annotations

import numpy as np

from bus_vision.process.yuv import bgr_to_yuv420, yuv420_to_bgr
from bus_vision.process.transform import letterbox, to_model_tensor
from bus_vision.types import Frame, PixelFormat


def test_yuv_roundtrip_preserves_strong_colors():
    bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    bgr[:32, :32] = (40, 200, 40)
    bgr[:32, 32:] = (0, 140, 255)
    yuv = bgr_to_yuv420(bgr)
    back = yuv420_to_bgr(yuv, 64, 64)
    # chroma subsampled — just require the quadrants stay in the right ballpark
    assert back[8, 8, 1] > back[8, 8, 0]
    assert back[8, 40, 2] > 80


def test_letterbox_pads_to_target_and_keeps_aspect():
    bgr = np.zeros((360, 640, 3), dtype=np.uint8)
    bgr[:] = 20
    out, scale, px, py = letterbox(bgr, 640, 640)
    assert out.shape == (640, 640, 3)
    assert abs(scale - 1.0) < 1e-6
    assert px == 0
    assert py == 140


def test_to_model_tensor_rgb():
    bgr = np.zeros((36, 64, 3), dtype=np.uint8)
    frame = Frame("cam_1", 0.0, 64, 36, PixelFormat.BGR, bgr)
    tensor = to_model_tensor(frame, 32, 32, "rgb")
    assert tensor.shape == (32, 32, 3)
