from __future__ import annotations

import pytest

from bus_vision.config import default_config, load_config
from bus_vision.inference.backend import build_backend
from bus_vision.inference.chip import ChipBackend
from bus_vision.inference.mock import MockBackend
from bus_vision.types import Frame, PixelFormat
import numpy as np


def test_default_backend_is_mock_not_a_vendor():
    cfg = default_config()
    assert cfg.inference.backend == "mock"
    assert not hasattr(cfg.inference, "hailo")
    dumped = cfg.model_dump()
    assert "hailo" not in dumped["inference"]
    backend = build_backend(cfg)
    assert isinstance(backend, MockBackend)
    assert backend.name == "mock"


def test_yaml_has_no_vendor_chip_keys():
    cfg = load_config()
    assert cfg.inference.backend == "mock"
    assert "hef" not in str(cfg.inference.models)
    assert cfg.inference.chip == {} or isinstance(cfg.inference.chip, dict)


def test_chip_backend_is_unimplemented_until_you_fill_it_in():
    cfg = default_config()
    cfg.inference.backend = "chip"
    backend = build_backend(cfg)
    assert isinstance(backend, ChipBackend)
    frame = Frame("cam_1", 0.0, 8, 8, PixelFormat.BGR, np.zeros((8, 8, 3), np.uint8))
    with pytest.raises(NotImplementedError):
        backend.infer("activity", frame, np.zeros((640, 640, 3), np.uint8))
