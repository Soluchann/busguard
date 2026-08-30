from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from bus_vision.config import AppConfig, HailoModelConfig
from bus_vision.types import Frame, InferenceResult


class InferenceBackend(ABC):
    """Swap point for Hailo silicon.

    The rest of the platform never talks to HailoRT directly. A tick:
      tensor = process.to_model_tensor(frame, spec)
      result = backend.infer(model_id, frame, tensor)
    """

    name = "base"

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def spec(self, model_id: str) -> HailoModelConfig:
        return self.cfg.inference.hailo.models[model_id]

    @abstractmethod
    def infer(self, model_id: str, frame: Frame, tensor: np.ndarray) -> InferenceResult:
        raise NotImplementedError

    def close(self) -> None:
        return


def build_backend(cfg: AppConfig) -> InferenceBackend:
    kind = (cfg.inference.backend or "mock").lower()
    if kind == "mock":
        from bus_vision.inference.mock_hailo import MockHailoBackend

        return MockHailoBackend(cfg)
    if kind == "hailo":
        from bus_vision.inference.hailo import HailoBackend

        return HailoBackend(cfg)
    raise ValueError(f"unknown inference backend {kind!r} (use 'mock' or 'hailo')")
