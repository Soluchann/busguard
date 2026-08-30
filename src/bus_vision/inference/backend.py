from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from bus_vision.config import AppConfig, ModelSpec
from bus_vision.types import Frame, InferenceResult


class InferenceBackend(ABC):
    """Accelerator plugin.

    Pipelines never import a vendor SDK. A tick is:
      tensor = process.to_model_tensor(frame, spec)
      result = backend.infer(model_id, frame, tensor)

    Implement ChipBackend with your company runtime, or keep backend: mock.
    """

    name = "base"

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def spec(self, model_id: str) -> ModelSpec:
        return self.cfg.inference.models[model_id]

    @abstractmethod
    def infer(self, model_id: str, frame: Frame, tensor: np.ndarray) -> InferenceResult:
        raise NotImplementedError

    def close(self) -> None:
        return


def build_backend(cfg: AppConfig) -> InferenceBackend:
    kind = (cfg.inference.backend or "mock").lower()
    if kind == "mock":
        from bus_vision.inference.mock import MockBackend

        return MockBackend(cfg)
    if kind in ("chip", "npu", "custom"):
        from bus_vision.inference.chip import ChipBackend

        return ChipBackend(cfg)
    raise ValueError(f"unknown inference backend {kind!r} (use 'mock' or 'chip')")
