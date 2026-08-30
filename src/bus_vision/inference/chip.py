"""Your company accelerator goes here.

The rest of BusGuard only calls `infer()`. Fill in SDK init and tensor run
using `cfg.inference.chip` for whatever device paths / weight files you need.

Expected heads and labels:

  activity → seated | standing | aggressive   (xyxy)
  vehicle  → vehicle                          (xyxy)
  plate    → plate                            (xyxy)
  ocr      → plate_text, extras["text"]
"""

from __future__ import annotations

import numpy as np

from bus_vision.config import AppConfig
from bus_vision.inference.backend import InferenceBackend
from bus_vision.types import Detection, Frame, InferenceResult

LABELS = {
    "activity": ["seated", "standing", "aggressive"],
    "vehicle": ["vehicle"],
    "plate": ["plate"],
    "ocr": ["plate_text"],
}


class ChipBackend(InferenceBackend):
    name = "chip"

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__(cfg)
        self.options = dict(cfg.inference.chip)
        # Load your runtime here, e.g.:
        #   self.engine = CompanyRuntime(self.options)
        #   self.engine.load(cfg.inference.models)

    def infer(self, model_id: str, frame: Frame, tensor: np.ndarray) -> InferenceResult:
        raise NotImplementedError(
            "ChipBackend.infer is the hook for your company NPU. "
            "Run model_id on `tensor`, then return Detection objects "
            "(see decode_detections). Set inference.backend: mock until that is ready."
        )

    def close(self) -> None:
        return


def decode_detections(model_id: str, raw: object) -> list[Detection]:
    """Optional helper if your runtime emits Nx6 (x1,y1,x2,y2,score,class)."""
    dets: list[Detection] = []
    arrays = list(raw.values()) if isinstance(raw, dict) else [raw]
    class_names = LABELS.get(model_id, ["object"])
    for arr in arrays:
        npy = np.asarray(arr)
        if npy.ndim == 3:
            npy = npy.reshape(-1, npy.shape[-1])
        if npy.ndim != 2 or npy.shape[-1] < 5:
            continue
        for row in npy:
            x1, y1, x2, y2, score = (float(v) for v in row[:5])
            if score < 0.4:
                continue
            cls = int(row[5]) if npy.shape[-1] > 5 else 0
            label = class_names[cls] if cls < len(class_names) else class_names[0]
            extras: dict[str, str] = {}
            if model_id == "ocr" and npy.shape[-1] > 6:
                extras["text"] = _codes_to_text(row[6:])
            dets.append(
                Detection(
                    label=label,
                    confidence=float(score),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    extras=extras,
                )
            )
    return dets


def _codes_to_text(codes: np.ndarray) -> str:
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
    chars: list[str] = []
    for c in codes:
        i = int(c)
        if 0 <= i < len(alphabet):
            chars.append(alphabet[i])
    return "".join(chars)
