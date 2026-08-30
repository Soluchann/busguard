from __future__ import annotations

from enum import Enum
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field


class PixelFormat(str, Enum):
    YUV420 = "yuv420"
    BGR = "bgr"
    RGB = "rgb"
    GRAY = "gray"


class IngestKind(str, Enum):
    ANALOG = "analog"
    FILE = "file"
    RTSP = "rtsp"


class UseCaseId(str, Enum):
    STUDENT_SAFETY = "student_safety"
    EDGE_REVIEWING = "edge_reviewing"
    ALPR = "alpr"


class GestureLabel(str, Enum):
    SEATED = "seated"
    STANDING = "standing"
    AGGRESSIVE = "aggressive"
    UNKNOWN = "unknown"


class Frame:
    """One captured or decoded frame.

    Analog sources deliver YUV420 (planar bytes). File/RTSP sources deliver BGR.
    """

    __slots__ = ("camera_id", "timestamp", "width", "height", "fmt", "data")

    def __init__(
        self,
        camera_id: str,
        timestamp: float,
        width: int,
        height: int,
        fmt: PixelFormat,
        data: np.ndarray,
    ) -> None:
        self.camera_id = camera_id
        self.timestamp = timestamp
        self.width = width
        self.height = height
        self.fmt = fmt
        self.data = data


class Detection(BaseModel):
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    # xyxy in the tensor/frame that was inferred
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: int | None = None
    extras: dict[str, str] = Field(default_factory=dict)


class InferenceResult(BaseModel):
    model_id: str
    camera_id: str
    timestamp: float
    detections: list[Detection] = Field(default_factory=list)
    latency_ms: float = 0.0


class BusEvent(BaseModel):
    id: str
    use_case: UseCaseId
    kind: str
    camera_id: str
    timestamp: float
    severity: Literal["info", "warning", "critical"] = "info"
    message: str
    payload: dict = Field(default_factory=dict)


class CameraStatus(BaseModel):
    id: str
    use_case: UseCaseId
    ingest: IngestKind
    mock: bool
    width: int
    height: int
    fps: float
    last_timestamp: float = 0.0
    frames: int = 0
    ok: bool = True
    detail: str = ""


class PipelineHealth(BaseModel):
    use_case: UseCaseId
    ingest_fps: float = 0.0
    process_ms: float = 0.0
    infer_ms: float = 0.0
    frames: int = 0
    events: int = 0
    backend: str = "mock"
