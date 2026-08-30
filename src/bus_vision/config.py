from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from bus_vision.types import IngestKind, UseCaseId

ROOT = Path(__file__).resolve().parents[2]


class HailoModelConfig(BaseModel):
    """One Hailo HEF and the tensor shape it expects."""

    hef: str = ""
    width: int = 640
    height: int = 640
    format: str = "rgb"


class HailoConfig(BaseModel):
    device: str = "auto"
    models: dict[str, HailoModelConfig] = Field(
        default_factory=lambda: {
            "activity": HailoModelConfig(),
            "vehicle": HailoModelConfig(),
            "plate": HailoModelConfig(),
            "ocr": HailoModelConfig(width=256, height=64, format="gray"),
        }
    )


class InferenceConfig(BaseModel):
    # "mock" uses synthetic CV. "hailo" loads hailo_platform + HEFs.
    backend: str = "mock"
    hailo: HailoConfig = Field(default_factory=HailoConfig)


class CameraConfig(BaseModel):
    id: str
    use_case: UseCaseId
    ingest: IngestKind
    mock: bool = True
    width: int = 640
    height: int = 360
    fps: float = 10.0
    # Analog: V4L2 device when mock is false
    device: str | None = None
    # File ingest
    path: str | None = None
    # RTSP ingest
    uri: str | None = None


class RuntimeConfig(BaseModel):
    tick_hz: float = 10.0
    jpeg_quality: int = 70
    thumbnail_width: int = 320
    ring_seconds: float = 8.0
    stop_arm_review_seconds: float = 6.0
    event_log: str = "data/events.jsonl"


class AppConfig(BaseModel):
    bus_id: str = "BUS-001"
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    cameras: list[CameraConfig] = Field(default_factory=list)

    def camera(self, camera_id: str) -> CameraConfig:
        for cam in self.cameras:
            if cam.id == camera_id:
                return cam
        raise KeyError(camera_id)

    def cameras_for(self, use_case: UseCaseId) -> list[CameraConfig]:
        return [c for c in self.cameras if c.use_case == use_case]


def default_cameras() -> list[CameraConfig]:
    cams: list[CameraConfig] = []
    for i in range(1, 9):
        cams.append(
            CameraConfig(
                id=f"cam_{i}",
                use_case=UseCaseId.STUDENT_SAFETY,
                ingest=IngestKind.ANALOG,
                mock=True,
                width=640,
                height=360,
                fps=10.0,
                device=f"/dev/video{i - 1}",
            )
        )
    cams.append(
        CameraConfig(
            id="cam_9",
            use_case=UseCaseId.EDGE_REVIEWING,
            ingest=IngestKind.FILE,
            mock=True,
            width=1280,
            height=720,
            fps=15.0,
            path="mocks/stop_arm_pass.mp4",
        )
    )
    for i, cam_id in enumerate((10, 11)):
        cams.append(
            CameraConfig(
                id=f"cam_{cam_id}",
                use_case=UseCaseId.ALPR,
                ingest=IngestKind.RTSP,
                mock=True,
                width=1280,
                height=720,
                fps=10.0,
                uri=f"rtsp://192.168.1.{20 + i}/stream",
                path=f"mocks/alpr_cam_{cam_id}.mp4",
            )
        )
    return cams


def default_config() -> AppConfig:
    return AppConfig(cameras=default_cameras())


def load_config(path: str | Path | None = None) -> AppConfig:
    cfg = default_config()
    if path is None:
        candidate = ROOT / "config" / "default.yaml"
        if candidate.exists():
            path = candidate
        else:
            return cfg
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    return AppConfig.model_validate({**cfg.model_dump(), **raw})
