from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from bus_vision.config import CameraConfig, ROOT
from bus_vision.ingest.scenes import (
    alpr_plate_for,
    render_alpr,
    render_interior,
    render_stop_arm,
)
from bus_vision.process.yuv import bgr_to_yuv420
from bus_vision.types import Frame, IngestKind, PixelFormat, UseCaseId


class FrameSource(ABC):
    def __init__(self, cam: CameraConfig) -> None:
        self.cam = cam
        self.frames_emitted = 0
        self.last_bgr: np.ndarray | None = None

    @abstractmethod
    def read(self, t: float) -> Frame | None:
        """Return the next frame at platform time t, or None if the source ended."""

    def close(self) -> None:
        return

    def _emit(self, t: float, bgr: np.ndarray, fmt: PixelFormat) -> Frame:
        self.frames_emitted += 1
        self.last_bgr = bgr
        if fmt is PixelFormat.YUV420:
            data = bgr_to_yuv420(bgr)
        else:
            data = bgr
        return Frame(
            camera_id=self.cam.id,
            timestamp=t,
            width=bgr.shape[1],
            height=bgr.shape[0],
            fmt=fmt,
            data=data,
        )


class AnalogMockSource(FrameSource):
    """Live YUV analog camera (MIPI path). Mock paints an interior bus scene."""

    def read(self, t: float) -> Frame | None:
        bgr = render_interior(self.cam.id, t, self.cam.width, self.cam.height)
        return self._emit(t, bgr, PixelFormat.YUV420)


class AnalogV4L2Source(FrameSource):
    """Real analog/MIPI camera via V4L2. Wire this when mock=false."""

    def __init__(self, cam: CameraConfig) -> None:
        super().__init__(cam)
        device = cam.device or "/dev/video0"
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open analog device {device}")
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.height)

    def read(self, t: float) -> Frame | None:
        ok, bgr = self.cap.read()
        if not ok:
            return None
        return self._emit(t, bgr, PixelFormat.YUV420)

    def close(self) -> None:
        self.cap.release()


class FileDecodeSource(FrameSource):
    """Decode a recorded H.264/H.265 file (Camera 9 stop-arm clip)."""

    def __init__(self, cam: CameraConfig, loop: bool = True) -> None:
        super().__init__(cam)
        path = _resolve_media(cam.path)
        self.path = path
        self.loop = loop
        self.cap = cv2.VideoCapture(str(path)) if path and path.exists() else None
        self._t0: float | None = None

    def read(self, t: float) -> Frame | None:
        if self.cap is None or not self.cap.isOpened():
            # Fall back to a generated stop-arm frame so the platform still runs.
            bgr = render_stop_arm(t, self.cam.width, self.cam.height, violation=True)
            return self._emit(t, bgr, PixelFormat.BGR)
        ok, bgr = self.cap.read()
        if not ok:
            if self.loop:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, bgr = self.cap.read()
            if not ok:
                return None
        if bgr.shape[1] != self.cam.width or bgr.shape[0] != self.cam.height:
            bgr = cv2.resize(bgr, (self.cam.width, self.cam.height))
        return self._emit(t, bgr, PixelFormat.BGR)

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


class GeneratedFileSource(FrameSource):
    """Procedural 'recorded file' used in tests and when no mp4 is on disk.

    `rewind()` replays from t=0 — that is the stop-arm review path.
    """

    def __init__(
        self,
        cam: CameraConfig,
        *,
        violation: bool = True,
        duration: float = 6.0,
    ) -> None:
        super().__init__(cam)
        self.violation = violation
        self.duration = duration
        self.origin = 0.0
        self.playing = True

    def rewind(self, t: float, *, violation: bool | None = None) -> None:
        self.origin = t
        if violation is not None:
            self.violation = violation
        self.playing = True

    def read(self, t: float) -> Frame | None:
        local = t - self.origin
        if local < 0:
            local = 0.0
        if local > self.duration:
            local = self.duration
        bgr = render_stop_arm(
            local,
            self.cam.width,
            self.cam.height,
            violation=self.violation,
            stop_arm_out=True,
        )
        return self._emit(t, bgr, PixelFormat.BGR)


class RtspMockSource(FrameSource):
    """Live IP-camera path. Mock generates an H.264-like BGR stream (ALPR scene).

    When mock=false, `RtspLiveSource` opens the real URI.
    """

    def __init__(self, cam: CameraConfig) -> None:
        super().__init__(cam)
        self.plate = alpr_plate_for(cam.id)

    def read(self, t: float) -> Frame | None:
        bgr = render_alpr(self.cam.id, t, self.cam.width, self.cam.height, self.plate)
        return self._emit(t, bgr, PixelFormat.BGR)


class RtspLiveSource(FrameSource):
    def __init__(self, cam: CameraConfig) -> None:
        super().__init__(cam)
        uri = cam.uri
        if not uri:
            raise ValueError(f"{cam.id} has no RTSP uri")
        self.cap = cv2.VideoCapture(uri)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open RTSP {uri}")

    def read(self, t: float) -> Frame | None:
        ok, bgr = self.cap.read()
        if not ok:
            return None
        return self._emit(t, bgr, PixelFormat.BGR)

    def close(self) -> None:
        self.cap.release()


class RingBuffer:
    """Keeps the last N seconds of BGR frames for stop-arm review."""

    def __init__(self, seconds: float, fps: float) -> None:
        self.seconds = seconds
        self.max_len = max(1, int(seconds * fps))
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=self.max_len)

    def push(self, t: float, bgr: np.ndarray) -> None:
        self._buf.append((t, bgr.copy()))

    def snapshot(self) -> list[tuple[float, np.ndarray]]:
        return list(self._buf)

    def clear(self) -> None:
        self._buf.clear()


def open_source(cam: CameraConfig) -> FrameSource:
    if cam.use_case is UseCaseId.STUDENT_SAFETY:
        if cam.mock:
            return AnalogMockSource(cam)
        return AnalogV4L2Source(cam)
    if cam.use_case is UseCaseId.EDGE_REVIEWING:
        if cam.ingest is IngestKind.FILE:
            path = _resolve_media(cam.path)
            if path is not None and path.exists():
                return FileDecodeSource(cam, loop=True)
            return GeneratedFileSource(cam, violation=True)
        return FileDecodeSource(cam)
    if cam.use_case is UseCaseId.ALPR:
        if cam.mock:
            return RtspMockSource(cam)
        return RtspLiveSource(cam)
    raise ValueError(f"no source for {cam.id}")


def _resolve_media(path: str | None) -> Path | None:
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    return ROOT / p
