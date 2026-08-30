"""Color-keyed mock of Hailo heads.

The mock is not a toy random generator: it runs cheap CV on the same frames the
real chip would see, so ingest → process → infer → use-case is a real path.
Replace this class with HailoBackend when HEFs are on the box.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from bus_vision.config import AppConfig
from bus_vision.inference.backend import InferenceBackend
from bus_vision.inference.font import read_plate
from bus_vision.process.yuv import frame_to_bgr
from bus_vision.types import Detection, Frame, InferenceResult

# HSV ranges matching ingest.scenes BGR colors (OpenCV H: 0-179)
_GREEN = ((35, 80, 80), (85, 255, 255))
_ORANGE = ((8, 80, 80), (25, 255, 255))
_RED_A = ((0, 80, 80), (7, 255, 255))
_RED_B = ((170, 80, 80), (179, 255, 255))
_BLUE_CAR = ((90, 40, 40), (130, 255, 255))
_YELLOW = ((20, 80, 120), (40, 255, 255))


class MockHailoBackend(InferenceBackend):
    name = "mock"

    def __init__(self, cfg: AppConfig) -> None:
        super().__init__(cfg)

    def infer(self, model_id: str, frame: Frame, tensor: np.ndarray) -> InferenceResult:
        t0 = time.perf_counter()
        bgr = frame_to_bgr(frame)
        if model_id == "activity":
            dets = self._activity(bgr)
        elif model_id == "vehicle":
            dets = self._vehicles(bgr)
        elif model_id == "plate":
            dets = self._plates(bgr)
        elif model_id == "ocr":
            dets = self._ocr(tensor if tensor.ndim == 2 else bgr)
        else:
            raise KeyError(model_id)
        ms = (time.perf_counter() - t0) * 1000
        return InferenceResult(
            model_id=model_id,
            camera_id=frame.camera_id,
            timestamp=frame.timestamp,
            detections=dets,
            latency_ms=ms,
        )

    def _activity(self, bgr: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        dets: list[Detection] = []
        dets.extend(self._blobs(hsv, _GREEN, "seated", 0.88, min_area=180))
        dets.extend(self._blobs(hsv, _ORANGE, "standing", 0.93, min_area=180))
        dets.extend(self._red_blobs(hsv, "aggressive", 0.95, min_area=180))
        return dets

    def _vehicles(self, bgr: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return self._blobs(hsv, _BLUE_CAR, "vehicle", 0.9, min_area=2500)

    def _plates(self, bgr: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return self._blobs(hsv, _YELLOW, "plate", 0.92, min_area=400)

    def _ocr(self, image: np.ndarray) -> list[Detection]:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.shape[2] == 3 else image[:, :, 0]
        else:
            gray = image
        text = read_plate(gray)
        if not text:
            return []
        h, w = gray.shape[:2]
        return [
            Detection(
                label="plate_text",
                confidence=0.96,
                x1=0,
                y1=0,
                x2=float(w),
                y2=float(h),
                extras={"text": text},
            )
        ]

    def _red_blobs(
        self, hsv: np.ndarray, label: str, conf: float, min_area: int
    ) -> list[Detection]:
        a = cv2.inRange(hsv, np.array(_RED_A[0]), np.array(_RED_A[1]))
        b = cv2.inRange(hsv, np.array(_RED_B[0]), np.array(_RED_B[1]))
        return self._mask_to_dets(a | b, label, conf, min_area)

    def _blobs(
        self,
        hsv: np.ndarray,
        rng: tuple[tuple[int, int, int], tuple[int, int, int]],
        label: str,
        conf: float,
        min_area: int,
    ) -> list[Detection]:
        mask = cv2.inRange(hsv, np.array(rng[0]), np.array(rng[1]))
        return self._mask_to_dets(mask, label, conf, min_area)

    def _mask_to_dets(
        self, mask: np.ndarray, label: str, conf: float, min_area: int
    ) -> list[Detection]:
        mask = cv2.medianBlur(mask, 5)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: list[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            dets.append(
                Detection(
                    label=label,
                    confidence=conf,
                    x1=float(x),
                    y1=float(y),
                    x2=float(x + w),
                    y2=float(y + h),
                )
            )
        return dets
