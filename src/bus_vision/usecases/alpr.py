from __future__ import annotations

import uuid

from bus_vision.inference.backend import InferenceBackend
from bus_vision.inference.font import read_plate
from bus_vision.process.yuv import frame_to_bgr
from bus_vision.types import BusEvent, Detection, Frame, InferenceResult, UseCaseId


def interpret_alpr(
    vehicle_result: InferenceResult,
    plate_result: InferenceResult,
    ocr_texts: list[tuple[Detection, str]],
) -> list[BusEvent]:
    events: list[BusEvent] = []
    for det, text in ocr_texts:
        if not _plausible_plate(text):
            continue
        events.append(
            BusEvent(
                id=str(uuid.uuid4()),
                use_case=UseCaseId.ALPR,
                kind="plate_read",
                camera_id=plate_result.camera_id,
                timestamp=plate_result.timestamp,
                severity="info",
                message=f"{text} on {plate_result.camera_id}",
                payload={
                    "plate": text,
                    "confidence": det.confidence,
                    "bbox": [det.x1, det.y1, det.x2, det.y2],
                    "vehicles": len(vehicle_result.detections),
                },
            )
        )
    return events


def _plausible_plate(text: str) -> bool:
    cleaned = text.strip().upper()
    if len(cleaned) < 4:
        return False
    return any(ch.isdigit() for ch in cleaned)


def read_plates_from_frame(
    backend: InferenceBackend,
    frame: Frame,
    plate_result: InferenceResult,
) -> list[tuple[Detection, str]]:
    """Crop each plate box and run the OCR head (Hailo or mock)."""
    bgr = frame_to_bgr(frame)
    out: list[tuple[Detection, str]] = []
    for det in plate_result.detections:
        if det.label != "plate":
            continue
        x1, y1, x2, y2 = (int(det.x1), int(det.y1), int(det.x2), int(det.y2))
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(bgr.shape[1], x2), min(bgr.shape[0], y2)
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        crop = bgr[y1:y2, x1:x2]
        spec = backend.spec("ocr")
        import cv2

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, (spec.width, spec.height), interpolation=cv2.INTER_LINEAR)
        # Build a tiny Frame so the backend API stays uniform.
        from bus_vision.types import PixelFormat

        crop_frame = Frame(
            camera_id=frame.camera_id,
            timestamp=frame.timestamp,
            width=crop.shape[1],
            height=crop.shape[0],
            fmt=PixelFormat.BGR,
            data=crop,
        )
        ocr = backend.infer("ocr", crop_frame, resized)
        text = ""
        if ocr.detections and ocr.detections[0].extras.get("text"):
            text = ocr.detections[0].extras["text"]
        else:
            text = read_plate(gray)
        if text:
            det.extras["text"] = text
            out.append((det, text))
    return out
