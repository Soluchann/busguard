from __future__ import annotations

import uuid

from bus_vision.types import BusEvent, Detection, GestureLabel, InferenceResult, UseCaseId


UNSAFE = {GestureLabel.STANDING.value, GestureLabel.AGGRESSIVE.value}


def interpret_student_safety(result: InferenceResult) -> list[BusEvent]:
    events: list[BusEvent] = []
    for det in result.detections:
        if det.label not in UNSAFE:
            continue
        severity = "critical" if det.label == GestureLabel.AGGRESSIVE.value else "warning"
        events.append(
            BusEvent(
                id=str(uuid.uuid4()),
                use_case=UseCaseId.STUDENT_SAFETY,
                kind=det.label,
                camera_id=result.camera_id,
                timestamp=result.timestamp,
                severity=severity,
                message=f"{det.label.replace('_', ' ')} detected on {result.camera_id}",
                payload={
                    "confidence": det.confidence,
                    "bbox": [det.x1, det.y1, det.x2, det.y2],
                },
            )
        )
    return events
