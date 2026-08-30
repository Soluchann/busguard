from __future__ import annotations

import uuid

from bus_vision.tracking import CentroidTracker
from bus_vision.types import BusEvent, Detection, InferenceResult, UseCaseId

# Vehicles whose center crosses this x (pixels in the 1280-wide mock) while the
# stop-arm is out are a passing violation. Matches ingest.scenes.render_stop_arm.
STOP_ARM_X = 310


class EdgeReviewer:
    def __init__(self) -> None:
        self.tracker = CentroidTracker(max_missed=10, max_dist=160.0)
        self.active = False
        self.started_at = 0.0
        self.violators: set[int] = set()
        self._prev_cx: dict[int, float] = {}

    def start(self, t: float) -> None:
        self.active = True
        self.started_at = t
        self.violators.clear()
        self._prev_cx.clear()
        self.tracker = CentroidTracker(max_missed=10, max_dist=160.0)

    def stop(self) -> None:
        self.active = False

    def interpret(self, result: InferenceResult) -> list[BusEvent]:
        if not self.active:
            return []
        vehicles = [d for d in result.detections if d.label == "vehicle"]
        tracked = self.tracker.update(vehicles)
        events: list[BusEvent] = []
        for det in tracked:
            tid = det.track_id
            if tid is None:
                continue
            cx = (det.x1 + det.x2) / 2.0
            prev = self._prev_cx.get(tid)
            self._prev_cx[tid] = cx
            if prev is None:
                continue
            crossed = prev > STOP_ARM_X >= cx or prev < STOP_ARM_X <= cx
            if crossed and tid not in self.violators:
                self.violators.add(tid)
                events.append(
                    BusEvent(
                        id=str(uuid.uuid4()),
                        use_case=UseCaseId.EDGE_REVIEWING,
                        kind="stop_arm_violation",
                        camera_id=result.camera_id,
                        timestamp=result.timestamp,
                        severity="critical",
                        message=f"vehicle {tid} passed stop-arm on {result.camera_id}",
                        payload={
                            "track_id": tid,
                            "confidence": det.confidence,
                            "bbox": [det.x1, det.y1, det.x2, det.y2],
                            "cx": cx,
                        },
                    )
                )
        return events
