from __future__ import annotations

from bus_vision.config import default_config
from bus_vision.inference.mock_hailo import MockHailoBackend
from bus_vision.ingest.scenes import render_stop_arm
from bus_vision.types import Frame, PixelFormat
from bus_vision.usecases.edge_reviewing import EdgeReviewer


def _frame(t: float, violation: bool) -> Frame:
    bgr = render_stop_arm(t, 1280, 720, violation=violation, stop_arm_out=True)
    return Frame("cam_9", t, 1280, 720, PixelFormat.BGR, bgr)


def test_passing_vehicle_is_a_violation():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    reviewer = EdgeReviewer()
    reviewer.start(0.0)
    events = []
    for i in range(0, 61):
        t = i * 0.1
        frame = _frame(t, violation=True)
        result = backend.infer("vehicle", frame, frame.data)
        events.extend(reviewer.interpret(result))
    kinds = [e.kind for e in events]
    assert "stop_arm_violation" in kinds


def test_stopping_vehicle_is_not_a_violation():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    reviewer = EdgeReviewer()
    reviewer.start(0.0)
    events = []
    for i in range(0, 61):
        t = i * 0.1
        frame = _frame(t, violation=False)
        result = backend.infer("vehicle", frame, frame.data)
        events.extend(reviewer.interpret(result))
    assert events == []
