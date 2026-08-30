from __future__ import annotations

from bus_vision.config import default_config
from bus_vision.inference.mock_hailo import MockHailoBackend
from bus_vision.ingest.scenes import render_interior
from bus_vision.types import Frame, PixelFormat
from bus_vision.usecases.student_safety import interpret_student_safety


def _frame(cam: str, t: float) -> Frame:
    bgr = render_interior(cam, t, 640, 360)
    return Frame(cam, t, 640, 360, PixelFormat.BGR, bgr)


def test_seated_is_not_flagged():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    frame = _frame("cam_1", 1.0)
    result = backend.infer("activity", frame, frame.data)
    labels = {d.label for d in result.detections}
    assert "seated" in labels
    assert interpret_student_safety(result) == []


def test_standing_on_cam3_is_flagged():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    frame = _frame("cam_3", 5.0)
    result = backend.infer("activity", frame, frame.data)
    labels = {d.label for d in result.detections}
    assert "standing" in labels
    events = interpret_student_safety(result)
    assert any(e.kind == "standing" and e.severity == "warning" for e in events)


def test_aggressive_on_cam7_is_critical():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    frame = _frame("cam_7", 12.0)
    result = backend.infer("activity", frame, frame.data)
    events = interpret_student_safety(result)
    assert any(e.kind == "aggressive" and e.severity == "critical" for e in events)
