from __future__ import annotations

from bus_vision.config import default_config
from bus_vision.inference.mock_hailo import MockHailoBackend
from bus_vision.ingest.scenes import alpr_plate_for, render_alpr
from bus_vision.types import Frame, PixelFormat
from bus_vision.usecases.alpr import interpret_alpr, read_plates_from_frame


def test_alpr_reads_bus_104_from_mock_rtsp_frame():
    cfg = default_config()
    backend = MockHailoBackend(cfg)
    plate = alpr_plate_for("cam_10")
    bgr = render_alpr("cam_10", 4.0, 1280, 720, plate)
    frame = Frame("cam_10", 4.0, 1280, 720, PixelFormat.BGR, bgr)
    vehicles = backend.infer("vehicle", frame, frame.data)
    plates = backend.infer("plate", frame, frame.data)
    assert plates.detections, "expected a plate box"
    reads = read_plates_from_frame(backend, frame, plates)
    texts = [text for _, text in reads]
    assert plate in texts
    events = interpret_alpr(vehicles, plates, reads)
    assert events[0].payload["plate"] == plate
