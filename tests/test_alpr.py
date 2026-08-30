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


def test_fragment_plates_are_dropped():
    from bus_vision.types import Detection, InferenceResult

    empty = InferenceResult(model_id="vehicle", camera_id="cam_10", timestamp=0)
    plate = InferenceResult(
        model_id="plate",
        camera_id="cam_10",
        timestamp=0,
        detections=[Detection(label="plate", confidence=0.9, x1=0, y1=0, x2=10, y2=10)],
    )
    det = plate.detections[0]
    events = interpret_alpr(empty, plate, [(det, "K"), (det, "I"), (det, "BUS-104")])
    assert [e.payload["plate"] for e in events] == ["BUS-104"]
