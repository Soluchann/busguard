from __future__ import annotations

from bus_vision.config import default_config
from bus_vision.runtime import Orchestrator
from bus_vision.types import PixelFormat, UseCaseId


def test_analog_ingest_is_yuv():
    orch = Orchestrator(default_config())
    src = orch.cameras["cam_1"].source
    frame = src.read(1.0)
    assert frame is not None
    assert frame.fmt is PixelFormat.YUV420
    assert frame.data.ndim == 1
    orch.stop()


def test_orchestrator_emits_safety_and_alpr_events():
    orch = Orchestrator(default_config())
    # Standing on cam_3 at t=5, aggressive on cam_7 at t=12, ALPR readable throughout.
    for i in range(0, 140):
        orch._tick(i * 0.1)
    snap = orch.snapshot()
    orch.stop()
    kinds = {e["kind"] for e in snap["events"]}
    assert "standing" in kinds
    assert "aggressive" in kinds
    plates = {p["payload"]["plate"] for p in snap["plates"]}
    assert "BUS-104" in plates
    assert "KID-22" in plates
    assert snap["backend"] == "mock"
    assert len(snap["cameras"]) == 11


def test_stop_arm_trigger_reviews_and_flags_pass():
    orch = Orchestrator(default_config())
    orch._tick(0.0)
    orch.trigger_stop_arm("violation")
    for i in range(1, 70):
        orch._tick(i * 0.1)
    snap = orch.snapshot()
    orch.stop()
    kinds = {e["kind"] for e in snap["events"]}
    assert "stop_arm_event" in kinds
    assert "stop_arm_violation" in kinds
    assert snap["health"][UseCaseId.EDGE_REVIEWING.value]["frames"] > 0
