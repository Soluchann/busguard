from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from bus_vision.config import AppConfig, CameraConfig
from bus_vision.inference.backend import InferenceBackend, build_backend
from bus_vision.ingest.sources import (
    FrameSource,
    GeneratedFileSource,
    RingBuffer,
    open_source,
)
from bus_vision.overlay import annotate
from bus_vision.output.store import EventStore
from bus_vision.process.transform import encode_jpeg, thumbnail, to_model_tensor
from bus_vision.process.yuv import frame_to_bgr
from bus_vision.types import (
    BusEvent,
    CameraStatus,
    Detection,
    Frame,
    PipelineHealth,
    UseCaseId,
)
from bus_vision.usecases.alpr import interpret_alpr, read_plates_from_frame
from bus_vision.usecases.edge_reviewing import EdgeReviewer
from bus_vision.usecases.student_safety import interpret_student_safety


@dataclass
class CameraRuntime:
    cfg: CameraConfig
    source: FrameSource
    status: CameraStatus
    jpeg: bytes = b""
    detections: list[Detection] = field(default_factory=list)
    ring: RingBuffer | None = None


class Orchestrator:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.backend: InferenceBackend = build_backend(cfg)
        self.store = EventStore(cfg.runtime.event_log)
        self.reviewer = EdgeReviewer()
        self.cameras: dict[str, CameraRuntime] = {}
        self.health: dict[UseCaseId, PipelineHealth] = {
            uc: PipelineHealth(use_case=uc, backend=self.backend.name) for uc in UseCaseId
        }
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = time.monotonic()
        self._last_emit: dict[tuple, float] = {}
        self.stop_arm_active = False
        self.stop_arm_until = 0.0
        self.last_stop_arm_at = 0.0
        self.last_stop_arm_scenario = ""
        self.started_at = time.time()

        for cam in cfg.cameras:
            src = open_source(cam)
            rt = CameraRuntime(
                cfg=cam,
                source=src,
                status=CameraStatus(
                    id=cam.id,
                    use_case=cam.use_case,
                    ingest=cam.ingest,
                    mock=cam.mock,
                    width=cam.width,
                    height=cam.height,
                    fps=cam.fps,
                ),
            )
            if cam.use_case is UseCaseId.EDGE_REVIEWING:
                rt.ring = RingBuffer(cfg.runtime.ring_seconds, cam.fps)
            self.cameras[cam.id] = rt

    # --- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="bus-vision", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        for rt in self.cameras.values():
            rt.source.close()
        self.backend.close()

    def now(self) -> float:
        return time.monotonic() - self._t0

    # --- stop-arm ----------------------------------------------------------

    def trigger_stop_arm(self, scenario: str = "violation") -> dict:
        t = self.now()
        cam = self.cameras["cam_9"]
        violation = scenario != "clean"
        if isinstance(cam.source, GeneratedFileSource):
            cam.source.rewind(t, violation=violation)
        self.reviewer.start(t)
        self.stop_arm_active = True
        self.stop_arm_until = t + self.cfg.runtime.stop_arm_review_seconds
        self.last_stop_arm_at = time.time()
        self.last_stop_arm_scenario = scenario
        ev = BusEvent(
            id=f"stoparm-{int(t * 1000)}",
            use_case=UseCaseId.EDGE_REVIEWING,
            kind="stop_arm_event",
            camera_id="cam_9",
            timestamp=t,
            severity="warning",
            message=f"stop-arm deployed ({scenario})",
            payload={"scenario": scenario},
        )
        self.store.add([ev])
        return {"ok": True, "scenario": scenario, "until": self.stop_arm_until}

    # --- main loop ---------------------------------------------------------

    def _loop(self) -> None:
        period = 1.0 / max(1.0, self.cfg.runtime.tick_hz)
        while not self._stop.is_set():
            t_loop = time.perf_counter()
            t = self.now()
            try:
                self._tick(t)
            except Exception as exc:  # keep the box alive; surface on dashboard
                for rt in self.cameras.values():
                    rt.status.ok = False
                    rt.status.detail = str(exc)
            elapsed = time.perf_counter() - t_loop
            self._stop.wait(max(0.0, period - elapsed))

    def _tick(self, t: float) -> None:
        for cam_id, rt in self.cameras.items():
            if rt.cfg.use_case is UseCaseId.EDGE_REVIEWING and not self.stop_arm_active:
                # Keep a live preview + ring buffer without running the NPU head.
                frame = rt.source.read(t)
                if frame is None:
                    continue
                bgr = frame_to_bgr(frame)
                if rt.ring:
                    rt.ring.push(t, bgr)
                self._publish(rt, bgr, [], t)
                continue
            frame = rt.source.read(t)
            if frame is None:
                rt.status.ok = False
                rt.status.detail = "no frame"
                continue
            rt.status.ok = True
            rt.status.detail = ""
            if rt.cfg.use_case is UseCaseId.STUDENT_SAFETY:
                self._tick_safety(rt, frame, t)
            elif rt.cfg.use_case is UseCaseId.EDGE_REVIEWING:
                self._tick_review(rt, frame, t)
            elif rt.cfg.use_case is UseCaseId.ALPR:
                self._tick_alpr(rt, frame, t)

        if self.stop_arm_active and t >= self.stop_arm_until:
            self.stop_arm_active = False
            self.reviewer.stop()

    def _infer(self, model_id: str, frame: Frame):
        spec = self.backend.spec(model_id)
        t0 = time.perf_counter()
        tensor = to_model_tensor(frame, spec.width, spec.height, spec.format)
        process_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        result = self.backend.infer(model_id, frame, tensor)
        infer_ms = (time.perf_counter() - t1) * 1000
        return result, process_ms, infer_ms

    def _tick_safety(self, rt: CameraRuntime, frame: Frame, t: float) -> None:
        result, process_ms, infer_ms = self._infer("activity", frame)
        events = self._debounce(interpret_student_safety(result), cooldown=2.5)
        self.store.add(events)
        bgr = frame_to_bgr(frame)
        vis = annotate(bgr, result.detections)
        self._publish(rt, vis, result.detections, t)
        self._note(UseCaseId.STUDENT_SAFETY, process_ms, infer_ms, events)

    def _tick_review(self, rt: CameraRuntime, frame: Frame, t: float) -> None:
        result, process_ms, infer_ms = self._infer("vehicle", frame)
        events = self._debounce(self.reviewer.interpret(result), cooldown=0.4)
        self.store.add(events)
        bgr = frame_to_bgr(frame)
        vis = annotate(bgr, result.detections, title="STOP-ARM REVIEW")
        self._publish(rt, vis, result.detections, t)
        self._note(UseCaseId.EDGE_REVIEWING, process_ms, infer_ms, events)

    def _tick_alpr(self, rt: CameraRuntime, frame: Frame, t: float) -> None:
        vehicles, p1, i1 = self._infer("vehicle", frame)
        plates, p2, i2 = self._infer("plate", frame)
        reads = read_plates_from_frame(self.backend, frame, plates)
        events = self._debounce(interpret_alpr(vehicles, plates, reads), cooldown=3.0)
        self.store.add(events)
        bgr = frame_to_bgr(frame)
        vis = annotate(bgr, vehicles.detections + plates.detections)
        self._publish(rt, vis, vehicles.detections + plates.detections, t)
        self._note(UseCaseId.ALPR, p1 + p2, i1 + i2, events)

    def _publish(
        self,
        rt: CameraRuntime,
        bgr: np.ndarray,
        detections: list[Detection],
        t: float,
    ) -> None:
        thumb = thumbnail(bgr, self.cfg.runtime.thumbnail_width)
        jpeg = encode_jpeg(thumb, self.cfg.runtime.jpeg_quality)
        with self._lock:
            rt.jpeg = jpeg
            rt.detections = detections
            rt.status.last_timestamp = t
            rt.status.frames += 1

    def _note(
        self,
        use_case: UseCaseId,
        process_ms: float,
        infer_ms: float,
        events: list[BusEvent],
    ) -> None:
        h = self.health[use_case]
        h.process_ms = h.process_ms * 0.8 + process_ms * 0.2
        h.infer_ms = h.infer_ms * 0.8 + infer_ms * 0.2
        h.frames += 1
        h.events += len(events)
        h.backend = self.backend.name

    def _debounce(self, events: list[BusEvent], cooldown: float) -> list[BusEvent]:
        kept: list[BusEvent] = []
        for ev in events:
            key = (ev.use_case, ev.camera_id, ev.kind, str(ev.payload.get("plate", "")))
            last = self._last_emit.get(key, -1e9)
            if ev.timestamp - last < cooldown:
                continue
            self._last_emit[key] = ev.timestamp
            kept.append(ev)
        return kept

    # --- snapshot for the API ---------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            cameras = [rt.status.model_dump() for rt in self.cameras.values()]
        return {
            "bus_id": self.cfg.bus_id,
            "backend": self.backend.name,
            "uptime_s": time.time() - self.started_at,
            "now": self.now(),
            "stop_arm": {
                "active": self.stop_arm_active,
                "until": self.stop_arm_until,
                "last_at": self.last_stop_arm_at,
                "scenario": self.last_stop_arm_scenario,
                "violations": len(self.reviewer.violators),
            },
            "cameras": cameras,
            "health": {k.value: v.model_dump() for k, v in self.health.items()},
            "events": [e.model_dump() for e in self.store.recent(60)],
            "plates": [e.model_dump() for e in self.store.plates(12)],
        }

    def jpeg_for(self, camera_id: str) -> bytes | None:
        rt = self.cameras.get(camera_id)
        if rt is None:
            return None
        with self._lock:
            return rt.jpeg or None
