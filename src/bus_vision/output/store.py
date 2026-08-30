from __future__ import annotations

from collections import deque
from pathlib import Path
from threading import Lock

from bus_vision.types import BusEvent


class EventStore:
    def __init__(self, path: str | None = None, maxlen: int = 500) -> None:
        self._events: deque[BusEvent] = deque(maxlen=maxlen)
        self._lock = Lock()
        self._path = Path(path) if path else None
        if self._path:
            self._path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, events: list[BusEvent]) -> None:
        if not events:
            return
        with self._lock:
            for ev in events:
                self._events.appendleft(ev)
            if self._path:
                with self._path.open("a") as f:
                    for ev in events:
                        f.write(ev.model_dump_json() + "\n")

    def recent(self, limit: int = 80, use_case: str | None = None) -> list[BusEvent]:
        with self._lock:
            items = list(self._events)
        if use_case:
            items = [e for e in items if e.use_case.value == use_case]
        return items[:limit]

    def plates(self, limit: int = 20) -> list[BusEvent]:
        with self._lock:
            items = [e for e in self._events if e.kind == "plate_read"]
        # de-dupe consecutive identical plates per camera
        out: list[BusEvent] = []
        last: dict[str, str] = {}
        for ev in items:
            plate = str(ev.payload.get("plate", ""))
            if last.get(ev.camera_id) == plate:
                continue
            last[ev.camera_id] = plate
            out.append(ev)
            if len(out) >= limit:
                break
        return out
