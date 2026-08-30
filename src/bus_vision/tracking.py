from __future__ import annotations

from dataclasses import dataclass, field

from bus_vision.types import Detection


@dataclass
class Track:
    track_id: int
    label: str
    x1: float
    y1: float
    x2: float
    y2: float
    cx: float
    cy: float
    hits: int = 1
    missed: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)


class CentroidTracker:
    def __init__(self, max_missed: int = 8, max_dist: float = 120.0) -> None:
        self.max_missed = max_missed
        self.max_dist = max_dist
        self._next = 1
        self.tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection]) -> list[Detection]:
        assigned: set[int] = set()
        for det in detections:
            cx = (det.x1 + det.x2) / 2
            cy = (det.y1 + det.y2) / 2
            best_id, best_d = None, self.max_dist
            for tid, tr in self.tracks.items():
                if tid in assigned or tr.label != det.label:
                    continue
                d = ((tr.cx - cx) ** 2 + (tr.cy - cy) ** 2) ** 0.5
                if d < best_d:
                    best_id, best_d = tid, d
            if best_id is None:
                tid = self._next
                self._next += 1
                self.tracks[tid] = Track(
                    track_id=tid,
                    label=det.label,
                    x1=det.x1,
                    y1=det.y1,
                    x2=det.x2,
                    y2=det.y2,
                    cx=cx,
                    cy=cy,
                    history=[(cx, cy)],
                )
            else:
                tid = best_id
                tr = self.tracks[tid]
                tr.x1, tr.y1, tr.x2, tr.y2 = det.x1, det.y1, det.x2, det.y2
                tr.cx, tr.cy = cx, cy
                tr.hits += 1
                tr.missed = 0
                tr.history.append((cx, cy))
                if len(tr.history) > 64:
                    tr.history = tr.history[-64:]
            assigned.add(tid)
            det.track_id = tid

        gone = []
        for tid, tr in self.tracks.items():
            if tid not in assigned:
                tr.missed += 1
                if tr.missed > self.max_missed:
                    gone.append(tid)
        for tid in gone:
            del self.tracks[tid]
        return detections
