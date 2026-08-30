"""Synthetic bus scenes used as mock analog / file / RTSP inputs."""

from __future__ import annotations

import math

import cv2
import numpy as np

from bus_vision.inference.font import plate_size, render_text
from bus_vision.types import GestureLabel

# BGR colors the mock inference heads key off.
COLOR_SEATED = (40, 200, 40)
COLOR_STANDING = (0, 140, 255)
COLOR_AGGRESSIVE = (40, 40, 220)
COLOR_VEHICLE = (160, 90, 40)
COLOR_PLATE = (0, 220, 255)
COLOR_ROAD = (58, 58, 58)
COLOR_BUS = (36, 72, 170)


def render_interior(camera_id: str, t: float, width: int, height: int) -> np.ndarray:
    """Eight slightly different interior views. Scripted unsafe moments."""
    rng = _camera_rng(camera_id)
    frame = np.full((height, width, 3), 32, dtype=np.uint8)
    # aisle
    cv2.rectangle(frame, (width // 2 - 28, 0), (width // 2 + 28, height), (48, 48, 52), -1)
    seats = _seat_layout(width, height)
    cam_n = int(camera_id.split("_")[-1])
    for i, (x, y, w, h) in enumerate(seats):
        cv2.rectangle(frame, (x, y), (x + w, y + h), (90, 55, 30), -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (20, 20, 24), 2)
        gesture = _gesture_for(cam_n, i, t)
        cx, cy = x + w // 2, y + h // 2
        _draw_student(frame, cx, cy, gesture, rng)

    cv2.putText(
        frame,
        f"{camera_id.upper()}  INTERIOR  t={t:5.1f}s",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    return frame


def render_stop_arm(
    t: float,
    width: int,
    height: int,
    *,
    violation: bool = True,
    stop_arm_out: bool = True,
) -> np.ndarray:
    """720p exterior. A vehicle either passes the stop-arm plane or stops short."""
    frame = np.full((height, width, 3), COLOR_ROAD, dtype=np.uint8)
    # lane lines
    for x in range(0, width, 50):
        cv2.rectangle(frame, (x, height // 2 - 4), (x + 28, height // 2 + 4), (0, 200, 220), -1)
    # bus on the left
    bus = (40, height // 2 - 90, 260, 180)
    cv2.rectangle(
        frame,
        (bus[0], bus[1]),
        (bus[0] + bus[2], bus[1] + bus[3]),
        COLOR_BUS,
        -1,
    )
    cv2.rectangle(frame, (bus[0] + 20, bus[1] + 20), (bus[0] + 90, bus[1] + 80), (180, 220, 240), -1)
    # stop-arm plane
    arm_x = bus[0] + bus[2] + 10
    if stop_arm_out:
        cv2.line(frame, (arm_x, bus[1] + 20), (arm_x, bus[1] + bus[3] - 20), (0, 0, 220), 6)
        cv2.rectangle(frame, (arm_x, bus[1] + 40), (arm_x + 70, bus[1] + 100), (0, 0, 200), -1)
        cv2.putText(frame, "STOP", (arm_x + 8, bus[1] + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # vehicle motion
    duration = 6.0
    phase = min(1.0, max(0.0, t / duration))
    if violation:
        vx = int(width - 80 - phase * (width - 40))
    else:
        # approach then stop before the arm
        stop_at = 0.55
        p = min(phase / stop_at, 1.0)
        vx = int(width - 80 - p * (width - arm_x - 280))
    vy = height // 2 - 40
    vw, vh = 180, 80
    cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), COLOR_VEHICLE, -1)
    cv2.rectangle(frame, (vx + 20, vy + 12), (vx + 70, vy + 40), (210, 230, 240), -1)
    cv2.circle(frame, (vx + 30, vy + vh), 14, (20, 20, 20), -1)
    cv2.circle(frame, (vx + vw - 30, vy + vh), 14, (20, 20, 20), -1)

    cv2.putText(
        frame,
        f"CAM_9  STOP-ARM  {'VIOLATION RUN' if violation else 'CLEAN RUN'}  t={t:4.1f}s",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return frame


def render_alpr(
    camera_id: str,
    t: float,
    width: int,
    height: int,
    plate: str,
) -> np.ndarray:
    frame = np.full((height, width, 3), COLOR_ROAD, dtype=np.uint8)
    for x in range(0, width, 60):
        cv2.rectangle(frame, (x, height // 2 + 40), (x + 32, height // 2 + 48), (0, 190, 210), -1)

    # car slides across
    period = 8.0
    phase = (t % period) / period
    cam_n = int(camera_id.split("_")[-1])
    direction = 1 if cam_n % 2 == 0 else -1
    if direction == 1:
        vx = int(-220 + phase * (width + 400))
    else:
        vx = int(width + 40 - phase * (width + 400))
    vy = height // 2 - 50
    vw, vh = 260, 110
    cv2.rectangle(frame, (vx, vy), (vx + vw, vy + vh), COLOR_VEHICLE, -1)
    cv2.rectangle(frame, (vx + 30, vy + 16), (vx + 110, vy + 58), (210, 230, 240), -1)

    pw, ph = plate_size(plate)
    pad = 8
    px = vx + vw // 2 - (pw + pad * 2) // 2
    py = vy + vh - ph - pad * 2 - 8
    cv2.rectangle(frame, (px, py), (px + pw + pad * 2, py + ph + pad * 2), COLOR_PLATE, -1)
    glyph = render_text(plate)
    # black glyphs on yellow
    plate_bgr = np.zeros((ph, pw, 3), dtype=np.uint8)
    plate_bgr[:] = (0, 0, 0)
    on = glyph > 0
    plate_bgr[on] = (20, 20, 20)
    # yellow already painted; stamp black glyphs
    roi = frame[py + pad : py + pad + ph, px + pad : px + pad + pw]
    if roi.shape[0] == ph and roi.shape[1] == pw:
        roi[:] = COLOR_PLATE
        roi[on] = (10, 10, 10)

    cv2.putText(
        frame,
        f"{camera_id.upper()}  ALPR  t={t:5.1f}s",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )
    return frame


def _seat_layout(width: int, height: int) -> list[tuple[int, int, int, int]]:
    seats: list[tuple[int, int, int, int]] = []
    sw, sh = 88, 70
    for row in range(3):
        y = 50 + row * (sh + 18)
        seats.append((40, y, sw, sh))
        seats.append((40 + sw + 16, y, sw, sh))
        seats.append((width - 40 - sw * 2 - 16, y, sw, sh))
        seats.append((width - 40 - sw, y, sw, sh))
    return seats[:8]


def _gesture_for(cam_n: int, seat_i: int, t: float) -> GestureLabel:
    """Scripted moments so tests and the dashboard stay deterministic."""
    cycle = t % 20.0
    # cam_3 seat 2 stands between 4–8s
    if cam_n == 3 and seat_i == 2 and 4.0 <= cycle < 8.0:
        return GestureLabel.STANDING
    # cam_7 seats 0 and 1 "fight" between 10–14s
    if cam_n == 7 and seat_i in (0, 1) and 10.0 <= cycle < 14.0:
        return GestureLabel.AGGRESSIVE
    return GestureLabel.SEATED


def _draw_student(
    frame: np.ndarray,
    cx: int,
    cy: int,
    gesture: GestureLabel,
    rng: np.random.Generator,
) -> None:
    jitter_x = int(rng.integers(-2, 3))
    jitter_y = int(rng.integers(-1, 2))
    cx += jitter_x
    cy += jitter_y
    if gesture is GestureLabel.SEATED:
        cv2.circle(frame, (cx, cy + 6), 16, COLOR_SEATED, -1)
        cv2.circle(frame, (cx, cy - 10), 9, (40, 170, 40), -1)
    elif gesture is GestureLabel.STANDING:
        cv2.rectangle(frame, (cx - 12, cy - 28), (cx + 12, cy + 22), COLOR_STANDING, -1)
        cv2.circle(frame, (cx, cy - 36), 9, (0, 110, 230), -1)
    else:
        cv2.circle(frame, (cx - 10, cy), 14, COLOR_AGGRESSIVE, -1)
        cv2.circle(frame, (cx + 12, cy + 4), 14, COLOR_AGGRESSIVE, -1)


def _camera_rng(camera_id: str) -> np.random.Generator:
    seed = sum(ord(c) for c in camera_id) & 0xFFFF
    return np.random.default_rng(seed)


def alpr_plate_for(camera_id: str) -> str:
    return "BUS-104" if camera_id.endswith("10") else "KID-22"
