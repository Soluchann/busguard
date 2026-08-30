"""5x7 bitmap font used by mock ALPR scenes and the mock OCR head.

Chip OCR replaces `read_plate` in production. The font is intentionally tiny and
high-contrast so the mock path is deterministic in tests.
"""

from __future__ import annotations

import cv2
import numpy as np

# Rows are 7 bits of a 5-pixel glyph, LSB = leftmost pixel.
_GLYPHS: dict[str, tuple[int, ...]] = {
    "0": (0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110),
    "1": (0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "2": (0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111),
    "3": (0b01110, 0b10001, 0b00001, 0b00110, 0b00001, 0b10001, 0b01110),
    "4": (0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010),
    "5": (0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110),
    "6": (0b01110, 0b10000, 0b11110, 0b10001, 0b10001, 0b10001, 0b01110),
    "7": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000),
    "8": (0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110),
    "9": (0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110),
    "A": (0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "B": (0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110),
    "C": (0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110),
    "D": (0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110),
    "E": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111),
    "F": (0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000),
    "G": (0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110),
    "H": (0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001),
    "I": (0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110),
    "J": (0b00111, 0b00001, 0b00001, 0b00001, 0b00001, 0b10001, 0b01110),
    "K": (0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001),
    "L": (0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111),
    "M": (0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001),
    "N": (0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001),
    "O": (0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "P": (0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000),
    "R": (0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001),
    "S": (0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110),
    "T": (0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100),
    "U": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110),
    "V": (0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100),
    "W": (0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010),
    "X": (0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001),
    "Y": (0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100),
    "Z": (0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111),
    "-": (0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000),
    " ": (0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000),
}


SCALE = 3
GLYPH_W = 5
GLYPH_H = 7
GAP = 1


def plate_size(text: str, scale: int = SCALE) -> tuple[int, int]:
    n = len(text)
    w = (n * (GLYPH_W + GAP) - GAP) * scale
    h = GLYPH_H * scale
    return w, h


def render_text(text: str, scale: int = SCALE) -> np.ndarray:
    """White glyphs on black, uint8, shape (h, w)."""
    text = text.upper()
    w, h = plate_size(text, scale)
    img = np.zeros((h, w), dtype=np.uint8)
    x = 0
    for ch in text:
        glyph = _GLYPHS.get(ch, _GLYPHS[" "])
        for row, bits in enumerate(glyph):
            for col in range(GLYPH_W):
                if bits & (1 << (GLYPH_W - 1 - col)):
                    y0, x0 = row * scale, x + col * scale
                    img[y0 : y0 + scale, x0 : x0 + scale] = 255
        x += (GLYPH_W + GAP) * scale
    return img


def read_plate(gray: np.ndarray) -> str:
    """Decode a plate crop rendered with `render_text`."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    bw = _binarize(gray)
    scale = _estimate_scale(bw)
    if scale < 1:
        return ""
    cell_w = (GLYPH_W + GAP) * scale
    glyph_w = GLYPH_W * scale
    glyph_h = GLYPH_H * scale
    if bw.shape[0] < glyph_h or bw.shape[1] < glyph_w:
        return ""
    xs = np.where(bw.max(axis=0) > 0)[0]
    ys = np.where(bw.max(axis=1) > 0)[0]
    if len(xs) == 0 or len(ys) == 0:
        return ""
    x0, y0 = int(xs[0]), int(ys[0])
    # If the crop is taller than one glyph (padding), pin to the ink band.
    if y0 + glyph_h > bw.shape[0]:
        y0 = max(0, bw.shape[0] - glyph_h)
    chars: list[str] = []
    x = x0
    misses = 0
    while x + glyph_w <= bw.shape[1] and len(chars) < 10:
        patch = bw[y0 : y0 + glyph_h, x : x + glyph_w]
        if patch.shape != (glyph_h, glyph_w):
            break
        ch = _match_glyph(patch, scale)
        if ch is None:
            misses += 1
            if chars and misses > 1:
                break
            x += scale
            continue
        misses = 0
        chars.append(ch)
        x += cell_w
    return "".join(chars)


def _binarize(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.uint8)
    if g.size == 0:
        return g
    _, bw = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Ink should be white on black. If the frame is mostly white, invert.
    if (bw > 0).mean() > 0.5:
        bw = 255 - bw
    return bw


def _estimate_scale(bw: np.ndarray) -> int:
    rows = np.where(bw.max(axis=1) > 0)[0]
    if len(rows) == 0:
        return 1
    height = int(rows[-1] - rows[0] + 1)
    return max(1, int(round(height / GLYPH_H)))


def _render_glyph(ch: str, scale: int) -> np.ndarray:
    rendered = np.zeros((GLYPH_H * scale, GLYPH_W * scale), dtype=np.uint8)
    for row, bits in enumerate(_GLYPHS[ch]):
        for col in range(GLYPH_W):
            if bits & (1 << (GLYPH_W - 1 - col)):
                y0, x0 = row * scale, col * scale
                rendered[y0 : y0 + scale, x0 : x0 + scale] = 1
    return rendered


def _match_glyph(patch: np.ndarray, scale: int) -> str | None:
    target = (patch > 0).astype(np.uint8)
    ink = int(target.sum())
    min_ink = scale * scale * 3
    if ink < min_ink:
        return None
    best, best_iou = None, 0.0
    for ch in _GLYPHS:
        if ch == " ":
            continue
        rendered = _render_glyph(ch, scale)
        inter = int((target & rendered).sum())
        union = int((target | rendered).sum())
        if union == 0:
            continue
        iou = inter / union
        if iou > best_iou:
            best, best_iou = ch, iou
    if best is None or best_iou < 0.55:
        return None
    return best
