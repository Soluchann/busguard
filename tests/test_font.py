from __future__ import annotations

from bus_vision.inference.font import read_plate, render_text


def test_bitmap_font_roundtrip():
    for text in ("BUS-104", "KID-22", "ABC123", "STOP"):
        glyph = render_text(text)
        assert read_plate(glyph) == text


def test_ocr_on_yellow_plate_crop():
    import numpy as np

    from bus_vision.inference.font import plate_size

    text = "KID-22"
    glyph = render_text(text)
    h, w = glyph.shape
    pad = 6
    plate = np.zeros((h + pad * 2, w + pad * 2, 3), dtype=np.uint8)
    plate[:] = (0, 220, 255)
    on = glyph > 0
    plate[pad : pad + h, pad : pad + w][on] = (10, 10, 10)
    assert read_plate(plate) == text
    assert plate_size(text) == (w, h)
