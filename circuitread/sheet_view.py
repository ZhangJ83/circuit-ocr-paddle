"""Derive a single enlarged schematic view from the input pixels alone."""
import numpy as np
from PIL import Image


def sheet_box(image, margin=.065):
    """Locate colored KiCad drawing content, leaving unfamiliar palettes untouched."""
    width, height = image.size
    full = (0, 0, width, height)
    if min(width, height) < 384:
        return full
    thumb = image.resize((width // 4, height // 4), Image.Resampling.BOX).convert("RGB")
    r, g, b = np.moveaxis(np.asarray(thumb, dtype=np.int16), -1, 0)
    # Red ink also draws the page frame and title block. Locate wires, labels
    # and symbol bodies independently from those administrative marks.
    wires = (g - r > 22) & (g - b > 22)
    labels = (g - r > 24) & (b - r > 24) & (abs(g - b) < 40)
    bodies = (r - b > 20) & (g - b > 20) & (abs(r - g) < 32)
    red = (r - g > 20) & (r - b > 20)
    if wires.sum() < 12 or red.sum() < 24:
        return full
    y, x = np.where(wires | labels | bodies)
    l = max(0, int((x.min() / thumb.width - margin) * width))
    t = max(0, int((y.min() / thumb.height - margin) * height))
    right = min(width, int(((x.max() + 1) / thumb.width + margin) * width) + 1)
    bottom = min(height, int(((y.max() + 1) / thumb.height + margin) * height) + 1)
    if (right - l) * (bottom - t) >= .9 * width * height:
        return full
    return l, t, right, bottom
