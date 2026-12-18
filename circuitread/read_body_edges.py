"""Extract candidate IC pin-number fields using geometry on a single intensity channel.

The coordinates are tentative. OCR supplies the printed strings. No reference file,
KiCad symbol library, prior netlist or diagram-specific identifier is consumed.
"""
from collections import defaultdict
import re

import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(1)


def monochrome(image):
    gray = np.asarray(image.convert("L"))
    if np.median(gray[::8, ::8]) < 128:
        gray = 255 - gray
    return gray


def body_candidates(ink):
    height, width = ink.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        (~ink).astype(np.uint8), connectivity=4)
    del labels
    for x, y, w, h, area in stats[1:].tolist():
        if min(w, h) < 20 or not 100 <= max(w, h) < .6 * max(height, width) or area < w*h*.42:
            continue
        u, v = x+w, y+h
        if min(x, y, width-u, height-v) < 24:
            continue
        perimeter = (ink[y-1, x:u], ink[v, x:u], ink[y:v, x-1], ink[y:v, u])
        if min(np.mean(side) for side in perimeter) < .72:
            continue
        yield x, y, u, v


def strokes(gray, box, side):
    """Project ink across one edge. Each short, uninterrupted stem is a query."""
    x, y, u, v = box
    vertical = side in ("top", "bottom")
    if vertical:
        gray = gray.T
        x, y, u, v = y, x, v, u
    sign = -1 if side in ("left", "top") else 1
    start = x if sign < 0 else u-1
    span = min(206, start+1 if sign < 0 else gray.shape[1]-start)
    outer = gray[y:v, start+sign*np.arange(span)]
    rows = np.flatnonzero((outer[:, 4:19] < 185).mean(axis=1) > .92)
    if not len(rows):
        return []
    result = []
    for line in np.split(rows, np.flatnonzero(np.diff(rows) > 2)+1):
        if len(line) > 9:
            continue
        profile = outer[line].min(axis=0).astype(float)
        # A transition in intensity often marks a connection to a wire. On a
        # binary page the line may be continuous, so keep the estimate tentative.
        baseline = np.median(profile[5:15])
        changed = (np.abs(profile - baseline) >= 18) | (profile >= 185)
        transitions = np.flatnonzero(changed[13:-1] & changed[14:])
        distance = int(transitions[0]) + 13 if len(transitions) else None
        row = y + round(float(line.mean()))
        result.append(dict(side=side, origin=start, row=row, direction=sign, length=distance))
    return result


def strip_field(gray, stem):
    """Keep the short line of text immediately above a horizontal stem."""
    vertical = stem["side"] in ("top", "bottom")
    start, row, sign = stem["origin"], stem["row"], stem["direction"]
    if vertical:
        gray = gray.T
    width = min(stem["length"] or 100, 172)
    distances = np.arange(6, width-5)
    cols = start + sign * distances
    cols = cols[(cols >= 0) & (cols < gray.shape[1])]
    if len(cols) < 4:
        return
    x, u = int(cols.min()), int(cols.max()) + 1
    upper = max(0, row-36)
    sample = gray[upper:row-2, x:u]
    ink = sample < 182
    ink[:, ink.mean(0) > .88] = False
    ink[ink.mean(1) > .92] = False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    letters = (stats[:, 3] >= 5) & (stats[:, 3] <= 30)
    letters[0] = False
    ink = letters[labels]
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        return
    lines = np.split(rows, np.flatnonzero(np.diff(rows) > 2)+1)
    lines = [line for line in lines if 6 <= len(line) <= 30]
    if not lines:
        return
    visible = lines[-1]
    lefts = np.flatnonzero(ink[visible].any(axis=0))
    words = np.split(lefts, np.flatnonzero(np.diff(lefts) > 10)+1)
    words = [word for word in words if 2 <= len(word) <= 100]
    if not words:
        return
    center = start + sign * width / 2 if stem["length"] else start
    text = min(words, key=lambda word: abs(x + (word[0]+word[-1])*0.5 - center))
    lo, hi = x + int(text[0]), x + int(text[-1])
    middle = (lo+hi)/2
    distance = stem["length"]
    if distance is None or distance > 2.0 * abs(middle-start)+14:
        distance = round(2.0 * abs(middle-start))
    if not (13 <= distance <= 185):
        return
    top, bottom = upper+int(visible[0]), upper+int(visible[-1])
    crop = gray[max(0, top-2):min(row-1, bottom+3), max(0, lo-2):hi+3]
    xy = [start + sign*(distance-2), row]
    if vertical:
        crop = crop[:, ::-1]
        xy = xy[::-1]
    field = [top, lo, bottom, hi] if vertical else [lo, top, hi, bottom]
    return dict(xy=xy, field=field), Image.fromarray(crop).convert("RGB")

def captions(ink, bodies):
    """Group compact glyphs into potential reference labels near the bodies."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink.astype(np.uint8), connectivity=8)
    del labels
    glyphs = np.zeros_like(ink, dtype=np.uint8)
    for x, y, w, h, area in stats[1:].tolist():
        if not (7 <= h <= 44 and 1 <= w <= 50 and area >= 8):
            continue
        for a, b, c, d in bodies:
            if a-118 <= x <= c+118 and (b-265 <= y <= b or d <= y <= d+105):
                glyphs[y:y+h, x:x+w] = 1
                break
    joined = cv2.dilate(glyphs, np.ones((3, 9), dtype=np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    del labels
    for x, y, w, h, area in stats[1:].tolist():
        if 20 <= w <= 164 and 11 <= h <= 47 and w >= h*.9:
            yield [x+2, y-1, x+w-2, y+h+1]


def candidates(image):
    gray = monochrome(image)
    ink = gray < 185
    bodies, queries = [], []
    for box in body_candidates(ink):
        sides = {name: strokes(gray, box, name) for name in ("left", "right", "top", "bottom")}
        counts = [len(items) for items in sides.values()]
        if sum(counts) < 7 or max(counts) < 4:
            continue
        fields = []
        for side, items in sides.items():
            for stem in items:
                result = strip_field(gray, stem)
                if result is None:
                    continue
                point, patch = result
                fields.append((dict(body=len(bodies), side=side, **point), patch))
        if len(fields) >= 4:
            bodies.append(box)
            queries.extend(fields)
    titles = list(captions(ink, bodies)) if bodies else []
    page = Image.fromarray(gray).convert("RGB")
    return bodies, queries, [(box, page.crop(box)) for box in titles]


def assign_bodies(bodies, headings):
    result = []
    for index, (x, y, u, v) in enumerate(bodies):
        nearby = []
        mid = (x+u)/2
        for (a, b, c, d), ref in headings:
            if not ref or not re.fullmatch(r"[A-Z]{1,5}[0-9]{1,5}[A-Z]?", ref):
                continue
            offset = min(abs((a+c)/2-mid), abs(a-x)+16, abs(c-u)+16)
            if offset > 115:
                continue
            if -5 <= y-d <= 260:
                nearby.append((offset * 1.45 + abs(y-d), ref))
            if -5 <= b-v <= 100:
                nearby.append((offset * 1.65 + abs(b-v) + 68, ref))
        if nearby:
            result.append(min(nearby)[1])
        else:
            previous = [(y-q, result[j]) for j, (a, b, c, q) in enumerate(bodies[:index])
                        if result[j] and abs(x-a)+abs(u-c) < 12 and 0 < y-q < 180]
            result.append(min(previous)[1] if previous else None)
    return result

def review(model, image):
    """Read only visible strings, preserving ambiguous and unassigned fields."""
    import torch
    from review_pin_fields import recognize, string

    boxes, fields, titles = candidates(image)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        answers = recognize(model, [crop for _, crop in fields + titles])
    decoded = [string(answer) for answer in answers]
    headings = [(box, ref) for (box, _), ref in zip(titles, decoded[len(fields):], strict=True)]
    names = assign_bodies(boxes, headings)
    observations = []
    assignments = defaultdict(list)
    for (geometry, _), number in zip(fields, decoded[:len(fields)], strict=True):
        ref = names[geometry["body"]]
        observations.append(dict(**geometry, reference=ref, pin=number))
        if ref and number and re.fullmatch(r"[a-zA-Z0-9+_./-]{1,10}", number):
            assignments[ref, number].append(observations[-1])
    unique, conflicts = [], []
    for matches in assignments.values():
        if len(matches) == 1:
            unique += matches
        else:
            conflicts += matches
    return dict(
        method="Grayscale IC body and stem detection with independent CircuitRead field recognition",
        units="pixels from top-left of provided image", manual_review_required=True,
        automatic_import_allowed=False, bodies=[dict(box=box, reference=ref)
                                               for box, ref in zip(boxes, names, strict=True)],
        headings=headings, observations=observations, unique=unique, conflicts=conflicts,
        unassigned=len(fields)-len(unique)-len(conflicts),
    )

