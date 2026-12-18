"""Review pin fields in color KiCad exports. Output is separate from the netlist."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label as connected, map_coordinates, maximum_filter
import torch

from detail_tiles import grid_boxes, read, settings
from fast_decode import fast_batch
from model import sized
from predict import save
from read_trained import digest, load
from thermal import pause_if_hot


MINIMUM_SUPPORT = .15
LENGTH = 640
STRIDE = 512
WIDTH = 224
THICKNESS = 12
MAX_GAP = 152
MIN_PINS = 4
PROMPT = "Read this field as a JSON string."


def suppress(points, radius=16):
    kept = []
    buckets = defaultdict(list)
    for point in sorted(points, reverse=True):
        _, x, y = point
        i, j = int(x / radius), int(y / radius)
        if any(math.hypot(u - x, v - y) <= radius
               for a in range(i-1, i+2) for b in range(j-1, j+2)
               for u, v in buckets.get((a, b), ())):
            continue
        buckets[i, j].append((x, y))
        kept.append(point)
    return kept


def peaks(fine, coarse, box, size, *, nearby=False):
    """Project original fine cells to source coordinates before any page resampling."""
    if fine.shape != (280, 280) or coarse.shape != (70, 70):
        raise ValueError("Unexpected feature grid")
    maxima = maximum_filter(fine, size=3, mode="constant")
    ys, xs = np.nonzero((maxima == fine) & (fine >= .5))
    center = np.array([ys, xs], dtype=np.float32) + .5
    support = maximum_filter(coarse, size=3, mode="constant") if nearby else coarse
    score = map_coordinates(support, center / 4 - .5, order=1, mode="nearest", prefilter=False)
    left, top, right, bottom = box
    for i in np.flatnonzero(score >= MINIMUM_SUPPORT):
        u = left + float(center[1, i]) * ((right - left) / 280)
        v = top + float(center[0, i]) * ((bottom - top) / 280)
        if 0 <= u < size[0] and 0 <= v < size[1]:
            yield [float(fine[ys[i], xs[i]]), u, v]


def axes(points, minimum=MIN_PINS):
    """Group nearly collinear peaks into rows, allowing horizontal or vertical layouts."""
    points = np.array(points, dtype=float).reshape(-1, 2)
    candidates = {}
    for axis in (0, 1):
        along, across = points[:, axis], points[:, 1-axis]
        for low in np.unique(across):
            ids = np.flatnonzero((across >= low) & (across <= low+THICKNESS))
            if len(ids) < minimum:
                continue
            ids = ids[np.argsort(along[ids])]
            cuts = np.flatnonzero(np.diff(along[ids]) > MAX_GAP) + 1
            for band in np.split(ids, cuts):
                if len(band) < minimum:
                    continue
                # Collapse duplicate detections along the thickness of the row.
                keep = []
                for index in band:
                    if not keep or along[index] - along[keep[-1]] >= 9:
                        keep.append(int(index))
                if len(keep) < minimum:
                    continue
                deviation = float(np.std(across[keep]))
                center = float(np.median(across[keep]))
                candidates[axis, tuple(keep)] = (deviation, center)
    result = []
    used = set()
    for (axis, indices), (deviation, center) in sorted(
            candidates.items(), key=lambda item: (-len(item[0][1]), item[1][0], item[0])):
        if len(set(indices) - used) < minimum:
            continue
        used.update(indices)
        lo, hi = (points[j, axis] for j in (indices[0], indices[-1]))
        start = round((lo + hi - LENGTH) / 2) if hi - lo <= STRIDE else round(lo - 64)
        while start <= hi:
            inside = [index for index in indices if start <= points[index, axis] < start+LENGTH]
            if inside:
                left = round(center) - WIDTH//2
                box = [start, left, start+LENGTH, left+WIDTH]
                if axis:
                    box = [box[1], box[0], box[3], box[2]]
                result.append(dict(axis=axis, box=box, hits=inside, row_size=len(indices)))
            if start + LENGTH - 64 >= hi:
                break
            start += STRIDE
    return result


def field(image, peak, axis):
    px, py = map(round, peak)
    tile = image.crop((px-96, py-96, px+97, py+97))
    if not axis:
        tile = tile.transpose(Image.Transpose.ROTATE_270)
    pixels = np.asarray(tile, dtype=np.int16)
    threshold = pixels[:, :, 0] - np.maximum(pixels[:, :, 1], pixels[:, :, 2])
    ink = threshold > 60
    # Locate the stroke that goes from an electrical contact into a symbol.
    candidates = []
    for sign in (-1, 1):
        columns = 96 + sign * np.arange(0, 90)
        for y in range(89, 104):
            trace = ink[y, columns]
            start = next((j for j in range(15) if trace[j]), None)
            if start is None:
                continue
            stop = next((j for j in range(start+1, len(trace)) if not trace[j]), len(trace))
            width = stop-start
            if width < 13:
                continue
            candidates.append((width - abs(y-96) - .5*start, y, sign, start, min(stop, start+75)))
    if not candidates:
        return None
    _, y, sign, start, stop = max(candidates)
    # The pin number sits immediately above the stroke and outside the body.
    while y > 82 and ink[y-1, 96 + sign*(start+6)]:
        y -= 1
    lo, hi = sorted((96 + sign*start, 96 + sign*(stop-1)))
    patch = ink[y-23:y, lo:hi+1]
    text = patch.copy()
    text[:, text.sum(0) >= 19] = False
    active_rows = np.flatnonzero(text.any(1))
    if not len(active_rows):
        return None
    rows = np.split(active_rows, np.flatnonzero(np.diff(active_rows) > 2)+1)
    spans = [part for part in rows if len(part) >= 6]
    if not spans:
        return None
    upper, lower = spans[-1][0], spans[-1][-1]
    cols = np.flatnonzero(text[upper:lower+1].any(0))
    if len(cols) < 2:
        return None
    return tile.crop((int(lo+cols[0]-2), int(y-23+upper-2), int(lo+cols[-1]+3),
                      min(y, int(y-23+lower+3))))


def regions(image, points):
    # This is specific to the colored KiCad export used for the development
    # images. Values, names and pin numbers are decoded by the model.
    r, g, b = np.asarray(image, dtype=np.int16).transpose(2, 0, 1)
    mask = (np.minimum(g, b) - r > 40) & (np.abs(g-b) < 25)
    letters = connected(maximum_filter(mask[::2, ::2], size=(3, 5)))[0]
    boxes = []
    for y, x in find_objects(letters):
        left, top, right, bottom = x.start*2, y.start*2, x.stop*2, y.stop*2
        w, h = right-left, bottom-top
        if not 14 <= w <= 155 or not 12 <= h <= 45 or w < h*.8:
            continue
        if not any(left-330 < px < right+330 and top-240 < py < bottom+680 for px, py in points):
            continue
        ink_y, ink_x = np.nonzero(mask[top:bottom, left:right])
        if len(ink_x):
            boxes.append([int(left+ink_x.min()-2), int(top+ink_y.min()-2),
                          int(left+ink_x.max()+3), int(top+ink_y.max()+3)])
    fill = connected((r > 248) & (g > 248) & (b < 204))[0]
    bodies = []
    for y, x in find_objects(fill):
        w, h = x.stop - x.start, y.stop - y.start
        if max(w, h) >= 110 and min(w, h) >= 24:
            bodies.append([x.start, y.start, x.stop, y.stop])
    return boxes, bodies


def string(answer):
    if answer["stopped"] != "end":
        return None
    try:
        text = json.loads(answer["raw"])
    except (ValueError, RecursionError):
        return None
    if isinstance(text, str) and text:
        return text
    return None


def labelled_bodies(objects):
    headings = []
    for record in objects["headings"]:
        ref = string(record["answer"])
        if ref and re.fullmatch(r"[A-Za-z]{1,6}[0-9]+[A-Za-z]?", ref):
            x, y, u, v = record["box"]
            headings.append(((x+u)/2, (y+v)/2, ref))
    result = []
    for box in sorted(objects["bodies"], key=lambda p: p[1]):
        x, y, u, v = box
        mid = (x+u)/2
        choices = []
        for a, b, ref in headings:
            dy = y-b
            dx = min(abs(mid-a), abs(x-a)+14, abs(u-a)+14)
            if -10 <= dy <= 240 and dx <= 110:
                choices.append((1.6 * dx + abs(dy), ref))
        if choices:
            name = min(choices)[1]
        else:
            # Sections of a multi-row connector often share the same heading.
            prior = [(y-t, ref) for (p, q, s, t), ref in result if abs(p-x)+abs(s-u) <= 12 and 0 < y-t < 180]
            name = min(prior)[1] if prior else None
        if name:
            result.append([box, name])
    return result


def associate(point, axis, boxes):
    col, row = point if axis else point[::-1]
    candidates = []
    for box, ref in boxes:
        x, y, u, v = box if axis else (box[1], box[0], box[3], box[2])
        distance = max(x-col, col-u)
        along = max(y-row, row-v, 0)
        if 5 <= distance <= 125 and along <= 135:
            candidates.append((abs(distance-45)+2*along, ref))
    return min(candidates)[1] if candidates else None


def terminal_crops(page, folder, checkpoint, key):
    candidates = []
    for index, box in enumerate(grid_boxes(page)):
        row = read(folder / f"{index:03d}.json")
        if (row["id"] != key or row["index"] != index or row["box"] != box
                or row["weights"] != checkpoint or row["size"] != list(page.size)):
            raise ValueError("Mismatched tile or checkpoint")
        with np.load(folder / f"{index:03d}.npz", allow_pickle=False) as data:
            fine = data["fine"][0].astype(np.float32)
            coarse = data["prob"][0].astype(np.float32)
        candidates.extend(peaks(fine, coarse, box, page.size))
    points = [[x, y] for _, x, y in suppress(candidates, radius=5.)]
    selected = {}
    for group in axes(points):
        if len(group["hits"]) < 8:
            continue
        for index in group["hits"]:
            if index in selected:
                continue
            patch = field(page, points[index], group["axis"])
            if patch is not None:
                selected[index] = (points[index], group["axis"], patch)
    return list(selected.values())


def recognize(model, patches):
    rows = []
    for start in range(0, len(patches), 16):
        pause_if_hot()
        batch = patches[start:start+16]
        embedded = [model.streams(sized(patch, 1280))[0] for patch in batch]
        rows.extend(fast_batch(model, embedded, [PROMPT]*len(batch), 48, context_size=model.context))
    return rows


@torch.inference_mode()
def review(model, protocol, folder, key, file):
    identity = digest(file)
    if protocol["images"][key] != identity or "pointer" not in protocol:
        raise ValueError("Need the same image and spatial-pointer tiles")
    with Image.open(file) as source:
        page = source.convert("RGB")
    requests = terminal_crops(page, folder / key, protocol["checkpoint"], key)
    heading_boxes, bodies = regions(page, [point for point, _, _ in requests]) if requests else ([], [])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        numbers = recognize(model, [patch for _, _, patch in requests])
        refs = recognize(model, [page.crop(box) for box in heading_boxes])
    headings = [dict(box=box, answer=answer) for box, answer in zip(heading_boxes, refs, strict=True)]
    blocks = labelled_bodies(dict(bodies=bodies, headings=headings))
    candidates = []
    unresolved = 0
    for (point, axis, _), output in zip(requests, numbers, strict=True):
        pin = string(output)
        ref = associate(point, axis, blocks)
        if pin and ref:
            candidates.append(dict(reference=ref, pin=pin, xy=point))
        else:
            unresolved += 1
    counts = Counter((item["reference"], item["pin"]) for item in candidates)
    unique, conflicts = [], []
    for item in candidates:
        target = unique if counts[item["reference"], item["pin"]] == 1 else conflicts
        target.append(item)
    return dict(checkpoint=protocol["checkpoint"], image=identity, method=digest(Path(__file__)),
                manual_review_required=True, automatic_import_allowed=False,
                domain="Color KiCad symbols with red pin strokes, pale yellow bodies and teal references",
                units="source pixel coordinates from top left", requests=len(requests),
                unresolved=unresolved, labelled_bodies=blocks, unique=unique, conflicts=conflicts)


def main(image, directory):
    release = Path(__file__).resolve().parent
    protocol = read(directory / "runtime.json")
    if protocol != settings(release, {"page": image}):
        raise ValueError("First run detail_tiles.py read for this image using the same release")
    model, metadata = load(release, "cuda")
    if protocol["checkpoint"] != metadata["checkpoint_sha256"]:
        raise ValueError("Different model")
    result = review(model, protocol, directory, "page", image)
    save(directory / "pin-fields.json", result)
    print(directory / "pin-fields.json", "unique", len(result["unique"]),
          "conflicting", len(result["conflicts"]), "unresolved", result["unresolved"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path, help="Output directory of detail_tiles.py read")
    main(**vars(parser.parse_args()))
