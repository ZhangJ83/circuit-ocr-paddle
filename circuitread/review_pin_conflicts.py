"""Resolve duplicate OCR contacts on a straight component edge without target pin counts."""
from argparse import ArgumentParser
from collections import defaultdict
from itertools import combinations
import math
from pathlib import Path
import re
from statistics import median

import numpy as np
from PIL import Image
import torch

from detail_tiles import grid_boxes, read, settings
from fast_decode import fast_batch
from model import sized
from predict import save
from read_trained import digest, load
from review_pin_fields import field, peaks, PROMPT, string
from thermal import pause_if_hot


def anchor(record, boxes):
    """Identify the closest edge belonging to the already predicted reference."""
    options = []
    for index, (box, ref) in enumerate(boxes):
        if ref != record["reference"]:
            continue
        for along in (0, 1):
            across = 1 - along
            u, v = record["xy"][along], record["xy"][across]
            miss = max(box[along] - u, u - box[along + 2], 0)
            for side, distance in ((0, box[across] - v), (1, v - box[across + 2])):
                if 5 <= distance <= 125 and miss <= 135:
                    options.append((abs(distance - 45) + 2 * miss, index, along, side))
    if not options:
        raise ValueError("A contact has lost its image-based symbol assignment")
    _, index, along, side = min(options)
    return index, along, side


def numeric(pin):
    match = re.fullmatch(r"([A-Za-z]*)([0-9]{1,6})", pin)
    if match:
        return match[1].casefold(), int(match[2])
    return None


def line_support(record, neighbors, axis):
    """Fit local pitch from distinct, conflict-free OCR values on this edge.

    Accept either ascending or descending pin order. No candidate gains an
    invented number when adjacent text is missing or the order is arbitrary.
    """
    number = numeric(record["pin"])
    if number is None:
        return None
    prefix, target = number
    anchors = []
    for candidate in neighbors:
        parsed = numeric(candidate["pin"])
        if parsed and parsed[0] == prefix and parsed[1] != target:
            anchors.append((parsed[1], candidate["xy"][axis]))
    anchors.sort(key=lambda item: abs(item[1] - record["xy"][axis]))
    anchors = anchors[:8]
    slopes = [(q - p) / (b - a) for (a, p), (b, q) in combinations(anchors, 2) if a != b]
    if len(slopes) < 3:
        return None
    pitch = median(slopes)
    if abs(pitch) < 2 or sum(s * pitch > 0 for s in slopes) < .8 * len(slopes):
        return None
    projected = [position + (target - n) * pitch for n, position in anchors]
    estimate = median(projected)
    if median(abs(x - estimate) for x in projected) > 8:
        return None
    return abs(estimate - record["xy"][axis])


@torch.inference_mode()
def confidence(model, image, conflicts, axes):
    """Re-read disputed crops only and verify the same text before using logits."""
    result = {}
    patches = []
    for i, item in enumerate(conflicts):
        patch = field(image, item["xy"], axes[i][1])
        if patch is not None:
            patches.append((i, patch))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(patches), 16):
            pause_if_hot()
            group = patches[start:start + 16]
            contexts = [model.streams(sized(patch, 1280))[0] for _, patch in group]
            trajectory = []
            answers = fast_batch(model, contexts, [PROMPT] * len(group), 48,
                                 context_size=model.context, trajectory=trajectory)
            for (i, _), answer, (tokens, states) in zip(group, answers, trajectory, strict=True):
                if not tokens or string(answer) != conflicts[i]["pin"]:
                    continue
                logits = model.base.lm_head(states).float()
                ids = torch.as_tensor(tokens, device=logits.device)
                selected = logits.log_softmax(-1).gather(1, ids[:, None])
                value = float(selected.mean().exp())
                if not math.isfinite(value):
                    raise ValueError("Non-finite OCR score")
                result[i] = value
    return result


def disambiguate(model, image, folder, report):
    conflicts, unique = report["conflicts"], report["unique"]
    if not conflicts:
        return [], []
    edges = defaultdict(list)
    for item in unique:
        edges[anchor(item, report["labelled_bodies"])].append(item)
    assignments = [anchor(item, report["labelled_bodies"]) for item in conflicts]
    probabilities = confidence(model, image, conflicts, assignments)
    candidates = []
    for i, box in enumerate(grid_boxes(image)):
        with np.load(folder / f"{i:03d}.npz", allow_pickle=False) as data:
            candidates.extend(peaks(data["fine"][0].astype(np.float32),
                                    data["prob"][0].astype(np.float32), box, image.size))
    grouped = defaultdict(list)
    for index, item in enumerate(conflicts):
        edge = assignments[index]
        neighbors = edges[edge]
        axis = edge[1]
        distance = line_support(item, neighbors, axis)
        column = [q["xy"][1-axis] for q in neighbors]
        offset = abs(item["xy"][1-axis] - median(column)) if column else None
        physical = max((prob for prob, x, y in candidates if math.dist(item["xy"], (x, y)) < 1), default=0.)
        evidence = dict(item=item, edge=list(edge), confidence=probabilities.get(index, 0.),
                        pitch_error=distance, line_error=offset, peak=physical)
        grouped[item["reference"], item["pin"]].append(evidence)
    chosen, audit = [], []
    for identity, alternatives in sorted(grouped.items()):
        ranked = []
        for i, row in enumerate(alternatives):
            if not row["confidence"] or not row["peak"]:
                continue
            across, along = row["line_error"], row["pitch_error"]
            if across is not None and across > 16 or along is not None and along > 14:
                continue
            compact = all(math.dist(row["item"]["xy"], other["item"]["xy"]) <= 18 for other in alternatives)
            if along is None and not compact:
                continue
            score = row["confidence"] * row["peak"]
            if along is not None:
                score *= math.exp(-along / 8)
            if across is not None:
                score *= math.exp(-across / 8)
            ranked.append((score, i))
        ranked.sort(reverse=True)
        selected = ranked[0][1] if ranked else None
        if len(ranked) >= 2:
            first, second = ranked[0], ranked[1]
            difference = math.dist(alternatives[first[1]]["item"]["xy"], alternatives[second[1]]["item"]["xy"])
            if difference > 18 and first[0] < 2 * second[0]:
                selected = None
        if selected is not None:
            chosen.append(alternatives[selected]["item"])
        audit.append(dict(identity=list(identity), evidence=alternatives, selected=selected))
    return chosen, audit


def input_record(fields, weights, file):
    report = read(fields)
    if (report["checkpoint"] != weights or report["image"] != digest(file)
            or report["method"] != digest(Path(__file__).with_name("review_pin_fields.py"))
            or report["automatic_import_allowed"] or not report["manual_review_required"]):
        raise ValueError("Incompatible input fields")
    return report


def main(image, directory):
    release = Path(__file__).resolve().parent
    protocol = read(directory / "runtime.json")
    if protocol != settings(release, {"page": image}) or "pointer" not in protocol:
        raise ValueError("Use the same image and release as the completed tile run")
    source = directory / "pin-fields.json"
    report = input_record(source, protocol["checkpoint"], image)
    if report["conflicts"]:
        model, meta = load(release, "cuda")
        if meta["checkpoint_sha256"] != protocol["checkpoint"]:
            raise ValueError("Changed model")
        with Image.open(image) as original:
            chosen, decisions = disambiguate(model, original.convert("RGB"), directory / "page", report)
    else:
        chosen, decisions = [], []
    target = directory / "pin-conflicts.json"
    save(target, dict(checkpoint=protocol["checkpoint"], image=report["image"],
                      method=digest(Path(__file__)), field_source=digest(source),
                      manual_review_required=True, automatic_import_allowed=False,
                      chosen=chosen, decisions=decisions))
    print(target, "proposals", len(chosen), "unresolved keys", len(decisions) - len(chosen))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("directory", type=Path, help="Output directory after review_pin_fields.py")
    main(**vars(parser.parse_args()))

