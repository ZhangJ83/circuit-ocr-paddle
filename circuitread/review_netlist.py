"""Localize schematic review issues using only immutable model outputs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math

import numpy as np
from scipy.spatial import cKDTree

from detail_tiles import PROMPTS, extract, read
from pointer_decode import decoded
from predict import save
from read_trained import digest


def coordinate(point):
    return [round(float(value), 3) for value in point]


def observations(folder, checkpoint, pointer, issues):
    """Retain the competing predictions, even when one won a majority vote."""
    guesses = defaultdict(list)
    scores = defaultdict(list)
    for path in sorted(folder.glob("[0-9]*.json")):
        if not path.stem.isdecimal():
            continue
        row = read(path)
        if row["weights"] != checkpoint or row["index"] != int(path.stem) or row["id"] != folder.name:
            raise ValueError("Tiles and assembled results must share the same image and checkpoint")
        for task in PROMPTS:
            answer = row[task]
            region = dict(tile=row["index"], box=row["box"], task=task)
            if pointer:
                answer = decoded(answer)
            try:
                items = extract(dict(row, **{task:answer}), task)
            except (TypeError, ValueError, IndexError, RecursionError):
                issues.append(dict(reason="unreadable_tile", stopped=answer["stopped"], **region))
                continue
            confidence = iter(answer["pointer"].get("confidence", [])) if pointer else iter(())
            def remember(identity, point):
                value = next(confidence, None)
                if value is not None:
                    if not 0 <= value <= 1:
                        raise ValueError("Invalid spatial likelihood")
                    scores[(*identity, *point)].append(value)
            if task == "attachment":
                for role, text, point in items:
                    remember((role, text), point)
                continue
            seen = set()
            for ref, kind, value, center, pins in items:
                remember(("center", ref), center)
                for number, point in pins:
                    remember(("pin", ref, number), point)
                candidate = dict(tile=row["index"], kind=kind, value=value,
                                 center=coordinate(center), pins=[p[0] for p in pins])
                guesses[ref].append(candidate)
                if ref in seen:
                    issues.append(dict(reason="repeated_reference", reference=ref, **candidate))
                seen.add(ref)
    return guesses, scores


def wire_observations(plane, step):
    """Measure the same 14-pixel contact radius used by wire_plane.assemble."""
    with np.load(plane, allow_pickle=False) as data:
        paths = data["paths"]
        prob = data["prob"]
        support = data["support"]
    yy, xx = np.nonzero(paths)
    centers = (np.stack((xx, yy), axis=1) + .5) * step
    tree = cKDTree(centers)

    def evidence(point):
        distance, index = tree.query(point)
        candidates = tree.query_ball_point(point, r=14)
        nearby = {int(paths[yy[i], xx[i]]) for i in candidates}
        observation = dict(xy=coordinate(point), nearby_paths=len(nearby),
                           distance_px=round(float(distance), 3) if math.isfinite(distance) else None)
        if nearby:
            x, y = xx[index], yy[index]
            observation.update(wire_xy=coordinate(centers[index]), wire_probability=float(prob[4, y, x]),
                               contributing_tiles=int(support[y, x]))
        return observation
    return evidence


def review(folder, protocol):
    pointer = "pointer" in protocol
    method = "assembly4-pointer" if pointer else ("assembly4" if (folder/"assembly4.json").is_file() else "assembly")
    model = folder/(method + ".json")
    plane = folder/("plane.npz" if method == "assembly" else "plane4.npz")
    result = read(model)
    issues = []
    guesses, scores = observations(folder, protocol["checkpoint"], pointer, issues)
    evidence = wire_observations(plane, result["diagnostics"]["step"])

    def inspect(point, identity, **fields):
        proof = evidence(point)
        values = scores.get((*identity, *point))
        if values:
            proof["pointer_cell_max"] = min(values)
        if proof["nearby_paths"] == 0:
            issues.append(dict(reason="no_wire_near_contact", **fields, **proof))
        elif proof["nearby_paths"] > 1:
            issues.append(dict(reason="ambiguous_wire", **fields, **proof))
        if pointer and (not values or min(values) < .5):
            issues.append(dict(reason="uncertain_location", **fields, **proof))
        return proof

    for ref in result["conflicts"]:
        issues.append(dict(reason="symbol_disagreement", reference=ref, candidates=guesses[ref]))
    for names in result["name_conflicts"]:
        labels = [dict(role=role, text=name, xy=coordinate(point))
                  for role, name, point in result["labels"] if name in names]
        issues.append(dict(reason="conflicting_net_names", labels=labels))
    for symbol, component in zip(result["parts"], result["netlist"], strict=True):
        ref, kind, value, center, pins = symbol
        terminals = component[3]
        if symbol[:3] != component[:3] or [n for n, _ in pins] != [n for n, _ in terminals]:
            raise ValueError("Changed pin order or component identity")
        observations_by_pin = []
        for (number, point), (_, net) in zip(pins, terminals, strict=True):
            proof = inspect(point, ("pin", ref, number), reference=ref, pin=number, net=net)
            observations_by_pin.append(dict(pin=number, **proof))
        # A shared connection may be intentional. Never rewrite it or guess the component class.
        if len(terminals) == 2 and terminals[0][1] == terminals[1][1]:
            issues.append(dict(reason="two_terminals_same_net", reference=ref, kind=kind, value=value,
                               center=coordinate(center), net=terminals[0][1], pins=observations_by_pin))
    for role, text, point in result["labels"]:
        inspect(point, (role, text), role=role, text=text)
    if not result["parts"]:
        issues.append(dict(reason="no_components"))
    return dict(image=protocol["images"][folder.name], checkpoint=protocol["checkpoint"],
                assembly_sha256=digest(model), plane_sha256=digest(plane), method=method,
                coordinates="image pixels from the top left, x right, y down",
                confidence="Uncalibrated. The pointer value is the maximum cell softmax, not circuit accuracy.",
                manual_review_required=True, automatic_import_allowed=False,
                counts=dict(Counter(issue["reason"] for issue in issues)), issues=issues)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("output", type=Path, help="Directory produced by detail_tiles.py read")
    args = cli.parse_args()
    protocol = read(args.output/"runtime.json")
    report = review(args.output/"page", protocol)
    save(args.output/"flags.json", report)
    print(args.output/"flags.json", report["counts"])

