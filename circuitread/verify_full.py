"""Optional S2: rank up to four electrical answers and retain only verified equivalents."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

def facts(rows, explicit):
    """Validate the netlist schema independently of any reference or training data."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("empty or invalid netlist")
    components, attrs, pins, labels = {}, {}, set(), set()
    nets = defaultdict(set)
    for row in rows:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("component schema")
        ref, kind, value, terminals = row
        if (not all(isinstance(v, str) for v in (ref, kind, value)) or not ref or ref in components
                or not isinstance(terminals, list) or not terminals):
            raise ValueError("component identity")
        components[ref] = kind
        attrs[ref] = value
        for terminal in terminals:
            if not isinstance(terminal, list) or len(terminal) != 2:
                raise ValueError("terminal schema")
            pin, net = terminal
            if not all(isinstance(v, str) and v for v in (pin, net)) or (ref, pin) in pins:
                raise ValueError("unknown or duplicate terminal")
            pins.add((ref, pin))
            nets[net].add((ref, pin))
            if net in explicit:
                labels.add((ref, pin, net))
    groups = {tuple(sorted(group)) for group in nets.values()}
    pairs = {edge for group in groups for edge in combinations(group, 2)}
    return components.items(), attrs.items(), pins, groups, pairs, labels


def rank(graph, candidates):
    from full_data import ROOT, compact, electrical
    bench = str(ROOT/"benchmark/CircuitRead-Bench")
    if bench not in sys.path:
        sys.path.insert(0, bench)
    from evaluate import f1

    if not 1 <= len(candidates) <= 4:
        raise ValueError("supply one to four candidate JSON strings")
    visible = {text for text, _, _, role in graph["t"] if role == "net"}
    gold = facts(electrical(graph), visible)
    ranked = []
    for raw in candidates:
        try:
            rows = json.loads(raw)
            result = facts(rows, visible)
            component, attr, pin, net, pair = [f1(a, b) for a, b in zip(gold[:5], result[:5])]
            reward = .10 + .20*component + .15*attr + .15*pin + .40*(net+pair)/2
            # Explicit labels are a hard acceptance gate, even if partition F1 is perfect.
            ranked.append((reward, result == gold, compact(rows)))
        except (TypeError, ValueError, RecursionError):
            ranked.append((0., False, ""))
    return sorted(ranked, reverse=True)


def prepare_verified(plan, candidates, out):
    from full_data import compact, read, make_view, segments
    from full_model import BASE
    from prepare_full import sha256
    from train_full import read_plan
    from transformers import AutoTokenizer

    info = read_plan(plan)
    if info["stage"] != "S1":
        raise ValueError("S2 requires an S1 training manifest")
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    with (plan/"rows.jsonl").open() as f:
        eligible = {row["id"]: row for row in map(json.loads, f)
                    if row["task"] == "electrical" and row["segments"] == 1}
    out.mkdir(parents=True, exist_ok=False)
    accepted = 0
    with candidates.open() as src, (out/"rows.jsonl").open("w") as dst, (out/"scores.jsonl").open("w") as log:
        for line in src:
            sample = json.loads(line)
            row = eligible.pop(sample["id"])
            _, graph, _ = read(row)
            ranked = rank(graph, sample["candidates"])
            selected = next((s for _, verified, s in ranked if verified), None)
            log.write(compact(dict(id=row["id"], scores=[s[:2] for s in ranked]))+"\n")
            if selected is None:
                continue
            view = make_view(row, "S2", info["budget"])
            view["target"] = json.loads(selected)
            if len(segments(view, tok, "S2")) != 1:
                continue
            tokens = len(tok.encode(selected, add_special_tokens=False))+1
            dst.write(compact(dict(row, verified=selected, tokens=tokens))+"\n")
            accepted += 1
    result = dict(stage="S2", subset=info["subset"], seed=info["seed"], budget=info["budget"],
                  parents=accepted, sequences=accepted, failed=0, sha256=sha256(out/"rows.jsonl"),
                  source=info["sha256"], candidates_sha256=sha256(candidates))
    (out/"manifest.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("out", type=Path)
    print(prepare_verified(**vars(parser.parse_args())))
