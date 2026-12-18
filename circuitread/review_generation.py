"""Find repeated network patterns in raw whole-page output, even after a generation error."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re


STRING = r'"(?:[^"\\]|\\.)*"'
CONTACT = re.compile(r"\[\s*(" + STRING + r")\s*,\s*(" + STRING + r")\s*\]")


def terminal_runs(text):
    """Do not join consecutive contacts across a component or a broken row."""
    previous_end = 0
    group = []
    for match in CONTACT.finditer(text):
        try:
            pin, net = (json.loads(token) for token in match.groups())
        except ValueError:
            continue
        if group and text[previous_end:match.start()].strip() != ",":
            yield group
            group = []
        group.append((pin, net, match.start()))
        previous_end = match.end()
    if group:
        yield group


def periodic_warning(contacts):
    """Spot cyclic network names masked by constantly increasing pin numbers."""
    if len(contacts) < 32:
        return None
    best = None
    for period in range(1, min(16, len(contacts) // 8) + 1):
        consecutive = 0
        for i in range(period, len(contacts)):
            if contacts[i][1] != contacts[i - period][1]:
                consecutive = 0
                continue
            consecutive += 1
            count = period + consecutive
            if count < max(32, 8 * period):
                continue
            if best is None or count > best[0]:
                best = (count, period, i - count + 1, i)
    if best is None:
        return None
    count, period, start, end = best
    names = [net for _, net, _ in contacts[start:start + period]]
    return dict(reason="periodic_networks", contacts=count, period=period, names=names,
                first_pin=contacts[start][0], last_pin=contacts[end][0], offset=contacts[start][2])


def review(record):
    answer = record["answer"]
    issues = []
    if answer["stopped"] != "end":
        issues.append(dict(reason="unfinished_generation", stopped=answer["stopped"]))
    if record.get("error"):
        issues.append(dict(reason="invalid_output", detail=record["error"]))
    for contacts in terminal_runs(answer["raw"]):
        warning = periodic_warning(contacts)
        if warning:
            issues.append(warning)
        if len(contacts) == 2 and contacts[0][1] == contacts[1][1]:
            issues.append(dict(reason="two_terminals_same_net", net=contacts[0][1],
                               pins=[item[0] for item in contacts], offset=contacts[0][2]))
    return dict(checkpoint=record["weights"], tokens=answer["tokens"], method=answer["backend"],
                manual_review_required=True, automatic_import_allowed=False, issues=issues)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("result", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.output.resolve() == args.result.resolve():
        cli.error("The original response must be preserved")
    source = args.result.read_bytes()
    report = review(json.loads(source))
    report["source_sha256"] = sha256(source).hexdigest()
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n")
    print(args.output, len(report["issues"]), "review flags")

