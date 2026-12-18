"""Associate grayscale text candidates globally, without a symbol dictionary."""
from collections import Counter, defaultdict
import re
import unicodedata

import numpy as np
from scipy.optimize import linear_sum_assignment


def names(boxes, headings):
    """Allow a designator once, except for vertically stacked connector units."""
    pattern = re.compile(r"([A-Z]{1,5})([0-9]{1,5})([A-Z]?)")
    labels = [(box, text) for box, text in headings if text and pattern.fullmatch(text)]
    counts = Counter(text for _, text in labels)
    refs = sorted(counts)
    costs = np.full((len(boxes), len(refs)+len(boxes)), 270.)
    costs[:, :len(refs)] = 1e5
    for i, (x, y, u, v) in enumerate(boxes):
        for (a, b, c, d), ref in labels:
            above = -16 <= y-d <= 260
            below = -4 <= b-v <= 100
            if not (above or below):
                continue
            dx = min(abs(a+c-x-u)/2, abs(a-x)+14, abs(c-u)+14,
                     abs(a-u)+23, abs(c-x)+23)
            if dx > 114:
                continue
            prefix, digits, suffix = pattern.fullmatch(ref).groups()
            # The first of two aligned lines is usually the designator. Part
            # names often contain a longer letter prefix and an orderable suffix.
            paired = any(0 <= other[1]-d <= 32 and other[1] > b and
                         min(abs(a-other[0]), abs(c-other[2]), abs(a+c-other[0]-other[2])/2) < 14
                         for other, text in headings if text and text != ref)
            form = 40*max(0, len(prefix)-1) + 18*max(0, len(digits)-2) + 60*bool(suffix)
            position = 1.35*dx + (abs(y-d) if above else abs(b-v)+72)
            penalty = 115*min(counts[ref]-1, 3)
            col = refs.index(ref)
            costs[i, col] = min(costs[i, col], position + form + penalty - 68*paired)
    result = [None]*len(boxes)
    indexes, columns = linear_sum_assignment(costs)
    for i, col in zip(indexes, columns, strict=True):
        if col < len(refs):
            result[i] = refs[col]
    for i, (x, y, u, v) in enumerate(boxes):
        if result[i]:
            continue
        prior = [(y-d, result[j]) for j, (a, b, c, d) in enumerate(boxes)
                 if result[j] and abs(x-a)+abs(u-c) < 12 and 0 < y-d < 180]
        if prior:
            result[i] = min(prior)[1]
    return result


def canonical(text):
    """Propose only typographic variants of letters already read by OCR."""
    if not text:
        return None
    text = "".join(c for c in unicodedata.normalize("NFKD",text) if not unicodedata.combining(c))
    return text.strip().rstrip(".,:;")


def link(report):
    labels = names([b["box"] for b in report["bodies"]], report["headings"])
    groups = defaultdict(list)
    for item in report["observations"]:
        groups[item["body"], item["side"]].append(item)
    assignments = defaultdict(list)
    rejected = []
    for (body, side), rows in groups.items():
        ref = labels[body]
        words = [canonical(row["pin"]) for row in rows]
        prefixes = Counter(match[1] for word in words
                           if word and (match := re.fullmatch("([A-Za-z])([0-9]+)",word)))
        common, support = prefixes.most_common(1)[0] if prefixes else ("", 0)
        for item, text in zip(rows, words, strict=True):
            if not ref or not text or not re.fullmatch(r"[a-zA-Z0-9+_./-]{1,10}", text):
                rejected.append(item)
                continue
            if support >= 4 and support*2 > len(rows) and text[0].lower() == common.lower() and text[1:].isdigit():
                text = common + text[1:]
            record = dict(item, reference=ref, pin=text, raw_pin=item["pin"])
            assignments[ref, text].append(record)
    unique, conflicts = [], []
    for matches in assignments.values():
        if len(matches) == 1:
            unique += matches
        else:
            conflicts += matches
    return dict(labels=labels, unique=unique, conflicts=conflicts, rejected=rejected,
                manual_review_required=True, automatic_import_allowed=False)
