"""Strict and flexible GSM8K scores of engine runs, and McNemar tests against the first run.

The strict score is the protocol score (lm-eval gsm8k-cot "strict-match": "The answer is N.").
It rejects "The answer is $12." although the number is right; 18 of the 87 per-pass outputs
use that form. The flexible score is the lm-eval gsm8k-cot "flexible-extract": the last
number in the text, then the same normalization as the lm-eval exact match ("," "$" and a
final "." removed, case ignored).

Usage: python exp/gsm8k_flexible.py <protocol-87.json> <base samples> <samples>...
"""

import json
import math
import re
import sys
from pathlib import Path

FLEXIBLE = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")
IGNORE = (",", r"\$", r"(?s).*#### ", r"\.$")


def normalize(text):
    for pattern in IGNORE:
        text = re.sub(pattern, "", text)
    return text.lower()


def flexible_answer(text):
    matches = FLEXIBLE.findall(text)
    if not matches:
        return "[invalid]"
    return next(group for group in matches[-1] if group).strip()


def mcnemar(lost, gained):
    n, k = lost + gained, min(lost, gained)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0


def main(protocol_path, *sample_paths):
    gold = {
        record["id"]: normalize(record["doc"]["answer"].split("####")[-1].strip())
        for record in json.loads(Path(protocol_path).read_text())["records"]
    }
    runs = {}
    for path in sample_paths:
        rows = {row["id"]: row for row in map(json.loads, open(path))}
        flexible = {i: normalize(flexible_answer(row["text"])) == gold[i] for i, row in rows.items()}
        runs[Path(path).name.removesuffix(".samples.jsonl")] = (rows, flexible)

    print("| run | strict | flexible | unparseable | 'The answer is $' | cut off |")
    print("|---|---|---|---|---|---|")
    for name, (rows, flexible) in runs.items():
        print(f"| {name} | {sum(row['correct'] for row in rows.values())} | "
              f"{sum(flexible.values())} | {sum(row['unparseable'] for row in rows.values())} | "
              f"{sum('The answer is $' in row['text'] for row in rows.values())} | "
              f"{sum(row['finish_reason'] == 'length' for row in rows.values())} |")

    (base_name, (base_rows, base_flexible)), *others = runs.items()
    print(f"\nAgainst {base_name}: lost / gained, exact McNemar p\n")
    print("| run | strict | flexible |")
    print("|---|---|---|")
    for name, (rows, flexible) in others:
        cells = []
        for before, after in (
            ({i: row["correct"] for i, row in base_rows.items()},
             {i: row["correct"] for i, row in rows.items()}),
            (base_flexible, flexible),
        ):
            lost = sum(before[i] and not after[i] for i in before)
            gained = sum(after[i] and not before[i] for i in before)
            cells.append(f"{lost} / {gained}, p = {mcnemar(lost, gained):.3f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main(*sys.argv[1:])
