"""Additivity of single-entry sensitivity, and its relation to pass-to-pass similarity.

Usage: python exp/sensitivity_stats.py <tf run dir> <similarity.json>
"""

import json
import sys
from pathlib import Path

PASSES = (1, 2, 3)
LAYERS = 24


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0] * len(values)
    for rank, index in enumerate(order):
        result[index] = rank
    return result


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    mean = (len(a) - 1) / 2
    cov = sum((x - mean) * (y - mean) for x, y in zip(ra, rb))
    var = sum((x - mean) ** 2 for x in ra)
    return cov / var


def main(run_dir, similarity_path):
    run = Path(run_dir)
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "config.json").read_text())
    similarity = json.loads(Path(similarity_path).read_text())
    single = {(depth, layer): summary[f"entry_p{depth + 1}_l{layer}"]["kl_mean"]
              for depth in range(len(PASSES)) for layer in range(LAYERS)}

    print("Combined KL against the sum of the single-entry KL of the same entries\n")
    print("| policy | entries | combined KL | sum of single KL | combined / sum |")
    print("|---|---|---|---|---|")
    for name, entries in config["policies"].items():
        if not entries or name.startswith("entry_") or name.endswith("+prompt"):
            continue
        total = sum(single[tuple(entry)] for entry in entries)
        print(f"| {name} | {len(entries)} | {summary[name]['kl_mean']:.5f} | {total:.5f} | "
              f"{summary[name]['kl_mean'] / total:.2f} |")

    print("\nSpearman rank correlation between single-entry KL and the distance to pass 4\n")
    keys = list(single)
    kl = [single[key] for key in keys]
    for kind in ("K", "V"):
        cos = similarity[kind]["output"]["cos"]
        distance = [1 - cos[similarity["pairs"].index(f"{depth + 1}-4")][layer]
                    for depth, layer in keys]
        rest = [i for i, key in enumerate(keys) if key != (0, 0)]
        print(f"- {kind}: all 72 entries {spearman(kl, distance):+.2f}; without pass 1 layer 0 "
              f"{spearman([kl[i] for i in rest], [distance[i] for i in rest]):+.2f}")
        for depth in range(len(PASSES)):
            row = [i for i, key in enumerate(keys) if key[0] == depth]
            print(f"  - pass {depth + 1} only (24 layers): "
                  f"{spearman([kl[i] for i in row], [distance[i] for i in row]):+.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
