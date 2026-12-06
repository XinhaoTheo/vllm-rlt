"""Markdown tables from a run dir of exp/tf_compare.py (summary.json and questions.jsonl).

Usage: python exp/tf_report.py <run dir>
"""

import json
import sys
from pathlib import Path

LAYERS = 24


def main(run_dir):
    run = Path(run_dir)
    summary = json.loads((run / "summary.json").read_text())
    rows = [json.loads(line) for line in (run / "questions.jsonl").open()]
    names = list(rows[0]["policies"])
    entries = [name for name in names if name.startswith("entry_")]
    policies = [name for name in names if name not in entries]
    questions = summary["questions"]
    ref = summary["ref_vs_vllm"]
    print(f"{questions} questions. Transformers reference vs vLLM output: top-1 "
          f"{ref['top1_agreement']:.4f}, stop token not top-1 in {ref['stop_not_top1']}, mean "
          f"stop probability {ref['stop_prob_mean']:.4f}\n")

    print("| policy | decode KV saving | KL mean | KL median | KL p99 | KL max | positions KL > 1 | "
          "top-1 agree | NLL delta/token | stop prob mean | stop not top-1 | end KL mean |")
    print("|---" * 12 + "|")
    for name in policies:
        s = summary[name]
        above = sum(x > 1 for row in rows for x in row["policies"][name]["kl"])
        positions = sum(len(row["policies"][name]["kl"]) for row in rows)
        print(f"| {name} | {s['decode_kv_saving']:.1%} | {s['kl_mean']:.5f} | {s['kl_median']:.6f} | "
              f"{s['kl_p99']:.4f} | {s['kl_max']:.3f} | {above}/{positions} | "
              f"{s['top1_agreement']:.4f} | {s['nll_delta_per_token']:+.5f} | "
              f"{s['stop_prob_mean']:.4f} | {s['stop_not_top1']}/{questions} | "
              f"{s['end_kl_mean']:.5f} |")

    labels = list(summary[policies[0]]["kl_mean_by_position"])
    print("\nKL mean by output position\n")
    print("| policy | " + " | ".join(labels) + " |")
    print("|---" * (len(labels) + 1) + "|")
    for name in policies:
        by_position = summary[name]["kl_mean_by_position"]
        print(f"| {name} | " + " | ".join(f"{by_position[label]:.5f}" for label in labels) + " |")

    if entries:
        print("\nMean KL when only one entry reads the pass-4 KV (rows: layers)\n")
        print("| layer | pass 1 | pass 2 | pass 3 |")
        print("|---|---|---|---|")
        for layer in range(LAYERS):
            print(f"| {layer} | " + " | ".join(
                f"{summary[f'entry_p{p}_l{layer}']['kl_mean']:.5f}" for p in (1, 2, 3)) + " |")
        ranked = sorted(entries, key=lambda name: -summary[name]["kl_mean"])
        print("\nMost sensitive entries: " + ", ".join(
            f"{name} {summary[name]['kl_mean']:.5f}" for name in ranked[:8]))
        print("Least sensitive entries: " + ", ".join(
            f"{name} {summary[name]['kl_mean']:.6f}" for name in ranked[-5:]))

    print("\nLowest stop probability per policy (question id: probability, stop token top-1)\n")
    for name in policies:
        worst = sorted(rows, key=lambda row: row["policies"][name]["stop_prob"])[:4]
        print(f"- {name}: " + ", ".join(
            f"{row['id']}: {row['policies'][name]['stop_prob']:.3f} "
            f"{'yes' if row['policies'][name]['stop_top1'] else 'NO'}" for row in worst))


if __name__ == "__main__":
    main(sys.argv[1])
