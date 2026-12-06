"""Relate the GSM8K changes of an engine policy run to the teacher-forced KL of the same policy.

Usage: python exp/gsm8k_vs_tf.py <tokenizer.json> <per-pass samples> <policy samples> <questions.jsonl> <policy>
"""

import json
import sys

from tokenizers import Tokenizer


def load(path):
    return {row["id"]: row for row in map(json.loads, open(path))}


def main(tokenizer_path, base_path, cand_path, questions_path, policy):
    tok = Tokenizer.from_file(tokenizer_path)
    base, cand = load(base_path), load(cand_path)
    tf = {row["id"]: row["policies"][policy] for row in map(json.loads, open(questions_path))}
    for i, row in cand.items():
        if row["finish_reason"] == "length":
            print(f"\n== length-limited q{i} (per-pass correct={base[i]['correct']}, "
                  f"{len(base[i]['token_ids'])} tokens), tf stop prob {tf[i]['stop_prob']:.3f}, "
                  f"tf max KL {max(tf[i]['kl']):.2f}")
            print("   per-pass tail:", repr(tok.decode(base[i]["token_ids"])[-160:]))
            print("   policy tail:  ", repr(tok.decode(row["token_ids"])[-300:]))
    lost = {i for i in base if base[i]["correct"] and not cand[i]["correct"]}
    gained = {i for i in base if cand[i]["correct"] and not base[i]["correct"]}
    big = {i for i, metrics in tf.items() if max(metrics["kl"]) > 1}
    changed = {i for i in base if base[i]["token_ids"] != cand[i]["token_ids"]}
    print(f"\nquestions with a tf KL > 1 position for {policy}: {len(big)} -> {sorted(big)}")
    print(f"lost   {len(lost)}: {sorted(lost)}; with tf KL > 1: {sorted(lost & big)}")
    print(f"gained {len(gained)}: {sorted(gained)}; with tf KL > 1: {sorted(gained & big)}")
    print(f"outputs that differ from per-pass: {len(changed)}; of the tf KL > 1 questions, "
          f"differ: {len(big & changed)}/{len(big)}")
    ranked = sorted(tf, key=lambda i: -sum(tf[i]["kl"]) / len(tf[i]["kl"]))
    for size in (10, 20, 40):
        top = set(ranked[:size])
        print(f"top {size} questions by tf mean KL: {len(top & changed)} differ, "
              f"{len(top & lost)} lost, {len(top & gained)} gained")
    rest = set(ranked[40:])
    print(f"other {len(rest)} questions: {len(rest & changed)} differ, {len(rest & lost)} lost, "
          f"{len(rest & gained)} gained")


if __name__ == "__main__":
    main(*sys.argv[1:])
