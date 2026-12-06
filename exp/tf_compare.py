"""Teacher-forced comparison of cross-loop KV sharing policies for Ouro (RFC 238, 3.4).

The per-pass reference output of each question goes into the official Transformers Ouro
code one token at a time, as decode steps. All batch rows get the same tokens. Row 0 keeps
per-pass KV and is the reference; each other row applies one policy. After a decode step, a
policy row copies the last-pass K/V of that token into the cache entries of its
(depth, layer) pairs, so later tokens read the copy. Depth 0 is pass 1. This is the
overwrite semantics of the vLLM experiment patch in vllm_rlt/models/ouro.py. A "+prompt"
policy also copies the last-pass K/V of all prompt tokens after the prefill: this is the
shared layout when the prompt is one prefill chunk. With --prefill-chunk, the prompt goes
in chunks of that size and the copy follows each chunk, so later chunks read the copy of
earlier chunks, as in the engine with chunked prefill.
"""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

LAYERS = 24
LAST = 3
SLOTS = (LAST + 1) * LAYERS
# The change can grow with the number of tokens that read shared KV, so KL is also given
# per range of output positions.
BUCKETS = ((32, "<32"), (64, "32-63"), (128, "64-127"), (1 << 20, "128+"))


def pairs(depths, layers=range(LAYERS)):
    return tuple((depth, layer) for depth in depths for layer in layers)


POLICIES = {
    # Method checks: the control must not change, and decode_last, which does not stop in
    # free generation, must stand out.
    "per_pass_control": (),
    "decode_last": pairs((0, 1, 2)),
    # Candidates from the pass-to-pass similarity (exp/results/kv-similarity-heatmap.png):
    # passes 3 and 4 are the closest, passes 2-4 are close, and pass 1 differs most in the
    # first layers.
    "share_3_4": pairs((2,)),
    "decode_keep_first": pairs((1, 2)),
    "keep_first_l0": pairs((1, 2)) + pairs((0,), range(1, LAYERS)),
    "keep_first_l0_3": pairs((1, 2)) + pairs((0,), range(4, LAYERS)),
    "keep_first_l0_7": pairs((1, 2)) + pairs((0,), range(8, LAYERS)),
    # In the RFC 238 discussion, layer 0 was sensitive to residual quantization on passes 2
    # and 3. These check that layer on its own and keep it in B and C.
    "share_l0_p2_p3": pairs((1, 2), range(1)),
    "decode_keep_first_keep_l0": pairs((1, 2), range(1, LAYERS)),
    "keep_first_l0_keep_l0": pairs((0, 1, 2), range(1, LAYERS)),
}
# One cache entry at a time shows how sensitive each entry is on its own.
ENTRIES = {
    f"entry_p{depth + 1}_l{layer}": ((depth, layer),)
    for depth in range(LAST)
    for layer in range(LAYERS)
}
PROMPT = {
    f"{name}+prompt": POLICIES[name]
    for name in ("share_3_4", "decode_keep_first", "keep_first_l0")
}
ALL = POLICIES | ENTRIES | PROMPT
GROUPS = {"policies": list(POLICIES)[:7], "full": list(ALL)}


def first_changed(name, chunked):
    """First output position a policy can change.

    Position 0 comes from the prefill: only a prompt copy between prefill chunks changes
    it. Position 1 reads the prompt copy; a decode copy changes position 2 and later.
    """
    if name not in PROMPT:
        return 2
    return 0 if chunked else 1


def stop_start(tokenizer, token_ids, stops):
    """Index of the token that starts the stop string, where the reference stopped."""
    if token_ids[-1] == tokenizer.eos_token_id:
        return len(token_ids) - 1
    text = tokenizer.decode(token_ids)
    char = min(text.find(stop) for stop in stops if stop in text)
    return next(
        index
        for index in range(len(token_ids))
        if len(tokenizer.decode(token_ids[: index + 1])) > char
    )


def copy_plan(cache, policies):
    """One indexed copy per cache entry for all the rows that share it.

    This keeps the kernel launches per step low with many rows.
    """
    rows_by_entry = {}
    for row, entries in enumerate(policies, start=1):
        for entry in entries:
            rows_by_entry.setdefault(entry, []).append(row)
    return [
        (
            cache.layers[LAST * LAYERS + layer],
            cache.layers[depth * LAYERS + layer],
            torch.tensor(entry_rows, device="cuda"),
        )
        for (depth, layer), entry_rows in rows_by_entry.items()
    ]


@torch.inference_mode()
def forced_metrics(model, prompt_ids, output_ids, names, chunk):
    """KL to row 0, top-1 token and NLL of the reference token, as [rows, positions].

    The metrics are computed at each step, so memory does not grow with rows x vocabulary.
    """
    rows = len(names) + 1
    # The official UniversalTransformerCache does not build on transformers 4.55; like the
    # reference backend, use one DynamicCache layer per slot, at depth * LAYERS + layer.
    cache = DynamicCache()
    cache.append_new_layers(SLOTS - 1)
    decode_copies = copy_plan(cache, [ALL[name] for name in names])
    prompt_copies = copy_plan(cache, [ALL[name] if name in PROMPT else () for name in names])
    kl, top1, nll = [], [], []

    def record(result, position):
        logprobs = result.logits[:, -1].float().log_softmax(-1)
        ref = logprobs[0]
        kl.append((ref.exp() * (ref - logprobs)).sum(-1))
        top1.append(logprobs.argmax(-1))
        nll.append(-logprobs[:, output_ids[position]])

    prompt = torch.tensor([prompt_ids] * rows, device="cuda")
    size = chunk or len(prompt_ids)
    for start in range(0, len(prompt_ids), size):
        result = model(
            input_ids=prompt[:, start : start + size],
            past_key_values=cache,
            use_cache=True,
            exit_at_step=LAST,
            logits_to_keep=1,
        )
        for source, target, entry_rows in prompt_copies:
            target.keys[entry_rows, :, start:] = source.keys[entry_rows, :, start:]
            target.values[entry_rows, :, start:] = source.values[entry_rows, :, start:]
    record(result, 0)
    for position, token in enumerate(output_ids[:-1], start=1):
        result = model(
            input_ids=torch.full((rows, 1), token, device="cuda"),
            past_key_values=cache,
            use_cache=True,
            exit_at_step=LAST,
            logits_to_keep=1,
        )
        record(result, position)
        # The token's own passes have already read its per-pass KV. Only later tokens read
        # the copy, as in the engine, where the copy happens after the last pass.
        for source, target, entry_rows in decode_copies:
            target.keys[entry_rows, :, -1] = source.keys[entry_rows, :, -1]
            target.values[entry_rows, :, -1] = source.values[entry_rows, :, -1]
    return torch.stack(kl, 1), torch.stack(top1, 1), torch.stack(nll, 1)


def question_metrics(kl, top1, nll, output_ids, stop, names, chunked):
    target = torch.tensor(output_ids, device=kl.device)
    end = slice(max(1, stop - 3), stop + 1)
    row = {
        "positions": len(output_ids),
        "stop": stop,
        "ref": {
            "top1_vs_output": int((top1[0] == target).sum()),
            "stop_prob": float((-nll[0, stop]).exp()),
            "stop_top1": bool(top1[0, stop] == output_ids[stop]),
        },
        "policies": {},
    }
    for index, name in enumerate(names, start=1):
        first = first_changed(name, chunked)
        row["policies"][name] = {
            "kl": [round(float(x), 7) for x in kl[index, first:]],
            "top1_match": int((top1[index, first:] == top1[0, first:]).sum()),
            "nll_delta": float(nll[index, first:].sum() - nll[0, first:].sum()),
            "stop_prob": float((-nll[index, stop]).exp()),
            "stop_top1": bool(top1[index, stop] == output_ids[stop]),
            "stop_kl": float(kl[index, stop]),
            "end_kl": float(kl[index, end].mean()),
        }
    return row


def position_bucket(position):
    return next(label for high, label in BUCKETS if position < high)


def summarize(rows, names, chunked):
    ref = [row["ref"] for row in rows]
    summary = {
        "questions": len(rows),
        "ref_vs_vllm": {
            "top1_agreement": sum(r["top1_vs_output"] for r in ref)
            / sum(row["positions"] for row in rows),
            "stop_not_top1": sum(not r["stop_top1"] for r in ref),
            "stop_prob_mean": statistics.mean(r["stop_prob"] for r in ref),
        },
    }
    for name in names:
        policy = [row["policies"][name] for row in rows]
        first = first_changed(name, chunked)
        changed = sum(row["positions"] - first for row in rows)
        kl = sorted(x for p in policy for x in p["kl"])
        by_position = {}
        for p in policy:
            for position, x in enumerate(p["kl"], start=first):
                by_position.setdefault(position_bucket(position), []).append(x)
        summary[name] = {
            "decode_kv_saving": len(ALL[name]) / SLOTS,
            "prompt_shared": name in PROMPT,
            "changed_positions": changed,
            "kl_mean": statistics.mean(kl),
            "kl_median": kl[len(kl) // 2],
            "kl_p99": kl[int(0.99 * len(kl))],
            "kl_max": kl[-1],
            "positions_kl_above_1": sum(x > 1 for x in kl),
            "kl_mean_by_position": {
                label: statistics.mean(values) for label, values in by_position.items()
            },
            "top1_agreement": sum(p["top1_match"] for p in policy) / changed,
            "nll_delta_per_token": sum(p["nll_delta"] for p in policy) / changed,
            "stop_prob_mean": statistics.mean(p["stop_prob"] for p in policy),
            "stop_not_top1": sum(not p["stop_top1"] for p in policy),
            "stop_kl_mean": statistics.mean(p["stop_kl"] for p in policy),
            "end_kl_mean": statistics.mean(p["end_kl"] for p in policy),
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--reference", required=True, help="samples.jsonl of a per-pass run")
    parser.add_argument("--policies", default="policies", help="a group or a comma-separated list")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prefill-chunk", type=int, default=0,
                        help="prompt tokens per prefill forward; 0 is the whole prompt")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    names = GROUPS.get(args.policies) or args.policies.split(",")
    protocol = json.loads(Path(args.protocol).read_text())
    outputs = {row["id"]: row for row in map(json.loads, Path(args.reference).open())}
    records = protocol["records"][: args.limit or None]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    )
    model = model.cuda().eval()
    output = Path(args.output)
    output.mkdir(parents=True)
    config = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model": args.model,
        "protocol": args.protocol,
        "reference": args.reference,
        "questions": len(records),
        "policies": {name: ALL[name] for name in names},
        "prompt_shared": [name for name in names if name in PROMPT],
        "prefill_chunk": args.prefill_chunk,
    }
    (output / "config.json").write_text(json.dumps(config, indent=1))
    rows = []
    with (output / "questions.jsonl").open("x", buffering=1) as stream:
        for count, record in enumerate(records, start=1):
            start = time.monotonic()
            output_ids = outputs[record["id"]]["token_ids"]
            stops = record["generation_kwargs"]["until"] + [tokenizer.eos_token]
            stop = stop_start(tokenizer, output_ids, stops)
            kl, top1, nll = forced_metrics(
                model, record["prompt_ids"], output_ids, names, args.prefill_chunk
            )
            row = question_metrics(
                kl, top1, nll, output_ids, stop, names, bool(args.prefill_chunk)
            )
            row.update(
                id=record["id"],
                stop_token=tokenizer.decode(output_ids[stop : stop + 1]),
                seconds=time.monotonic() - start,
            )
            stream.write(json.dumps(row) + "\n")
            rows.append(row)
            print(
                f"tf {count}/{len(records)}: id {record['id']}, "
                f"{len(record['prompt_ids'])} + {len(output_ids)} tokens, "
                f"stop at {stop} {row['stop_token']!r}, {row['seconds']:.1f}s, "
                f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                flush=True,
            )
    summary = summarize(rows, names, bool(args.prefill_chunk))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({name: summary[name]["kl_mean"] for name in names}, indent=1))


if __name__ == "__main__":
    main()
