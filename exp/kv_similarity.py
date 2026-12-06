"""Similarity of Ouro KV between recurrent passes (RFC 238, 3.4).

For each question, one forward over the prompt and the per-pass reference output fills the
per-pass cache of the official Transformers Ouro code. With per-pass KV, the KV of a token
at a pass is the same for prefill and decode, so this cache is the decode cache. For each
layer and each pair of passes, the script compares the K (and V) vectors of the same token
and head. Keys are compared after RoPE: all passes of a token use the same rotation, so
the cosine and the norms are the same as before RoPE.
"""

import argparse
import itertools
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

LAYERS = 24
PASSES = 4
PAIRS = list(itertools.combinations(range(PASSES), 2))
BINS = 20


def ouro_cache():
    """One DynamicCache layer per (pass, layer) slot, at depth * LAYERS + layer.

    The official UniversalTransformerCache does not build on transformers 4.55; the
    reference backend in benchmarks/gsm8k_backends.py uses this cache for the same reason.
    """
    cache = DynamicCache()
    cache.append_new_layers(PASSES * LAYERS - 1)
    return cache


@torch.inference_mode()
def pass_kv(model, ids):
    """K and V as [passes, layers, heads, tokens, dim] in float32."""
    cache = ouro_cache()
    model(
        input_ids=torch.tensor([ids], device="cuda"),
        past_key_values=cache,
        use_cache=True,
        exit_at_step=PASSES - 1,
        logits_to_keep=1,
    )
    return [
        torch.stack(
            [
                torch.stack(
                    [getattr(cache.layers[depth * LAYERS + layer], name)[0] for layer in range(LAYERS)]
                )
                for depth in range(PASSES)
            ]
        ).float()
        for name in ("keys", "values")
    ]


def accumulate(total, x):
    norm = x.norm(dim=-1)
    cos = torch.stack([(x[i] * x[j]).sum(-1) / (norm[i] * norm[j]) for i, j in PAIRS])
    rel = torch.stack([(x[i] - x[j]).norm(dim=-1) * 2 / (norm[i] + norm[j]) for i, j in PAIRS])
    hist = torch.stack(
        [
            torch.stack([torch.histc(cos[pair, layer], BINS, -1, 1) for layer in range(LAYERS)])
            for pair in range(len(PAIRS))
        ]
    )
    parts = {
        "tokens": x.shape[3],
        "norm": norm.sum(dim=(2, 3)),
        "cos": cos.sum(dim=3),
        "rel": rel.sum(dim=3),
        "hist": hist,
    }
    for key, value in parts.items():
        total[key] = total.get(key, 0) + value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--reference", required=True, help="samples.jsonl of a per-pass run")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    protocol = json.loads(Path(args.protocol).read_text())
    outputs = {row["id"]: row for row in map(json.loads, Path(args.reference).open())}
    records = protocol["records"][: args.limit or None]
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=True,
    )
    model = model.cuda().eval()
    totals = {(kind, segment): {} for kind in ("K", "V") for segment in ("prompt", "output")}
    for count, record in enumerate(records, start=1):
        prompt = record["prompt_ids"]
        output_ids = outputs[record["id"]]["token_ids"]
        keys, values = pass_kv(model, prompt + output_ids)
        for kind, x in (("K", keys), ("V", values)):
            accumulate(totals[kind, "prompt"], x[:, :, :, : len(prompt)])
            accumulate(totals[kind, "output"], x[:, :, :, len(prompt) :])
        print(
            f"kv {count}/{len(records)}: id {record['id']}, {len(prompt)} + {len(output_ids)} tokens",
            flush=True,
        )

    heads = keys.shape[2]
    pairs = [f"{i + 1}-{j + 1}" for i, j in PAIRS]
    result = {"questions": len(records), "pairs": pairs, "layers": LAYERS, "passes": PASSES}
    for (kind, segment), total in totals.items():
        count = total["tokens"] * heads
        cos = total["cos"].sum(-1) / count
        result.setdefault(kind, {})[segment] = {
            "tokens": total["tokens"],
            "norm": (total["norm"] / count).tolist(),
            "cos": cos.tolist(),
            "rel": (total["rel"].sum(-1) / count).tolist(),
            "cos_by_head": (total["cos"] / total["tokens"]).tolist(),
            "cos_hist": (total["hist"] / count).tolist(),
        }
        print(f"{kind} {segment} ({total['tokens']} tokens): mean cos over layers, lowest layer")
        for pair, row in zip(pairs, cos):
            low = int(row.argmin())
            print(f"  pass {pair}: mean {row.mean():.3f}, min {row[low]:.3f} at layer {low}")
    output = Path(args.output)
    output.mkdir(parents=True)
    (output / "similarity.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
