# RFC 238 (3.4) experiments: cross-loop KV sharing on Ouro-1.4B

This file lists all the experiments of the cross-loop KV sharing and selective retention
track. Each run dir is on the Modal volume `rfc238-results`. Copies of the main results
are in `exp/results/`.

## Common setup

- Model: `ByteDance/Ouro-1.4B`, revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`. 24
  layers, 4 passes, 16 KV heads, head size 128, BF16, full attention in all layers.
- KV size: 8 KiB for each (pass, layer, token). Per-pass KV keeps 96 cache entries for
  each token, 768 KiB in total.
- Task: GSM8K-87 from `benchmarks/gsm8k.py prepare` (`protocol-87.json`): strict match,
  stop strings `Q:`, `</s>`, `<|im_end|>` and EOS. `protocol-87-cap256.json` is the same
  with `max_new_tokens` 256 and no frozen baseline. The longest per-pass output is 187
  tokens, so the cap does not change the baseline.
- Engine runs: vLLM 0.35.0rc0 (wheel of 6b013f57), vllm-rlt at b26eaeb (plugin2 cf7e2bb
  and an empty commit), with the local `vllm_rlt/models/ouro.py` copied over it. Options:
  `TRITON_ATTN`, `--enforce-eager`, `--max-num-seqs 1`, `--max-num-batched-tokens 128`,
  no prefix caching, fixed 4 passes. The experiment patch reads the policy from the
  environment variable `RLT_EXP_KV_POLICY`. All caches stay allocated, so the engine runs
  measure accuracy, not memory.
- The engine does the prefill in chunks of 128 tokens (about 3 chunks for each GSM8K
  prompt), and each chunk runs all 4 passes before the next chunk. With a `+prompt`
  policy, the patch also copies after the last pass of each chunk, so later chunks of
  the prompt read the copy of earlier chunks. A shared layout with chunked prefill does
  the same.
- Transformers runs: the official `modeling_ouro.py`, transformers 4.55.0, torch 2.13.0,
  eager attention, `exit_at_step=3`, one `DynamicCache` layer per cache entry. The
  official `UniversalTransformerCache` does not build on transformers 4.55.
- Reference token histories: the per-pass engine outputs of E1.

## Policies

A policy lists the cache entries that read the pass-4 KV of earlier generated tokens.
The other entries keep their own KV. Pass numbers start at 1.

| Name | Entries that read pass-4 KV | Decode KV saving |
| --- | --- | ---: |
| `per_pass` | none | 0% |
| `decode_last` | passes 1-3, all layers | 75.0% |
| `share_3_4` (A) | pass 3, all layers | 25.0% |
| `decode_keep_first` (B) | passes 2-3, all layers | 50.0% |
| `keep_first_l0` (C) | B, and pass 1 in layers 1-23 | 74.0% |
| `keep_first_l0_3` | B, and pass 1 in layers 4-23 | 70.8% |
| `keep_first_l0_7` | B, and pass 1 in layers 8-23 | 66.7% |
| `share_l0_p2_p3` | passes 2-3, layer 0 only | 2.1% |
| `decode_keep_first_keep_l0` | passes 2-3, layers 1-23 | 47.9% |
| `keep_first_l0_keep_l0` | passes 1-3, layers 1-23 | 71.9% |
| `entry_p{p}_l{l}` | pass p, layer l only | 1.0% |
| `<policy>+prompt` | the same entries, also for prompt tokens | the same, and for the prompt |

## Experiments

| ID | Date | Experiment | GPU | Run dir | Result |
| --- | --- | --- | --- | --- | --- |
| E1 | 12-05 | Per-pass baseline, engine, GSM8K-87 (1024 tokens) | L40S | `20261205-005558-gsm8k87-per_pass` | 59/87, 0 cut off, 102.7 tokens/question, max 187 |
| E2 | 12-05 | `decode_last`, engine, GSM8K-87 (1024 tokens) | L40S | `20261205-010238-gsm8k87-decode_last` | Stopped after 22 questions: 11/22 (per-pass 11/22), but 20/22 went past 256 tokens and 14 to 1024 (runs of new lines and commas) |
| E3 | 12-05 | `decode_keep_first` (B), engine, GSM8K-87 cap 256 | L40S | `20261205-072607-gsm8k87-cap256-decode_keep_first` | 62/87 (lost 2, gained 5, McNemar p = 0.45), 0 cut off, 104.1 tokens/question, 38/87 outputs the same as per-pass |
| E4 | 12-05 | Pass-to-pass KV similarity, Transformers, 87 questions | L40S | `20261205-171942-kvsim-87` | `results/similarity.json`, `results/kv-similarity-heatmap.png` |
| E5 | 12-05 | Teacher-forced comparison, 7 policies, Transformers | L40S | `20261205-213637-tf-2` (smoke), `20261205-213737-tf-87` | `results/tf-summary.json`, `results/tf-policy-comparison.png` |
| E6 | 12-05 | `keep_first_l0` (C), engine, GSM8K-87 cap 256 | L40S | `20261205-215543-smoke-keep_first_l0`, `20261205-215725-gsm8k87-cap256-keep_first_l0` | 56/87 (lost 11, gained 8, p = 0.65), 2 cut off (repetition loops on questions that per-pass also got wrong), 106.1 tokens/question, 21/87 the same as per-pass |
| E7 | 12-06 | Teacher-forced, 85 policies: each single entry, layer-0 checks, prompt sharing | A100-80GB | `20261206-053513-tf-full-2` (smoke), `20261206-053627-tf-full-87` | Only pass 1 layer 0 is sensitive: KL 0.078 alone, 92% of `decode_last` (0.085). All other single entries 0.00017-0.0017. Layer 0 of passes 2-3 together: 0.0002. Prompt sharing with one prefill chunk: A 0.0028, B 0.0088, C 0.063, no stop failures. `results/tf-full-*.json`, `results/sensitivity-map.png` |

| E8 | 12-06 | `decode_keep_first+prompt` (B+prompt), engine, GSM8K-87 cap 256 | L40S | `20261206-065523-smoke-decode_keep_first+prompt`, `20261206-065759-gsm8k87-cap256-decode_keep_first+prompt` | Strict 52/87 (lost 9, gained 2, p = 0.065), flexible 65/87 (per-pass 73; lost 10, gained 2, p = 0.039). 68/87 outputs differ from per-pass (B 49, C 66), first changed token 20 (median; B 35, C 30). 1 cut off (a long re-check on a question that per-pass also got wrong), 100.7 tokens/question. 3 of the 9 lost questions only add "$" to the right number |
| E9 | 12-06 | Teacher-forced, prompt sharing with 128-token prefill chunks, as in the engine | A100-80GB | `20261206-071545-tf-chunk128-2` (smoke), `20261206-071719-tf-chunk128-87` | Chunks increase the KL of A+prompt and B+prompt: B+prompt 0.0115 (one chunk in E7: 0.0088), A+prompt 0.0033 (0.0028); C+prompt does not change (0.060; E7 0.063). Control 0; decode-only B 0.0062, the same as E7. KL in the first 32 output positions: B+prompt 0.011, C 0.0072, B 0.0030. `results/tf-chunk128-*.json` |
| E10 | 12-06 | `share_3_4+prompt` (A+prompt), engine, GSM8K-87 cap 256 | L40S | `20261206-145651-smoke-share_3_4+prompt`, `20261206-145848-gsm8k87-cap256-share_3_4+prompt` | Strict 53/87 (lost 8, gained 2, p = 0.11), flexible 69/87 (per-pass 73; lost 5, gained 1, p = 0.22). 41/87 outputs the same as per-pass (B: 38), first changed token 38 (median). 0 cut off, 101.7 tokens/question. 4 of the 8 strict losses change only the form of the answer |

Failed or stopped runs: `20261205-171809-kvsim-87` failed at once on the official cache
class (E4 was the rerun with `DynamicCache`). E2 was stopped on purpose.

## Teacher-forced method (E5, E7, E9)

The per-pass output of each question goes into the Transformers model one token at a time.
All batch rows get the same tokens. Row 0 keeps per-pass KV and is the reference. Each
other row applies one policy: after the last pass of a token, it copies the pass-4 K/V of
that token into its entries, so later tokens read the copy. For each output position,
the script compares the next-token distribution of each row with row 0: KL(reference ||
policy), top-1 agreement, the NLL change of the reference token, and the probability of
the token that starts the stop string. A control row with no copies must give KL 0.

E9 sends the prompt in chunks of 128 tokens (`--prefill-chunk 128`), as the engine does.
A `+prompt` row then copies after each chunk. Output position 0 is also counted, because
a copy between chunks can change it.

## Engine GSM8K scores (E1, E3, E6, E8, E10)

The strict score is the protocol score (lm-eval gsm8k-cot strict-match). It rejects "The
answer is $12." although the number is right; 18 of the 87 per-pass outputs use that form.
`exp/gsm8k_flexible.py` also gives the lm-eval gsm8k-cot flexible-extract score: the last
number in the text, with "$", commas and a final period removed. The shared part of all KV
uses the per-pass token counts: 27,711 prompt and 8,938 output tokens.

| Run | Shared KV | Strict | Flexible | Cut off | Same output as per-pass | First changed token (median) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E1 `per_pass` | 0% | 59 | 73 | 0 | 87 | |
| E3 B | 50% of decode KV, 12% of all | 62 | 74 | 0 | 38 | 35 |
| E6 C | 74% of decode KV, 18% of all | 56 | 64 | 2 | 21 | 30 |
| E10 A+prompt | 25% of all | 53 | 69 | 0 | 41 | 38 |
| E8 B+prompt | 50% of all | 52 | 65 | 1 | 19 | 20 |

Lost / gained questions against per-pass, with the exact McNemar p (not corrected for the
4 comparisons):

| Run | Strict | Flexible |
| --- | --- | --- |
| E3 B | 2 / 5, p = 0.45 | 1 / 2, p = 1.0 |
| E6 C | 11 / 8, p = 0.65 | 12 / 3, p = 0.035 |
| E10 A+prompt | 8 / 2, p = 0.11 | 5 / 1, p = 0.22 |
| E8 B+prompt | 9 / 2, p = 0.065 | 10 / 2, p = 0.039 |

GSM8K-87 cannot resolve a difference of a few questions. The number of changed outputs
follows the teacher-forced KL: A+prompt 46 and B 49, C 66 and B+prompt 68. B+prompt
changes as many outputs as C, and earlier, although its mean KL is lower (0.0115 against
0.0147). The probable cause is where the change starts: prompt sharing changes the next-
token distribution from the first output position, but a decode-only policy starts near
zero and grows with the position. In the first 32 output positions the KL is B 0.0030,
A+prompt 0.0031, C 0.0072 and B+prompt 0.011 (E7, E9). Of the 8 strict losses of
A+prompt, 4 change only the form of the answer: 3 add "$" (for example "The answer is
$21."), and 1 is "The answer is 12 - 9 = 3.".

## Files in `results/`

| File | Experiment | Content |
| --- | --- | --- |
| `similarity.json`, `kv-similarity-heatmap*.png` | E4 | Same-token cosine and relative distance between passes, per layer, for K and V, prompt and output tokens |
| `tf-summary.json`, `tf-questions.jsonl` | E5 | Teacher-forced summary and per-question data (KL at each position, stop token) |
| `tf-policy-comparison*.png` | E5, E7 | Policy chart |
| `tf-full-summary.json`, `tf-full-questions.jsonl`, `tf-full-config.json` | E7 | The same for 85 policies, and the entries of each policy |
| `sensitivity-map.png` | E4, E7 | Single-entry KL and distance to pass 4 |
| `tf-chunk128-*.json*` | E9 | The same with 128-token prefill chunks |
| `gsm8k/per_pass-87.samples.jsonl` | E1 | Engine outputs (token ids, text, score) |
| `gsm8k/keep_first-87.samples.jsonl` | E3 | `decode_keep_first` (B) |
| `gsm8k/keep_first_l0-87.samples.jsonl` | E6 | `keep_first_l0` (C) |
| `gsm8k/keep_first_prompt-87.*` | E8 | `decode_keep_first+prompt` (B+prompt), samples and engine summary |
| `gsm8k/share_3_4_prompt-87.*` | E10 | `share_3_4+prompt` (A+prompt), samples and engine summary |

`sensitivity-map.png` and the `*-en.png` charts have English labels; the other charts have
Chinese labels.

## Commands

Run from the worktree root with the Modal CLI.

```sh
modal run exp/modal_ouro.py::setup                       # model and protocols (CPU)
modal run exp/modal_ouro.py::smoke --policy <policy>     # 2 train questions, engine
modal run exp/modal_ouro.py::full --policy <policy>      # GSM8K-87 cap 256, engine (E3, E6)
modal run exp/modal_ouro.py::kvsim                       # E4
modal run exp/modal_ouro.py::tf                          # E5
modal run exp/modal_ouro.py::tf --group full             # E7
modal run exp/modal_ouro.py::full --policy decode_keep_first+prompt   # E8
modal run exp/modal_ouro.py::tf --group chunk128         # E9
modal run exp/modal_ouro.py::full --policy share_3_4+prompt   # E10
```

Analysis, on the downloaded run dirs:

```sh
python exp/tf_report.py <tf run dir>                      # tables
python exp/plot_tf.py <summary.json> <png>                # policy chart
python exp/plot_similarity.py <similarity.json> <png>     # similarity heatmap
python exp/compare_gsm8k.py <base samples> <policy samples>   # lost/gained, McNemar
python exp/tf_big_kl.py <tokenizer.json> <per-pass samples> <questions.jsonl>
python exp/gsm8k_vs_tf.py <tokenizer.json> <per-pass samples> <policy samples> <questions.jsonl> <policy>
python exp/gsm8k_flexible.py <protocol-87.json> <per-pass samples> <samples>...   # strict and flexible
python exp/plot_sensitivity.py <E7 summary.json> <similarity.json> <png>
python exp/sensitivity_stats.py <E7 run dir> <similarity.json>   # additivity, rank correlation
```

The chart scripts take `en` as an optional last argument for English labels.

## Cost

Modal list prices: L40S about $1.95/h, A100-80GB about $2.50/h. E1-E6 with the smoke runs
cost about $3.9 in total; E7 (smoke and full, 21 minutes of compute) about $1.1; E8
(smoke and full on L40S, about 21 minutes) about $0.7; E9 (smoke and full on A100-80GB,
about 19 minutes) about $0.8; E10 (smoke and full on L40S, about 21 minutes) about $0.7.
Total by E10: about $7.2.

E5 (L40S) and E7 (A100-80GB) both contain the 7 policies of E5. Their mean KL agrees to
within 10%, so the teacher-forced numbers do not depend on the GPU.
