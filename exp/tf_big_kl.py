import json, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
outputs = {r["id"]: r["token_ids"] for r in map(json.loads, open(sys.argv[2]))}
rows = [json.loads(l) for l in open(sys.argv[3])]
for name in ("decode_keep_first", "keep_first_l0", "keep_first_l0_7", "share_3_4"):
    hits = sorted(((x, r["id"], i + 2, r["stop"]) for r in rows for i, x in enumerate(r["policies"][name]["kl"]) if x > (1.0 if name != "share_3_4" else 0.3)), reverse=True)
    print(f"== {name}: {len(hits)} positions")
    for x, qid, pos, stop in hits[:10]:
        ids = outputs[qid]
        before = tok.decode(ids[max(0, pos - 10):pos]).replace("\n", "\\n")
        print(f"  q{qid:<5} pos {pos:3d}/{len(ids)} KL {x:5.2f}  ...{before[-45:]!s:>45} [{tok.decode([ids[pos]])!r}]")
