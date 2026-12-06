import json, math, sys
from collections import Counter

def load(p):
    return {r["id"]: r for r in map(json.loads, open(p))}

base, cand = load(sys.argv[1]), load(sys.argv[2])
ids = [i for i in base if i in cand]
b = sum(base[i]["correct"] for i in ids)
c = sum(cand[i]["correct"] for i in ids)
lost = [i for i in ids if base[i]["correct"] and not cand[i]["correct"]]
gained = [i for i in ids if cand[i]["correct"] and not base[i]["correct"]]
n = len(lost) + len(gained)
k = min(len(lost), len(gained))
p = min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0
same = sum(base[i]["token_ids"] == cand[i]["token_ids"] for i in ids)
firsts = []
for i in ids:
    t1, t2 = base[i]["token_ids"], cand[i]["token_ids"]
    d = next((j for j, (x, y) in enumerate(zip(t1, t2)) if x != y), None)
    if d is None and len(t1) != len(t2):
        d = min(len(t1), len(t2))
    if d is not None:
        firsts.append(d)
firsts.sort()
med = firsts[len(firsts) // 2] if firsts else None
print(f"questions {len(ids)}")
print(f"correct  base {b}  cand {c}  delta {c - b:+d} ({100 * (c - b) / len(ids):+.1f} pp)")
print(f"lost {len(lost)}  gained {len(gained)}  exact McNemar p = {p:.4f}")
print(f"identical token outputs {same}/{len(ids)}")
print(f"first divergence token: median {med}, min {firsts[0] if firsts else None}, quartiles "
      f"{firsts[len(firsts)//4] if firsts else None}/{firsts[3*len(firsts)//4] if firsts else None}")
for name, d in (("base", base), ("cand", cand)):
    rows = [d[i] for i in ids]
    print(f"{name}: length_limited {sum(r['finish_reason']=='length' for r in rows)}  "
          f"unparseable {sum(r['unparseable'] for r in rows)}  "
          f"tokens/q {sum(len(r['token_ids']) for r in rows)/len(rows):.1f}")
