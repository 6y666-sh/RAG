"""Build a submission whose rank 1 comes from BASE and ranks 2-5 from OTHER (near-duplicates of rank 1 skipped).

Usage: python scripts/anchor_top1.py BASE.json OTHER.json OUT.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.score import coverage  # noqa: E402


def body(t: str) -> str:
    return t.split("\n", 1)[1] if t.startswith("[") and "\n" in t else t


def near_dup(a: str, b: str) -> bool:
    a, b = body(a), body(b)
    return coverage(a, b) >= 0.8 or coverage(b, a) >= 0.8


base_p, other_p, out_p = sys.argv[1:4]
base = json.load(open(base_p))
other = {r["id"]: r["contexts"] for r in json.load(open(other_p))["results"]}
for r in base["results"]:
    top1 = r["contexts"][0]
    rest = [c for c in other[r["id"]] if c != top1 and not near_dup(c, top1)]
    fill = [c for c in r["contexts"][1:] if c not in rest and not near_dup(c, top1)]
    out = ([top1] + rest + fill)[:5]
    for c in other[r["id"]] + r["contexts"]:  # last resort: allow near-duplicates, never exact duplicates
        if len(out) >= 5:
            break
        if c not in out:
            out.append(c)
    r["contexts"] = out
json.dump(base, open(out_p, "w"), ensure_ascii=False, indent=1)
print("wrote", out_p)
