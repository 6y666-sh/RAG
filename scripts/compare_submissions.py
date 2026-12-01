"""Score several submission files on the local eval set (data/eval_v2.json) with the official-rule scorer.

Usage: python scripts/compare_submissions.py name=path [name=path ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pipeline.score import evaluate, score_question  # noqa: E402

items = json.load(open(ROOT / "data" / "eval_v2.json"))["items"]


def load_contexts(path: Path) -> dict[str, list[str]]:
    data = json.load(open(path))
    rows = data["results"] if isinstance(data, dict) else data
    return {r["id"]: r.get("contexts", []) for r in rows}


subs = {}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    subs[name] = load_contexts(Path(path))

print(f"eval set: {len(items)} questions "
      f"(tune {sum(i['split'] == 'tune' for i in items)}, val {sum(i['split'] == 'val' for i in items)})\n")
header = f"{'submission':<22}{'split':<7}{'MRR@5':>8}{'Hit@1':>8}{'Hit@5':>8}"
print(header)
print("-" * len(header))
ranks = {}
for name, ctx in subs.items():
    for split in ["tune", "val", "all"]:
        qs = [i for i in items if split == "all" or i["split"] == split]
        res = evaluate([{"id": i["id"], "golds": i["golds"], "passages": ctx.get(i["id"], [])} for i in qs])
        print(f"{name:<22}{split:<7}{res['mrr5']:>8.4f}{res['hit1']:>8.4f}{res['hit5']:>8.4f}")
    ranks[name] = {}
    for i in items:
        rr = score_question(i["golds"], ctx.get(i["id"], []))["rr5"]
        ranks[name][i["id"]] = round(1 / rr) if rr else 0
    print()

print("rank distribution (0 = not in top 5):")
for name, r in ranks.items():
    dist = {}
    for v in r.values():
        dist[v] = dist.get(v, 0) + 1
    print(f"  {name:<20} {dict(sorted(dist.items()))}")

names = list(subs)
if len(names) >= 2:
    a, b = names[-2], names[-1]
    better = [q for q in ranks[a] if (ranks[b][q] or 9) < (ranks[a][q] or 9)]
    worse = [q for q in ranks[a] if (ranks[b][q] or 9) > (ranks[a][q] or 9)]
    print(f"\n{b} vs {a}: better on {len(better)} {better}")
    print(f"{b} vs {a}: worse on {len(worse)} {worse}")
