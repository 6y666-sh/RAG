"""Undo HTML entity escaping (e.g. &lt;부표1&gt; -> <부표1>) in every context of a submission.

docling's markdown export escapes < and >; the policy text itself has plain <부표N>. The escaped form adds
non-policy bigrams and wastes ~8 characters of the 500-char budget per reference.
Usage: python scripts/unescape_contexts.py IN.json OUT.json
"""
import html
import json
import re
import sys

src, out = sys.argv[1:3]
data = json.load(open(src))
changed = 0
for r in data["results"]:
    new = [html.unescape(c) for c in r["contexts"]]
    changed += sum(a != b for a, b in zip(new, r["contexts"]))
    r["contexts"] = new
left = sum(bool(re.search(r"&[a-zA-Z]+;|&#\d+;", c)) for r in data["results"] for c in r["contexts"])
json.dump(data, open(out, "w"), ensure_ascii=False, indent=1)
print(f"wrote {out}: {changed} contexts changed, {left} still contain entities")
