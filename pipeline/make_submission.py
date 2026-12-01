"""최종 제출물(Task 7): 선정된 조합으로 템플릿 250개 질문의 contexts를 채우고 검증한다.

- 조합은 results/selection.json(parser, retriever, contract_filter) 하나만 따른다. 검색기는
  run_grid의 팩토리(get_chunks / get_retriever / _search)로 만들므로 그리드에서 평가한 순위와
  같다(hybrid_rerank는 run_grid.CachedRerank, 재정렬 점수 디스크 캐시 사용).
- contexts = 순위 순서의 청크 전문(헤더 줄 포함) 정확히 5개. id·question·순서는 템플릿 그대로.
- 쓰기 전에 기존 out 파일을 <stem>_v1_backup<suffix>로 한 번만 복사해 둔다.
- 재실행: 재정렬 점수 캐시(data/cache/rerank/)가 있어 이미 계산한 질문은 즉시 끝난다.
- CLI: python -m pipeline.make_submission [--template ...] [--out ...] [--selection ...]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from pipeline import run_grid
from pipeline.evalset import question_contract
from pipeline.score import TOP_K

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "submission_template.json"
SUBMISSION = ROOT / "submission.json"
SELECTION = ROOT / "results" / "selection.json"
MAX_CHARS = 500


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _load(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_submission(sub: dict, template: dict) -> None:
    """규칙 위반이면 ValueError."""
    if not isinstance(sub, dict) or not isinstance(sub.get("results"), list):
        raise ValueError("submission must be {'results': [...]}")
    got = [r.get("id") if isinstance(r, dict) else None for r in sub["results"]]
    want = [r["id"] for r in template["results"]]
    if len(set(got)) != len(got):
        raise ValueError("duplicate ids in submission")
    if set(got) != set(want):
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want), key=str)
        raise ValueError(f"id set differs from template: missing {missing[:5]} "
                         f"({len(missing)}), extra {extra[:5]} ({len(extra)})")
    if got != want:
        i = next(i for i, (a, b) in enumerate(zip(got, want)) if a != b)
        raise ValueError(f"id order differs from template at position {i}: {got[i]} != {want[i]}")
    for r, t in zip(sub["results"], template["results"]):
        qid, ctx = r["id"], r.get("contexts")
        if r.get("question") != t.get("question"):
            raise ValueError(f"{qid}: question text differs from template")
        if not isinstance(ctx, list) or len(ctx) != TOP_K:
            n = len(ctx) if isinstance(ctx, list) else type(ctx).__name__
            raise ValueError(f"{qid}: expected exactly {TOP_K} contexts, got {n}")
        for j, c in enumerate(ctx):
            if not isinstance(c, str):
                raise ValueError(f"{qid}: context {j} is not a string")
            if not c.strip():
                raise ValueError(f"{qid}: context {j} is empty")
            if len(c) > MAX_CHARS:
                raise ValueError(f"{qid}: context {j} has {len(c)} chars > {MAX_CHARS}")
        if len(set(ctx)) != len(ctx):
            raise ValueError(f"{qid}: duplicate contexts")


def validate_submission(path: str, template_path: str = str(TEMPLATE)) -> None:
    """템플릿과 id 집합·순서·질문 문장 일치, 질문당 contexts 정확히 5개, 각 1..500자, 질문 내 중복 없음."""
    check_submission(_load(path), _load(template_path))


def _backup(out: Path) -> Path | None:
    backup = out.with_name(f"{out.stem}_v1_backup{out.suffix}")
    if out.exists() and not backup.exists():
        shutil.copy2(out, backup)
        _log(f"[submit] backed up {out.name} -> {backup.name}")
        return backup
    return None


def _write_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def build_submission(template_path: str, out_path: str, selection_path: str = str(SELECTION)) -> None:
    sel = _load(selection_path)
    parser, retriever, cf = run_grid.parse_config(
        run_grid.config_name(sel["parser"], sel["retriever"], bool(sel.get("contract_filter"))))
    name = run_grid.config_name(parser, retriever, cf)
    template = _load(template_path)
    items = template["results"]
    _log(f"[submit] config={name} questions={len(items)}")

    chunks = run_grid.get_chunks(parser)
    names = run_grid.contract_names(chunks)
    r = run_grid.get_retriever(parser, retriever)

    results = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        contract = question_contract(it["question"], names) if cf else None
        tq = time.perf_counter()
        out, _ = run_grid._search(r, it["question"], TOP_K, contract)
        results.append({"id": it["id"], "question": it["question"], "contexts": [c.text for c in out]})
        el = time.perf_counter() - t0
        _log(f"[submit] {i}/{len(items)} {it['id']} {time.perf_counter() - tq:.1f}s "
             f"elapsed={el:.0f}s eta={el / i * (len(items) - i):.0f}s")

    sub = {"results": results}
    check_submission(sub, template)
    out = Path(out_path)
    _backup(out)
    _write_atomic(out, sub)
    _log(f"[submit] wrote {out} in {time.perf_counter() - t0:.0f}s")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", default=str(TEMPLATE))
    ap.add_argument("--out", default=str(SUBMISSION))
    ap.add_argument("--selection", default=str(SELECTION))
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.validate_only:
        build_submission(args.template, args.out, args.selection)
    validate_submission(args.out, args.template)
    print("OK")


if __name__ == "__main__":
    main()
