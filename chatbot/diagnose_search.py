"""검색 진단: S 묶음 10문항에서 pool 10 과 pool 20 의 정답 청크 포함 여부와 검색 시간을 잰다 (LLM 호출 없음).

실행: .venv/bin/python -m chatbot.diagnose_search
같은 검색 질의(기준선 평가가 쓴 search_queries[0], 없으면 원 질문)와 같은 also=[원 질문]으로 두 pool을 비교한다.
리랭커는 임시 캐시 폴더로 바꿔 실제 CrossEncoder 시간을 재고(디스크 캐시 적중 방지), 모델은 warm-up 1회로 미리 불러 둔다.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

from pipeline.score import is_hit

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "results" / "chatbot_eval_pool10.json"
OUT = ROOT / "results" / "chatbot_search_diag.md"
POOLS = (10, 20)
K = 8


def gold_in(found: list, golds: list[str]) -> bool:
    """검색된 청크 중 하나라도 정답 문장 중 하나를 공식 hit 규칙(bigram 커버리지)으로 맞히는가."""
    return any(is_hit(g, c.text) for g in golds for c in found)


def was_searched(status: str, search_queries: list) -> bool:
    """기준선 턴이 실제로 약관 검색을 했는가 (범위 밖·개요 응답이거나 검색 질의가 없으면 검색 안 함)."""
    return bool(search_queries) and status not in ("out_of_scope", "overview")


def classify_missed(cases: list[dict], in_found: list[bool]) -> tuple[list[str], list[str]]:
    """(후보에는 있으나 인용 실패, 기준선에서 검색 안 함) 문항 id 목록. 검색 안 한 문항은 인용 실패로 세지 않는다."""
    cited_fail, not_searched = [], []
    for c, found in zip(cases, in_found):
        if not c["searched"]:
            not_searched.append(c["id"])
        elif found and not c["baseline_hit"]:
            cited_fail.append(c["id"])
    return cited_fail, not_searched


def _load_cases() -> list[dict]:
    from chatbot import eval_scenarios as sc
    items = {i["id"]: i for i in json.loads((ROOT / "data" / "eval_v2.json").read_text(encoding="utf-8"))["items"]}
    rows = {r["scenario"]: r for r in json.loads(BASELINE.read_text(encoding="utf-8"))["rows"]}
    cases = []
    for qid in sc.S_IDS:
        it, r = items[qid], rows[f"S-{qid}"]
        sq = r["search_queries"]
        cases.append({"id": qid, "question": it["question"], "golds": it["golds"],
                      "query": sq[0] if sq else it["question"], "no_query": not sq, "baseline_hit": r["gold_hit"],
                      "searched": was_searched(r["status"], sq)})
    return cases


def _measure(pool: int, cases: list[dict]) -> list[dict]:
    from chatbot.service import build_deps
    from pipeline.retrieve_v2 import RERANK_MODEL
    from pipeline.run_grid import RerankCache
    os.environ["CHATBOT_POOL"] = str(pool)
    deps, _llm, pipe = build_deps()
    with tempfile.TemporaryDirectory() as tmp:
        pipe.reranker = RerankCache(RERANK_MODEL, root=Path(tmp))
        deps.search("보험금 청구 서류 제출 방법", K, None, ["보험금 청구 절차"])  # warm-up: 모델 적재
        out = []
        for c in cases:
            contract = deps.detect_contract(c["question"])
            t0 = time.perf_counter()
            found = deps.search(c["query"], K, contract, [c["question"]])
            sec = time.perf_counter() - t0
            out.append({"in_found": gold_in(found, c["golds"]), "in_pool": gold_in(pipe.last.get("pool", []), c["golds"]),
                        "sec": sec, "contract": contract})
            print(f"[pool{pool} {c['id']}] found={out[-1]['in_found']} pool={out[-1]['in_pool']} {sec:.2f}s",
                  file=sys.stderr, flush=True)
    return out


def render(cases: list[dict], res: dict[int, list[dict]]) -> str:
    a, b = POOLS
    yn = lambda v: "O" if v else "X"  # noqa: E731
    lines = ["# 검색 진단: pool 10 vs 20", "",
             f"S 묶음 {len(cases)}문항, 같은 검색 질의로 `search(k={K})`를 실행 (LLM 호출 없음). "
             "'결과'는 상위 8개 안, '후보'는 리랭크 전 pool 안에 정답 청크가 있는지 본다. "
             "시간은 리랭커 warm-up 뒤 문항별 검색 1회(임시 캐시, 디스크 캐시 미사용)다.", "",
             f"| 문항 | 계약 필터 | 기준선 인용 적중 | 결과 pool{a} | 결과 pool{b} | 후보 pool{a} | 후보 pool{b} | 시간 pool{a}(초) | 시간 pool{b}(초) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, c in enumerate(cases):
        ra, rb = res[a][i], res[b][i]
        note = " (질의 없음→원 질문)" if c["no_query"] else ""
        lines.append(f"| q{c['id'][1:]}{note} | {ra['contract'] or '-'} | {yn(c['baseline_hit'])} | {yn(ra['in_found'])} | {yn(rb['in_found'])} "
                     f"| {yn(ra['in_pool'])} | {yn(rb['in_pool'])} | {ra['sec']:.2f} | {rb['sec']:.2f} |")
    n = len(cases)
    cnt = lambda p, k: sum(r[k] for r in res[p])  # noqa: E731
    med = {p: statistics.median(r["sec"] for r in res[p]) for p in POOLS}
    lines += ["", f"- 정답 청크가 결과(top {K})에 든 문항: pool{a} {cnt(a, 'in_found')}/{n}, pool{b} {cnt(b, 'in_found')}/{n}",
              f"- 정답 청크가 후보에 든 문항: pool{a} {cnt(a, 'in_pool')}/{n}, pool{b} {cnt(b, 'in_pool')}/{n}",
              f"- 기준선(pool10) 인용 적중: {sum(bool(c['baseline_hit']) for c in cases)}/{n}",
              f"- 검색 시간 중앙값: pool{a} {med[a]:.2f}초, pool{b} {med[b]:.2f}초 (최대 {max(r['sec'] for r in res[a]):.2f} / {max(r['sec'] for r in res[b]):.2f}초)", ""]
    cited_fail, not_searched = classify_missed(cases, [r["in_found"] for r in res[a]])
    better = cnt(b, "in_found") > cnt(a, "in_found")
    ok_time = med[b] <= 20  # 한 턴 중앙값 20초 기준의 검색 단계 부분만 본다. 최종 결정은 전체 턴 시간으로 한다.
    verdict = "pool 20 채택 후보" if better and ok_time else "pool 10 유지"
    lines.append(f"판정(후보): {verdict} (pool20이 결과 정답 포함 {'더 많음' if better else '더 많지 않음'}, "
                 f"검색 시간 중앙값 {med[b]:.2f}초). 후보에는 있으나 인용 실패(기준선 gold_hit=False): "
                 f"{', '.join(cited_fail) or '없음'}. "
                 f"기준선에서 검색 안 함(범위 오판정): {', '.join(not_searched) or '없음'}")
    return "\n".join(lines) + "\n"


def main() -> None:
    cases = _load_cases()
    res = {p: _measure(p, cases) for p in POOLS}
    OUT.write_text(render(cases, res), encoding="utf-8")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
