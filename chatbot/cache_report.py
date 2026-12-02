"""Prefix cache 측정: data/chat_logs/turns.jsonl의 호출 기록에서 단계별 캐시 hit 비율·비용·지연을 집계한다.

hit 비율 = cache_read / (input + cache_read + cache_create). 첫 호출은 cache_create가 크고, 같은 시스템 프롬프트를
쓰는 뒤 호출은 cache_read가 생긴다. `claude -p`가 호출마다 붙이는 기본 프롬프트(약 2.5k 토큰)가 공통 prefix다.
실행: .venv/bin/python -m chatbot.cache_report [로그경로]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "data" / "chat_logs" / "turns.jsonl"


def collect(path: Path = LOG) -> list[dict]:
    calls = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                calls += json.loads(line).get("llm_calls", [])
    return calls


def _hit(rows: list[dict]) -> float:
    read = sum(r.get("cache_read") or 0 for r in rows)
    total = read + sum((r.get("input_tokens") or 0) + (r.get("cache_create") or 0) for r in rows)
    return read / total if total else 0.0


def report(calls: list[dict]) -> str:
    by = defaultdict(list)
    for c in calls:
        by[c["step"]].append(c)
    lines = ["| 단계 | 호출 | hit 비율 | 평균 지연(s) | 평균 비용($) | 평균 출력토큰 |", "|---|---|---|---|---|---|"]
    for step in sorted(by) + ["전체"]:
        rows = calls if step == "전체" else by[step]
        n = len(rows)
        lines.append(f"| {step} | {n} | {_hit(rows):.1%} | {sum(r['sec'] for r in rows) / n:.1f} | "
                     f"{sum(r['cost'] for r in rows) / n:.4f} | "
                     f"{sum(r.get('output_tokens') or 0 for r in rows) / n:.0f} |")
    read = sum(c.get("cache_read") or 0 for c in calls)
    create = sum(c.get("cache_create") or 0 for c in calls)
    lines += ["", f"입력 토큰 합: 캐시 읽기 {read:,} / 캐시 생성 {create:,}. 단계마다 시스템 프롬프트가 달라 공유되는 prefix는 "
                  "`claude -p`의 기본 프롬프트(약 2.5k 토큰)뿐이라 hit 비율이 낮다."]
    return "\n".join(lines)


if __name__ == "__main__":
    calls = collect(Path(sys.argv[1]) if len(sys.argv) > 1 else LOG)
    print(report(calls) if calls else "기록이 없습니다. 먼저 챗봇으로 대화하세요.")
