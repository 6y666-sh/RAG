"""공식 채점 규칙: 정규화된 문자 bigram 커버리지와 MRR@5."""
from __future__ import annotations

import unicodedata
from collections import Counter

PASSAGE_CHARS = 500
TOP_K = 5
DEFAULT_THRESHOLD = 0.7


def _normalize(text: str) -> str:
    """NFKC 정규화 후 공백과 문장부호를 제거한다."""
    text = unicodedata.normalize("NFKC", text)
    return "".join(
        ch for ch in text
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def to_bigrams(text: str) -> Counter[str]:
    s = _normalize(text)
    return Counter(s[i:i + 2] for i in range(len(s) - 1))


def coverage(gold: str, passage: str) -> float:
    """정답 bigram 중 passage에 포함된 비율 (중복 횟수 반영)."""
    g = to_bigrams(gold)
    total = sum(g.values())
    if total == 0:
        return 0.0
    p = to_bigrams(passage)
    return sum(min(c, p[b]) for b, c in g.items()) / total


def is_hit(gold: str, passage: str, threshold: float = DEFAULT_THRESHOLD) -> bool:
    return coverage(gold, passage[:PASSAGE_CHARS]) >= threshold


def score_question(gold_list: list[str], passages: list[str]) -> dict:
    """상위 5개 passage 중 어느 정답 문장이라도 처음 hit한 순위로 rr5를 계산한다."""
    for rank, passage in enumerate(passages[:TOP_K], start=1):
        if any(is_hit(gold, passage) for gold in gold_list):
            return {"rr5": 1.0 / rank, "hit1": rank == 1, "hit5": True}
    return {"rr5": 0.0, "hit1": False, "hit5": False}


def evaluate(questions: list[dict]) -> dict:
    """입력 항목 {"id", "golds", "passages"} → {"mrr5", "hit1", "hit5", "n"}."""
    n = len(questions)
    if n == 0:
        return {"mrr5": 0.0, "hit1": 0.0, "hit5": 0.0, "n": 0}
    results = [score_question(q["golds"], q["passages"]) for q in questions]
    return {
        "mrr5": sum(r["rr5"] for r in results) / n,
        "hit1": sum(r["hit1"] for r in results) / n,
        "hit5": sum(r["hit5"] for r in results) / n,
        "n": n,
    }
