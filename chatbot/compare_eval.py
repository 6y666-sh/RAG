"""기준선·개선판 요약(chatbot_eval_<tag>_summary.json)을 비교하는 Markdown 표."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results"


def _frac(s: dict, key: str, total_key: str | None) -> str:
    v = s.get(key)
    if v is None:
        return "-"
    t = s.get(total_key) if total_key else None
    return f"{v}/{t}" if t is not None else str(v)


def _num(s: dict, key: str) -> str:
    v = s.get(key)
    return "-" if v is None else f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _over(s: dict) -> str:
    v = s.get("over_ask")
    return "-" if v is None else str(len(v))


# (라벨, 값 포맷터, 목표 문구, 달성 판정(개선판 요약 -> bool|None))
def _ge(key: str, n: float):
    return lambda s: None if s.get(key) is None else s[key] >= n


ROWS = [
    ("상태 적중 (기존 31턴)", lambda s: _frac(s, "status_ok_31", "status_ok_31_total"),
     "30/31 이상", _ge("status_ok_31", 30)),
    ("상태 적중 (신규 X턴)", lambda s: _frac(s, "status_ok_new", "status_ok_new_total"), "-", None),
    ("N4·N5 되묻기", lambda s: _frac(s, "needs_info_ok", None) + ("/2" if s.get("needs_info_ok") is not None else ""),
     "2/2", _ge("needs_info_ok", 2)),
    ("N2·S-q049 범위", lambda s: _frac(s, "scope_ok", None) + ("/2" if s.get("scope_ok") is not None else ""),
     "2/2", _ge("scope_ok", 2)),
    ("근거 적중", lambda s: _frac(s, "gold_hit", "gold_total"), "7/10 이상", _ge("gold_hit", 7)),
    ("턴 시간 중앙값(초)", lambda s: _num(s, "turn_median"), "15~20초",
     lambda s: None if s.get("turn_median") is None else s["turn_median"] <= 20),
    ("턴 시간 최대(초)", lambda s: _num(s, "turn_max"), "-", None),
    ("비용", lambda s: _num(s, "cost"), "-", None),
    ("과잉 되묻기 수", _over, "-", None),
]


def compare(base: dict, new: dict) -> str:
    lines = ["| 항목 | 기준선 | 개선판 | 목표 |", "|---|---|---|---|"]
    for label, fmt, target, met in ROWS:
        mark = ""
        if met is not None:
            r = met(new)
            mark = "" if r is None else " ✓" if r else " ✗"
        lines.append(f"| {label} | {fmt(base)} | {fmt(new)} | {target}{mark} |")
    return "\n".join(lines)


def load(tag: str) -> dict:
    return json.loads((OUT / f"chatbot_eval_{tag}_summary.json").read_text(encoding="utf-8"))


def main(base_tag: str, new_tag: str) -> None:
    print(compare(load(base_tag), load(new_tag)))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -m chatbot.compare_eval <base_tag> <new_tag>")
    main(sys.argv[1], sys.argv[2])
