"""서비스용 검색 설정과 Deps 조립.

순위 제출용 최종 설정(results/selection_v2.json: 질의 재작성 + Opus 재정렬, 질문당 ~25초)은 실시간 상담에
느려서, 서비스는 재작성·LLM 재정렬을 끄고(02단계가 대화 반영 재작성을 맡는다) pool을 줄인다.
환경변수 CHATBOT_POOL로 pool을 바꿀 수 있다.
"""
from __future__ import annotations

import html
import os
import re
import threading
from collections import OrderedDict

from chatbot.flow import Deps
from chatbot.llm import Llm
from pipeline.evalset import question_contract
from pipeline.retrieve_v2 import V2Config, V2Pipeline

_LOCK = threading.Lock()
_TITLE = re.compile(r"(제\d+조(?:의\d+)?)\s*[\(（]?\s*([^\n\)）]{2,40}?)\s*[\)）]?\s*$", re.M)


def build_outline(chunks: list) -> str:
    """약관 전체 구조(주계약 조항 제목, 특약·별첨의 쪽 범위)를 문서 구조에서 직접 만든 안내문. LLM·검색을 쓰지 않는다."""
    by: OrderedDict = OrderedDict()
    for c in chunks:
        d = by.setdefault(c.contract or "주계약", {"min": c.page, "max": c.page, "titles": OrderedDict()})
        d["min"], d["max"] = min(d["min"], c.page), max(d["max"], c.page)
        if c.article and "의" not in c.article and c.article not in d["titles"]:
            m = next((m for m in _TITLE.finditer(c.text) if m.group(1) == c.article), None)
            d["titles"][c.article] = (m.group(2).strip() if m else "", c.page)
    main = by.pop("주계약", None)
    lines = ["**약관 전체 구성**: 주계약 약관 1개와 특약 " + str(sum("특약" in k for k in by)) + "개, 별첨(법 조문·분류표)으로 이뤄져 있습니다. "
             "특약은 고객이 가입한 것만 적용됩니다."]
    if main:
        lines += ["", f"**주계약** ({main['min']}~{main['max']}쪽) 주요 조항"]
        lines += [f"- {a} {t} ({p}쪽)".replace("  ", " ") for a, (t, p) in main["titles"].items()]
    lines += ["", "**특약·별첨**"]
    for k, d in by.items():
        name = re.sub(r"\(.*?\)", "", k).strip()
        lines.append(f"- {name} ({d['min']}~{d['max']}쪽)")
    lines += ["", "어느 부분이 궁금하신가요? 예: 보장 범위, 보험금 지급 조건, 면책(지급하지 않는 경우), 청구·해지 절차, "
                  "특정 특약의 내용. 특약명이나 상황을 알려 주시면 해당 조항을 찾아 안내합니다."]
    return "\n".join(lines)


_NOTICE = re.compile(r"^\s*<[^<>]*>\s*")
_HEAD = re.compile(r"^(\d+(?:-\d+)?)\.\s+(\S.*)$")


def _annex1_titles(chunks: list) -> list[str]:
    """별첨1 청크 앞머리의 번호 제목("N. 제목")을 문서 순서대로, 번호 중복 없이 모은다."""
    seen: set[str] = set()
    out: list[tuple] = []
    for c in chunks:
        if "별첨1" not in (c.contract or ""):
            continue
        text = _NOTICE.sub("", re.sub(r"^\s*\[[^\]]*\]\s*", "", html.unescape(c.text)))
        text = _NOTICE.sub("", text)  # 머리말 뒤 개정 안내 "<...>"
        for line in text.split("\n"):
            m = _HEAD.match(line.strip())
            if not m:
                break
            num, title = m.group(1), m.group(2).strip()
            for i in range(4, len(title) // 2 + 1):  # 제목이 그대로 한 번 더 반복되면 앞쪽만
                if title[i:].lstrip().startswith(title[:i].rstrip()):
                    title = title[:i].rstrip()
                    break
            if len(title) > 40:
                title = title[:40].rstrip() + "…"
            if num not in seen:
                seen.add(num)
                out.append((tuple(int(x) for x in num.split("-")), f"{num}. {title}"))
    return [t for _, t in sorted(out)]  # 청크 순서가 번호 순서와 다를 수 있어 번호로 정렬


_ARTICLE = re.compile(r"제(\d+)조(?:의(\d+))?\([^)]{1,30}\)")


def _main_articles(chunks: list) -> list[str]:
    """주계약 청크 텍스트에서 조 제목("제32조(…)")을 모아 조 번호 순으로 돌려준다."""
    found: dict[str, tuple] = {}
    for c in chunks:
        if (c.contract or "") != "주계약":
            continue
        for m in _ARTICLE.finditer(html.unescape(c.text)):
            found.setdefault(m.group(0), (int(m.group(1)), int(m.group(2) or 0)))
    return [t for t, _ in sorted(found.items(), key=lambda kv: kv[1])]


def build_scope(chunks: list) -> str:
    """라우팅 프롬프트에 넣는 약관 구성 목록(섹션별 한 줄). 청크의 contract 값에서 만든다. 사람이 쓰지 않는다."""
    from pipeline import run_grid
    names = run_grid.contract_names(chunks)
    main = [n for n in names if n == "주계약"]
    riders = [n for n in names if "특약" in n and not n.startswith("별첨")]
    annex = [n for n in names if n.startswith("별첨")]
    lines = []
    if main:
        lines.append("주계약: 주계약(보험기간·보험료 납입·청구·해지·고지의무 등 계약 공통 조항)")
    if riders:
        lines.append(f"특약 {len(riders)}개: " + ", ".join(riders))
    if annex:
        lines.append(f"별첨 {len(annex)}개: " + ", ".join(annex))
    arts = _main_articles(chunks)
    if arts:
        lines.append("주계약 조항: " + "; ".join(arts))
    titles = _annex1_titles(chunks)
    if titles:
        lines.append("별첨1 수록 법령: " + "; ".join(titles))
    return "\n".join(lines)


def build_deps(llm: Llm | None = None) -> tuple[Deps, Llm, V2Pipeline]:
    from pipeline import run_grid
    chunks = run_grid.get_chunks("docling")
    names = [n for n in run_grid.contract_names(chunks) if "특약" in n]
    # rewrite=True는 "추가 질의를 RRF로 융합"하는 스위치다. 추가 질의는 LLM 재작성 대신 flow가 넘기는
    # 독립 질문(also)이다. 캐시된 평가에서 +qr은 작은 pool의 검색 누락을 크게 줄였다.
    cfg = V2Config(first_stage="hybrid", pool=int(os.environ.get("CHATBOT_POOL", "10")),
                   rewrite=True, llm=None, contract_filter=True)
    extra: dict = {"also": []}
    pipe = V2Pipeline(chunks, cfg, rewriter=lambda q: list(extra["also"]))
    llm = llm or Llm()

    def search(query: str, k: int, contract: str | None, also: list[str] | None = None):
        with _LOCK:  # 파이프라인은 직전 질의 상태(self.last)를 쓰므로 한 번에 하나씩
            extra["also"] = list(also or [])
            return pipe.search(query, k, contract)

    outline = build_outline(chunks)
    return Deps(llm=llm.call, search=search, contract_names=names, overview=lambda: outline, scope=build_scope(chunks),
                detect_contract=lambda q: question_contract(q, names)), llm, pipe
