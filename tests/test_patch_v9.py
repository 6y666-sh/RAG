# tests/test_patch_v9.py — v9: docling이 빠뜨린 원문 줄 탐지, 패치 창, 글리프 정리, 특약 필터, 판정 규칙
import pytest

from pipeline import retrieve_v2
from pipeline.chunk import Chunk
from pipeline.patch_v9 import (
    action_for,
    build_contexts,
    clean_glyphs,
    filter_by_contract,
    group_segments,
    judge_key,
    line_kind,
    missing_flags,
    norm,
    parse_verdict,
    patch_window,
)


@pytest.fixture(autouse=True)
def _isolated_spend(monkeypatch):
    monkeypatch.setattr(retrieve_v2, "_SPENT", {"usd": 0.0, "init": True})


# ---------- 글리프 · 정규화 ----------

def test_clean_glyphs_maps_brackets_and_strips_controls():
    s = "보험금(<부표1>뺵보험금 지급기준표뺶참조)\x01을\x01 지급 숔총칙 숕장해"
    out = clean_glyphs(s)
    assert "뺵" not in out and "뺶" not in out and "\x01" not in out
    assert "「보험금 지급기준표」" in out
    assert "숔" not in out and "숕" not in out
    assert "을 지급" in out


def test_norm_removes_space_punct_controls_and_unescapes():
    assert norm("제5조  보험금(&lt;부표1&gt;)\x01 지급") == norm("제5조보험금<부표1>지급")
    assert norm("가, 나. 다") == "가나다"


# ---------- 빠진 줄 탐지 ----------

def test_missing_flags_marks_absent_lines_and_ignores_short():
    big = norm("1) 어깨뼈(견갑골)에 뚜렷한 기형을 남긴 때 15 나. 장해판정기준")
    lines = ["1) 어깨뼈(견갑골)에 뚜렷한 기형을 남긴 때",
             "2) 빗장뼈(쇄골), 가슴뼈(흉골), 갈비뼈(늑골)에 뚜렷",
             "한 기형을",
             "나. 장해판정기준"]
    flags = missing_flags(lines, big, min_len=12)
    assert flags == [False, True, None, None]


def test_line_kind_filters_footer_toc_gwan_and_article_titles():
    names = {norm("특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)")}
    assert line_kind("221215220000000282", names) == "footer"
    assert line_kind("특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)", names) == "footer"
    assert line_kind("SHINHAN LIFE", names) == "footer"
    assert line_kind("- 22 -", names) == "footer"
    assert line_kind("제6관  특약의 해지 및 해약환급금 등 ", names) == "gwan"
    assert line_kind("제5조  보험금 등을 지급하지 않는 사유", names) == "article_title"
    assert line_kind("제3조 보험금의 지급사유 ··········· 12", names) == "toc"
    assert line_kind("제5조 보험금을 지급하지 않는 사유에 해당하는 경우에는 지급하지 않습니다.", names) is None
    assert line_kind("2) 빗장뼈(쇄골), 가슴뼈(흉골), 갈비뼈(늑골)에 뚜렷한 기형을 남긴 때", names) is None


def test_group_segments_merges_runs_absorbs_short_gaps_and_drops_small():
    lines = ["본문 A 있는 줄입니다 길게 길게", "빠진 줄 하나 길게 길게 길게 길게", "짧은줄",
             "빠진 줄 둘 길게 길게 길게 길게 길게", "본문 B 있는 줄입니다 길게", "빠짐 작음 열두자이상임"]
    flags = [False, True, None, True, False, True]
    segs = group_segments(7, lines, flags, min_chars=20)
    assert len(segs) == 1
    s = segs[0]
    assert (s["page"], s["start"], s["end"]) == (7, 1, 3)
    assert "짧은줄" in s["text"] and "빠진 줄 둘" in s["text"]


def test_group_segments_drops_noise_lines():
    lines = ["제6관  특약의 해지 및 해약환급금 등", "221215220000000282"]
    segs = group_segments(3, lines, [True, True], min_chars=5, contract_norms=set())
    assert segs == []


# ---------- 패치 창 ----------

_PAGE = ["- 22 -",
         "7. 체간골의 장해",
         "가. 장해의 분류",
         "장해의 분류",
         "지급률",
         "1) 어깨뼈(견갑골)나 골반뼈(장골, 제2천추 이하의 천골, 미골, 좌골 포함)에 뚜렷",
         "한 기형을 남긴 때",
         "2) 빗장뼈(쇄골), 가슴뼈(흉골), 갈비뼈(늑골)에 뚜렷한 기형을 남긴 때",
         "15",
         "10",
         "나. 장해판정기준",
         "1) ‘체간골’이라 함은 어깨뼈(견갑골), 골반뼈를 말하며 이를 모두 동일한 부위로 본다. " * 3,
         "SHINHAN LIFE",
         "276"]


def test_patch_window_contains_segment_and_context_and_fits():
    seg = {"page": 276, "start": 5, "end": 7}
    w = patch_window(_PAGE, seg, next_lines=None, limit=500)
    assert len(w) <= 500
    for ln in _PAGE[5:8]:
        assert ln in w
    assert "장해의 분류" in w  # 표 머리글
    assert w.index("1) 어깨뼈") < w.index("2) 빗장뼈")
    assert "SHINHAN LIFE" not in w and "- 22 -" not in w


def test_patch_window_starts_at_clause_marker_line():
    lines = ["다른 조항 끝 문장입니다.", "② 회사는 다음 각 호의 경우 보험금을", "지급하지 않습니다. 빠진 줄 길게 길게"]
    seg = {"page": 1, "start": 2, "end": 2}
    w = patch_window(lines, seg, limit=500)
    assert w.startswith("다른 조항") or w.splitlines()[0].startswith("②") or "② 회사는" in w
    assert "② 회사는" in w and lines[2] in w


def test_patch_window_long_segment_is_capped():
    lines = ["가" * 300, "나" * 300]
    w = patch_window(lines, {"page": 1, "start": 0, "end": 1}, limit=500)
    assert len(w) <= 500


def test_patch_window_uses_next_page_when_segment_at_bottom():
    lines = ["본문 첫 줄", "(주) 특약보험기간 중 발생한 재해를 직접적인 원인으로", "221215220000000282", "161"]
    nxt = ["갱신계약에서 치료를 받은 경우에는 삭감없이 지급합니다.", "다음 내용"]
    w = patch_window(lines, {"page": 161, "start": 1, "end": 1}, next_lines=nxt, limit=500)
    assert "갱신계약에서" in w and "221215220000000282" not in w


def test_patch_window_cleans_glyphs():
    lines = ["약정한 보험금(<부표1>뺵보험금 지급기준표뺶참조)을 지급합니다 길게 길게"]
    w = patch_window(lines, {"page": 1, "start": 0, "end": 0}, limit=500)
    assert "뺵" not in w and "「보험금 지급기준표」" in w


# ---------- 특약 필터 ----------

def _p(cid, contract):
    return Chunk(cid, f"text {cid}", 1, contract, "", "")


def test_filter_by_contract_named_rider_only():
    ps = [_p("a", "주계약"), _p("b", "특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형)"), _p("c", "다른특약(무배당)")]
    assert [p.chunk_id for p in filter_by_contract(ps, None)] == ["a", "b", "c"]
    assert [p.chunk_id for p in filter_by_contract(ps, "특정임플란트치조골이식술치료보장특약A10")] == ["b"]
    assert filter_by_contract(ps, "없는특약") == []


# ---------- 판정 · 결정 ----------

def test_parse_verdict_maps_labels_by_order():
    assert parse_verdict({"choice": "A"}, patch_first=True) == "patch"
    assert parse_verdict({"choice": "A"}, patch_first=False) == "current"
    assert parse_verdict({"choice": "B"}, patch_first=False) == "patch"
    assert parse_verdict({"choice": "both"}, patch_first=True) == "both"
    assert parse_verdict({"choice": "zzz"}, patch_first=True) == "neither"


def test_judge_key_depends_on_order():
    assert judge_key("q", "P", "C", True) != judge_key("q", "P", "C", False)


def test_action_rule():
    assert action_for(["patch", "patch"]) == "rank1"
    assert action_for(["both", "both"]) == "rank2"
    assert action_for(["patch", "both"]) is None
    assert action_for(["patch", "current"]) is None
    assert action_for(["neither", "neither"]) is None
    assert action_for(["patch"]) is None


def test_build_contexts_rank1_rank2_and_unchanged_identity():
    old = ["o1", "o2", "o3", "o4", "o5"]
    assert build_contexts(old, "P", "rank1") == ["P", "o1", "o2", "o3", "o4"]
    assert build_contexts(old, "P", "rank2") == ["o1", "P", "o2", "o3", "o4"]
    same = build_contexts(old, "P", None)
    assert same is old
    assert build_contexts(["P", "o2", "o3", "o4", "o5"], "P", "rank1") == ["P", "o2", "o3", "o4", "o5"]
    assert build_contexts(["o1", "P", "o3", "o4", "o5"], "P", "rank1") == ["P", "o1", "o3", "o4", "o5"]


def test_keep_pair_margin_in_logit_space_or_overlap():
    from pipeline.patch_v9 import keep_pair
    assert keep_pair(0.966, 0.972, 0.0)          # 로짓 차 < 1
    assert not keep_pair(0.57, 0.89, 0.10)       # 로짓 차 ~1.8
    assert keep_pair(0.57, 0.89, 0.44)           # 겹침 >= 0.25
    assert not keep_pair(0.0, 1.0, 0.24)


def test_product_footer_line_and_window_start_at_marker():
    assert line_kind("ThePride신한우리아이치아보험PlusⅢ(무배당, 갱신형)") == "footer"
    lines = ["앞 문장 중간에서 이어지는 줄", "14) 다른 항목의 정의 문장", "이어지는 줄", "2) 빠진 표 행 길게 길게 길게 길게"]
    w = patch_window(lines, {"page": 1, "start": 3, "end": 3}, limit=500, header_lines=0)
    assert w.startswith("14)")
