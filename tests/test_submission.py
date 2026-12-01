# tests/test_submission.py
import json, pytest
from pipeline.make_submission import validate_submission

def test_validator_rejects_long_passage(tmp_path):
    bad = {"results": [{"id": "q001", "question": "q", "contexts": ["x" * 501] * 5}]}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_submission(str(p))


# ---------- 추가 테스트 ----------

from pipeline import make_submission, run_grid
from pipeline.chunk import Chunk


def _write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    return str(path)


def _template(tmp_path, ids=("q001", "q002")):
    return _write(tmp_path / "template.json",
                  {"results": [{"id": i, "question": f"질문 {i}", "contexts": []} for i in ids]})


def _good(ids=("q001", "q002")):
    return {"results": [{"id": i, "question": f"질문 {i}",
                         "contexts": [f"{i} 문단 {j}" for j in range(5)]} for i in ids]}


def _check(tmp_path, sub):
    tpl = _template(tmp_path)
    p = _write(tmp_path / "s.json", sub)
    validate_submission(p, template_path=tpl)


def test_validator_accepts_good(tmp_path):
    _check(tmp_path, _good())


def test_validator_accepts_exactly_500_chars(tmp_path):
    sub = _good()
    sub["results"][0]["contexts"][0] = "가" * 500
    _check(tmp_path, sub)


def test_validator_rejects_501_chars(tmp_path):
    sub = _good()
    sub["results"][1]["contexts"][4] = "가" * 501
    with pytest.raises(ValueError, match="500"):
        _check(tmp_path, sub)


def test_validator_rejects_wrong_id_set(tmp_path):
    sub = _good(("q001", "q003"))
    with pytest.raises(ValueError, match="id"):
        _check(tmp_path, sub)


def test_validator_rejects_missing_question(tmp_path):
    sub = _good(("q001",))
    with pytest.raises(ValueError, match="id"):
        _check(tmp_path, sub)


def test_validator_rejects_wrong_order(tmp_path):
    sub = _good(("q002", "q001"))
    with pytest.raises(ValueError, match="order"):
        _check(tmp_path, sub)


@pytest.mark.parametrize("n", [0, 4, 6])
def test_validator_rejects_not_five_contexts(tmp_path, n):
    sub = _good()
    sub["results"][0]["contexts"] = [f"문단 {j}" for j in range(n)]
    with pytest.raises(ValueError, match="5"):
        _check(tmp_path, sub)


@pytest.mark.parametrize("empty", ["", "   \n"])
def test_validator_rejects_empty_context(tmp_path, empty):
    sub = _good()
    sub["results"][1]["contexts"][2] = empty
    with pytest.raises(ValueError, match="empty"):
        _check(tmp_path, sub)


def test_validator_rejects_non_string_context(tmp_path):
    sub = _good()
    sub["results"][1]["contexts"][2] = None
    with pytest.raises(ValueError):
        _check(tmp_path, sub)


def test_validator_rejects_duplicate_contexts(tmp_path):
    sub = _good()
    sub["results"][0]["contexts"][3] = sub["results"][0]["contexts"][1]
    with pytest.raises(ValueError, match="duplicate"):
        _check(tmp_path, sub)


# ---------- build_submission: selection 파일을 그대로 따른다 ----------

class _StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def search(self, query, k=5):
        self.calls.append(query)
        # 질의마다 결정적으로 다른 순서
        off = sum(map(ord, query)) % len(self.chunks)
        rot = self.chunks[off:] + self.chunks[:off]
        return rot[:k]


def _chunks():
    out = []
    for i in range(8):
        contract = "치아보험특약A" if i % 2 else "주계약"
        out.append(Chunk(f"stub-{i:05d}", f"[{contract}] 제{i}조\n본문 {i}", i + 1, contract, f"제{i}조", ""))
    return out


@pytest.fixture
def stub(monkeypatch):
    chunks = _chunks()
    seen = {}

    def get_chunks(parser):
        seen.setdefault("parsers", []).append(parser)
        return chunks

    def get_retriever(parser, retriever):
        seen.setdefault("configs", []).append((parser, retriever))
        r = _StubRetriever(chunks)
        seen["r"] = r
        return r

    monkeypatch.setattr(run_grid, "get_chunks", get_chunks)
    monkeypatch.setattr(run_grid, "get_retriever", get_retriever)
    return chunks, seen


def _selection(tmp_path, parser="docling", retriever="hybrid_rrf", cf=False):
    return _write(tmp_path / "selection.json",
                  {"parser": parser, "retriever": retriever, "contract_filter": cf, "reason": "x"})


def test_build_reads_selection_and_writes_valid_file(tmp_path, stub):
    chunks, seen = stub
    tpl = _template(tmp_path)
    out = tmp_path / "submission.json"
    make_submission.build_submission(tpl, str(out), selection_path=_selection(tmp_path, "markitdown", "dense_e5"))
    assert seen["configs"] == [("markitdown", "dense_e5")]
    sub = json.loads(out.read_text(encoding="utf-8"))
    tmpl = json.loads(open(tpl, encoding="utf-8").read())
    assert [(r["id"], r["question"]) for r in sub["results"]] == \
           [(r["id"], r["question"]) for r in tmpl["results"]]
    for r in sub["results"]:
        expected = [c.text for c in _StubRetriever(chunks).search(r["question"], 5)]
        assert r["contexts"] == expected  # 청크 전문(헤더 포함), 순위 순서
    validate_submission(str(out), template_path=tpl)


def test_build_applies_contract_filter_from_selection(tmp_path, stub):
    chunks, _ = stub
    tpl = _write(tmp_path / "template.json", {"results": [
        {"id": "q001", "question": "치아보험특약A에서 보장하나요?", "contexts": []},
        {"id": "q002", "question": "주계약 질문", "contexts": []}]})
    out = tmp_path / "submission.json"
    make_submission.build_submission(tpl, str(out), selection_path=_selection(tmp_path, cf=True))
    sub = json.loads(out.read_text(encoding="utf-8"))
    rider = {c.text for c in chunks if c.contract == "치아보험특약A"}
    # 특약 청크가 4개뿐이므로 앞 4개는 특약, 마지막은 나머지로 채움
    assert set(sub["results"][0]["contexts"][:4]) == rider
    assert sub["results"][0]["contexts"][4] not in rider
    validate_submission(str(out), template_path=tpl)


def test_build_rejects_unknown_selection(tmp_path, stub):
    tpl = _template(tmp_path)
    with pytest.raises(ValueError):
        make_submission.build_submission(tpl, str(tmp_path / "o.json"),
                                         selection_path=_selection(tmp_path, retriever="nope"))


def test_build_backs_up_existing_once(tmp_path, stub):
    tpl = _template(tmp_path)
    out = tmp_path / "submission.json"
    out.write_text("OLD", encoding="utf-8")
    sel = _selection(tmp_path)
    make_submission.build_submission(tpl, str(out), selection_path=sel)
    backup = tmp_path / "submission_v1_backup.json"
    assert backup.read_text(encoding="utf-8") == "OLD"
    make_submission.build_submission(tpl, str(out), selection_path=sel)
    assert backup.read_text(encoding="utf-8") == "OLD"  # 이미 있으면 덮어쓰지 않는다


def test_validator_rejects_changed_question_text(tmp_path):
    sub = _good()
    sub["results"][1]["question"] = "다른 질문"
    with pytest.raises(ValueError, match="question"):
        _check(tmp_path, sub)
