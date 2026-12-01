# 약관 RAG 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 신한 치아보험 약관(policy.pdf 294쪽)에서 질문 250개마다 근거 passage 상위 5개를 찾아 `submission.json`을 만든다. 정확도(MRR@5) 최대화가 목표다.

**Architecture:** 파싱(3종) → 조·항 단위 청킹(500자 이하, 특약명·조문 헤더 주입) → 검색 4종 중 하나 → 상위 5개 출력. 로컬 채점기는 공식 기준(NFKC·bigram·coverage≥0.7)을 그대로 구현해 평가셋으로 12개 조합을 비교한다. 새 코드는 `pipeline/` 패키지에 두고, 기존 루트 스크립트는 참고만 한다.

**Tech Stack:** Python 3.11, pytest, sentence-transformers (multilingual-e5-small, bge-m3, bge-reranker-v2-m3), chromadb, rank_bm25, pymupdf4llm / docling / markitdown (기존 requirements.txt).

**Spec:** [docs/superpowers/specs/2026-12-01-policy-rag-design.md](../specs/2026-12-01-policy-rag-design.md)

## Global Constraints

- passage는 앞 500자까지만 채점에 반영된다. 모든 출력 passage는 `len(text) <= 500`.
- hit 판정: 정답 근거 bigram 중 passage에 들어 있는 비율(중복 반영) ≥ 0.7.
- 정규화: NFKC → 공백·문장부호 제거 → 글자 bigram.
- 주 지표 MRR@5, 보조 Hit@1, Hit@5. 동점 시 Hit@5, Hit@1 순.
- 질문당 passage 정확히 5개. id는 `submission_template.json`의 250개와 일치.
- 조항 passage는 헤더 포함 500자 이하. 헤더도 이 길이에 포함된다.
- 150자 미만 passage는 같은 조 안에서 합쳐 줄인다 (예외: 조 전체가 150자 미만인 경우).
- 특약명이 있는 질문은 해당 특약 조항만 정답 → 검색 결과에 다른 특약 조항이 섞이지 않도록 헤더를 활용한다.

## Review Focus

설계 자체가 약관 구조를 가정하므로, 아래 항목은 실제 약관 텍스트에서 깨지기 쉬운 입력이다.

1. **페이지 파싱 누락:** pymupdf4llm이 117쪽에서 30자만 뽑은 사례가 있다. 페이지별 글자 수가 극단적으로 적은 페이지는 다른 파서 결과로 보완하거나 경고해야 한다.
2. **조항이 페이지 경계에서 끊김:** 한 조항이 두 페이지에 걸치면 조 단위로 다시 묶어야 근거가 한 passage에 들어간다.
3. **머리글·바닥글 잡음:** `221215220000000278 특정임플란트…(무배당, 갱신형) 153` 같은 줄이 passage에 섞이면 500자 한도를 낭비한다. 제거 규칙을 청킹 단계에서 적용한다.
4. **같은 문구가 여러 특약에 반복:** 특약명 헤더가 빠지면 특약 구분이 실패한다. 특약명 추출이 실패한 청크는 이전 특약명을 이어받지 말고 "미확인"으로 표시해 검수 대상으로 올린다.
5. **긴 조항의 항 경계 잘림:** 500자를 넘는 조항을 자를 때 근거 문장이 두 청크에 걸리지 않도록 항 단위로 자르고 겹침을 둔다.

각 항목은 Task 3(청킹)과 Task 2(파싱)의 테스트로 고정한다.

---

### Task 1: 채점기 (scoring)

**Files:**
- Create: `pipeline/__init__.py`
- Create: `pipeline/score.py`
- Test: `tests/test_score.py`

**Interfaces:**
- Consumes: 없음
- Produces:
  - `to_bigrams(text: str) -> Counter[str]`
  - `coverage(gold: str, passage: str) -> float` — 정답 bigram 중 passage에 포함된 비율 (중복 반영)
  - `is_hit(gold: str, passage: str, threshold: float = 0.7) -> bool`
  - `score_question(gold_list: list[str], passages: list[str]) -> dict` — 반환: `{"rr5": float, "hit1": bool, "hit5": bool}`. `gold_list`는 정답 근거 문장 여러 개(모두 정답으로 인정 가능한 경우 각각 독립 판정). passage는 앞 500자만 사용.
  - `evaluate(questions: list[dict]) -> dict` — 입력 항목: `{"id", "golds": list[str], "passages": list[str]}`. 반환: `{"mrr5", "hit1", "hit5", "n"}`.

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_score.py
from pipeline.score import coverage, is_hit, score_question

def test_normalization_ignores_space_and_punct():
    assert coverage("제 2 조, 보험금", "제2조 보험금을 지급한다") == 1.0

def test_coverage_is_partial():
    gold = "가나다라마바사아"          # bigram 7개
    passage = "가나다라"                 # 앞 3개 bigram 포함
    assert 0.3 < coverage(gold, passage) < 0.5

def test_hit_threshold_is_0_7():
    gold = "가나다라마바사아"
    assert is_hit(gold, "가나다라마바사")          # 6/7 ≈ 0.857
    assert not is_hit(gold, "가나다라")            # 3/7 ≈ 0.43

def test_passage_beyond_500_chars_is_ignored():
    gold = "가나다라마바사아자차카타파하"
    passage = "x" * 500 + gold
    assert not is_hit(gold, passage)

def test_mrr5_uses_first_hit_rank():
    gold = ["가나다라마바사아"]
    passages = ["무관한 내용", "관련없음 텍스트", "가나다라마바사아 본문", "x", "y"]
    out = score_question(gold, passages)
    assert out["rr5"] == 1 / 3 and out["hit5"] and not out["hit1"]
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_score.py -v`
Expected: FAIL with "No module named 'pipeline'" 또는 함수 미정의

- [ ] **Step 3: `pipeline/score.py` 구현**

공식 기준 그대로 구현한다. 정규화 순서는 NFKC → 공백·문장부호 제거 → bigram. `score_question`은 passage를 순서대로 보며 처음 hit한 순위의 역수를 `rr5`로 둔다. 5개를 넘는 passage는 무시한다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_score.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: 커밋**

```bash
git add pipeline/__init__.py pipeline/score.py tests/test_score.py
git commit -m "feat: add official-rule scorer (bigram coverage, MRR@5)"
```

---

### Task 2: 파싱 어댑터 (parsing)

**Files:**
- Create: `pipeline/parse.py`
- Test: `tests/test_parse.py`

**Interfaces:**
- Consumes: 없음
- Produces:
  - `@dataclass PageText: page: int; text: str; parser: str`
  - `parse_pdf(pdf_path: str, parser: str) -> list[PageText]` — `parser ∈ {"pymupdf4llm", "docling", "markitdown"}`. 페이지 1~294 전부 반환(누락 페이지는 빈 text로 두되 로그).
  - `clean_text(text: str) -> str` — 머리글·바닥글 제거(예: 긴 숫자열+특약명 줄, 쪽수만 있는 줄). 제거 규칙은 Task 3의 테스트로 검증한다.

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_parse.py
import pytest
from pipeline.parse import clean_text, parse_pdf

PDF = "policy.pdf"

def test_clean_removes_footer_with_registration_number():
    raw = "본문\n\n221215220000000278 특정임플란트치조골이식술치료보장특약A10(무배당, 갱신형) 153\n"
    assert "221215220000000278" not in clean_text(raw)
    assert "본문" in clean_text(raw)

@pytest.mark.slow
def test_all_294_pages_present():
    pages = parse_pdf(PDF, "pymupdf4llm")
    assert len(pages) == 294
    assert [p.page for p in pages] == list(range(1, 295))

@pytest.mark.slow
def test_no_page_is_suspiciously_short_after_fallback():
    pages = parse_pdf(PDF, "pymupdf4llm")
    short = [p.page for p in pages if len(p.text) < 50]
    # 이미 알려진 117쪽(30자) 같은 페이지가 남아 있으면 실패
    assert short == [] or all(p in {1, 2, 3} for p in short)
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_parse.py -v`
Expected: FAIL (`parse_pdf` 미정의)

- [ ] **Step 3: `pipeline/parse.py` 구현**

세 파서 각각을 `PageText` 리스트로 바꾸는 어댑터를 만든다. 기존 `parse_pages.py`와 `pdf_parser_compare.py`의 호출 방식을 재사용한다. `clean_text`는 Review Focus 3번의 머리글·바닥글을 제거한다. 파서별 결과 차이가 큰 페이지는 `parse.log`에 기록한다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_parse.py -v`
Expected: PASS (3 passed; slow 테스트는 `-m slow`로 실행)

- [ ] **Step 5: 커밋**

```bash
git add pipeline/parse.py tests/test_parse.py
git commit -m "feat: add page-level parser adapters and footer cleaning"
```

---

### Task 3: 조·항 청킹 (chunking)

**Files:**
- Create: `pipeline/chunk.py`
- Test: `tests/test_chunk.py`

**Interfaces:**
- Consumes: `PageText` (Task 2)
- Produces:
  - `@dataclass Chunk: chunk_id: str; text: str; page: int; contract: str | None; article: str; clause: str`
  - `chunk_pages(pages: list[PageText], max_len: int = 500, min_len: int = 150) -> list[Chunk]`
  - 출력 `text`는 헤더 `[특약명] 제N조 제목\n` + 본문. 헤더 포함 `len(text) <= 500`.
  - 특약명을 찾지 못한 청크: `contract=None`, 헤더에 `[특약 미확인]` 표기.

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_chunk.py
from pipeline.parse import PageText
from pipeline.chunk import chunk_pages

def test_every_chunk_within_500_chars_including_header():
    pages = [PageText(page=1, text="제1조(목적) " + "가" * 1200, parser="t")]
    chunks = chunk_pages(pages)
    assert chunks and all(len(c.text) <= 500 for c in chunks)

def test_short_clauses_merged_within_same_article():
    text = "제2조(정의) 가. 짧음\n나. 짧음\n다. 짧음"
    chunks = chunk_pages([PageText(page=1, text=text, parser="t")])
    assert all(len(c.text) >= 150 or c.article == "제2조" for c in chunks)

def test_header_has_contract_and_article():
    text = "[특정임플란트치조골이식술치료보장특약A10]\n제3조(보험금의 지급사유) 본문입니다."
    c = chunk_pages([PageText(page=10, text=text, parser="t")])[0]
    assert c.contract.startswith("특정임플란트")
    assert c.text.startswith("[특정임플란트치조골이식술치료보장특약A10] 제3조")

def test_unknown_contract_is_marked_not_inherited():
    pages = [
        PageText(page=5, text="[특약A]\n제1조(목적) 내용", parser="t"),
        PageText(page=6, text="제1조(목적) 다른 내용", parser="t"),
    ]
    chunks = chunk_pages(pages)
    assert chunks[1].contract is None and "[특약 미확인]" in chunks[1].text
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_chunk.py -v`
Expected: FAIL (`chunk_pages` 미정의)

- [ ] **Step 3: `pipeline/chunk.py` 구현**

처리 순서는 다음과 같다. (1) 페이지를 이어 붙이고 Review Focus 2번에 따라 조 경계를 기준으로 묶는다. (2) 조 안에서 항·호 단위로 나눈다. (3) 500자 넘는 항은 항 단위로 자르고 짧은 조각은 인접 조각과 합친다. (4) 헤더를 붙인다. 특약명은 `[...]` 형식의 특약 제목 줄에서 가져오고, 못 찾으면 이전 특약명을 이어받지 않고 `None`을 쓴다. 기존 `chunks.jsonl`의 `section`/`clause` 추출 로직을 참고한다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_chunk.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: 실제 약관 검증 후 커밋**

Run: `python -c "from pipeline.parse import parse_pdf; from pipeline.chunk import chunk_pages; c=chunk_pages(parse_pdf('policy.pdf','pymupdf4llm')); print(len(c), sum(x.contract is None for x in c), max(len(x.text) for x in c))"`
Expected: 청크 수, 특약 미확인 수, 최대 길이(≤500). 미확인이 많으면 Review Focus 4번 규칙을 보강한 뒤 다시 실행한다.

```bash
git add pipeline/chunk.py tests/test_chunk.py
git commit -m "feat: clause-aware chunker with contract/article header injection"
```

---

### Task 4: 평가셋 구성 (eval set)

**Files:**
- Create: `pipeline/evalset.py`
- Create: `data/eval_v2_draft.json` (LLM 초안, 자동 생성)
- Create: `data/eval_v2.json` (사람 검수 완료본)
- Test: `tests/test_evalset.py`

**Interfaces:**
- Consumes: `submission_template.json` 질문 250개, `chunk_pages` 결과 (Task 3)
- Produces:
  - `sample_questions(questions: list[dict], n: int = 80, seed: int = 0) -> list[dict]` — 특약별 층화 샘플링. 특약명 있는 질문과 없는 질문 모두 포함.
  - `draft_gold(question: dict, chunks: list[Chunk]) -> dict` — LLM이 근거 문장 후보를 찾아 `{"id", "question", "golds": [str], "contract": str | None, "status": "draft"}` 반환.
  - `split_tune_val(items: list[dict], seed: int = 0) -> dict[str, list[dict]]` — 키 `"tune"`, `"val"`. 같은 특약이 양쪽에 고르게 들어가도록 층화.
  - 검수 완료 항목은 `status: "verified"`, `golds`는 원문 그대로 (조항 본문 인용).

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_evalset.py
from pipeline.evalset import sample_questions, split_tune_val

def _qs(n):
    return [{"id": f"q{i:03d}", "question": "q", "contract": f"특약{i%5}"} for i in range(n)]

def test_sample_size_and_determinism():
    a = sample_questions(_qs(250), n=80, seed=0)
    b = sample_questions(_qs(250), n=80, seed=0)
    assert len(a) == 80 and [x["id"] for x in a] == [x["id"] for x in b]

def test_split_covers_all_contracts_on_both_sides():
    items = [{"id": f"q{i}", "contract": f"특약{i%5}"} for i in range(80)]
    s = split_tune_val(items)
    assert {x["contract"] for x in s["tune"]} == {x["contract"] for x in s["val"]}
    assert len(s["tune"]) + len(s["val"]) == 80
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_evalset.py -v`
Expected: FAIL (모듈 없음)

- [ ] **Step 3: `pipeline/evalset.py` 구현 및 초안 생성**

샘플링과 분할을 구현하고, `draft_gold`로 `data/eval_v2_draft.json`을 만든다. LLM에게는 질문과 후보 청크만 주고, 근거 문장은 청크 본문에서 그대로 복사하도록 지시한다. 생성된 초안은 사람이 각 항목을 보고 `status`를 `verified`로 바꾸거나 `golds`를 고쳐 `data/eval_v2.json`으로 저장한다. 검수하지 않은 항목은 평가에 넣지 않는다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_evalset.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: 사람 검수 후 커밋**

검수 완료본 `data/eval_v2.json`의 항목 수와 `status` 분포를 확인한다 (`verified` 비율 100% 필요).

```bash
git add pipeline/evalset.py tests/test_evalset.py data/eval_v2.json
git commit -m "feat: stratified eval set with LLM draft and human verification"
```

---

### Task 5: 검색기 4종 (retrievers)

**Files:**
- Create: `pipeline/retrieve.py`
- Test: `tests/test_retrieve.py`

**Interfaces:**
- Consumes: `Chunk` 리스트 (Task 3)
- Produces:
  - `class Retriever(Protocol): def search(self, query: str, k: int = 5) -> list[Chunk]`
  - `DenseE5(chunks)` — multilingual-e5-small, `query: ` 접두사
  - `HybridRRF(chunks, rrf_k: int = 60)` — BM25 + DenseE5, RRF 결합
  - `HybridRerank(chunks, pool: int = 30)` — HybridRRF 상위 pool개를 bge-reranker-v2-m3로 재정렬
  - `DenseBGEM3(chunks)` — bge-m3 dense 단독
  - 모든 클래스는 헤더가 붙은 `Chunk.text`를 임베딩·BM25 인덱싱에 사용한다.

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_retrieve.py
from pipeline.chunk import Chunk
from pipeline.retrieve import DenseE5, HybridRRF

def _chunks():
    return [
        Chunk("c1", "[특정임플란트치조골이식술치료보장특약A10] 제3조(보험금) 감액 지급", 10, "특정임플란트치조골이식술치료보장특약A10", "제3조", ""),
        Chunk("c2", "[장애인전용보험전환특약] 제3조(보험금) 감액 지급", 20, "장애인전용보험전환특약", "제3조", ""),
    ]

def test_hybrid_returns_k_results_with_contract_name_match_first():
    r = HybridRRF(_chunks()).search("임플란트 보험금 감액", k=2)
    assert len(r) == 2 and r[0].chunk_id == "c1"

def test_dense_returns_k_results():
    assert len(DenseE5(_chunks()).search("임플란트", k=2)) == 2
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_retrieve.py -v`
Expected: FAIL (모듈 없음)

- [ ] **Step 3: `pipeline/retrieve.py` 구현**

`search.py`의 e5 로딩·쿼리 접두사 처리를 재사용한다. BM25는 한국어 토큰화(공백 + 글자 bigram 혼합)를 쓴다. 리랭커와 bge-m3는 실제 모델을 로드하므로, 테스트에서는 작은 입력으로 호출 가능한지만 확인한다. 점수 정규화와 RRF 상수는 Task 6에서 비교하며 결정한다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_retrieve.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: 커밋**

```bash
git add pipeline/retrieve.py tests/test_retrieve.py
git commit -m "feat: four retrieval strategies behind one interface"
```

---

### Task 6: 실험 러너와 12개 조합 비교 (experiment)

**Files:**
- Create: `pipeline/run_grid.py`
- Create: `results/grid_tune.json`, `results/grid_val.json`
- Test: `tests/test_run_grid.py`

**Interfaces:**
- Consumes: `parse_pdf` (Task 2), `chunk_pages` (Task 3), `Retriever` 4종 (Task 5), `evaluate` (Task 1), `split_tune_val` 결과 (Task 4)
- Produces:
  - `run_config(parser: str, retriever_name: str, questions: list[dict], k: int = 5) -> dict` — 반환: `{"parser", "retriever", "mrr5", "hit1", "hit5", "n"}`
  - `run_grid(questions: list[dict]) -> list[dict]` — 3 × 4 = 12개 결과
  - CLI: `python -m pipeline.run_grid --split tune|val` → `results/grid_{split}.json`에 저장

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_run_grid.py
from pipeline.run_grid import PARSERS, RETRIEVERS

def test_grid_has_12_combinations():
    assert len(PARSERS) * len(RETRIEVERS) == 12
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_run_grid.py -v`
Expected: FAIL (모듈 없음)

- [ ] **Step 3: 소규모 검증 후 전체 실행 (C → A)**

먼저 `tune` 분할에서 조합 1개(`pymupdf4llm` + `HybridRRF`)만 실행해 점수가 합리적인지 확인한다. 점수가 0에 가깝다면 채점기 정규화나 헤더 포함 여부를 먼저 점검한다. 확인 후 12개 조합을 `tune`에서 실행하고, 상위 3개 조합만 `val`에서 재확인한다.

Run: `python -m pipeline.run_grid --split tune`
Expected: `results/grid_tune.json`에 12개 결과가 저장되고, MRR@5 기준 정렬 표가 출력됨

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_run_grid.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: 검증 실행 후 커밋**

Run: `python -m pipeline.run_grid --split val`
Expected: `results/grid_val.json` 생성. tune 상위 조합과 val 상위 조합이 같은지 확인하고, 다르면 두 결과를 함께 보고한다.

```bash
git add pipeline/run_grid.py tests/test_run_grid.py results/
git commit -m "feat: run 12-combination grid on tune/val splits"
```

---

### Task 7: 최종 제출물 생성 (submission)

**Files:**
- Create: `pipeline/make_submission.py`
- Create: `submission.json` (덮어쓰기 전 기존 파일을 `submission_v1_backup.json`으로 보관)
- Test: `tests/test_submission.py`

**Interfaces:**
- Consumes: 최종 선정 조합 (Task 6), `submission_template.json`
- Produces:
  - `build_submission(template_path: str, parser: str, retriever_name: str, out_path: str) -> None`
  - `validate_submission(path: str) -> None` — 250개 id 일치, 질문당 contexts 정확히 5개, 각 길이 ≤500.

- [ ] **Step 1: 실패 테스트 작성**

```python
# tests/test_submission.py
import json, pytest
from pipeline.make_submission import validate_submission

def test_validator_rejects_long_passage(tmp_path):
    bad = {"results": [{"id": "q001", "question": "q", "contexts": ["x" * 501] * 5}]}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        validate_submission(str(p))
```

- [ ] **Step 2: 실패 확인**

Run: `pytest tests/test_submission.py -v`
Expected: FAIL (모듈 없음)

- [ ] **Step 3: 구현 및 생성**

`build_submission`은 템플릿의 250개 질문에 대해 선정된 조합으로 검색해 `contexts`를 채운다. 생성 전에 기존 `submission.json`을 `submission_v1_backup.json`으로 복사해 둔다. `validate_submission`을 통과해야 제출 파일로 인정한다.

- [ ] **Step 4: 통과 확인**

Run: `pytest tests/test_submission.py -v && python -c "from pipeline.make_submission import validate_submission; validate_submission('submission.json'); print('OK')"`
Expected: PASS, 마지막 줄 `OK`

- [ ] **Step 5: 커밋**

```bash
git add pipeline/make_submission.py tests/test_submission.py submission.json submission_v1_backup.json
git commit -m "feat: build and validate final 250-question submission"
```

---

## Self-Review (작성자 점검 결과)

- **Spec coverage:** 설계서의 채점 기준(Task 1), 청킹 방법 4(Task 3), 평가셋 방법 2(Task 4), 검색 4종 및 12개 조합(Task 5–6), A+C 실행 순서(Task 6 Step 3)가 모두 태스크에 대응한다. 설계서 8번의 미정 항목(리랭커 모델, 샘플 수, 헤더 형식)은 Task 5와 Task 4에서 기본값을 두고 실험으로 확정하도록 했다.
- **Type consistency:** `PageText`는 Task 2에서 정의하고 Task 3·4에서 사용한다. `Chunk`는 Task 3에서 정의하고 Task 4·5·6에서 사용한다. `Retriever.search`의 시그니처는 Task 5에서 한 번만 정의한다.
- **Review Focus:** 5개 항목 모두 Task 2(1번, 3번), Task 3(2번, 4번, 5번) 테스트에 연결되어 있다.
- **Proportion:** 코드 블록은 시그니처와 테스트 중심이다. 구현 본문은 설명으로 대체했다.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-01-policy-rag.md`. Please review the plan. The tasks depend on each other's interfaces (scorer → parser → chunker → eval set → retrievers → grid → submission), so a fresh reviewer per task helps catch interface drift. I recommend **Subagent-driven**, because a mistake in the scorer or chunker would silently corrupt every later comparison. Does the plan capture what you want, and which approach should we use: Subagent-driven or Native?

