"""벡터 검색: chroma_db의 'policy' 컬렉션에서 질문과 가까운 청크를 찾는다.

- 질문 임베딩 입력: 'query: ' + query (multilingual-e5-small, 정규화)
- 거리: 코사인. 반환 score = 유사도 = 1 - 코사인 거리 (1에 가까울수록 유사)
"""

import json
from functools import lru_cache
from pathlib import Path

import chromadb
from kiwipiepy import Kiwi
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "chroma_db"
CHUNKS_PATH = BASE / "chunks.jsonl"
COLLECTION = "policy"
MODEL_NAME = "intfloat/multilingual-e5-small"
QUERY_PREFIX = "query: "
RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

# BM25 토큰: 내용어만 (일반명사, 고유명사, 동사·형용사 어간, 어근, 외국어, 숫자)
# 조사(JX·JKB 등), 어미(EF 등), 대명사(NP), 관형사(MM), 의존명사(NNB)는 제외
BM25_TAGS = ("NNG", "NNP", "VV", "VA", "XR", "SL", "SN")
RRF_K = 60
CANDIDATES = 20


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME, device="cpu")


@lru_cache(maxsize=1)
def _collection():
    client = chromadb.PersistentClient(path=str(DB_PATH))
    return client.get_collection(COLLECTION)


def vector_search(query: str, k: int = 5) -> list[dict]:
    """질문과 가장 가까운 청크 k개를 유사도 내림차순으로 반환한다."""
    if not query.strip():
        return []
    emb = _model().encode(QUERY_PREFIX + query, normalize_embeddings=True).tolist()
    res = _collection().query(
        query_embeddings=[emb],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    out = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        out.append({
            "chunk_id": cid,
            "page": meta["page"],
            "clause": meta["clause"],
            "text": doc,
            "score": round(1.0 - float(dist), 4),
        })
    return out


# ---------- BM25 · 하이브리드 ----------

@lru_cache(maxsize=1)
def _kiwi() -> Kiwi:
    return Kiwi()


def tokenize(text: str) -> list[str]:
    """kiwipiepy 형태소 분석 후 내용어 형태만 남긴다."""
    return [t.form for t in _kiwi().tokenize(text) if t.tag in BM25_TAGS]


@lru_cache(maxsize=1)
def _chunks() -> dict[str, dict]:
    """chunks.jsonl을 chunk_id -> {chunk_id, page, clause, text} 로 읽는다 (BM25·하이브리드 공통)."""
    out = {}
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                c = json.loads(line)
                out[c["chunk_id"]] = {
                    "chunk_id": c["chunk_id"],
                    "page": c["page"],
                    "clause": c["clause"],
                    "text": c["text"],
                }
    return out


@lru_cache(maxsize=1)
def _bm25() -> BM25Okapi:
    return BM25Okapi([tokenize(c["text"]) for c in _chunks().values()])


def _bm25_ranked(query: str, n: int) -> list[tuple[str, float]]:
    """BM25 점수가 0보다 큰 청크 중 상위 n개 (chunk_id, 점수). 겹치는 내용어가 없으면 제외."""
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = _bm25().get_scores(tokens)
    ids = list(_chunks().keys())
    ranked = sorted(zip(ids, scores), key=lambda x: x[1], reverse=True)
    return [(cid, float(s)) for cid, s in ranked[:n] if s > 0]


def bm25_search(query: str, k: int = 5) -> list[dict]:
    """BM25 상위 k개. 반환 형식은 vector_search와 같다 (score = BM25 점수)."""
    chunks = _chunks()
    return [
        {**chunks[cid], "score": round(s, 4)}
        for cid, s in _bm25_ranked(query, k)
    ]


def _rrf_candidates(query: str, n: int = CANDIDATES) -> list[tuple[str, float]]:
    """Vector Top-n 과 BM25 Top-n 을 RRF(k=60)로 합친 순위 (chunk_id, RRF 점수)."""
    vec = vector_search(query, n)
    bm = _bm25_ranked(query, n)

    fused: dict[str, float] = {}
    for ranking in ([r["chunk_id"] for r in vec], [cid for cid, _ in bm]):
        for rank, cid in enumerate(ranking, 1):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


@lru_cache(maxsize=1)
def _reranker() -> CrossEncoder:
    return CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)


def rerank(query: str, chunk_ids: list[str]) -> list[tuple[str, float]]:
    """후보 청크를 교차 인코더로 채점해 (chunk_id, 리랭커 점수)를 점수 내림차순으로 반환한다."""
    if not chunk_ids:
        return []
    chunks = _chunks()
    pairs = [(query, chunks[cid]["text"]) for cid in chunk_ids]
    scores = _reranker().predict(pairs, batch_size=16)
    ranked = sorted(zip(chunk_ids, (float(s) for s in scores)), key=lambda x: x[1], reverse=True)
    return ranked


def hybrid_search(query: str, k: int = 5, rerank_top: bool = False) -> list[dict]:
    """Vector Top-20 + BM25 Top-20 을 RRF(k=60)로 합쳐 상위 k개를 반환한다.

    rerank_top=False: score = RRF 점수 (Σ 1/(60+순위))
    rerank_top=True : RRF 후보 20개를 리랭커로 다시 채점해 상위 k개를 고르고, score = 리랭커 점수
    """
    chunks = _chunks()
    cands = _rrf_candidates(query, CANDIDATES)
    if not rerank_top:
        return [{**chunks[cid], "score": round(score, 6)} for cid, score in cands[:k]]

    ranked = rerank(query, [cid for cid, _ in cands])[:k]
    return [{**chunks[cid], "score": round(score, 4)} for cid, score in ranked]


def retrieve(query: str, k: int = 5) -> list[dict]:
    """최종 검색: 하이브리드 후보 20개 -> 리랭커 -> 상위 k개. score = 리랭커 점수."""
    return hybrid_search(query, k, rerank_top=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        questions = [{"id": "adhoc", "question": " ".join(sys.argv[1:]), "in_policy": None}]
    else:
        questions = json.loads((BASE / "test_questions.json").read_text(encoding="utf-8"))
    for q in questions:
        print(f"\n[{q['id']}] {q['question']}  (in_policy={q['in_policy']})")
        for r in vector_search(q["question"], k=3):
            print(f"  {r['score']:.4f}  {r['page']}쪽  {r['clause'] or '(조항 없음)'}  {r['chunk_id']}")
