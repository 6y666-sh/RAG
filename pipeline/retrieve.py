"""검색기 4종: 같은 인터페이스(`search(query, k) -> list[Chunk]`)로 Task 6에서 비교한다.

- DenseE5      : intfloat/multilingual-e5-small ("query: " / "passage: " 접두사, 정규화)
- HybridRRF    : 자체 구현 BM25(Okapi, k1=1.5, b=0.75) + DenseE5, RRF(rrf_k=60, 각 상위 100)
- HybridRerank : HybridRRF 상위 pool개를 BAAI/bge-reranker-v2-m3 CrossEncoder로 재정렬
- DenseBGEM3   : BAAI/bge-m3 dense 단독(접두사 없음, 정규화)

모든 검색기는 헤더가 붙은 Chunk.text 전체를 색인한다. 결과는 결정적이다: 점수가 같으면
청크 순서(인덱스)가 앞선 것이 먼저 온다. 반환 개수는 정확히 min(k, len(chunks)).

passage 임베딩은 data/cache/emb/<model-slug>/<sha1>.npy 에 캐시하고(sha1은 청크 id+text를
이어 붙인 값), 모델은 프로세스당 한 번만 필요할 때 로드한다.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Protocol

import numpy as np

from pipeline.chunk import Chunk

ROOT = Path(__file__).resolve().parent.parent
EMB_CACHE = ROOT / "data" / "cache" / "emb"

E5_MODEL = "intfloat/multilingual-e5-small"
BGEM3_MODEL = "BAAI/bge-m3"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
RRF_DEPTH = 100
RERANK_POOL = 30


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[Chunk]: ...


def _top(scores: np.ndarray, k: int) -> list[int]:
    """점수 내림차순, 동점은 인덱스 오름차순(안정 정렬)."""
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order[: max(0, min(k, len(scores)))]]


# ---------- 모델 / 임베딩 캐시 ----------

_MODELS: dict[tuple[str, str], object] = {}


def _sentence_model(name: str):
    key = ("st", name)
    if key not in _MODELS:
        from sentence_transformers import SentenceTransformer

        _MODELS[key] = SentenceTransformer(name, device="cpu")
    return _MODELS[key]


def _cross_encoder(name: str):
    key = ("ce", name)
    if key not in _MODELS:
        from sentence_transformers import CrossEncoder

        _MODELS[key] = CrossEncoder(name, device="cpu")
    return _MODELS[key]


def _chunks_digest(chunks: list[Chunk]) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(c.chunk_id.encode("utf-8"))
        h.update(b"\x1f")
        h.update(c.text.encode("utf-8"))
        h.update(b"\x1e")
    return h.hexdigest()


def _passage_embeddings(model_name: str, chunks: list[Chunk], prefix: str = "") -> np.ndarray:
    path = EMB_CACHE / model_name.replace("/", "__") / f"{_chunks_digest(chunks)}.npy"
    if path.exists():
        emb = np.load(path)
        if emb.shape[0] == len(chunks):
            return emb
    texts = [prefix + c.text for c in chunks]
    emb = _sentence_model(model_name).encode(
        texts, normalize_embeddings=True, batch_size=32, convert_to_numpy=True
    ).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, emb)
    tmp.replace(path)
    return emb


class _Dense:
    model_name = ""
    query_prefix = ""
    passage_prefix = ""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self.emb = (
            _passage_embeddings(self.model_name, self.chunks, self.passage_prefix)
            if self.chunks
            else np.zeros((0, 1), dtype=np.float32)
        )

    def scores(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros(0, dtype=np.float32)
        q = _sentence_model(self.model_name).encode(
            self.query_prefix + query, normalize_embeddings=True, convert_to_numpy=True
        ).astype(np.float32)
        return self.emb @ q

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        return [self.chunks[i] for i in _top(self.scores(query), k)]


class DenseE5(_Dense):
    model_name = E5_MODEL
    query_prefix = "query: "
    passage_prefix = "passage: "


class DenseBGEM3(_Dense):
    model_name = BGEM3_MODEL


# ---------- BM25 ----------

def _strip_punct(text: str) -> str:
    # 구두점(P*)·기호(S*)는 공백으로 바꿔 토큰 경계로 쓴다: "제3조(보험금)" -> "제3조", "보험금"
    return "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)


_WS = re.compile(r"\s+")


def tokenize(text: str) -> list[str]:
    """NFKC + 소문자 → 공백 토큰(구두점 제거) + 각 토큰의 글자 bigram."""
    text = unicodedata.normalize("NFKC", text).lower()
    words = [w for w in _WS.split(_strip_punct(text)) if w]
    bigrams = [w[i : i + 2] for w in words for i in range(len(w) - 1)]
    return words + bigrams


class BM25:
    """Okapi BM25 (idf = ln(1 + (N - df + 0.5) / (df + 0.5)))."""

    def __init__(self, chunks: list[Chunk], k1: float = BM25_K1, b: float = BM25_B):
        self.chunks = list(chunks)
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(c.text)) for c in self.chunks]
        lens = np.array([sum(d.values()) for d in docs], dtype=np.float64)
        n = len(docs)
        avgdl = float(lens.mean()) if n and lens.mean() > 0 else 1.0
        self._norm = k1 * (1 - b + b * lens / avgdl)  # 문서별 길이 정규화 항
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        tmp: dict[str, tuple[list[int], list[int]]] = {}
        for i, d in enumerate(docs):
            for t, f in d.items():
                ids, tfs = tmp.setdefault(t, ([], []))
                ids.append(i)
                tfs.append(f)
        self._idf: dict[str, float] = {}
        for t, (ids, tfs) in tmp.items():
            self._postings[t] = (np.array(ids), np.array(tfs, dtype=np.float64))
            df = len(ids)
            self._idf[t] = math.log(1 + (n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.chunks), dtype=np.float64)
        for t in tokenize(query):
            if t not in self._postings:
                continue
            ids, tf = self._postings[t]
            s[ids] += self._idf[t] * tf * (self.k1 + 1) / (tf + self._norm[ids])
        return s

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        return [self.chunks[i] for i in _top(self.scores(query), k)]


# ---------- 하이브리드 ----------

class HybridRRF:
    def __init__(self, chunks: list[Chunk], rrf_k: int = RRF_K, depth: int = RRF_DEPTH):
        self.chunks = list(chunks)
        self.rrf_k, self.depth = rrf_k, depth
        self.bm25 = BM25(self.chunks)
        self.dense = DenseE5(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks), dtype=np.float64)
        for ranker in (self.bm25, self.dense):
            for rank, i in enumerate(_top(ranker.scores(query), self.depth), start=1):
                fused[i] += 1.0 / (self.rrf_k + rank)
        return fused

    def ranked(self, query: str, n: int) -> list[int]:
        """RRF 순위 상위 n개의 청크 인덱스 (RRF 밖 청크는 인덱스 순으로 채움)."""
        return _top(self.scores(query), n)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        return [self.chunks[i] for i in self.ranked(query, k)]


class HybridRerank:
    def __init__(self, chunks: list[Chunk], pool: int = RERANK_POOL):
        self.chunks = list(chunks)
        self.pool = pool
        self.rrf = HybridRRF(self.chunks)

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        k = max(0, min(k, len(self.chunks)))
        if k == 0:
            return []
        cand = self.rrf.ranked(query, max(self.pool, k))
        pairs = [(query, self.chunks[i].text) for i in cand]
        sc = np.asarray(_cross_encoder(RERANK_MODEL).predict(pairs, batch_size=16), dtype=np.float64)
        # 동점이면 RRF 순위가 앞선 것 먼저
        return [self.chunks[cand[j]] for j in _top(sc, k)]


RETRIEVER_CLASSES = {
    "dense_e5": DenseE5,
    "hybrid_rrf": HybridRRF,
    "hybrid_rerank": HybridRerank,
    "dense_bgem3": DenseBGEM3,
}
