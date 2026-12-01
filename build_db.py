"""chunks.jsonl을 multilingual-e5-small로 임베딩해 chroma_db의 'policy' 컬렉션(코사인 거리)에 저장한다.

- 문서 임베딩 입력: 'passage: ' + text
- 메타데이터: page, section, clause
- 실행할 때마다 컬렉션을 새로 만든다.
"""

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE = Path(__file__).resolve().parent
JSONL_PATH = BASE / "chunks.jsonl"
DB_PATH = BASE / "chroma_db"
COLLECTION = "policy"
MODEL_NAME = "intfloat/multilingual-e5-small"
DOC_PREFIX = "passage: "


def load_chunks() -> list[dict]:
    with JSONL_PATH.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    chunks = load_chunks()
    print(f"청크 {len(chunks)}개 로드")

    model = SentenceTransformer(MODEL_NAME, device="cpu")
    embeddings = model.encode(
        [DOC_PREFIX + c["text"] for c in chunks],
        batch_size=16,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    client = chromadb.PersistentClient(path=str(DB_PATH))
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    col.add(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings.tolist(),
        metadatas=[
            {"page": int(c["page"]), "section": c["section"], "clause": c["clause"]}
            for c in chunks
        ],
    )
    print(f"컬렉션 '{COLLECTION}' 저장 완료: {col.count()}개, 거리=cosine, 경로={DB_PATH}")


if __name__ == "__main__":
    main()
