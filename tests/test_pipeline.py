"""
Fast, offline test of the full load -> chunk -> embed -> store pipeline.
Uses a deterministic hash-based fake embedder instead of downloading a
real model, so this runs anywhere with no network and no GPU.
"""
import hashlib
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.chunker import chunk_documents
from src.loader import load_documents
from src.vectorstore import ChromaStore

DIM = 32


class FakeEmbedder:
    """Deterministic, hash-based fake embeddings — same text -> same vector."""

    def embed(self, texts):
        vectors = []
        for t in texts:
            h = hashlib.sha256(t.encode("utf-8")).digest()
            vec = [b / 255.0 for b in h[:DIM]]
            vectors.append(vec)
        return vectors


def test_full_pipeline(tmp_path):
    # 1. Load
    records = load_documents("data")
    assert len(records) == 8, "expected all 8 sample records to load"
    assert all(r["text"] for r in records)
    assert records[0]["metadata"].get("product_id")

    # 2. Chunk
    chunks = chunk_documents(records)
    assert len(chunks) >= len(records), "each doc should produce >=1 chunk"
    for c in chunks:
        assert c["metadata"]["doc_id"]
        assert isinstance(c["metadata"]["chunk_index"], int)

    # 3. Embed
    embedder = FakeEmbedder()
    texts = [c["text"] for c in chunks]
    vectors = embedder.embed(texts)
    assert len(vectors) == len(chunks)
    assert len(vectors[0]) == DIM

    # 4. Store
    persist_dir = str(tmp_path / "chroma_test")
    store = ChromaStore(persist_dir=persist_dir, collection_name="test_collection")
    n = store.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )
    assert n == len(chunks)
    assert store.count() == len(chunks)

    # 5. Query with metadata filter (proves cosine search + filtering work)
    query_vec = embedder.embed(["blender for kitchen use"])[0]
    result = store.query(query_vec, n_results=3, where={"warehouse_id": "WH-03"})
    assert len(result["ids"][0]) > 0
    for meta in result["metadatas"][0]:
        assert meta["warehouse_id"] == "WH-03"

    shutil.rmtree(persist_dir, ignore_errors=True)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        test_full_pipeline(Path(td))
    print("All pipeline tests passed.")
