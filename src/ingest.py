import argparse
import time

from . import config
from .chunker import chunk_documents
from .embedder import get_embedder
from .loader import load_documents
from .vectorstore import ChromaStore


def run(
    data_dir: str = None,
    backend: str = "sentence-transformers",
) -> ChromaStore:
    t0 = time.time()

    print(f"[1/4] Loading raw documents from '{data_dir or config.DATA_DIR}' ...")
    records = load_documents(data_dir)
    print(f"      -> {len(records)} documents loaded")

    print(f"[2/4] Chunking (size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP}) ...")
    chunks = chunk_documents(records)
    print(f"      -> {len(chunks)} chunks produced")

    print(f"[3/4] Embedding with '{backend}' ({config.EMBEDDING_MODEL}) ...")
    embedder = get_embedder(backend)
    texts = [c["text"] for c in chunks]
    vectors = embedder.embed(texts)
    print(f"      -> {len(vectors)} vectors ({len(vectors[0]) if vectors else 0} dims)")

    print(f"[4/4] Storing in Chroma (dir='{config.CHROMA_PERSIST_DIR}', "
          f"collection='{config.COLLECTION_NAME}', metric='{config.DISTANCE_METRIC}') ...")
    store = ChromaStore()
    n = store.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"      -> upserted {n} chunks (collection now has {store.count()} total)")

    return store


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the vector store.")
    parser.add_argument("--data-dir", default=None, help="Override DATA_DIR")
    parser.add_argument(
        "--backend",
        default="sentence-transformers",
        choices=["sentence-transformers", "chroma-default"],
        help="Which embedding backend to use",
    )
    args = parser.parse_args()
    run(data_dir=args.data_dir, backend=args.backend)


if __name__ == "__main__":
    main()
