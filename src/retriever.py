from typing import Dict, List, Optional

from .vectorstore import ChromaStore


class RetrievedChunk(dict):
    """One retrieved chunk: id, text, metadata, distance."""


class Retriever:
    def __init__(self, embedder, store: Optional[ChromaStore] = None):
        self.embedder = embedder
        self.store = store or ChromaStore()

    def retrieve(
        self,
        query: str,
        n_results: int = 5,
        where: Optional[Dict] = None,
    ) -> List[RetrievedChunk]:
        if not query or not query.strip():
            return []

        query_vector = self.embedder.embed([query])[0]
        result = self.store.query(
            query_embedding=query_vector,
            n_results=n_results,
            where=where,
        )

        chunks: List[RetrievedChunk] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        dists = result.get("distances", [[]])[0]

        for i in range(len(ids)):
            chunks.append(
                RetrievedChunk(
                    id=ids[i],
                    text=docs[i],
                    metadata=metas[i],
                    distance=dists[i] if i < len(dists) else None,
                )
            )
        return chunks


if __name__ == "__main__":
    import sys

    from .embedder import get_embedder

    query = " ".join(sys.argv[1:]) or "toaster browning levels"
    retriever = Retriever(embedder=get_embedder())
    for chunk in retriever.retrieve(query, n_results=3):
        print(f"[{chunk['distance']:.4f}] {chunk['metadata'].get('source_type')} :: {chunk['text'][:120]}")
