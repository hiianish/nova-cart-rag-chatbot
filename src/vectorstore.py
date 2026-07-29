"""
Stage 1d — Storing.

Thin wrapper around a persistent Chroma collection, configured for
cosine-similarity semantic search with metadata filtering support.
"""
from typing import Dict, List, Optional

import chromadb

from . import config


class ChromaStore:
    def __init__(
        self,
        persist_dir: str = None,
        collection_name: str = None,
        distance_metric: str = None,
    ):
        self.persist_dir = persist_dir or config.CHROMA_PERSIST_DIR
        self.collection_name = collection_name or config.COLLECTION_NAME
        self.distance_metric = distance_metric or config.DISTANCE_METRIC

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": self.distance_metric},
        )

    def upsert(
        self,
        ids: List[str],
        embeddings: List[List[float]],
        documents: List[str],
        metadatas: List[Dict],
        batch_size: int = 128,
    ) -> int:
        total = 0
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.upsert(
                ids=ids[start:end],
                embeddings=embeddings[start:end],
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
            total += end - start if end <= len(ids) else len(ids) - start
        return total

    def count(self) -> int:
        return self.collection.count()

    def query(
        self,
        query_embedding: List[float],
        n_results: int = 5,
        where: Optional[Dict] = None,
    ):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where,
        )
