from typing import Dict, Optional

from .embedder import get_embedder
from .generator import generate_answer
from .retriever import Retriever
from .vectorstore import ChromaStore

_retriever: Optional[Retriever] = None


def get_retriever() -> Retriever:
    """Lazily build one Retriever (and its embedder/store) per process."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever(embedder=get_embedder(), store=ChromaStore())
    return _retriever


def answer_query(
    query: str,
    n_results: int = 5,
    where: Optional[Dict] = None,
) -> Dict:
    retriever = get_retriever()
    chunks = retriever.retrieve(query, n_results=n_results, where=where)
    return generate_answer(query, chunks)
