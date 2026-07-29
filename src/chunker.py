import re
from typing import Dict, List

from . import config
from .loader import Record

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class Chunk(dict):
    """A chunk ready for embedding: id, text, metadata."""


def _split_into_sentences(text: str) -> List[str]:
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: List[str] = []
    for para in paragraphs:
        sentences.extend(s for s in _SENTENCE_SPLIT_RE.split(para) if s)
    return sentences or [text]


def _pack_sentences(
    sentences: List[str], chunk_size: int, overlap: int
) -> List[str]:
    chunks: List[str] = []
    current = ""

    for sentence in sentences:
        # Hard-split any single sentence that alone exceeds chunk_size.
        if len(sentence) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            for start in range(0, len(sentence), chunk_size - overlap):
                chunks.append(sentence[start:start + chunk_size].strip())
            continue

        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            chunks.append(current.strip())
            # start new chunk, seeded with overlap from the end of the last one
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {sentence}".strip()

    if current:
        chunks.append(current.strip())

    return [c for c in chunks if c]


def chunk_document(
    record: Record,
    chunk_size: int = None,
    overlap: int = None,
) -> List[Chunk]:
    chunk_size = chunk_size or config.CHUNK_SIZE
    overlap = overlap or config.CHUNK_OVERLAP

    sentences = _split_into_sentences(record["text"])
    pieces = _pack_sentences(sentences, chunk_size, overlap)

    chunks = []
    for idx, piece in enumerate(pieces):
        meta: Dict = dict(record["metadata"])
        meta["doc_id"] = record["id"]
        meta["chunk_index"] = idx
        chunks.append(
            Chunk(
                id=f"{record['id']}::chunk{idx}",
                text=piece,
                metadata=meta,
            )
        )
    return chunks


def chunk_documents(records: List[Record]) -> List[Chunk]:
    all_chunks: List[Chunk] = []
    for record in records:
        all_chunks.extend(chunk_document(record))
    return all_chunks


if __name__ == "__main__":
    from .loader import load_documents

    docs = load_documents()
    chunks = chunk_documents(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    if chunks:
        print("Example chunk:", chunks[0])
