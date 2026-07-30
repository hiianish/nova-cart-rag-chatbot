import os
from typing import Dict, List

from groq import Groq

from .retriever import RetrievedChunk


GENERATION_BACKEND = os.getenv("GENERATION_BACKEND", "groq")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "llama-3.3-70b-versatile",
)


SYSTEM_PROMPT = """
You are a support assistant for NovaCart operations data
(orders, refunds, shipments, support tickets, supplier reports,
marketing campaigns, and internal policy documents).

Answer ONLY from the supplied context.

Rules:
- Never use outside knowledge.
- If the answer is not in the context, say:
  "I couldn't find that information in the indexed documents."
- Cite every factual statement using [1], [2], etc.
- Keep answers concise and accurate.
"""


def _format_context(chunks: List[RetrievedChunk]) -> str:
    blocks = []

    for i, chunk in enumerate(chunks, start=1):
        source = chunk["metadata"].get(
            "source_type",
            chunk["metadata"].get("source_file", "unknown"),
        )

        blocks.append(
            f"[{i}] ({source})\n{chunk['text']}"
        )

    return "\n\n".join(blocks)


def build_prompt(query: str, chunks: List[RetrievedChunk]) -> str:
    return f"""
Context:

{_format_context(chunks)}

----------------------------

Question:
{query}
"""


def _build_sources(chunks: List[RetrievedChunk]) -> List[Dict]:
    return [
        {
            "ref": i + 1,
            "id": chunk["id"],
            "source_type": chunk["metadata"].get("source_type"),
            "source_file": chunk["metadata"].get("source_file"),
            "distance": chunk["distance"],
        }
        for i, chunk in enumerate(chunks)
    ]


def _call_groq(
    prompt: str,
    api_key: str,
    max_tokens: int,
    model: str,
) -> str:

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
    )

    return response.choices[0].message.content


def generate_answer(
    query: str,
    chunks: List[RetrievedChunk],
    api_key: str = None,
    max_tokens: int = 700,
    backend: str = None,
) -> Dict:

    if not chunks:
        return {
            "answer": "I couldn't find anything relevant in the indexed documents.",
            "sources": [],
        }

    backend = backend or GENERATION_BACKEND

    prompt = build_prompt(query, chunks)

    if backend == "groq":

        key = api_key or os.getenv("GROQ_API_KEY")

        if not key:
            raise RuntimeError(
                "GROQ_API_KEY is not set."
            )

        answer = _call_groq(
            prompt,
            key,
            max_tokens,
            GROQ_MODEL,
        )

    else:
        raise ValueError(
            f"Unsupported backend: {backend}"
        )

    return {
        "answer": answer,
        "sources": _build_sources(chunks),
    }