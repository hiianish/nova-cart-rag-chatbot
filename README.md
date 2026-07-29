# Stage 1 — Ingestion Pipeline (load → chunk → embed → store)

Self-contained, offline-capable pipeline that loads raw documents, splits
them into overlapping chunks, embeds them locally, and stores them in a
persistent Chroma collection configured for cosine-similarity semantic
search with metadata filtering.

## Layout

```
src/
  config.py       all tunables (chunk size, model name, metric, ...)
  loader.py        Stage 1a — reads .jsonl/.json/.csv from data/
  chunker.py        Stage 1b — sentence-aware overlapping chunking
  embedder.py        Stage 1c — local sentence-transformers embeddings
  vectorstore.py       Stage 1d — Chroma persistent client wrapper
  ingest.py         orchestrates all four stages, CLI entry point
data/
  sample_products.jsonl   synthetic placeholder dataset — REPLACE with
                          the real NovaCart dataset (same schema, or
                          adjust TEXT_FIELD / METADATA_FIELDS in config.py)
tests/
  test_pipeline.py   offline end-to-end test using a fake embedder
```

## Run locally

```bash
pip install -r requirements.txt
python -m src.ingest
```

## Run in Docker (recommended — matches the "reproducible setup" requirement)

```bash
docker compose up --build
```

This builds the image (pre-downloading the embedding model so the
container has no runtime network dependency), then runs the full
ingestion pipeline against `./data`, persisting the Chroma index to a
named Docker volume so it survives container restarts.

## Swapping in the real dataset

Drop the real files into `data/` (`.jsonl`, `.json`, or `.csv`). Each
record just needs:
- a text field (default name `text` — change `TEXT_FIELD` in `.env` if
  the real field is named differently, e.g. `description` or `body`)
- optionally `warehouse_id`, `product_id`, `source_type` — these get
  carried through as Chroma metadata for filtering. Add any other field
  names to `METADATA_FIELDS` in `src/config.py`.

Nothing else in the pipeline needs to change.

## Design choices

- **Chroma over Pinecone**: runs embedded in the Docker container with a
  local persisted volume — no external account, no API key, no internet
  dependency at demo time.
- **all-MiniLM-L6-v2 (local, via sentence-transformers)**: free, no API
  key, 384-dim, good semantic quality for a scoped prototype. Swap in an
  API-based embedder in `embedder.py` if you'd rather.
- **Cosine similarity**: set as the collection's `hnsw:space` at creation
  time. Embeddings are L2-normalized on the way out of the embedder, so
  cosine and dot-product are equivalent — this is the standard way to do
  semantic (meaning-based) search once text has been turned into vectors.
- **Metadata filtering**: `warehouse_id` / `product_id` / `source_type`
  pass straight through into Chroma's `where` filter at query time,
  satisfying the "semantic search + at least one metadata filter"
  requirement without needing hybrid/keyword search.

## Test

```bash
python tests/test_pipeline.py
```

Runs the full load → chunk → (fake) embed → store → query pipeline
offline in a temp directory, including a metadata-filtered cosine query,
so you can verify the plumbing without waiting on a model download.
