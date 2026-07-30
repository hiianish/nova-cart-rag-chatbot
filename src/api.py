from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .rag import answer_query

app = FastAPI(title="NovaCart RAG API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, description="The user's question")
    n_results: int = Field(5, ge=1, le=20, description="How many chunks to retrieve")
    filters: Optional[Dict] = Field(
        None, description='Metadata filter, e.g. {"warehouse_id": "WH-01"}'
    )


class Source(BaseModel):
    ref: int
    id: str
    source_type: Optional[str] = None
    source_file: Optional[str] = None
    distance: Optional[float] = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    try:
        result = answer_query(
            query=request.query,
            n_results=request.n_results,
            where=request.filters,
        )
    except RuntimeError as e:
        # e.g. missing ANTHROPIC_API_KEY
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {e}")
    return result


_static_dir = Path(__file__).resolve().parents[1] / "static"
if _static_dir.exists():
    app.mount("/", StaticFiles(directory=str(_static_dir), html=True), name="static")
