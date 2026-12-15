# Modified from github.com/entbappy/Enterprise-IT-Support-Agentic-RAG-Copilot (Apache-2.0); see NOTICE.
import logging
import secrets
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from app.core.config import get_settings
from app.rag.vectorstore import add_documents
from app.services.audit import recent_queries, usage_stats
from app.services.chat import answer_question
from app.services.ingestion import SUPPORTED, chunk_documents, load_file

logger = logging.getLogger(__name__)
settings = get_settings()
router = APIRouter(prefix="/api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024   # 10 MB


# ---------- request / response models ----------
class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000,
                          examples=["How many vacation days do I get after 6 years?"])


class Citation(BaseModel):
    title: str
    url: str = ""
    type: str


class ChatResponse(BaseModel):
    answer: str
    source_used: str
    route: str | None = None
    trace: list[str]
    citations: list[Citation]


# ---------- security ----------
def require_admin(x_admin_key: str = Header(default="")):
    """Dependency: only lets the request through if the X-Admin-Key header is correct."""
    if not settings.admin_enabled:
        raise HTTPException(status_code=503,
                            detail="Admin endpoints are disabled: set ADMIN_API_KEY in .env")
    # compare bytes: compare_digest rejects non-ASCII strings
    if not secrets.compare_digest(x_admin_key.encode(), settings.admin_api_key.encode()):
        raise HTTPException(status_code=401, detail="Invalid or missing admin key")


# ---------- endpoints ----------
@router.get("/health")
def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "llm_model": settings.gemini_model,
        "configured": {
            "google": bool(settings.google_api_key),
            "pinecone": bool(settings.pinecone_api_key),
            "tavily": bool(settings.tavily_api_key),
        },
    }


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty")

    try:
        result = answer_question(question)
    except Exception:
        logger.exception("Agent failed for question: %s", question)
        raise HTTPException(status_code=503,
                            detail="The assistant is temporarily unavailable. Please try again.")

    return ChatResponse(
        answer=result.get("answer", ""),
        source_used=result.get("source_used", "unknown"),
        route=result.get("route"),
        trace=result.get("trace", []),
        citations=result.get("citations", []),
    )


@router.post("/ingest", dependencies=[Depends(require_admin)])
def ingest(file: UploadFile = File(...)):
    # 1) Validate the name and type
    filename = Path(file.filename or "").name          # strips any folder parts like ../../
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED:
        raise HTTPException(status_code=400,
                            detail=f"Unsupported file type '{suffix}'. Allowed: {sorted(SUPPORTED)}")

    # 2) Validate the size
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB)")

    # 3) Save it
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / filename
    dest.write_bytes(data)

    # 4) Load → chunk → embed → store (same pipeline as ingest_sample_kb.py)
    try:
        chunks = chunk_documents(load_file(dest))
        if not chunks:
            raise HTTPException(status_code=400,
                                detail="No readable text found (is it a scanned PDF?)")
        ids = add_documents(chunks)
    except HTTPException:
        raise
    except Exception:
        logger.exception("Ingestion failed for %s", filename)
        raise HTTPException(status_code=500, detail="Could not index this file")

    logger.info("Ingested %s → %d chunks", filename, len(chunks))
    return {"filename": filename, "chunks": len(chunks), "vectors": len(ids)}


@router.get("/audit", dependencies=[Depends(require_admin)])
def audit(limit: int = Query(20, ge=1, le=200)):
    return {"recent": recent_queries(limit), "stats": usage_stats()}