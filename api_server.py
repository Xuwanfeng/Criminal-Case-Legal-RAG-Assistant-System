"""
FastAPI backend for the Criminal Case Legal RAG Assistant System.

Run:
    uvicorn api_server:app --host 0.0.0.0 --port 8000

Open:
    http://localhost:8000/docs
"""

import json
import logging
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_chain import LegalRAGChain


Path("logs").mkdir(exist_ok=True)
Path("feedback").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler("logs/api.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Criminal Case Legal RAG Assistant API",
    description="FastAPI service for legal RAG retrieval, reranking and answer generation.",
    version="1.0.0",
)

rag_chain: LegalRAGChain | None = None


class ChatRequest(BaseModel):
    question: str = Field(..., description="User legal question or case description")
    verbose: bool = Field(False, description="Whether to print retrieval details on server side")


class ChatResponse(BaseModel):
    request_id: str
    answer: str
    rewritten: str | None = None
    candidate_accusations: str | None = None
    top_docs: list[dict[str, Any]] = []
    latency_ms: float


class RetrieveRequest(BaseModel):
    query: str = Field(..., description="Retrieval query")
    top_k: int = Field(3, ge=1, le=20, description="Number of reranked documents to return")


class RetrieveResponse(BaseModel):
    request_id: str
    rewritten_query: str | None = None
    docs: list[dict[str, Any]]
    latency_ms: float


class FeedbackRequest(BaseModel):
    request_id: str
    rating: int = Field(..., ge=1, le=5)
    comment: str | None = None
    question: str | None = None
    answer: str | None = None


class FeedbackResponse(BaseModel):
    status: str
    request_id: str


def get_request_id() -> str:
    return str(uuid.uuid4())


def get_rag_chain() -> LegalRAGChain:
    global rag_chain
    if rag_chain is None:
        logger.info("Initializing LegalRAGChain...")
        rag_chain = LegalRAGChain()
        logger.info("LegalRAGChain initialized.")
    return rag_chain


def serialize_doc(doc: Any) -> dict[str, Any]:
    return {
        "content": getattr(doc, "page_content", "")[:800],
        "metadata": getattr(doc, "metadata", {}),
    }


def save_feedback(data: dict[str, Any]) -> None:
    with Path("feedback/feedback.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def log_error(request_id: str, endpoint: str, error: Exception) -> None:
    logger.error(json.dumps({
        "request_id": request_id,
        "endpoint": endpoint,
        "error": str(error),
        "traceback": traceback.format_exc(),
    }, ensure_ascii=False))


@app.get("/")
def root() -> dict[str, str]:
    return {
        "message": "Criminal Case Legal RAG Assistant API is running.",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "Criminal Case Legal RAG Assistant API",
        "rag_loaded": rag_chain is not None,
    }


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    request_id = get_request_id()
    start = time.time()

    try:
        chain = get_rag_chain()
        result = chain.run(req.question, verbose=req.verbose)

        return ChatResponse(
            request_id=request_id,
            answer=result.get("answer", ""),
            rewritten=result.get("rewritten"),
            candidate_accusations=result.get("candidate_accusations"),
            top_docs=[serialize_doc(doc) for doc in result.get("top_docs", [])],
            latency_ms=round((time.time() - start) * 1000, 2),
        )
    except Exception as e:
        log_error(request_id, "/chat", e)
        raise HTTPException(status_code=500, detail={
            "request_id": request_id,
            "message": "RAG chat failed.",
            "error": str(e),
        })


@app.post("/retrieve", response_model=RetrieveResponse)
def retrieve(req: RetrieveRequest) -> RetrieveResponse:
    request_id = get_request_id()
    start = time.time()

    try:
        chain = get_rag_chain()
        result = chain.retrieve(req.query, top_k=req.top_k)

        return RetrieveResponse(
            request_id=request_id,
            rewritten_query=result.get("rewritten_query"),
            docs=[serialize_doc(doc) for doc in result.get("docs", [])],
            latency_ms=round((time.time() - start) * 1000, 2),
        )
    except Exception as e:
        log_error(request_id, "/retrieve", e)
        raise HTTPException(status_code=500, detail={
            "request_id": request_id,
            "message": "RAG retrieval failed.",
            "error": str(e),
        })


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(req: FeedbackRequest) -> FeedbackResponse:
    data = req.model_dump()
    data["created_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_feedback(data)
    return FeedbackResponse(status="saved", request_id=req.request_id)
