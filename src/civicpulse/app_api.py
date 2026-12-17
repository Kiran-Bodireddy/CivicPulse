"""FastAPI REST API for CivicPulse Indian Agreement Auditor."""

from __future__ import annotations

import os
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from civicpulse.auditor import (
    AgreementAuditor,
    HFLoraAnalyzer,
    InLegalBERTAnalyzer,
    OllamaAnalyzer,
    is_ollama_available,
)
from civicpulse.rag.loader import SUPPORTED_EXTENSIONS
from civicpulse.schemas import AuditReport, ChatResponse, ChatTurn, StatuteSection
from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR

app = FastAPI(
    title="CivicPulse — Indian Agreement Auditor API",
    version="0.1.0",
    description="Audits Indian rental & employment agreements across PDF, Word, images (OCR), and raw text with deterministic citation verification.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextAuditRequest(BaseModel):
    text: str
    domain: str | None = None
    state: str | None = None


class StatuteSearchRequest(BaseModel):
    query: str
    domain: str = "general"
    state: str | None = None
    top_k: int = 5


class ChatRequest(BaseModel):
    question: str
    history: list[ChatTurn] = []
    domain: str | None = None
    state: str | None = None
    agreement_text: str | None = None
    top_k_statutes: int = 4


@lru_cache(maxsize=1)
def get_auditor() -> AgreementAuditor:
    chat_llm: OllamaAnalyzer | None = None
    if is_ollama_available(model_name="qwen2.5:3b"):
        chat_llm = OllamaAnalyzer(model_name="qwen2.5:3b", fast_hybrid=False)
    elif is_ollama_available(model_name="civicpulse-qwen"):
        chat_llm = OllamaAnalyzer(model_name="civicpulse-qwen", fast_hybrid=False)

    ollama_model = os.environ.get("CIVICPULSE_OLLAMA_MODEL")
    if ollama_model:
        return AgreementAuditor(analyzer=OllamaAnalyzer(model_name=ollama_model))
    adapter = os.environ.get("CIVICPULSE_ADAPTER_PATH")
    if adapter:
        return AgreementAuditor(analyzer=HFLoraAnalyzer(adapter))
    if DEFAULT_CPU_MODEL_DIR.exists():
        return AgreementAuditor(analyzer=InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR), chat_analyzer=chat_llm)
    return AgreementAuditor(chat_analyzer=chat_llm)


@app.get("/health")
def health() -> dict:
    auditor = get_auditor()
    return {
        "status": "ok",
        "statutes_indexed": len(auditor.statutes),
        "backend": type(auditor.analyzer).__name__,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/audit/text", response_model=AuditReport)
def audit_text_endpoint(req: TextAuditRequest) -> AuditReport:
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Agreement text cannot be empty.")
    return get_auditor().audit_text(
        agreement_text=req.text,
        domain_override=req.domain,
        state_override=req.state,
    )


@app.post("/audit/file", response_model=AuditReport)
async def audit_file_endpoint(
    file: UploadFile = File(...),
    domain: str | None = Form(None),
    state: str | None = Form(None),
) -> AuditReport:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        report = get_auditor().audit_bytes(
            data=raw,
            filename=file.filename or "upload.txt",
            domain_override=domain or None,
            state_override=state or None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not report.findings:
        raise HTTPException(
            status_code=422,
            detail="No readable clauses could be extracted from the uploaded file.",
        )
    return report


@app.post("/statutes/search", response_model=list[StatuteSection])
def search_statutes(req: StatuteSearchRequest) -> list[StatuteSection]:
    return get_auditor().retriever.retrieve(
        query=req.query,
        domain=req.domain,
        detected_state=req.state,
        top_k=req.top_k,
    )


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    auditor = get_auditor()
    report = (
        auditor.audit_text(
            agreement_text=req.agreement_text,
            domain_override=req.domain,
            state_override=req.state,
        )
        if req.agreement_text and req.agreement_text.strip()
        else None
    )
    return auditor.chat(
        question=req.question,
        report=report,
        history=req.history,
        domain_override=req.domain,
        state_override=req.state,
        top_k_statutes=req.top_k_statutes,
    )
