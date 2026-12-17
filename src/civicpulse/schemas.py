"""Typed Pydantic schemas for statutes, clauses, findings, page summaries, and verification."""

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    SAFE = "SAFE"
    ABSTAIN = "ABSTAIN"


class StatuteSection(BaseModel):
    """A single indexed statutory section from an Indian Act."""

    id: str
    act: str
    year: int
    section: str
    title: str
    text: str
    jurisdiction: Literal["Central", "Central-Model", "State"] = "Central"
    state: str | None = None
    domains: list[str] = Field(default_factory=lambda: ["general"])
    keywords: list[str] = Field(default_factory=list)
    source_url: str = "https://www.indiacode.nic.in"


class AgreementClause(BaseModel):
    """A parsed clause from an uploaded agreement, preserving page provenance."""

    clause_id: str
    heading: str
    text: str
    page_number: int | None = None


class CitationRef(BaseModel):
    """Structured statutory citation emitted by the auditor."""

    act: str
    section: str
    verified: bool = False
    verification_note: str = ""


class ClauseFinding(BaseModel):
    """Audit output for a single clause."""

    clause_id: str
    page_number: int | None = None
    clause_quote: str
    risk_level: RiskLevel
    risk_score: float = 0.0
    risk_source: Literal["contractual", "statutory", "boilerplate", "abstention", "safe"] = "safe"
    matched_signals: list[str] = Field(default_factory=list)
    issue_summary: str
    plain_english: str
    citations: list[CitationRef] = Field(default_factory=list)
    suggested_redline: str = ""
    abstention_reason: str | None = None
    quote_grounded: bool = False


class PageAuditSummary(BaseModel):
    """Clause-max aggregated triage summary for a single page."""

    page_number: int
    overall_risk: RiskLevel
    max_risk_score: float = 0.0
    top_trigger_clause_ids: list[str] = Field(default_factory=list)
    top_trigger_snippets: list[str] = Field(default_factory=list)
    active_jurisdiction: str = "Central / Unspecified"
    rag_source: str = "Indian Central Acts"
    clause_scores: dict[str, float] = Field(default_factory=dict)


class AuditReport(BaseModel):
    """Full agreement audit report with verification telemetry and per-page max-pooling."""

    agreement_domain: Literal["rental", "employment", "mixed", "general"]
    legal_system: Literal["India", "US", "Other", "Unknown"] = "India"
    detected_state: str | None = None
    active_jurisdiction: str = "India (Central / Unspecified)"
    active_rag_source: str = "Indian Central Acts + Model Tenancy Act (2021)"
    is_relevant_agreement: bool = True
    relevance_reason: str | None = None
    source_format: str = "raw_text"
    ingestion_notes: list[str] = Field(default_factory=list)
    jurisdiction_warnings: list[str] = Field(default_factory=list)
    overall_risk: RiskLevel
    page_summaries: list[PageAuditSummary] = Field(default_factory=list)
    findings: list[ClauseFinding] = Field(default_factory=list)
    citation_validity_rate: float = 1.0
    quote_grounding_rate: float = 1.0
    disclaimer: str


class ChatTurn(BaseModel):
    """Single conversational turn in the Legal Assistant."""

    role: Literal["user", "assistant"]
    content: str


class ChatResponse(BaseModel):
    """Grounded RAG chatbot reply backed by retrieved Indian statutes and audit findings."""

    answer: str
    citations: list[CitationRef] = Field(default_factory=list)
    matched_clauses: list[str] = Field(default_factory=list)
    engine: str = "RuleAssisted"
    grounded: bool = True
    disclaimer: str
