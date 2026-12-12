"""Typed Pydantic schemas for statutes, clauses, findings, and verification."""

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
    """A parsed clause from an uploaded agreement."""

    clause_id: str
    heading: str
    text: str


class CitationRef(BaseModel):
    """Structured statutory citation emitted by the auditor."""

    act: str
    section: str
    verified: bool = False
    verification_note: str = ""


class ClauseFinding(BaseModel):
    """Audit output for a single clause."""

    clause_id: str
    clause_quote: str
    risk_level: RiskLevel
    issue_summary: str
    plain_english: str
    citations: list[CitationRef] = Field(default_factory=list)
    suggested_redline: str = ""
    abstention_reason: str | None = None
    quote_grounded: bool = False


class AuditReport(BaseModel):
    """Full agreement audit report with verification telemetry."""

    agreement_domain: Literal["rental", "employment", "mixed", "general"]
    detected_state: str | None = None
    source_format: str = "raw_text"
    ingestion_notes: list[str] = Field(default_factory=list)
    jurisdiction_warnings: list[str] = Field(default_factory=list)
    overall_risk: RiskLevel
    findings: list[ClauseFinding] = Field(default_factory=list)
    citation_validity_rate: float = 1.0
    quote_grounding_rate: float = 1.0
    disclaimer: str
