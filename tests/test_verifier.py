"""Tests for Layer 4 deterministic CitationVerifier."""

from civicpulse.schemas import CitationRef, ClauseFinding, RiskLevel
from civicpulse.statutes.seed_corpus import get_seed_sections
from civicpulse.verifier.citation_verifier import CitationVerifier


def test_verifier_accepts_valid_citation_and_quote() -> None:
    statutes = get_seed_sections()
    verifier = CitationVerifier(statutes)
    source_clause = "4. Employee shall not join any competitor for 24 months after termination."
    finding = ClauseFinding(
        clause_id="C4",
        clause_quote="Employee shall not join any competitor for 24 months after termination.",
        risk_level=RiskLevel.HIGH,
        issue_summary="Post-employment non-compete is void.",
        plain_english="Void under Indian law.",
        citations=[CitationRef(act="Indian Contract Act, 1872", section="Section 27")],
    )
    verified = verifier.verify_finding(
        finding=finding,
        source_clause_text=source_clause,
        retrieved_statutes=statutes,
        detected_state="karnataka",
    )
    assert verified.quote_grounded is True
    assert verified.citations[0].verified is True
    assert verified.risk_level == RiskLevel.HIGH


def test_verifier_rejects_hallucinated_section_and_downgrades_to_abstain() -> None:
    statutes = get_seed_sections()
    verifier = CitationVerifier(statutes)
    source_clause = "5. Arbitrary penalty of Rs. 5,00,000."
    finding = ClauseFinding(
        clause_id="C5",
        clause_quote="Arbitrary penalty of Rs. 5,00,000.",
        risk_level=RiskLevel.HIGH,
        issue_summary="Fake citation test.",
        plain_english="Should be downgraded.",
        citations=[CitationRef(act="Indian Contract Act, 1872", section="999Z")],
    )
    verified = verifier.verify_finding(
        finding=finding,
        source_clause_text=source_clause,
        retrieved_statutes=statutes,
    )
    assert verified.citations[0].verified is False
    assert verified.risk_level == RiskLevel.ABSTAIN
    assert verified.abstention_reason is not None


def test_verifier_rejects_mta_citation_in_maharashtra() -> None:
    statutes = get_seed_sections()
    verifier = CitationVerifier(statutes)
    source_clause = "2. Deposit of 6 months rent in Mumbai, Maharashtra."
    finding = ClauseFinding(
        clause_id="C2",
        clause_quote="Deposit of 6 months rent in Mumbai, Maharashtra.",
        risk_level=RiskLevel.HIGH,
        issue_summary="Deposit cap violation.",
        plain_english="Exceeds 2 months.",
        citations=[CitationRef(act="Model Tenancy Act, 2021", section="11")],
    )
    verified = verifier.verify_finding(
        finding=finding,
        source_clause_text=source_clause,
        retrieved_statutes=statutes,
        detected_state="maharashtra",
    )
    assert verified.citations[0].verified is False
    assert verified.risk_level == RiskLevel.ABSTAIN


def test_verifier_detects_ungrounded_quote() -> None:
    statutes = get_seed_sections()
    verifier = CitationVerifier(statutes)
    finding = ClauseFinding(
        clause_id="C1",
        clause_quote="This fabricated sentence never appeared anywhere in the contract.",
        risk_level=RiskLevel.SAFE,
        issue_summary="Safe.",
        plain_english="Safe.",
        citations=[],
    )
    verified = verifier.verify_finding(
        finding=finding,
        source_clause_text="1. Monthly rent is Rs. 20,000.",
        retrieved_statutes=statutes,
    )
    assert verified.quote_grounded is False
