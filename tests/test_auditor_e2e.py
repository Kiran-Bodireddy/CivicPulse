"""End-to-end integration tests on realistic Indian rental & employment agreements."""

from civicpulse.auditor import AgreementAuditor
from civicpulse.config import PROJECT_ROOT
from civicpulse.schemas import RiskLevel


def test_sample_rental_agreement_audit() -> None:
    text = (PROJECT_ROOT / "examples" / "sample_rental_agreement.txt").read_text(encoding="utf-8")
    report = AgreementAuditor().audit_text(text)
    assert report.agreement_domain == "rental"
    assert report.detected_state == "uttar pradesh"
    assert report.overall_risk == RiskLevel.HIGH
    assert report.citation_validity_rate == 1.0
    assert report.quote_grounding_rate == 1.0
    assert len(report.findings) == 5
    # Clause 1 safe, Clauses 2-5 flagged HIGH
    assert report.findings[0].risk_level == RiskLevel.SAFE
    assert all(f.risk_level == RiskLevel.HIGH for f in report.findings[1:])


def test_sample_employment_agreement_audit() -> None:
    text = (PROJECT_ROOT / "examples" / "sample_employment_agreement.txt").read_text(encoding="utf-8")
    report = AgreementAuditor().audit_text(text)
    assert report.agreement_domain == "employment"
    assert report.detected_state == "karnataka"
    assert report.overall_risk == RiskLevel.HIGH
    assert report.citation_validity_rate == 1.0
    assert report.quote_grounding_rate == 1.0
    assert len(report.findings) == 7
    # Clauses 1-2 SAFE, Clauses 3-7 HIGH
    assert report.findings[0].risk_level == RiskLevel.SAFE
    assert report.findings[1].risk_level == RiskLevel.SAFE
    assert all(f.risk_level == RiskLevel.HIGH for f in report.findings[2:])


def test_legacy_state_rental_abstains_safely() -> None:
    mumbai_lease = (
        "LEAVE AND LICENCE AGREEMENT (MUMBAI, MAHARASHTRA)\n\n"
        "1. Security Deposit: The Licensee shall pay an interest-free security deposit "
        "equivalent to 6 months' rent for the residential flat in Mumbai, Maharashtra."
    )
    report = AgreementAuditor().audit_text(mumbai_lease)
    assert report.detected_state == "maharashtra"
    assert report.findings[0].risk_level == RiskLevel.ABSTAIN
    assert "Maharashtra Rent Control Act, 1999" in (report.findings[0].abstention_reason or "")


def test_irrelevant_documents_are_rejected_with_abstain() -> None:
    auditor = AgreementAuditor()
    for junk in (
        "Grocery List: 2kg tomatoes, 1 litre milk, bread, butter, coffee.",
        "def fibonacci(n):\n    return n if n <= 1 else fibonacci(n-1) + fibonacci(n-2)",
        "John Doe - Software Engineer Resume. Skills: Python, Docker, Kubernetes, React, SQL.",
        "   ",
    ):
        rep = auditor.audit_text(junk)
        assert rep.is_relevant_agreement is False
        assert rep.overall_risk == RiskLevel.ABSTAIN
        assert rep.relevance_reason is not None
        assert rep.findings[0].risk_level == RiskLevel.ABSTAIN

