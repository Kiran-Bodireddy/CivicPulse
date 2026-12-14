"""Tests for local CPU InLegalBERT trainer and inference backend."""

import json

import pytest

from civicpulse.auditor import AgreementAuditor, InLegalBERTAnalyzer
from civicpulse.config import TRAINING_DIR
from civicpulse.schemas import RiskLevel
from civicpulse.training.inlegalbert_trainer import (
    DEFAULT_CPU_MODEL_DIR,
    _extract_clause_fields,
    format_bert_input,
)


def test_format_and_extract_clause_fields() -> None:
    sft_path = TRAINING_DIR / "sft_train.jsonl"
    first = json.loads(sft_path.read_text(encoding="utf-8").splitlines()[0])
    fields = _extract_clause_fields(first)
    assert fields["domain"] in ("employment", "rental", "general")
    assert fields["risk_level"] in ("HIGH", "SAFE", "ABSTAIN")
    formatted = format_bert_input(fields["domain"], fields["state"], fields["clause_text"])
    assert "domain:" in formatted and "clause:" in formatted


@pytest.mark.skipif(
    not (DEFAULT_CPU_MODEL_DIR / "model_state.pt").exists(),
    reason="CPU InLegalBERT checkpoint not trained yet",
)
def test_trained_inlegalbert_analyzer_e2e() -> None:
    auditor = AgreementAuditor(analyzer=InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR))
    rep = auditor.audit_text(
        "1. Post-Exit Industry Bar: Following termination, the Consultant shall not join "
        "a competing biotech organization for 20 months in Bengaluru, Karnataka.",
        domain_override="employment",
    )
    assert rep.overall_risk == RiskLevel.HIGH
    assert rep.citation_validity_rate == 1.0
    assert rep.quote_grounding_rate == 1.0
    assert any(
        c.act == "Indian Contract Act, 1872" and c.section == "27"
        for c in rep.findings[0].citations
    )
