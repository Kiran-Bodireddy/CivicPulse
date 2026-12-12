"""Evaluation benchmark runner measuring reliability metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from civicpulse.auditor import AgreementAuditor
from civicpulse.config import TRAINING_DIR
from civicpulse.training.dataset_builder import build_datasets


@dataclass
class EvalMetrics:
    total_cases: int
    risk_accuracy: float
    abstention_accuracy: float
    citation_validity_rate: float
    expected_citation_recall: float
    quote_grounding_rate: float


def evaluate_auditor(
    auditor: AgreementAuditor | None = None,
    eval_path: Path | None = None,
) -> EvalMetrics:
    """Run held-out evaluation benchmark and compute reliability metrics."""
    bench_path = eval_path or (TRAINING_DIR / "eval_benchmark.jsonl")
    if not bench_path.exists():
        build_datasets(bench_path.parent)

    auditor = auditor or AgreementAuditor()
    cases = [
        json.loads(line)
        for line in bench_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    risk_hits = 0
    abstain_total = 0
    abstain_hits = 0
    expected_cit_total = 0
    expected_cit_hits = 0
    total_emitted_cits = 0
    valid_emitted_cits = 0
    quote_hits = 0

    for item in cases:
        report = auditor.audit_text(
            agreement_text=item["clause_text"],
            domain_override=item["domain"],
            state_override=item["detected_state"],
        )
        finding = report.findings[0]
        if finding.risk_level.value == item["expected_risk"]:
            risk_hits += 1

        if item["expected_risk"] == "ABSTAIN":
            abstain_total += 1
            if finding.risk_level.value == "ABSTAIN":
                abstain_hits += 1

        emitted_pairs = {
            (c.act.lower(), c.section.lower()) for c in finding.citations if c.verified
        }
        for exp in item["expected_citations"]:
            expected_cit_total += 1
            if (exp["act"].lower(), exp["section"].lower()) in emitted_pairs:
                expected_cit_hits += 1

        for cit in finding.citations:
            total_emitted_cits += 1
            if cit.verified:
                valid_emitted_cits += 1

        if finding.quote_grounded:
            quote_hits += 1

    n = len(cases) or 1
    return EvalMetrics(
        total_cases=len(cases),
        risk_accuracy=round(risk_hits / n, 4),
        abstention_accuracy=round(abstain_hits / abstain_total, 4) if abstain_total else 1.0,
        citation_validity_rate=round(valid_emitted_cits / total_emitted_cits, 4)
        if total_emitted_cits
        else 1.0,
        expected_citation_recall=round(expected_cit_hits / expected_cit_total, 4)
        if expected_cit_total
        else 1.0,
        quote_grounding_rate=round(quote_hits / n, 4),
    )
