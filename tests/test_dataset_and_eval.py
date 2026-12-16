"""Tests for scaled SFT/DPO dataset generation, Colab notebook JSON, and eval benchmark."""

import json
from pathlib import Path

from civicpulse.config import PROJECT_ROOT
from civicpulse.eval import evaluate_auditor
from civicpulse.statutes.seed_corpus import load_statutes
from civicpulse.training.dataset_builder import build_datasets
from civicpulse.verifier.citation_verifier import CitationVerifier


def test_build_datasets_produces_scaled_grounded_jsonl(tmp_path: Path) -> None:
    paths = build_datasets(output_dir=tmp_path)
    sft_lines = paths["sft"].read_text(encoding="utf-8").strip().splitlines()
    dpo_lines = paths["dpo"].read_text(encoding="utf-8").strip().splitlines()
    eval_lines = paths["eval"].read_text(encoding="utf-8").strip().splitlines()

    assert len(sft_lines) >= 300
    assert len(dpo_lines) >= 300
    assert len(eval_lines) >= 50

    verifier = CitationVerifier(load_statutes())
    for line in sft_lines:
        rec = json.loads(line)
        assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
        assistant_obj = json.loads(rec["messages"][2]["content"])
        for cit in assistant_obj["citations"]:
            assert verifier.lookup(cit["act"], cit["section"]) is not None

    sample_dpo = json.loads(dpo_lines[0])
    assert "prompt" in sample_dpo and "chosen" in sample_dpo and "rejected" in sample_dpo


def test_colab_and_kaggle_notebooks_are_valid_json() -> None:
    for nb_name in (
        "colab_finetune_qwen25_3b.ipynb",
        "kaggle_finetune_qwen25_3b.ipynb",
        "colab_run_civicpulse_ui.ipynb",
        "kaggle_run_civicpulse_ui.ipynb",
    ):
        nb_path = PROJECT_ROOT / "notebooks" / nb_name
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 6


def test_eval_benchmark_achieves_perfect_verification(tmp_path: Path) -> None:
    paths = build_datasets(output_dir=tmp_path)
    metrics = evaluate_auditor(eval_path=paths["eval"])
    assert metrics.total_cases >= 50
    assert metrics.citation_validity_rate == 1.0
    assert metrics.quote_grounding_rate == 1.0
    assert metrics.abstention_accuracy == 1.0
    assert metrics.risk_accuracy >= 0.8
