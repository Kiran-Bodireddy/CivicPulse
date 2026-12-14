"""CPU-friendly multi-task fine-tuning of law-ai/InLegalBERT on Indian agreement clauses."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from civicpulse.config import PROJECT_ROOT, TRAINING_DIR
from civicpulse.training.dataset_builder import build_datasets

INLEGALBERT_ID = "law-ai/InLegalBERT"
DEFAULT_CPU_MODEL_DIR = PROJECT_ROOT / "models" / "inlegalbert-indian-auditor"
RISK_LABELS = ("HIGH", "SAFE", "ABSTAIN")


def _extract_clause_fields(sft_record: dict) -> dict:
    """Parse domain, state, clause_text, and ground-truth labels from an SFT JSONL record."""
    user_content = sft_record["messages"][1]["content"]
    assistant_obj = json.loads(sft_record["messages"][2]["content"])

    dom_m = re.search(r"^Agreement Domain:\s*(.+)$", user_content, re.MULTILINE)
    st_m = re.search(r"^Detected State:\s*(.+)$", user_content, re.MULTILINE)
    domain = dom_m.group(1).strip().lower() if dom_m else "general"
    raw_state = st_m.group(1).strip().lower() if st_m else ""
    state = None if "not specified" in raw_state or not raw_state else raw_state

    return {
        "domain": domain,
        "state": state,
        "clause_text": assistant_obj["clause_quote"],
        "risk_level": assistant_obj["risk_level"],
        "citations": assistant_obj["citations"],
        "issue_summary": assistant_obj["issue_summary"],
        "plain_english": assistant_obj["plain_english"],
        "suggested_redline": assistant_obj["suggested_redline"],
        "abstention_reason": assistant_obj.get("abstention_reason"),
    }


def format_bert_input(domain: str, detected_state: str | None, clause_text: str) -> str:
    """Deterministic text input shared between CPU training and inference."""
    state_str = detected_state.lower() if detected_state else "unspecified"
    return f"domain: {domain.lower()} | state: {state_str} | clause: {clause_text}"


def _cit_key(act: str, section: str) -> str:
    return f"{act}::{section}"


class InLegalBERTMultiTask(nn.Module):
    """InLegalBERT backbone with joint Risk (3-class) and Citation (multi-label) heads."""

    def __init__(self, model_name: str, num_risks: int, num_citations: int) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.15)
        self.risk_head = nn.Linear(hidden, num_risks)
        self.citation_head = nn.Linear(hidden, num_citations)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Mean pooling over non-padding tokens is stronger than raw CLS for short legal spans
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = self.dropout(pooled)
        return self.risk_head(pooled), self.citation_head(pooled)


class _ClauseDataset(Dataset):
    def __init__(
        self,
        samples: list[dict],
        tokenizer,
        cit_to_idx: dict[str, int],
        max_len: int = 160,
    ) -> None:
        self.texts = [
            format_bert_input(s["domain"], s["state"], s["clause_text"]) for s in samples
        ]
        self.enc = tokenizer(
            self.texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        self.risk_y = torch.tensor(
            [RISK_LABELS.index(s["risk_level"]) for s in samples], dtype=torch.long
        )
        cit_y = torch.zeros((len(samples), len(cit_to_idx)), dtype=torch.float32)
        for i, s in enumerate(samples):
            for c in s["citations"]:
                key = _cit_key(c["act"], c["section"])
                if key in cit_to_idx:
                    cit_y[i, cit_to_idx[key]] = 1.0
        self.cit_y = cit_y

    def __len__(self) -> int:
        return len(self.risk_y)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "risk_y": self.risk_y[idx],
            "cit_y": self.cit_y[idx],
        }


@dataclass
class CpuTrainResult:
    output_dir: Path
    train_samples: int
    epochs: int
    elapsed_seconds: float
    final_loss: float
    num_citation_labels: int


def train_inlegalbert_cpu(
    sft_path: Path | None = None,
    output_dir: Path = DEFAULT_CPU_MODEL_DIR,
    epochs: int = 6,
    batch_size: int = 16,
    learning_rate: float = 4e-5,
    max_len: int = 160,
) -> CpuTrainResult:
    """Fine-tune law-ai/InLegalBERT locally on CPU and save weights + template bank."""
    t0 = time.time()
    train_jsonl = sft_path or (TRAINING_DIR / "sft_train.jsonl")
    if not train_jsonl.exists():
        build_datasets(train_jsonl.parent)

    samples = [
        _extract_clause_fields(json.loads(line))
        for line in train_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cit_labels = sorted(
        {_cit_key(c["act"], c["section"]) for s in samples for c in s["citations"]}
    )
    cit_to_idx = {lbl: i for i, lbl in enumerate(cit_labels)}

    # Build grounded plain-English & redline lookup keyed by (risk, tuple(sorted citations))
    template_bank: dict[str, dict] = {}
    for s in samples:
        key = f"{s['risk_level']}|" + ",".join(
            sorted(_cit_key(c["act"], c["section"]) for c in s["citations"])
        )
        if key not in template_bank:
            template_bank[key] = {
                "issue_summary": s["issue_summary"],
                "plain_english": s["plain_english"],
                "suggested_redline": s["suggested_redline"],
                "abstention_reason": s["abstention_reason"],
            }

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(INLEGALBERT_ID)
    dataset = _ClauseDataset(samples, tokenizer, cit_to_idx, max_len=max_len)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = InLegalBERTMultiTask(
        model_name=INLEGALBERT_ID,
        num_risks=len(RISK_LABELS),
        num_citations=len(cit_labels),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    risk_loss_fn = nn.CrossEntropyLoss()
    cit_loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    last_loss = 0.0
    for epoch in range(epochs):
        epoch_loss = 0.0
        for batch in loader:
            optimizer.zero_grad()
            risk_logits, cit_logits = model(batch["input_ids"], batch["attention_mask"])
            loss = risk_loss_fn(risk_logits, batch["risk_y"]) + 2.0 * cit_loss_fn(
                cit_logits, batch["cit_y"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += float(loss.item())
        last_loss = epoch_loss / max(1, len(loader))
        print(f"Epoch {epoch + 1}/{epochs} | loss={last_loss:.4f}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_dir / "model_state.pt")
    tokenizer.save_pretrained(output_dir)

    meta = {
        "base_model": INLEGALBERT_ID,
        "risk_labels": list(RISK_LABELS),
        "citation_labels": cit_labels,
        "max_len": max_len,
        "template_bank": template_bank,
    }
    (output_dir / "label_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    return CpuTrainResult(
        output_dir=output_dir,
        train_samples=len(samples),
        epochs=epochs,
        elapsed_seconds=round(time.time() - t0, 2),
        final_loss=round(last_loss, 4),
        num_citation_labels=len(cit_labels),
    )
