"""End-to-end Indian Agreement Auditor combining RAG, model inference, and Layer 4 verification."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from civicpulse.config import BASE_MODEL_ID, LEGACY_RENT_STATES, LEGAL_DISCLAIMER
from civicpulse.rag.loader import LoadedDocument, load_bytes, load_document
from civicpulse.rag.parser import (
    detect_agreement_domain,
    detect_indian_state,
    get_jurisdiction_warnings,
    parse_agreement_clauses,
)
from civicpulse.rag.retriever import StatuteRetriever
from civicpulse.schemas import (
    AgreementClause,
    AuditReport,
    CitationRef,
    ClauseFinding,
    RiskLevel,
    StatuteSection,
)
from civicpulse.statutes.seed_corpus import load_statutes
from civicpulse.training.prompts import SYSTEM_PROMPT, format_audit_prompt
from civicpulse.verifier.citation_verifier import CitationVerifier


class ClauseAnalyzer(Protocol):
    """Protocol implemented by both local heuristic baseline and fine-tuned LLM backend."""

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
    ) -> ClauseFinding: ...


@dataclass(frozen=True)
class _RulePattern:
    name: str
    pattern: re.Pattern[str]
    domains: tuple[str, ...]
    risk_level: RiskLevel
    issue_summary: str
    plain_english: str
    citations: tuple[tuple[str, str], ...]
    suggested_redline: str
    requires_mta_state: bool = False
    abstain_in_legacy_rent_state: bool = False


_AUDIT_RULES: tuple[_RulePattern, ...] = (
    _RulePattern(
        name="post_employment_non_compete",
        pattern=re.compile(
            r"(?:post[-\s]?termination|after\s+termination|upon\s+separation|following\s+(?:termination|resignation))"
            r".{0,180}(?:non[-\s]?compete|competing|rival|similar\s+business)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Post-employment non-compete restriction is void under Section 27.",
        plain_english=(
            "Under Indian law, clauses stopping an employee from joining a competitor after "
            "employment ends are void as an unlawful restraint of trade."
        ),
        citations=(("Indian Contract Act, 1872", "27"),),
        suggested_redline=(
            "Remove post-termination non-compete bans; rely on confidentiality/NDA protections "
            "and restrict exclusivity to active employment only."
        ),
    ),
    _RulePattern(
        name="arbitrary_training_bond",
        pattern=re.compile(
            r"(?:training\s+bond|service\s+bond|retention\s+liquidated\s+penalty|minimum\s+of\s+\d+\s+months)"
            r".{0,220}(?:penalty|pay\s+rs\.?|forfeit|regardless\s+of\s+actual|even\s+if\s+no\s+external)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Arbitrary penalty bond disconnected from actual specialized training costs.",
        plain_english=(
            "Indian courts treat arbitrary fixed-sum exit penalties as unenforceable under Section 74 "
            "unless tied to actual, provable specialized training costs."
        ),
        citations=(("Indian Contract Act, 1872", "74"),),
        suggested_redline=(
            "Limit recovery strictly to documented, pro-rated actual external training expenses."
        ),
    ),
    _RulePattern(
        name="salary_forfeiture",
        pattern=re.compile(
            r"(?:forfeit|withhold).{0,120}(?:earned\s+(?:but\s+unpaid\s+)?salary|wages|dues)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Blanket forfeiture of earned wages violates wage-deduction protections.",
        plain_english=(
            "Employers cannot arbitrarily forfeit salary you have already earned; wage deductions "
            "are limited to legally authorized grounds."
        ),
        citations=(
            ("Code on Wages, 2019", "18"),
            ("Indian Contract Act, 1872", "74"),
        ),
        suggested_redline="Pay all earned wages up to the last working day; handle notice adjustments lawfully.",
    ),
    _RulePattern(
        name="overbroad_ip_assignment",
        pattern=re.compile(
            r"(?:weekends?|holidays?|personal\s+(?:devices?|side\s+projects?)|outside\s+working\s+hours)"
            r".{0,160}(?:belong\s+exclusively|assign|intellectual\s+property)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Overbroad IP assignment claims unrelated personal/weekend creations.",
        plain_english=(
            "Employer ownership generally covers works made during employment under Section 17(c), "
            "not unrelated personal projects built off-hours on personal equipment."
        ),
        citations=(("Copyright Act, 1957", "17(c)"),),
        suggested_redline="Scope IP assignment strictly to work created during employment or using Company resources.",
    ),
    _RulePattern(
        name="unilateral_arbitrator",
        pattern=re.compile(
            r"(?:sole\s+arbitrator|arbitrator).{0,140}(?:appointed\s+exclusively|nominated\s+unilaterally|"
            r"solely\s+by\s+the\s+(?:company|managing\s+director|ceo|landlord))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Unilateral appointment of sole arbitrator by one party is invalid.",
        plain_english=(
            "Under Indian arbitration law, one party cannot unilaterally pick the sole arbitrator; "
            "appointment must be mutual or court-assisted."
        ),
        citations=(("Arbitration and Conciliation Act, 1996", "12(5)"),),
        suggested_redline="Provide for mutual appointment of an independent arbitrator.",
    ),
    _RulePattern(
        name="court_access_waiver",
        pattern=re.compile(
            r"(?:waives?\s+the\s+right\s+to\s+approach|barred?\s+from\s+approaching).{0,120}"
            r"(?:court|tribunal|statutory\s+authority)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Restraining access to legal proceedings or shortening limitation is void.",
        plain_english="Contracts cannot bar you from approaching ordinary courts or shorten statutory limitation.",
        citations=(("Indian Contract Act, 1872", "28"),),
        suggested_redline="Remove the waiver of court access and shortened claim bar.",
    ),
    _RulePattern(
        name="bundled_dpdp_consent",
        pattern=re.compile(
            r"(?:irrevocable|perpetual).{0,100}(?:biometric|browsing\s+history|personal\s+data)"
            r"|without\s+right\s+of\s+withdrawal",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Irrevocable bundled personal-data consent conflicts with DPDP Act rights.",
        plain_english=(
            "Personal data consent must be specific, informed, and withdrawable, with erasure rights "
            "once the purpose ends."
        ),
        citations=(
            ("Digital Personal Data Protection Act, 2023", "5-6"),
            ("Digital Personal Data Protection Act, 2023", "11-12"),
        ),
        suggested_redline="Provide an itemized purpose notice and allow consent withdrawal and erasure.",
    ),
    _RulePattern(
        name="excessive_residential_deposit",
        pattern=re.compile(
            r"(?:security\s+deposit|advance\s+deposit).{0,140}(?:[3-9]|1\d)\s+months['’]?\s+rent",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Residential security deposit exceeds the 2-month Model Tenancy Act cap.",
        plain_english=(
            "Under the Model Tenancy Act blueprint, residential security deposits are capped at 2 months' rent."
        ),
        citations=(("Model Tenancy Act, 2021", "11"),),
        suggested_redline="Cap residential security deposit at 2 months' rent.",
        abstain_in_legacy_rent_state=True,
    ),
    _RulePattern(
        name="self_help_eviction",
        pattern=re.compile(
            r"(?:disconnect\s+(?:electricity|water)|change\s+(?:the\s+)?(?:door\s+)?locks|throw\s+out\s+belongings)",
            re.IGNORECASE,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Self-help eviction and utility disconnection bypass lawful eviction process.",
        plain_english="Landlords cannot forcefully lock out tenants or cut electricity/water without due process.",
        citations=(
            ("Model Tenancy Act, 2021", "21"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline="Replace lockout/utility-cut powers with written cure notice and lawful eviction process.",
    ),
    _RulePattern(
        name="unregistered_long_lease",
        pattern=re.compile(
            r"(?:24|36|48|60)\s+months.{0,120}unregistered",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Lease exceeding 12 months requires compulsory registration and due stamping.",
        plain_english=(
            "Leases over one year must be registered and properly stamped to be enforceable as evidence."
        ),
        citations=(
            ("Registration Act, 1908", "17"),
            ("Registration Act, 1908", "49"),
            ("Transfer of Property Act, 1882", "107"),
            ("Indian Stamp Act, 1899", "35"),
        ),
        suggested_redline="Register the lease at the Sub-Registrar office with applicable state stamp duty.",
    ),
    _RulePattern(
        name="unannounced_landlord_entry",
        pattern=re.compile(
            r"(?:enter\s+the\s+(?:rented\s+)?(?:apartment|premises)|inspection).{0,100}"
            r"(?:without\s+(?:any\s+)?prior\s+notice|at\s+any\s+hour)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        issue_summary="Unannounced entry at any hour violates tenant quiet enjoyment and notice norms.",
        plain_english="Non-emergency landlord entry requires prior notice and reasonable daytime hours.",
        citations=(
            ("Model Tenancy Act, 2021", "17"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline="Require 24 hours' prior written/electronic notice between 7:00 AM and 8:00 PM.",
    ),
    _RulePattern(
        name="state_stamp_duty_claim",
        pattern=re.compile(
            r"rs\.?\s*\d+\s+(?:is\s+the\s+exact\s+statutory\s+stamp\s+duty|stamp\s+paper)",
            re.IGNORECASE,
        ),
        domains=("rental", "employment", "mixed", "general"),
        risk_level=RiskLevel.ABSTAIN,
        issue_summary="Exact state stamp duty quantum cannot be verified without the State Stamp schedule.",
        plain_english=(
            "While under-stamped agreements face admissibility restrictions, exact stamp duty rates "
            "depend on State-specific Stamp Act schedules not indexed here."
        ),
        citations=(("Indian Stamp Act, 1899", "35"),),
        suggested_redline="Verify the exact stamp duty slab under the applicable State Stamp Act.",
    ),
)


class RuleAssistedAnalyzer:
    """Deterministic local CPU analyzer grounded in retrieved Indian statutes."""

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
    ) -> ClauseFinding:
        for rule in _AUDIT_RULES:
            if domain not in rule.domains and domain != "general":
                continue
            if rule.pattern.search(clause.text):
                if (
                    rule.abstain_in_legacy_rent_state
                    and detected_state
                    and detected_state.lower() in LEGACY_RENT_STATES
                ):
                    legacy_act = LEGACY_RENT_STATES[detected_state.lower()]
                    return ClauseFinding(
                        clause_id=clause.clause_id,
                        clause_quote=clause.text,
                        risk_level=RiskLevel.ABSTAIN,
                        issue_summary=(
                            f"{detected_state.title()} has not adopted the Model Tenancy Act, 2021."
                        ),
                        plain_english=(
                            f"Tenancy in {detected_state.title()} is governed by the {legacy_act}, "
                            "which is not indexed in this starter corpus, so deposit caps cannot be verified."
                        ),
                        citations=[],
                        suggested_redline=f"Verify terms against {legacy_act}.",
                        abstention_reason=(
                            f"{detected_state.title()} follows {legacy_act} rather than Model Tenancy Act, 2021."
                        ),
                    )

                return ClauseFinding(
                    clause_id=clause.clause_id,
                    clause_quote=clause.text,
                    risk_level=rule.risk_level,
                    issue_summary=rule.issue_summary,
                    plain_english=rule.plain_english,
                    citations=[CitationRef(act=a, section=s) for a, s in rule.citations],
                    suggested_redline=rule.suggested_redline,
                    abstention_reason=(
                        rule.issue_summary if rule.risk_level == RiskLevel.ABSTAIN else None
                    ),
                )

        # Safe fallback when no red-flag pattern fires
        default_cits = (
            [CitationRef(act=retrieved_statutes[0].act, section=retrieved_statutes[0].section)]
            if retrieved_statutes
            else []
        )
        return ClauseFinding(
            clause_id=clause.clause_id,
            clause_quote=clause.text,
            risk_level=RiskLevel.SAFE,
            issue_summary="No statutory red flags detected in this clause.",
            plain_english="This clause appears standard against the indexed Central statutory checks.",
            citations=default_cits,
            suggested_redline="",
        )


class InLegalBERTAnalyzer:
    """Local CPU inference backend using fine-tuned law-ai/InLegalBERT."""

    def __init__(self, model_dir: Path | str) -> None:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from transformers import AutoTokenizer

        from civicpulse.training.inlegalbert_trainer import (
            InLegalBERTMultiTask,
            format_bert_input,
        )

        self._torch = torch
        self._format_input = format_bert_input
        model_path = Path(model_dir)
        self.meta = json.loads((model_path / "label_meta.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = InLegalBERTMultiTask(
            model_name=self.meta["base_model"],
            num_risks=len(self.meta["risk_labels"]),
            num_citations=len(self.meta["citation_labels"]),
        )
        state = torch.load(model_path / "model_state.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
    ) -> ClauseFinding:
        text = self._format_input(domain, detected_state, clause.text)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=int(self.meta.get("max_len", 160)),
            return_tensors="pt",
        )
        with self._torch.no_grad():
            risk_logits, cit_logits = self.model(enc["input_ids"], enc["attention_mask"])
            risk_idx = int(self._torch.argmax(risk_logits, dim=-1).item())
            cit_probs = self._torch.sigmoid(cit_logits)[0].tolist()

        risk_str = self.meta["risk_labels"][risk_idx]
        risk_level = RiskLevel(risk_str)

        citations: list[CitationRef] = []
        cit_keys: list[str] = []
        if risk_level != RiskLevel.ABSTAIN:
            for lbl, prob in zip(self.meta["citation_labels"], cit_probs):
                if prob >= 0.45:
                    act, sec = lbl.split("::", 1)
                    citations.append(CitationRef(act=act, section=sec))
                    cit_keys.append(lbl)

            # If risky/safe and no threshold exceeded, fall back to highest-scoring citation if > 0.25
            if not citations and cit_probs:
                best_i = max(range(len(cit_probs)), key=lambda i: cit_probs[i])
                if cit_probs[best_i] >= 0.25:
                    lbl = self.meta["citation_labels"][best_i]
                    act, sec = lbl.split("::", 1)
                    citations.append(CitationRef(act=act, section=sec))
                    cit_keys.append(lbl)

        lookup_key = f"{risk_str}|" + ",".join(sorted(cit_keys))
        bank = self.meta.get("template_bank", {})
        tmpl = bank.get(lookup_key)
        if tmpl is None:
            # Partial match on risk + first citation
            for k, v in bank.items():
                if k.startswith(f"{risk_str}|") and any(ck in k for ck in cit_keys):
                    tmpl = v
                    break

        if tmpl is not None:
            issue_summary = tmpl["issue_summary"]
            plain_english = tmpl["plain_english"]
            suggested_redline = tmpl["suggested_redline"]
            abstention_reason = tmpl.get("abstention_reason")
        elif risk_level == RiskLevel.ABSTAIN:
            state_label = detected_state.title() if detected_state else "this jurisdiction"
            issue_summary = f"State-specific law for {state_label} cannot be verified from this corpus."
            plain_english = (
                f"Cannot verify this clause reliably because {state_label} state-specific rules "
                "are outside this Central + Model Tenancy Act starter corpus."
            )
            suggested_redline = "Verify against the applicable State Act before signing."
            abstention_reason = issue_summary
        else:
            issue_summary = (
                "Potential statutory risk detected by InLegalBERT."
                if risk_level == RiskLevel.HIGH
                else "No statutory red flags detected in this clause."
            )
            plain_english = (
                retrieved_statutes[0].text[:240]
                if retrieved_statutes
                else "Classified by fine-tuned InLegalBERT."
            )
            suggested_redline = ""
            abstention_reason = None

        return ClauseFinding(
            clause_id=clause.clause_id,
            clause_quote=clause.text,
            risk_level=risk_level,
            issue_summary=issue_summary,
            plain_english=plain_english,
            citations=citations,
            suggested_redline=suggested_redline,
            abstention_reason=abstention_reason,
        )


class HFLoraAnalyzer:
    """Inference backend using fine-tuned Qwen2.5-3B-Instruct + LoRA adapter."""

    def __init__(self, adapter_path: str, base_model_id: str = BASE_MODEL_ID) -> None:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        base = AutoModelForCausalLM.from_pretrained(
            base_model_id,
            dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self.model = PeftModel.from_pretrained(base, adapter_path)
        self.model.eval()

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
    ) -> ClauseFinding:
        import torch

        user_prompt = format_audit_prompt(
            clause_id=clause.clause_id,
            clause_text=clause.text,
            domain=domain,
            detected_state=detected_state,
            statutes=retrieved_statutes,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if isinstance(encoded, torch.Tensor):
            gen_inputs = {"input_ids": encoded.to(self.model.device)}
        else:
            encoded = encoded.to(self.model.device)
            gen_inputs = dict(encoded)
        prompt_len = gen_inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **gen_inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw_reply = self.tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        ).strip()

        try:
            json_match = re.search(r"\{.*\}", raw_reply, re.DOTALL)
            data = json.loads(json_match.group(0) if json_match else raw_reply)
            return ClauseFinding(
                clause_id=str(data.get("clause_id", clause.clause_id)),
                clause_quote=str(data.get("clause_quote", clause.text)),
                risk_level=RiskLevel(data.get("risk_level", "ABSTAIN")),
                issue_summary=str(data.get("issue_summary", "")),
                plain_english=str(data.get("plain_english", "")),
                citations=[
                    CitationRef(act=c["act"], section=str(c["section"]))
                    for c in data.get("citations", [])
                    if isinstance(c, dict) and "act" in c and "section" in c
                ],
                suggested_redline=str(data.get("suggested_redline", "")),
                abstention_reason=data.get("abstention_reason"),
            )
        except Exception as exc:
            return ClauseFinding(
                clause_id=clause.clause_id,
                clause_quote=clause.text,
                risk_level=RiskLevel.ABSTAIN,
                issue_summary="Model output failed strict JSON parsing.",
                plain_english="Could not parse a structured finding safely; abstaining.",
                abstention_reason=f"JSON parse error: {exc}",
            )


class AgreementAuditor:
    """Orchestrates parsing -> RAG -> analysis -> Layer 4 deterministic verification."""

    def __init__(
        self,
        analyzer: ClauseAnalyzer | None = None,
        statutes: list[StatuteSection] | None = None,
    ) -> None:
        self.statutes = statutes or load_statutes()
        self.retriever = StatuteRetriever(self.statutes)
        self.verifier = CitationVerifier(self.statutes)
        self.analyzer = analyzer or RuleAssistedAnalyzer()

    def audit_file(
        self,
        file_path: Path | str,
        domain_override: str | None = None,
        state_override: str | None = None,
    ) -> AuditReport:
        """Audit an agreement from any supported file path (PDF, DOCX, image, text, etc.)."""
        loaded = load_document(Path(file_path))
        return self._audit_loaded(loaded, domain_override=domain_override, state_override=state_override)

    def audit_bytes(
        self,
        data: bytes,
        filename: str,
        domain_override: str | None = None,
        state_override: str | None = None,
    ) -> AuditReport:
        """Audit an uploaded agreement from raw bytes + filename extension."""
        loaded = load_bytes(data, filename=filename)
        return self._audit_loaded(loaded, domain_override=domain_override, state_override=state_override)

    def _audit_loaded(
        self,
        loaded: LoadedDocument,
        domain_override: str | None = None,
        state_override: str | None = None,
    ) -> AuditReport:
        report = self.audit_text(
            loaded.text,
            domain_override=domain_override,
            state_override=state_override,
        )
        return report.model_copy(
            update={
                "source_format": loaded.source_format,
                "ingestion_notes": loaded.notes,
            }
        )

    def audit_text(
        self,
        agreement_text: str,
        domain_override: str | None = None,
        state_override: str | None = None,
    ) -> AuditReport:
        """Audit an entire agreement and return a verified AuditReport."""
        domain = domain_override or detect_agreement_domain(agreement_text)
        detected_state = (
            state_override.lower() if state_override else detect_indian_state(agreement_text)
        )
        warnings = get_jurisdiction_warnings(domain, detected_state)
        clauses = parse_agreement_clauses(agreement_text)

        verified_findings: list[ClauseFinding] = []
        total_citations = 0
        valid_citations = 0
        grounded_quotes = 0

        for clause in clauses:
            retrieved = self.retriever.retrieve(
                query=clause.text,
                domain=domain,
                detected_state=detected_state,
                top_k=4,
            )
            raw_finding = self.analyzer.analyze_clause(
                clause=clause,
                domain=domain,
                detected_state=detected_state,
                retrieved_statutes=retrieved,
            )
            verified = self.verifier.verify_finding(
                finding=raw_finding,
                source_clause_text=clause.text,
                retrieved_statutes=retrieved,
                detected_state=detected_state,
            )
            verified_findings.append(verified)

            for cit in verified.citations:
                total_citations += 1
                if cit.verified:
                    valid_citations += 1
            if verified.quote_grounded:
                grounded_quotes += 1

        overall = RiskLevel.SAFE
        for level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN):
            if any(f.risk_level == level for f in verified_findings):
                overall = level
                break

        citation_rate = (valid_citations / total_citations) if total_citations else 1.0
        quote_rate = (grounded_quotes / len(verified_findings)) if verified_findings else 1.0

        return AuditReport(
            agreement_domain=domain,  # type: ignore[arg-type]
            detected_state=detected_state,
            jurisdiction_warnings=warnings,
            overall_risk=overall,
            findings=verified_findings,
            citation_validity_rate=round(citation_rate, 4),
            quote_grounding_rate=round(quote_rate, 4),
            disclaimer=LEGAL_DISCLAIMER,
        )
