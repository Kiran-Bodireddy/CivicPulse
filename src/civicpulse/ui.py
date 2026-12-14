"""Streamlit Web UI for CivicPulse Indian Agreement & Contract Auditor."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from civicpulse.auditor import AgreementAuditor, HFLoraAnalyzer, InLegalBERTAnalyzer
from civicpulse.config import PROJECT_ROOT
from civicpulse.rag.loader import SUPPORTED_EXTENSIONS
from civicpulse.schemas import AuditReport, RiskLevel
from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR

st.set_page_config(
    page_title="CivicPulse — Indian Agreement Auditor",
    page_icon="⚖️",
    layout="wide",
)


@st.cache_resource
def load_auditor(backend_mode: str, adapter_path: str | None) -> AgreementAuditor:
    if backend_mode == "Qwen2.5-3B LoRA Adapter (Colab)" and adapter_path:
        return AgreementAuditor(analyzer=HFLoraAnalyzer(adapter_path))
    if backend_mode == "Fine-Tuned InLegalBERT (Local CPU)" and DEFAULT_CPU_MODEL_DIR.exists():
        return AgreementAuditor(analyzer=InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR))
    return AgreementAuditor()


def _render_report(report: AuditReport) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Risk", report.overall_risk.value)
    c2.metric("Domain", report.agreement_domain.title())
    c3.metric("Detected State", (report.detected_state or "Central / Unspecified").title())
    c4.metric(
        "Citation Validity / Grounding",
        f"{report.citation_validity_rate:.0%} / {report.quote_grounding_rate:.0%}",
    )

    for note in report.ingestion_notes:
        st.info(f"Ingestion: {note}")
    for warn in report.jurisdiction_warnings:
        st.warning(f"Jurisdiction Notice: {warn}")

    st.subheader(f"Clause-by-Clause Audit ({len(report.findings)} clauses)")
    for finding in report.findings:
        badge = {
            RiskLevel.HIGH: "🔴 HIGH RISK",
            RiskLevel.MEDIUM: "🟠 MEDIUM RISK",
            RiskLevel.LOW: "🟡 LOW RISK",
            RiskLevel.ABSTAIN: "⚪ ABSTAIN (Unverified / State Rule)",
            RiskLevel.SAFE: "🟢 SAFE",
        }[finding.risk_level]

        with st.expander(f"{badge} | {finding.clause_id} — {finding.issue_summary}", expanded=(finding.risk_level != RiskLevel.SAFE)):
            st.markdown(f"**Quoted Clause:**\n> {finding.clause_quote}")
            st.markdown(f"**Plain English:** {finding.plain_english}")
            if finding.citations:
                st.markdown("**Statutory Citations:**")
                for cit in finding.citations:
                    status = "Verified" if cit.verified else f"Rejected ({cit.verification_note})"
                    st.markdown(f"- `{cit.act}` — **Section {cit.section}** (*{status}*)")
            if finding.abstention_reason:
                st.warning(f"Abstention Reason: {finding.abstention_reason}")
            if finding.suggested_redline:
                st.success(f"Suggested Fair Redline: {finding.suggested_redline}")

    st.caption(report.disclaimer)


def main() -> None:
    st.title("⚖️ CivicPulse — Indian Agreement & Contract Auditor")
    st.caption(
        "Audit Indian Rental & Employment agreements from PDF (including scanned OCR), Word (.docx/.odt/.rtf), "
        "Images (.png/.jpg), HTML, JSON, or raw text—with deterministic citation verification."
    )

    with st.sidebar:
        st.header("Settings")
        cpu_trained = DEFAULT_CPU_MODEL_DIR.exists()
        backend_choices = (
            [
                "Fine-Tuned InLegalBERT (Local CPU)",
                "RuleAssistedAnalyzer (Baseline)",
                "Qwen2.5-3B LoRA Adapter (Colab)",
            ]
            if cpu_trained
            else [
                "RuleAssistedAnalyzer (Baseline)",
                "Qwen2.5-3B LoRA Adapter (Colab)",
            ]
        )
        backend_mode = st.selectbox("Model Backend", backend_choices)
        domain_opt = st.selectbox("Domain", ["auto", "rental", "employment"])
        state_opt = st.text_input("State override (optional)", placeholder="e.g. uttar pradesh, karnataka")
        adapter_path = ""
        if backend_mode == "Qwen2.5-3B LoRA Adapter (Colab)":
            adapter_path = st.text_input(
                "LoRA Adapter Path",
                placeholder="e.g. ./qwen25-3b-indian-legal-dpo",
            )
        auditor = load_auditor(backend_mode, adapter_path.strip() or None)
        st.divider()
        st.write(f"Indexed Indian Statutory Sections: **{len(auditor.statutes)}**")
        st.write(f"Active Backend: `{type(auditor.analyzer).__name__}`")

    tab_audit, tab_statutes = st.tabs(["Audit Agreement", "Search Indian Statutes (RAG)"])

    with tab_audit:
        input_mode = st.radio(
            "Input Method",
            ["Upload File (PDF / Word / Image / Text)", "Paste Raw Text", "Load Sample Agreement"],
            horizontal=True,
        )

        domain_val = None if domain_opt == "auto" else domain_opt
        state_val = state_opt.strip().lower() or None

        if input_mode == "Upload File (PDF / Word / Image / Text)":
            exts = sorted(e.lstrip(".") for e in SUPPORTED_EXTENSIONS)
            uploaded = st.file_uploader("Upload Agreement", type=exts)
            if uploaded is not None and st.button("Audit Uploaded Document", type="primary"):
                with st.spinner("Extracting text (running OCR if scanned) and auditing clauses..."):
                    report = auditor.audit_bytes(
                        data=uploaded.getvalue(),
                        filename=uploaded.name,
                        domain_override=domain_val,
                        state_override=state_val,
                    )
                _render_report(report)

        elif input_mode == "Paste Raw Text":
            pasted = st.text_area("Paste agreement clauses here", height=240)
            if st.button("Audit Pasted Text", type="primary") and pasted.strip():
                report = auditor.audit_text(
                    pasted, domain_override=domain_val, state_override=state_val
                )
                _render_report(report)

        else:
            sample_choice = st.selectbox(
                "Choose Sample",
                ["sample_rental_agreement.txt", "sample_employment_agreement.txt"],
            )
            sample_path = Path(PROJECT_ROOT) / "examples" / sample_choice
            sample_text = sample_path.read_text(encoding="utf-8")
            st.code(sample_text, language="text")
            if st.button("Audit Sample Agreement", type="primary"):
                report = auditor.audit_file(
                    sample_path, domain_override=domain_val, state_override=state_val
                )
                _render_report(report)

    with tab_statutes:
        q = st.text_input("Search Indian Central Acts + Model Tenancy Act", placeholder="e.g. restraint of trade non-compete")
        q_domain = st.selectbox("Filter Domain", ["general", "employment", "rental"], key="rag_dom")
        q_state = st.text_input("Filter State (optional)", key="rag_state")
        if q.strip():
            hits = auditor.retriever.retrieve(
                query=q,
                domain=q_domain,
                detected_state=q_state.strip().lower() or None,
                top_k=6,
            )
            for s in hits:
                with st.expander(f"{s.act} — Section {s.section}: {s.title} ({s.jurisdiction})"):
                    st.write(s.text)
                    st.caption(f"Domains: {', '.join(s.domains)} | Source: {s.source_url}")


if __name__ == "__main__":
    main()
