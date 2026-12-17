"""Regression tests for 6-page multi-clause lease triage, US/India jurisdiction routing, and boilerplate calibration."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from civicpulse.auditor import (
    AgreementAuditor,
    HFLoraAnalyzer,
    InLegalBERTAnalyzer,
    OllamaAnalyzer,
    _parse_llm_json_finding,
    is_ollama_available,
)
from civicpulse.pdf_highlighter import annotate_pdf_risks, render_pdf_pages_png
from civicpulse.schemas import AgreementClause, ClauseFinding, RiskLevel
from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR
from civicpulse.ui import (
    _THEMES,
    _build_executive_bento_html,
    _build_finding_card_html,
    _build_insights_row_html,
    _build_telemetry_html,
    _build_theme_css,
    _collect_system_telemetry,
    _format_markdown_brief,
    _run_audit_with_live_telemetry,
)


def _build_six_page_us_lease_pdf(path: Path) -> None:
    pages = [
        (
            "RESIDENTIAL LEASE AGREEMENT\n"
            "Rent: $2,000/month payable via ACH. Late fee: $50.00. Tenant must carry HO-4 renter's insurance.\n"
            "Lead-Based Paint Disclosure: Built prior to 1978.\n\n"
            "2.2 Automatic Renewal & Escalation: Unless canceled 90 days prior, this lease shall automatically renew "
            "for a full 12-month term at 115% of current monthly rent with no early exit."
        ),
        (
            "2.3 Holdover Penalty: Any holdover after expiration incurs a holdover fee equal to 300% of monthly rent.\n\n"
            "3.2 Late Fees & Acceleration: Unpaid rent incurs a $50/day compounding late fee and Landlord may "
            "accelerate the entire remaining rent for the lease term as immediately due.\n\n"
            "3.4 Payment Order: All funds received from Tenant shall be applied first toward accrued late fees, "
            "administrative penalties, utility reimbursements, and repair assessments, and lastly toward Base "
            "Monthly Rent, regardless of any restrictive endorsement or memo notation placed on the payment "
            "instrument by Tenant."
        ),
        (
            "4.1 Utilities: Tenant shall pay electricity, gas, and internet directly to utility providers.\n\n"
            "4.2 Guests: Guests staying longer than 14 consecutive days require prior written notice.\n\n"
            "4.3 Subletting: Tenant shall not sublet the premises without Landlord's reasonable written consent.\n\n"
            "4.4 Pets & Routine Care: Pets require an addendum and Tenant shall keep interior fixtures clean."
        ),
        (
            "6.2 Structural Repairs: Tenant accepts the premises as-is and assumes sole responsibility for all "
            "structural, foundation, roof, HVAC, and major plumbing repairs.\n\n"
            "6.3 Lightbulbs: Tenant shall replace interior lightbulbs and smoke detector batteries.\n\n"
            "7.1 Entry & Privacy: Landlord may enter the unit at any hour with no prior notice; Tenant shall not "
            "install deadbolt locks or indoor security cameras.\n\n"
            "7.2 Quiet Hours: Quiet hours apply after 10:00 PM.\n\n"
            "8.1 Insurance: Tenant shall maintain personal contents coverage.\n\n"
            "8.2 Indemnification: Tenant shall indemnify, defend, and hold harmless Landlord and Landlord's "
            "agents from and against all claims, bodily injuries, wrongful death actions, property losses, fines, "
            "and attorney's fees arising in or around the Premises, expressly including claims caused in whole or "
            "in part by the sole negligence, gross negligence, structural neglect, or willful misconduct of Landlord "
            "or Landlord's employees. Tenant irrevocably waives all rights to bring any civil claim or seek rent "
            "abatement against Landlord for personal injury or property damage resulting from defective conditions "
            "on the Premises."
        ),
        (
            "9.2 Unilateral Termination & Lockout: Landlord may terminate without cause on 72-hour notice, "
            "disconnect essential utilities, change locks, and remove Tenant belongings to the curb.\n\n"
            "10.1 Arbitration Carve-Out: Tenant claims must go to binding arbitration and Tenant waives jury trial, "
            "except Landlord may pursue eviction and money damages in court.\n\n"
            "10.2 Attorney's Fees: In any legal action, arbitration, or collection proceeding arising out of this "
            "Agreement, Landlord shall be entitled to recover all reasonable attorney's fees, court costs, and "
            "collection expenses from Tenant regardless of which Party prevails on the merits, whereas Tenant "
            "shall bear Tenant's own legal fees and costs under all circumstances."
        ),
        (
            "11.1 Severability: If any provision of this Agreement is held invalid or unenforceable, the remaining "
            "provisions shall remain in full force and effect.\n\n"
            "11.2 Notices: All written notices shall be sent to the mailing or email address listed above.\n\n"
            "11.3 Entire Agreement: This document constitutes the entire agreement and supersedes prior discussions.\n\n"
            "12. Signatures: IN WITNESS WHEREOF, the Parties have executed this Agreement.\n"
            "Landlord Signature: ____________   Tenant Signature: ____________"
        ),
    ]
    doc = pymupdf.open()
    for page_text in pages:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(45, 45, 550, 790), page_text, fontsize=10)
    doc.save(str(path))
    doc.close()


def _assert_six_page_expectations(auditor: AgreementAuditor, pdf_path: Path) -> None:
    report = auditor.audit_file(pdf_path)

    # Jurisdiction & non-Indian guard
    assert report.legal_system == "US"
    assert report.detected_state is None
    assert "Indian" not in report.active_rag_source or "withheld" in report.active_rag_source.lower()
    assert len(report.page_summaries) == 6

    p1, p2, p3, p4, p5, p6 = report.page_summaries

    # Page 1: HIGH RISK (Clause 2.2), NOT ABSTAIN / Maharashtra
    assert p1.overall_risk == RiskLevel.HIGH
    assert "C2.2" in p1.top_trigger_clause_ids
    assert all("maharashtra" not in f.plain_english.lower() for f in report.findings)

    # Page 2: HIGH RISK (2.3, 3.2, 3.4) with grounded holdover/late-fee/waterfall explanations
    assert p2.overall_risk == RiskLevel.HIGH
    assert {"C2.3", "C3.2", "C3.4"}.issubset(set(p2.top_trigger_clause_ids))
    c23 = next(f for f in report.findings if f.clause_id == "C2.3")
    assert "holdover" in c23.issue_summary.lower()
    assert "self-help eviction" not in c23.issue_summary.lower()
    c34 = next(f for f in report.findings if f.clause_id == "C3.4")
    assert c34.risk_level == RiskLevel.HIGH
    assert "payment" in c34.issue_summary.lower() or "base rent" in c34.issue_summary.lower()

    # Verify all 10 target high-risk clauses are flagged HIGH
    findings_by_id = {f.clause_id: f for f in report.findings}
    for cid in ("C2.2", "C2.3", "C3.2", "C3.4", "C6.2", "C7.1", "C8.2", "C9.2", "C10.1", "C10.2"):
        assert findings_by_id[cid].risk_level == RiskLevel.HIGH, f"{cid} was {findings_by_id[cid].risk_level}"
    assert len(report.findings) == sum(len(ps.clause_scores) for ps in report.page_summaries)

    # Page 3: SAFE (utilities, guests, subletting, pets)
    assert p3.overall_risk == RiskLevel.SAFE

    # Page 4: HIGH RISK (6.2, 7.1, 8.2 NOT diluted by 6.3, 7.2, 8.1)
    assert p4.overall_risk == RiskLevel.HIGH
    assert {"C6.2", "C7.1", "C8.2"}.issubset(set(p4.top_trigger_clause_ids))

    # Page 5: HIGH RISK (9.2, 10.1, 10.2)
    assert p5.overall_risk == RiskLevel.HIGH
    assert {"C9.2", "C10.1", "C10.2"}.issubset(set(p5.top_trigger_clause_ids))

    # Page 6: SAFE (Severability/Notices/Signatures must NOT false-positive)
    assert p6.overall_risk == RiskLevel.SAFE
    assert p6.top_trigger_clause_ids == []


def test_six_page_lease_rule_backend(tmp_path: Path) -> None:
    pdf_path = tmp_path / "six_page_lease.pdf"
    _build_six_page_us_lease_pdf(pdf_path)
    _assert_six_page_expectations(AgreementAuditor(), pdf_path)


@pytest.mark.skipif(
    not (DEFAULT_CPU_MODEL_DIR / "model_state.pt").exists(),
    reason="CPU InLegalBERT checkpoint not trained yet",
)
def test_six_page_lease_inlegalbert_backend(tmp_path: Path) -> None:
    pdf_path = tmp_path / "six_page_lease.pdf"
    _build_six_page_us_lease_pdf(pdf_path)
    auditor = AgreementAuditor(analyzer=InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR))
    _assert_six_page_expectations(auditor, pdf_path)


def test_fair_reciprocity_counterparts_remain_safe() -> None:
    safe_lease = (
        "3.4 Fair Payment Order: All funds received from Tenant shall be applied first toward Base Monthly Rent "
        "and lastly toward any undisputed administrative fees.\n\n"
        "8.2 Mutual Indemnity: Tenant shall indemnify Landlord only for claims caused by the sole negligence of Tenant.\n\n"
        "10.2 Mutual Fees: In any legal action arising out of this Agreement, the prevailing party shall be entitled "
        "to recover reasonable attorney's fees from the non-prevailing party."
    )
    report = AgreementAuditor().audit_text(safe_lease, domain_override="rental")
    assert [f.risk_level for f in report.findings] == [RiskLevel.SAFE, RiskLevel.SAFE, RiskLevel.SAFE]


def test_ui_finding_card_html_avoids_blank_lines() -> None:
    finding = ClauseFinding(
        clause_id="C8.2",
        page_number=4,
        clause_quote="Line 1\n\nLine 2\n\nLine 3",
        risk_level=RiskLevel.SAFE,
        risk_score=0.05,
        risk_source="safe",
        issue_summary="Standard clause",
        plain_english="No risk\n\nSecond paragraph",
        citations=[],
        suggested_redline="",
    )
    rendered = _build_finding_card_html(finding)
    assert "\n" not in rendered
    assert "<br><br>" in rendered
    assert rendered.startswith('<div class="cp-card cp-card-safe">')
    assert rendered.endswith("</div>")


def test_hflora_fast_hybrid_lazy_loads_3b_model() -> None:
    analyzer = HFLoraAnalyzer(adapter_path="./qwen25-3b-indian-legal-dpo", fast_hybrid=True)
    assert analyzer.model is None
    assert analyzer.tokenizer is None


def test_ollama_analyzer_mocked_and_hybrid_six_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    class _FakeResp:
        def __init__(self, payload: dict) -> None:
            self._data = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._data

        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req, timeout=1.5):
        url = req if isinstance(req, str) else req.full_url
        if url.endswith("/api/tags"):
            return _FakeResp({"models": [{"name": "civicpulse-qwen:latest"}]})
        return _FakeResp(
            {
                "message": {
                    "content": json.dumps(
                        {
                            "risk_level": "HIGH",
                            "issue_summary": "Unfair forfeiture clause.",
                            "plain_english": "Clause imposes unlawful penalty.",
                            "citations": [{"act": "Indian Contract Act, 1872", "section": "74"}],
                            "suggested_redline": "Limit recovery to proven actual loss.",
                            "abstention_reason": None,
                        }
                    )
                }
            }
        )

    monkeypatch.setattr("civicpulse.auditor.urllib.request.urlopen", _fake_urlopen)
    assert is_ollama_available(model_name="civicpulse-qwen") is True

    pdf_path = tmp_path / "six_page_lease.pdf"
    _build_six_page_us_lease_pdf(pdf_path)
    ollama_hybrid = AgreementAuditor(analyzer=OllamaAnalyzer(model_name="civicpulse-qwen", fast_hybrid=True))
    _assert_six_page_expectations(ollama_hybrid, pdf_path)

    # Non-hybrid path invokes mocked Ollama HTTP endpoint and passes verifier
    ollama_direct = AgreementAuditor(analyzer=OllamaAnalyzer(model_name="civicpulse-qwen", fast_hybrid=False))
    rep = ollama_direct.audit_text(
        "5. Deposit Penalty: Landlord may forfeit Rs. 50,000 liquidated damages arbitrarily.",
        domain_override="rental",
    )
    assert rep.findings[0].risk_level == RiskLevel.HIGH
    assert rep.findings[0].citations[0].verified is True


def test_ui_executive_bento_insights_and_brief(tmp_path: Path) -> None:
    pdf_path = tmp_path / "six_page_lease.pdf"
    _build_six_page_us_lease_pdf(pdf_path)
    report = AgreementAuditor().audit_file(pdf_path)

    bento = _build_executive_bento_html(report)
    insights = _build_insights_row_html(report)
    brief = _format_markdown_brief(report)

    assert "cp-bento-dark" in bento
    assert "P1" in bento and "P6" in bento
    assert "Top Negotiation Priorities" in insights
    assert "Risk Taxonomy" in insights
    assert "# CivicPulse Legal Audit Brief (HIGH)" in brief
    assert "C8.2" in brief


def test_pdf_risk_highlighter_and_png_renderer(tmp_path: Path) -> None:
    pdf_path = tmp_path / "six_page_lease.pdf"
    _build_six_page_us_lease_pdf(pdf_path)
    raw_pdf = pdf_path.read_bytes()
    report = AgreementAuditor().audit_bytes(raw_pdf, "six_page_lease.pdf")

    annotated_pdf, hits = annotate_pdf_risks(raw_pdf, report.findings)
    pngs = render_pdf_pages_png(annotated_pdf, dpi=96)

    assert len(pngs) == 6
    assert all(img.startswith(b"\x89PNG") for img in pngs)
    # High-risk pages (1, 2, 4, 5) have visual highlights; safe pages (3, 6) have 0
    for pno in (1, 2, 4, 5):
        assert hits[pno] > 0, f"Expected red highlights on page {pno}"
    assert hits[3] == 0
    assert hits[6] == 0


def test_theme_palettes_and_heading_copy() -> None:
    for theme_name in _THEMES:
        css = _build_theme_css(theme_name)
        assert "cp-bento-shell" in css
        assert "cpSpin" in css
        assert "folio edition" not in css.lower()


def test_karnataka_rental_clauses_and_section_header_filtering() -> None:
    pages = [
        (
            "GOVERNMENT OF KARNATAKA • E-STAMP CERTIFICATE NO. IN-KA48920174562901U • BENGALURU URBAN\n"
            "RESIDENTIAL RENTAL AGREEMENT\n"
            "This Deed of Residential Lease (\"Agreement\") is made and executed at Bengaluru, Karnataka on this 14th day of November, 2026.\n\n"
            "1. CONTRACTING PARTIES AND SCHEDULED PREMISES\n"
            "1.1 Lessor and Lessee. This Agreement is entered into between Shri Raghavendra Murthy AND Ms. Ananya Deshmukh.\n\n"
            "1.2 Description of Demised Premises. Flat No. B-402, HSR Layout Sector 2, Bengaluru - 560102, Karnataka. "
            "Monthly Rent Rs. 38,000/-. Interest-Free Security Deposit Rs. 3,80,000/- (10 Months' Rent)."
        ),
        (
            "2. TENURE, LOCK-IN PERIOD, ESCALATION, AND RENEWAL\n"
            "2.2 Mutual Lock-In Period and Pre-Closure Liquidated Damages. The initial twenty-four (24) months of this Agreement "
            "shall constitute a mandatory lock-in period for the Lessee. Should the Lessee vacate or seek termination prior to "
            "completing twenty-four (24) months, the Lessee shall forfeit the entire Security Deposit of Rs. 3,80,000/- AND remain "
            "liable to pay liquidated damages equal to six (6) months' gross rent (Rs. 2,28,000/-), whereas the Lessor may terminate "
            "this Agreement at any time during the lock-in period upon giving thirty (30) days' notice without penalty.\n\n"
            "2.3 Annual Rent Escalation and Deemed Renewal. If the Lessee fails to serve written notice of vacation at least ninety (90) "
            "days prior to expiry, the tenancy shall automatically stand renewed for a further locked-in period of twenty-four (24) months "
            "with a fifteen percent (15%) step-up in Monthly Rent.\n\n"
            "3.2 Delayed Payment Compensation and Interest. Any delay in payment beyond the 7th day shall attract a daily delayed-payment "
            "fee of Rs. 750/- per day plus compound interest at twenty-four percent (24%) per annum.\n\n"
            "3.3 Order of Appropriation of Remittances. The Lessor shall be entitled to appropriate every sum received first toward accrued "
            "compound interest, daily delay fees, painting deductions, and disputed repair bills, and only the residual balance toward the Monthly Rent."
        ),
        (
            "4.2 Mandatory Refurbishment Deduction and Deferred Refund. Upon vacation, the Lessor shall be entitled to retain an automatic, "
            "non-itemized refurbishment and deep-cleaning deduction equal to two (2) months' prevailing rent regardless of the physical "
            "condition of the flat. The remaining balance of the Security Deposit shall be refunded within ninety (90) days after the Lessor "
            "successfully inducts a replacement tenant."
        ),
        (
            "6.2 Comprehensive Assumption of Structural and Latent Repairs. After the first fifteen (15) days of occupancy, the Lessee shall "
            "bear 100% of the cost of all repairs, replacements, and civil works including concealed plumbing pipelines, terrace waterproofing "
            "failure, electrical distribution boards, and structural cracks even if arising from ordinary wear and tear.\n\n"
            "7.1 Inspection, Marketing Access, and Smart-Lock Override. The Lessor may enter the Scheduled Premises at any time between 7:00 AM "
            "and 10:00 PM on any day without prior notice. The Lessee shall provide master override keys and admin PIN access to the smart lock "
            "and shall not activate any internal privacy deadbolt.\n\n"
            "8.2 Indemnification and Exclusion of Lessor Liability. The Lessee shall indemnify and hold harmless the Lessor from all claims, "
            "expressly including bodily injury or property loss caused by structural collapse or the gross negligence and willful default of the "
            "Lessor, and waives any right to withhold or abate rent."
        ),
        (
            "9.2 Summary Termination, Amenity Disconnection, and Possession Re-Entry. Notwithstanding the Transfer of Property Act, 1882, the "
            "Lessor may terminate by 48-hour WhatsApp notice, request utility disconnection, deactivate lift access, change the smart-lock passcode, "
            "and remove belongings without approaching a Civil Court.\n\n"
            "10.1 Unilateral Sole Arbitrator Appointment and Cost Shifting. Any dispute shall be referred to a Sole Arbitrator unilaterally "
            "nominated by the Lessor under the Arbitration and Conciliation Act, 1996. Notwithstanding the outcome, the Lessee shall bear 100% "
            "of the arbitrator's fees and the Lessor's advocate fees, while the Lessor retains the right to institute summary eviction suits in City Civil Court."
        ),
        (
            "LESSOR (OWNER)\n"
            "LESSEE (TENANT)\n"
            "Signature of Lessor\n"
            "Name: Shri Raghavendra Murthy\n"
            "Witness 1: Srikanth Hegde, JP Nagar, Bengaluru\n"
            "Signature of Lessee\n"
            "Name: Ms. Ananya Deshmukh\n"
            "Witness 2: Priya Kulkarni, Indiranagar, Bengaluru\n"
            "Page 6 of 6"
        ),
    ]

    auditor = AgreementAuditor()
    report = auditor.audit_text("\n\n".join(pages), pages=pages)
    findings_by_id = {f.clause_id: f for f in report.findings}

    # Bare ALL-CAPS section headers ("1. CONTRACTING PARTIES...", "2. TENURE...") are skipped
    assert "C1" not in findings_by_id
    assert "C2" not in findings_by_id

    for high_id in ("C2.2", "C2.3", "C3.2", "C3.3", "C4.2", "C6.2", "C7.1", "C8.2", "C9.2", "C10.1"):
        assert high_id in findings_by_id, f"Missing expected clause {high_id}"
        assert findings_by_id[high_id].risk_level == RiskLevel.HIGH, (
            f"Expected {high_id} to be HIGH, got {findings_by_id[high_id]}"
        )

    assert findings_by_id["C1.2"].risk_level == RiskLevel.ABSTAIN
    assert findings_by_id["P1.0"].risk_level == RiskLevel.SAFE
    assert findings_by_id["P1.0"].risk_source == "boilerplate"
    assert findings_by_id["P6.1"].risk_level == RiskLevel.SAFE
    assert findings_by_id["P6.1"].risk_source == "boilerplate"


def test_parse_llm_json_finding_handles_truncation() -> None:
    clause = AgreementClause(
        clause_id="C2.1",
        heading="2.1 Residential Purpose",
        text="2.1 The tenancy shall be strictly for private residential accommodation.",
        page_number=2,
    )
    truncated_before_risk = (
        '{"clause_quote": "2.1 The tenancy shall be strictly for private residential '
        'accommodation and not for any commercial'
    )
    assert _parse_llm_json_finding(truncated_before_risk, clause) is None

    truncated_after_risk = (
        '{"risk_level": "HIGH", "risk_score": 0.91, "issue_summary": "Unfair lock-in", '
        '"plain_english": "Asymmetric lock-in penalty.'
    )
    parsed = _parse_llm_json_finding(truncated_after_risk, clause)
    assert parsed is not None
    assert parsed.risk_level == RiskLevel.HIGH
    assert parsed.risk_score >= 0.80
    assert "Unfair lock-in" in parsed.issue_summary
    assert parsed.page_number == 2


def test_bottom_right_telemetry_toggle_and_css() -> None:
    css = _build_theme_css("Light")
    assert ".st-key-sys_monitor_dock" in css
    assert "bottom: 18px" in css
    assert "right: 20px" in css

    stats = _collect_system_telemetry(AgreementAuditor().analyzer)
    assert "pipeline_note" in stats
    markup = _build_telemetry_html(stats, status_badge="AUDITING 2s")
    assert "\n\n" not in markup
    assert "Compute Monitor" in markup
    assert "AUDITING 2s" in markup
    assert "CPU" in markup
    assert "GPU" in markup

    captured: list[str] = []

    class _DummySlot:
        def markdown(self, body: str, unsafe_allow_html: bool = False) -> None:
            captured.append(body)

    def _slow_job() -> str:
        import time

        time.sleep(0.25)
        return "done"

    res = _run_audit_with_live_telemetry(
        AgreementAuditor().analyzer,
        _slow_job,
        telemetry_slot=_DummySlot(),
        show_telemetry=True,
    )
    assert res == "done"
    assert captured and "AUDITING" in captured[0]


def test_rag_chatbot_clause_grounding_jurisdiction_and_offtopic() -> None:
    auditor = AgreementAuditor()
    report = auditor.audit_text(
        (
            "RESIDENTIAL RENTAL AGREEMENT\n"
            "Bengaluru, Karnataka\n"
            "2.2 Lock-In Period: Tenant forfeits full deposit plus 6 months rent on early exit, "
            "while Lessor can terminate on 30 days notice.\n"
            "9.2 Summary Eviction: Lessor may disconnect water and electricity and change smart-lock codes without court."
        ),
        domain_override="rental",
        state_override="karnataka",
    )

    clause_ans = auditor.chat("Explain clause C2.2 and why it is risky", report=report)
    assert clause_ans.grounded is True
    assert "C2.2" in clause_ans.matched_clauses
    assert "Karnataka Rent Act, 2001" in clause_ans.answer
    assert all(c.act != "Model Tenancy Act, 2021" for c in clause_ans.citations)

    statute_ans = auditor.chat("Are post-termination non-compete clauses valid in India?")
    assert statute_ans.grounded is True
    assert any(c.act == "Indian Contract Act, 1872" and c.section == "27" for c in statute_ans.citations)

    offtopic = auditor.chat("Who won the FIFA World Cup in 2022?")
    assert offtopic.grounded is False
    assert offtopic.citations == []

    gst_query = auditor.chat("What are the GST slabs in India?")
    assert gst_query.grounded is False
    assert gst_query.citations == []

    missing_clause = auditor.chat("Explain clause C99", report=report)
    assert missing_clause.grounded is False
    assert "not found" in missing_clause.answer.lower()


def test_rag_chatbot_blocks_llm_hallucinations() -> None:
    from civicpulse.auditor import RuleAssistedAnalyzer

    class _HallucinatingAnalyzer(RuleAssistedAnalyzer):
        def chat_reply(self, system_prompt: str, user_prompt: str, history=None) -> str:
            return (
                "Under Section 999 of the California Business Code and the Model Tenancy Act, 2021, "
                "Clause C99 allows landlord lockouts."
            )

    auditor = AgreementAuditor(analyzer=_HallucinatingAnalyzer())
    report = auditor.audit_text(
        (
            "RESIDENTIAL RENTAL AGREEMENT\n"
            "Bengaluru, Karnataka\n"
            "2.2 Lock-In Period: Tenant forfeits full deposit plus 6 months rent on early exit."
        ),
        domain_override="rental",
        state_override="karnataka",
    )

    res = auditor.chat("Explain C2.2", report=report)
    assert res.grounded is True
    assert "Section 999" not in res.answer
    assert "California" not in res.answer
    assert "C99" not in res.answer
    assert "Karnataka Rent Act, 2001" in res.answer


def test_bottom_left_law_chat_dock_and_local_chat_analyzer() -> None:
    from civicpulse.auditor import RuleAssistedAnalyzer

    css = _build_theme_css("Dark")
    assert ".st-key-law_chat_panel" in css
    assert "left: 50%" in css
    assert ".stButton > button *" in css
    assert "bottom: 16px" in css

    class _NaturalChatBackend:
        def chat_reply(self, system_prompt: str, user_prompt: str, history=None) -> str:
            return (
                "Clause C2.2 covers residential lease lock-in obligations governed by "
                "Transfer of Property Act, 1882 Section 105."
            )

    auditor = AgreementAuditor(
        analyzer=RuleAssistedAnalyzer(),
        chat_analyzer=_NaturalChatBackend(),
    )
    report = auditor.audit_text(
        (
            "RESIDENTIAL RENTAL AGREEMENT\n"
            "Bengaluru, Karnataka\n"
            "2.2 Lock-In Period: Mandatory 24-month lock-in where Tenant forfeits full security deposit plus "
            "six (6) months gross rent on early exit, whereas Lessor may terminate at any time on 30 days notice without penalty."
        ),
        domain_override="rental",
        state_override="karnataka",
    )
    res = auditor.chat("Explain C2.2 in simple words", report=report)
    assert res.grounded is True
    assert "Transfer of Property Act, 1882 Section 105" in res.answer
    assert res.engine == "_NaturalChatBackend"


def test_hflora_avoids_meta_tensor_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types
    import torch

    calls: dict[str, object] = {}

    class _FakeMerged:
        def tie_weights(self) -> None:
            calls["tied"] = True

        def to(self, dev: str):
            calls["moved_to"] = dev
            return self

        def eval(self) -> None:
            calls["eval"] = True

    class _FakePeft:
        def merge_and_unload(self):
            return _FakeMerged()

    fake_tf = types.SimpleNamespace(
        AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: object()),
        AutoModelForCausalLM=types.SimpleNamespace(
            from_pretrained=lambda *a, **k: calls.__setitem__("base_kwargs", k) or object()
        ),
    )
    fake_peft = types.SimpleNamespace(
        PeftModel=types.SimpleNamespace(
            from_pretrained=lambda *a, **k: calls.__setitem__("peft_kwargs", k) or _FakePeft()
        )
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    analyzer = HFLoraAnalyzer("./dummy-adapter", fast_hybrid=True)
    analyzer._ensure_model_loaded()

    assert calls["base_kwargs"].get("low_cpu_mem_usage") is False
    assert "device_map" not in calls["base_kwargs"]
    assert calls["peft_kwargs"].get("low_cpu_mem_usage") is False
    assert calls["tied"] is True
    assert calls["moved_to"] == "cuda:0"
    assert calls["eval"] is True


def test_render_blueprint_and_no_eager_torch_imports() -> None:
    import subprocess
    import sys
    from civicpulse.config import PROJECT_ROOT

    render_yaml = (PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "civicpulse-auditor" in render_yaml
    assert "streamlit run src/civicpulse/ui.py" in render_yaml
    assert "/_stcore/health" in render_yaml

    probe = (
        "import sys, civicpulse.ui, civicpulse.app_api; "
        "assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules; "
        "assert 'peft' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
