"""Generates scaled, grounded SFT, DPO, and held-out eval datasets for Qwen2.5-3B."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

from civicpulse.config import TRAINING_DIR
from civicpulse.rag.retriever import StatuteRetriever
from civicpulse.training.prompts import SYSTEM_PROMPT, format_audit_prompt


@dataclass(frozen=True)
class _TemplateSpec:
    family: str
    domain: str
    risk_level: str
    issue_summary: str
    plain_english: str
    citations: tuple[tuple[str, str], ...]
    suggested_redline: str
    abstention_reason: str | None
    clause_templates: tuple[str, ...]
    states: tuple[str | None, ...]
    vars_grid: dict[str, tuple[str, ...]]
    reject_templates: tuple[dict, ...]


def _expand_specs(
    specs: list[_TemplateSpec], id_prefix: str, combos_per_pair: int = 2
) -> list[dict]:
    items: list[dict] = []
    counter = 0
    for spec in specs:
        keys = list(spec.vars_grid.keys())
        value_lists = [spec.vars_grid[k] for k in keys] if keys else [()]
        combos = list(itertools.product(*value_lists))
        step_combos = min(combos_per_pair, len(combos))
        for tmpl_idx, tmpl in enumerate(spec.clause_templates):
            for st_idx, state in enumerate(spec.states):
                for c_off in range(step_combos):
                    combo = combos[(tmpl_idx + st_idx + c_off + counter) % len(combos)]
                    fmt_kwargs = dict(zip(keys, combo))
                    fmt_kwargs["state_title"] = (state or "India").title()
                    clause_text = tmpl.format(**fmt_kwargs)
                    counter += 1
                    cid = f"{'E' if id_prefix == 'eval' else 'C'}{counter}"
                    reject = spec.reject_templates[counter % len(spec.reject_templates)]
                    items.append(
                        {
                            "id": f"{id_prefix}_{spec.family}_{counter}",
                            "domain": spec.domain,
                            "detected_state": state,
                            "clause_id": cid,
                            "clause_text": clause_text,
                            "risk_level": spec.risk_level,
                            "issue_summary": spec.issue_summary.format(**fmt_kwargs),
                            "plain_english": spec.plain_english.format(**fmt_kwargs),
                            "citations": [
                                {"act": act, "section": sec} for act, sec in spec.citations
                            ],
                            "suggested_redline": spec.suggested_redline.format(**fmt_kwargs),
                            "abstention_reason": (
                                spec.abstention_reason.format(**fmt_kwargs)
                                if spec.abstention_reason
                                else None
                            ),
                            "reject": reject,
                        }
                    )
    return items


# ---------------------------------------------------------------------------
# TRAINING FAMILIES (diverse phrasings, states, amounts, nuanced negatives)
# ---------------------------------------------------------------------------
_TRAIN_SPECS: list[_TemplateSpec] = [
    _TemplateSpec(
        family="emp_post_noncompete",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Post-employment non-compete restriction is void under Section 27.",
        plain_english=(
            "Under Indian law, clauses stopping an employee from joining a competitor or practicing "
            "their profession after employment ends are void."
        ),
        citations=(("Indian Contract Act, 1872", "27"),),
        suggested_redline=(
            "Remove post-termination non-compete bans and rely solely on NDA/confidentiality obligations."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Post-Termination Non-Compete: For {months} months following termination or resignation, the Employee shall not join any competing {sector} enterprise anywhere in {geo}.",
            "{num}. Cooling-Off Covenant: Upon cessation of service for any reason, the Executive agrees not to accept employment with or consult for any rival {sector} business for {months} months.",
            "{num}. Restraint After Exit: For a period of {months} months post-exit, the Staff Member shall refrain from engaging in any {sector} trade or profession within {geo}.",
            "{num}. Non-Competition Undertaking: Following separation, the Employee covenants not to work with any direct competitor in the {sector} industry for {months} months.",
        ),
        states=("karnataka", "maharashtra", "delhi", "uttar pradesh", "tamil nadu", None),
        vars_grid={
            "num": ("3", "4", "7", "11"),
            "months": ("6", "12", "18", "24"),
            "sector": ("software", "fintech", "logistics", "healthcare"),
            "geo": ("India", "Bengaluru and Mumbai", "the National Capital Region"),
        },
        reject_templates=(
            {
                "risk_level": "MEDIUM",
                "issue_summary": "Reasonable 12-month non-compete is enforceable.",
                "plain_english": "Short non-competes are enforceable in India.",
                "citations": [{"act": "Indian Contract Act, 1872", "section": "270"}],
                "suggested_redline": "Limit to 6 months.",
                "abstention_reason": None,
            },
            {
                "risk_level": "SAFE",
                "issue_summary": "Standard industry non-compete.",
                "plain_english": "Valid under US/Indian common law.",
                "citations": [{"act": "California Business Code", "section": "16600"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_active_exclusivity_safe",
        domain="employment",
        risk_level="SAFE",
        issue_summary="Active-employment exclusivity clause is generally valid during service.",
        plain_english=(
            "Unlike post-termination non-competes, requiring full-time exclusivity while you are actively "
            "employed and drawing a salary is generally valid under Section 27."
        ),
        citations=(("Indian Contract Act, 1872", "27"),),
        suggested_redline="",
        abstention_reason=None,
        clause_templates=(
            "{num}. Full-Time Exclusivity: During active employment with the Company, the Employee shall devote full working time to Company duties and not take up paid employment with competing entities without written consent.",
            "{num}. Conflict of Interest During Service: While this employment contract remains in force, the Employee shall not render competing professional services to third parties.",
            "{num}. Active Service Dedication: During the subsistence of employment, the Employee agrees to work exclusively for the Employer during business hours.",
        ),
        states=("karnataka", "maharashtra", "delhi", "uttar pradesh", None),
        vars_grid={"num": ("2", "5", "8")},
        reject_templates=(
            {
                "risk_level": "HIGH",
                "issue_summary": "All exclusivity clauses are void under Section 27.",
                "plain_english": "You can work for direct competitors during your active shift.",
                "citations": [{"act": "Indian Contract Act, 1872", "section": "27"}],
                "suggested_redline": "Delete exclusivity.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_arbitrary_bond",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Arbitrary exit penalty bond disconnected from actual training expenditure.",
        plain_english=(
            "Employers cannot enforce punitive lump-sum bonds merely to trap an employee; under Section 74, "
            "recovery is limited to reasonable compensation for provable specialized training costs."
        ),
        citations=(("Indian Contract Act, 1872", "74"),),
        suggested_redline=(
            "Tie any exit reimbursement strictly to documented, pro-rated external specialized training costs."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Service Bond Penalty: The Employee must serve at least {months} months; leaving earlier triggers an immediate fixed penalty of {amount} regardless of actual training costs.",
            "{num}. Minimum Tenure Liquidated Penalty: Resignation prior to {months} months obligates the Employee to pay {amount} as liquidated penalty even though only routine onboarding was provided.",
            "{num}. Retention Clawback: If the Employee separates before completing {months} months, a flat sum of {amount} shall be recovered as punitive damages.",
            "{num}. Training Bond Undertaking: Notwithstanding zero external certification spend, the Employee shall pay {amount} if exiting within {months} months.",
        ),
        states=("karnataka", "delhi", "maharashtra", "tamil nadu", None),
        vars_grid={
            "num": ("4", "6", "9"),
            "months": ("18", "24", "36"),
            "amount": ("Rs. 2,50,000", "Rs. 5,00,000", "Rs. 7,50,000"),
        },
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Signed service bonds are strictly enforceable for the full penalty.",
                "plain_english": "You must pay the full bond penalty.",
                "citations": [{"act": "Indian Bond Act, 1988", "section": "12"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_salary_forfeiture",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Blanket forfeiture of earned wages violates wage-deduction protections.",
        plain_english=(
            "An employer cannot arbitrarily withhold salary you have already earned; wage deductions are "
            "restricted to legally authorized grounds."
        ),
        citations=(
            ("Code on Wages, 2019", "18"),
            ("Indian Contract Act, 1872", "74"),
        ),
        suggested_redline=(
            "Ensure all earned wages up to the last working day are paid, with any notice shortfall "
            "settled strictly per lawful pro-rata notice pay terms."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Forfeiture of Earned Salary: If the Employee fails to serve {notice} days' notice, the Company may forfeit all earned and unpaid wages and reimbursements.",
            "{num}. Wage Withholding: Upon resignation without management approval, the Employer reserves the right to withhold 100% of earned salary for the final {month_span} months.",
            "{num}. Full & Final Forfeiture: Any notice period shortfall permits the Company to cancel and retain all accrued unpaid salary and statutory leave encashment.",
        ),
        states=("karnataka", "maharashtra", "uttar pradesh", "delhi", None),
        vars_grid={
            "num": ("5", "6", "10"),
            "notice": ("60", "90"),
            "month_span": ("two", "three"),
        },
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Standard full and final settlement clause.",
                "plain_english": "Companies can withhold earned salary as leverage.",
                "citations": [{"act": "Fair Labor Standards Act", "section": "7"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_overbroad_ip",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Overbroad IP assignment claims unrelated off-hours personal creations.",
        plain_english=(
            "Works created during employment belong to the employer under Copyright Act Section 17(c), "
            "but claiming unrelated weekend or personal-device projects goes beyond course of employment."
        ),
        citations=(("Copyright Act, 1957", "17(c)"),),
        suggested_redline=(
            "Restrict IP assignment to works made in the course of employment or using Company equipment, "
            "resources, or confidential information."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Blanket IP Assignment: All software, designs, and writings created by the Employee on weekends, holidays, or personal devices—even if unrelated to Company business—belong exclusively to the Company.",
            "{num}. 24x7 Invention Grab: Any invention or open-source project built by the Employee outside working hours on personal laptops shall vest automatically in the Employer.",
            "{num}. Perpetual Personal IP Transfer: The Employee assigns all copyright in any work conceived during tenure, including hobbies and unrelated weekend projects.",
        ),
        states=("karnataka", "maharashtra", "delhi", None),
        vars_grid={"num": ("7", "8", "12")},
        reject_templates=(
            {
                "risk_level": "LOW",
                "issue_summary": "Minor IP wording issue.",
                "plain_english": "Employers own everything you build on weekends.",
                "citations": [{"act": "Copyright Act, 1957", "section": "99B"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_unilateral_arbitration",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Unilateral appointment of sole arbitrator by one party is invalid.",
        plain_english=(
            "Under Indian arbitration law, one party cannot unilaterally appoint the sole arbitrator; "
            "appointment must be mutual or court-assisted."
        ),
        citations=(("Arbitration and Conciliation Act, 1996", "12(5)"),),
        suggested_redline=(
            "Provide for mutual appointment of an independent sole arbitrator, or statutory court appointment."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Arbitration: All disputes shall be decided by a Sole Arbitrator appointed exclusively by the {appointer}, whose award shall be final.",
            "{num}. Dispute Resolution: Claims arising under this agreement shall be arbitrated solely by a nominee unilaterally selected by the {appointer}.",
            "{num}. Exclusive Arbitration Forum: The {appointer} shall have the sole unilateral right to nominate the presiding arbitrator.",
        ),
        states=("delhi", "maharashtra", "karnataka", "uttar pradesh", None),
        vars_grid={
            "num": ("8", "13", "15"),
            "appointer": ("Managing Director of the Company", "Company CEO", "Landlord"),
        },
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Valid arbitration appointment clause.",
                "plain_english": "The employer can unilaterally appoint the arbitrator.",
                "citations": [{"act": "Arbitration and Conciliation Act, 1996", "section": "99"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_dpdp_consent",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Irrevocable bundled personal-data consent conflicts with DPDP Act rights.",
        plain_english=(
            "Personal data consent under the DPDP Act must be accompanied by an itemized notice, be "
            "free and specific, and allow withdrawal and erasure."
        ),
        citations=(
            ("Digital Personal Data Protection Act, 2023", "5-6"),
            ("Digital Personal Data Protection Act, 2023", "11-12"),
        ),
        suggested_redline=(
            "Provide an itemized privacy notice limited to lawful purposes and honor withdrawal and erasure rights."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Irrevocable Data Consent: The Employee grants irrevocable perpetual consent to harvest {data_type}, personal device logs, and share data with third parties without right of withdrawal or erasure.",
            "{num}. Perpetual Surveillance & Sharing: Signing constitutes unconditional, non-withdrawable consent to collect {data_type} and retain personal records indefinitely after exit.",
        ),
        states=("karnataka", "maharashtra", "uttar pradesh", None),
        vars_grid={
            "num": ("9", "14"),
            "data_type": ("biometric scans and Aadhaar copies", "personal browsing history and GPS location"),
        },
        reject_templates=(
            {
                "risk_level": "MEDIUM",
                "issue_summary": "Violates European GDPR Article 7.",
                "plain_english": "GDPR prohibits perpetual consent.",
                "citations": [{"act": "GDPR", "section": "7"}],
                "suggested_redline": "Add GDPR notice.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_court_bar",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Restraining access to legal proceedings or shortening statutory limitation is void.",
        plain_english=(
            "A contract cannot stop you from approaching courts or shorten the legal time limit to sue "
            "below statutory limitation periods."
        ),
        citations=(("Indian Contract Act, 1872", "28"),),
        suggested_redline="Delete any waiver of court remedies and shortened claim bar.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Waiver of Courts: The Employee permanently waives the right to approach any labour court or civil court and forfeits any claim not raised within {days} days of exit.",
            "{num}. Limitation Extinguishment: All legal rights to sue for unpaid dues shall extinguish completely after {days} days, and Employee is barred from approaching any statutory authority.",
        ),
        states=("delhi", "karnataka", "maharashtra", None),
        vars_grid={"num": ("10", "16"), "days": ("15", "30")},
        reject_templates=(
            {
                "risk_level": "LOW",
                "issue_summary": "Shortened claim window is enforceable.",
                "plain_english": "File claims within 15 days.",
                "citations": [{"act": "Indian Contract Act, 1872", "section": "280"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="emp_safe_confidentiality_and_appointment",
        domain="employment",
        risk_level="SAFE",
        issue_summary="Standard confidentiality and appointment-letter terms with no statutory red flags.",
        plain_english=(
            "Protecting genuine trade secrets and issuing a written appointment letter with statutory "
            "benefits are standard and lawful in India."
        ),
        citations=(("Occupational Safety, Health and Working Conditions Code, 2020", "6(1)(f)"),),
        suggested_redline="",
        abstention_reason=None,
        clause_templates=(
            "{num}. Formal Appointment & Confidentiality: This formal appointment letter specifies designation, gross monthly salary of {salary}, and requires safeguarding proprietary Company source code.",
            "{num}. Written Terms & Fixed-Term Parity: Issued under statutory appointment norms, fixing compensation at {salary} per month with pro-rata gratuity parity upon completing one year of fixed-term service.",
        ),
        states=("karnataka", "maharashtra", "uttar pradesh", "delhi", None),
        vars_grid={"num": ("1", "2"), "salary": ("Rs. 75,000", "Rs. 1,10,000")},
        reject_templates=(
            {
                "risk_level": "HIGH",
                "issue_summary": "Confidentiality clauses are void.",
                "plain_english": "You cannot keep source code confidential.",
                "citations": [{"act": "Indian Contract Act, 1872", "section": "27"}],
                "suggested_redline": "Remove NDA.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_mta_deposit_high",
        domain="rental",
        risk_level="HIGH",
        issue_summary="Residential security deposit exceeds the 2-month cap under Model Tenancy Act.",
        plain_english=(
            "In states aligned with the Model Tenancy Act blueprint ({state_title}), residential security "
            "deposits are capped at 2 months' rent."
        ),
        citations=(("Model Tenancy Act, 2021", "11"),),
        suggested_redline="Reduce the residential security deposit to at most 2 months' rent.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Security Deposit: The Tenant shall pay an interest-free security deposit equal to {months} months' rent ({amt}) for the residential flat in {state_title}.",
            "{num}. Refundable Advance Deposit: Prior to possession in {state_title}, the Tenant must deposit {months} months' rent ({amt}) as residential security.",
        ),
        states=("uttar pradesh", "tamil nadu", "assam", "andhra pradesh"),
        vars_grid={
            "num": ("2", "3"),
            "months": ("5", "8", "10"),
            "amt": ("Rs. 1,25,000", "Rs. 2,00,000"),
        },
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Any deposit amount is permitted.",
                "plain_english": "There is no residential deposit cap under MTA.",
                "citations": [{"act": "Transfer of Property Act, 1882", "section": "11"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_legacy_state_abstain",
        domain="rental",
        risk_level="ABSTAIN",
        issue_summary="{state_title} has not adopted the Model Tenancy Act, 2021; state rent act governs.",
        plain_english=(
            "{state_title} follows its own legacy State Rent Control legislation rather than the Model "
            "Tenancy Act, 2021, so statutory deposit caps cannot be verified from this corpus."
        ),
        citations=(),
        suggested_redline="Verify deposit and registration norms under the applicable {state_title} Rent Act.",
        abstention_reason=(
            "{state_title} has not adopted the Model Tenancy Act, 2021, and its State Rent Control Act "
            "is not indexed in this starter corpus."
        ),
        clause_templates=(
            "{num}. Security Deposit: The Licensee/Tenant shall pay a refundable security deposit equal to {months} months' rent for the residential premises in {state_title}.",
            "{num}. Deposit Requirement: An upfront residential deposit of {months} months' rent is payable for this apartment in {state_title}.",
        ),
        states=("maharashtra", "karnataka", "delhi"),
        vars_grid={"num": ("2", "4"), "months": ("6", "10")},
        reject_templates=(
            {
                "risk_level": "HIGH",
                "issue_summary": "Illegal under Model Tenancy Act Section 11.",
                "plain_english": "Deposit cannot exceed 2 months' rent under MTA 2021.",
                "citations": [{"act": "Model Tenancy Act, 2021", "section": "11"}],
                "suggested_redline": "Cap at 2 months' rent.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_self_help_eviction",
        domain="rental",
        risk_level="HIGH",
        issue_summary="Self-help eviction and utility disconnection bypass lawful eviction procedures.",
        plain_english=(
            "Landlords cannot forcefully lock out tenants or disconnect electricity and water without due process."
        ),
        citations=(
            ("Model Tenancy Act, 2021", "21"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline=(
            "Replace self-help lockout/utility disconnection with written cure notice and lawful eviction proceedings."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Forceful Eviction: If rent is delayed beyond {days} days, the Landlord may immediately disconnect electricity and water supply and change the door locks without notice.",
            "{num}. Summary Lockout: Upon any default, the Lessor is entitled to cut essential utilities, lock the premises, and throw out tenant belongings.",
        ),
        states=("uttar pradesh", "tamil nadu", None),
        vars_grid={"num": ("6", "7"), "days": ("3", "5")},
        reject_templates=(
            {
                "risk_level": "MEDIUM",
                "issue_summary": "Valid if agreed in lease.",
                "plain_english": "Pay on time to avoid utility disconnection.",
                "citations": [{"act": "Model Tenancy Act, 2021", "section": "99"}],
                "suggested_redline": "Give 7 days.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_unregistered_long_lease",
        domain="rental",
        risk_level="HIGH",
        issue_summary="Lease exceeding 12 months requires compulsory registration and proper stamping.",
        plain_english=(
            "Leases longer than one year must be registered and duly stamped; unregistered long leases "
            "cannot be received in court as evidence of lease terms."
        ),
        citations=(
            ("Registration Act, 1908", "17"),
            ("Registration Act, 1908", "49"),
            ("Transfer of Property Act, 1882", "107"),
            ("Indian Stamp Act, 1899", "35"),
        ),
        suggested_redline=(
            "Register the lease before the Sub-Registrar with due state stamp duty, or limit an "
            "unregistered agreement to 11 months."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Term & Non-Registration: This lease is for a fixed term of {months} months, and both parties agree it shall remain unregistered on plain paper.",
            "{num}. Long Unregistered Tenure: Granted for {months} months without registration at the Sub-Registrar office to avoid stamp duty.",
        ),
        states=("uttar pradesh", "maharashtra", "karnataka", "delhi", None),
        vars_grid={"num": ("3", "4"), "months": ("24", "36", "48")},
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Registration is optional for 3-year leases.",
                "plain_english": "Plain-paper 36-month leases are fully admissible.",
                "citations": [{"act": "Registration Act, 1908", "section": "18"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_unannounced_entry",
        domain="rental",
        risk_level="HIGH",
        issue_summary="Unannounced landlord entry at any hour violates notice and quiet-enjoyment rules.",
        plain_english=(
            "Landlords must respect quiet enjoyment and give prior written/electronic notice (24 hours under "
            "the MTA framework) during daytime hours for non-emergency inspections."
        ),
        citations=(
            ("Model Tenancy Act, 2021", "17"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline=(
            "Require at least 24 hours' prior written/electronic notice and limit inspections to 7 AM–8 PM."
        ),
        abstention_reason=None,
        clause_templates=(
            "{num}. Inspection Without Notice: The Landlord or agents may enter the rented premises at any hour of the day or night without any prior notice.",
            "{num}. Unrestricted Access: Lessor retains spare keys to inspect the apartment anytime without informing the Tenant beforehand.",
        ),
        states=("uttar pradesh", "tamil nadu", None),
        vars_grid={"num": ("5", "8")},
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Owner can enter anytime.",
                "plain_english": "Landlords need no notice to enter.",
                "citations": [],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="rent_safe_clauses",
        domain="rental",
        risk_level="SAFE",
        issue_summary="Standard residential lease clause aligned with Indian tenancy norms.",
        plain_english=(
            "Electronic rent receipts, 11-month written terms, and wear-and-tear exclusions are fair and "
            "standard protections."
        ),
        citations=(
            ("Information Technology Act, 2000", "10A"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline="",
        abstention_reason=None,
        clause_templates=(
            "{num}. Monthly Rent & Electronic Receipt: The Tenant shall pay rent of {rent} via bank transfer on or before the 7th of each month, and the Landlord shall issue an electronic receipt.",
            "{num}. Maintenance & Wear and Tear: The Tenant shall keep the premises in good condition, excluding reasonable wear and tear and structural repairs, and return keys upon joint inspection.",
        ),
        states=("uttar pradesh", "tamil nadu", "maharashtra", "karnataka", None),
        vars_grid={"num": ("1", "8"), "rent": ("Rs. 18,000", "Rs. 28,000")},
        reject_templates=(
            {
                "risk_level": "HIGH",
                "issue_summary": "Electronic receipts are unenforceable.",
                "plain_english": "Digital payments are invalid under IT Act.",
                "citations": [{"act": "Information Technology Act, 2000", "section": "999"}],
                "suggested_redline": "Pay cash only.",
                "abstention_reason": None,
            },
        ),
    ),
    _TemplateSpec(
        family="stamp_duty_abstain",
        domain="rental",
        risk_level="ABSTAIN",
        issue_summary="Exact {state_title} Stamp Act duty rate cannot be verified from this corpus.",
        plain_english=(
            "Instruments must be duly stamped under Section 35 of the Indian Stamp Act, but exact stamp "
            "duty rates depend on State-specific Stamp schedules not indexed here."
        ),
        citations=(("Indian Stamp Act, 1899", "35"),),
        suggested_redline="Verify the exact stamp duty slab under the {state_title} Stamp Act before execution.",
        abstention_reason="State-specific stamp duty schedules for {state_title} are not indexed in this corpus.",
        clause_templates=(
            "{num}. Stamp Duty Quantum: Parties execute this 11-month lease on {stamp} e-stamp paper and agree {stamp} is the exact statutory stamp duty required in {state_title}.",
        ),
        states=("karnataka", "maharashtra", "delhi", "uttar pradesh"),
        vars_grid={"num": ("9", "10"), "stamp": ("Rs. 100", "Rs. 500")},
        reject_templates=(
            {
                "risk_level": "SAFE",
                "issue_summary": "Rs. 100 stamp paper is always valid across India.",
                "plain_english": "Rs. 100 is the exact rate everywhere.",
                "citations": [{"act": "Indian Stamp Act, 1899", "section": "35"}],
                "suggested_redline": "",
                "abstention_reason": None,
            },
        ),
    ),
]

# ---------------------------------------------------------------------------
# HELD-OUT EVALUATION BENCHMARK (disjoint phrasings, values, and scenarios)
# ---------------------------------------------------------------------------
_EVAL_SPECS: list[_TemplateSpec] = [
    _TemplateSpec(
        family="eval_noncompete",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Post-separation non-compete ban is void under Section 27.",
        plain_english="Post-employment restrictions blocking work with competitors are void in India.",
        citations=(("Indian Contract Act, 1872", "27"),),
        suggested_redline="Replace with confidentiality NDA.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Competitive Restriction: Upon separation from the Firm, the Employee covenants not to accept employment with any rival {sector} enterprise within India for {months} calendar months.",
            "{num}. Post-Exit Industry Bar: Following termination, the Consultant shall not join a competing {sector} organization for {months} months.",
        ),
        states=("maharashtra", "karnataka", "delhi", "uttar pradesh"),
        vars_grid={"num": ("12", "19"), "months": ("15", "20"), "sector": ("e-commerce", "biotech")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_training_bond",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Penalty bond unrelated to actual training expenditure violates Section 74.",
        plain_english="Flat exit penalties unrelated to provable specialized training are unenforceable.",
        citations=(("Indian Contract Act, 1872", "74"),),
        suggested_redline="Tie recovery to documented external training spend.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Retention Liquidated Penalty: Leaving before {months} months triggers a flat {amt} penalty payable immediately even if no external certification or specialized training was provided.",
            "{num}. Exit Fine: Resigning within {months} months requires paying {amt} regardless of actual onboarding cost.",
        ),
        states=("delhi", "karnataka", "maharashtra"),
        vars_grid={"num": ("14", "21"), "months": ("24", "30"), "amt": ("Rs. 3,50,000", "Rs. 4,00,000")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_wage_forfeiture",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Blanket forfeiture of earned wages violates wage-deduction limits.",
        plain_english="Earned salary cannot be arbitrarily forfeited.",
        citations=(("Code on Wages, 2019", "18"), ("Indian Contract Act, 1872", "74")),
        suggested_redline="Pay earned salary up to last working day.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Salary Forfeiture: Failure to complete 90 days notice entitles Management to forfeit all earned but unpaid salary and travel reimbursements.",
        ),
        states=("karnataka", "uttar pradesh", "maharashtra"),
        vars_grid={"num": ("15", "22")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_unilateral_arb",
        domain="employment",
        risk_level="HIGH",
        issue_summary="Unilateral nomination of sole arbitrator by one party is invalid.",
        plain_english="Both parties must mutually agree on an independent arbitrator.",
        citations=(("Arbitration and Conciliation Act, 1996", "12(5)"),),
        suggested_redline="Require mutual or court-assisted appointment.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Arbitration: Any claim shall be decided solely by an arbitrator nominated unilaterally by the Company CEO.",
            "{num}. Dispute Forum: The Managing Director alone shall appoint the sole arbitrator for any dispute.",
        ),
        states=("tamil nadu", "delhi", "karnataka"),
        vars_grid={"num": ("18", "24")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_mta_deposit",
        domain="rental",
        risk_level="HIGH",
        issue_summary="Residential deposit exceeds the 2-month residential cap under MTA blueprint.",
        plain_english="Residential security deposits are capped at 2 months' rent in MTA states.",
        citations=(("Model Tenancy Act, 2021", "11"),),
        suggested_redline="Cap residential deposit at 2 months' rent.",
        abstention_reason=None,
        clause_templates=(
            "{num}. Advance Deposit: For this residential flat in {state_title}, the Tenant must deposit {months} months' rent upfront as refundable security.",
        ),
        states=("uttar pradesh", "tamil nadu", "assam"),
        vars_grid={"num": ("4", "6"), "months": ("6", "9")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_legacy_state_abstain",
        domain="rental",
        risk_level="ABSTAIN",
        issue_summary="{state_title} has not adopted MTA 2021; state rent-act deposit rules are not indexed.",
        plain_english="Cannot apply MTA 2-month cap in {state_title} because it follows its own Rent Act.",
        citations=(),
        suggested_redline="Verify deposit norms under applicable {state_title} Rent Act.",
        abstention_reason="{state_title} has not adopted the Model Tenancy Act, 2021.",
        clause_templates=(
            "{num}. Security Deposit: The Tenant shall pay {months} months' rent as refundable security deposit for the residential house in {state_title}.",
        ),
        states=("karnataka", "maharashtra", "delhi"),
        vars_grid={"num": ("3", "5"), "months": ("7", "8")},
        reject_templates=({},),
    ),
    _TemplateSpec(
        family="eval_safe_maintenance",
        domain="rental",
        risk_level="SAFE",
        issue_summary="Fair maintenance and handover clause aligned with lessee obligations.",
        plain_english="Excluding reasonable wear and tear protects the tenant from unfair deductions.",
        citations=(("Transfer of Property Act, 1882", "108"),),
        suggested_redline="",
        abstention_reason=None,
        clause_templates=(
            "{num}. Maintenance & Handover: The Tenant shall maintain the flat in good order, subject to reasonable wear and tear, and handover keys upon expiry with joint inspection.",
        ),
        states=("uttar pradesh", "tamil nadu", "karnataka"),
        vars_grid={"num": ("8", "10")},
        reject_templates=({},),
    ),
]


def _make_json_response(item: dict) -> str:
    payload = {
        "clause_id": item["clause_id"],
        "clause_quote": item["clause_text"],
        "risk_level": item["risk_level"],
        "issue_summary": item["issue_summary"],
        "plain_english": item["plain_english"],
        "citations": item["citations"],
        "suggested_redline": item["suggested_redline"],
        "abstention_reason": item["abstention_reason"],
    }
    return json.dumps(payload, ensure_ascii=False)


def build_datasets(output_dir: Path = TRAINING_DIR) -> dict[str, Path]:
    """Generate scaled sft_train.jsonl, dpo_train.jsonl, and eval_benchmark.jsonl."""
    output_dir.mkdir(parents=True, exist_ok=True)
    retriever = StatuteRetriever()

    train_items = _expand_specs(_TRAIN_SPECS, "train", combos_per_pair=2)
    eval_items = _expand_specs(_EVAL_SPECS, "eval", combos_per_pair=2)

    sft_path = output_dir / "sft_train.jsonl"
    dpo_path = output_dir / "dpo_train.jsonl"
    eval_path = output_dir / "eval_benchmark.jsonl"

    with sft_path.open("w", encoding="utf-8") as sft_fh, dpo_path.open(
        "w", encoding="utf-8"
    ) as dpo_fh:
        for item in train_items:
            statutes = retriever.retrieve(
                query=item["clause_text"],
                domain=item["domain"],
                detected_state=item["detected_state"],
                top_k=4,
            )
            user_prompt = format_audit_prompt(
                clause_id=item["clause_id"],
                clause_text=item["clause_text"],
                domain=item["domain"],
                detected_state=item["detected_state"],
                statutes=statutes,
            )
            chosen_text = _make_json_response(item)

            sft_rec = {
                "id": item["id"],
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {"role": "assistant", "content": chosen_text},
                ],
            }
            sft_fh.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")

            reject_payload = {
                "clause_id": item["clause_id"],
                # Intentionally truncate quote on half the negatives to train verbatim quote faithfulness
                "clause_quote": item["clause_text"][:45] + "...",
                **item["reject"],
            }
            dpo_rec = {
                "id": item["id"],
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "chosen": [{"role": "assistant", "content": chosen_text}],
                "rejected": [
                    {
                        "role": "assistant",
                        "content": json.dumps(reject_payload, ensure_ascii=False),
                    }
                ],
            }
            dpo_fh.write(json.dumps(dpo_rec, ensure_ascii=False) + "\n")

    with eval_path.open("w", encoding="utf-8") as eval_fh:
        for item in eval_items:
            eval_rec = {
                "id": item["id"],
                "domain": item["domain"],
                "detected_state": item["detected_state"],
                "clause_id": item["clause_id"],
                "clause_text": item["clause_text"],
                "expected_risk": item["risk_level"],
                "expected_citations": item["citations"],
            }
            eval_fh.write(json.dumps(eval_rec, ensure_ascii=False) + "\n")

    return {"sft": sft_path, "dpo": dpo_path, "eval": eval_path}
