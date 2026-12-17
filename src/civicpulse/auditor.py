"""End-to-end Agreement Auditor combining page-aware clause chunking, jurisdiction routing, RAG, model inference, and Layer 4 verification."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from civicpulse.config import (
    BASE_MODEL_ID,
    LEGACY_RENT_STATES,
    LEGAL_DISCLAIMER,
    MTA_ADOPTED_STATES,
)
from civicpulse.rag.loader import LoadedDocument, load_bytes, load_document
from civicpulse.rag.parser import (
    assess_agreement_relevance,
    detect_agreement_domain,
    detect_indian_state,
    detect_legal_system,
    get_jurisdiction_warnings,
    is_standard_boilerplate,
    parse_agreement_clauses,
    parse_pages_to_clauses,
)
from civicpulse.rag.retriever import StatuteRetriever
from civicpulse.schemas import (
    AgreementClause,
    AuditReport,
    ChatResponse,
    ChatTurn,
    CitationRef,
    ClauseFinding,
    PageAuditSummary,
    RiskLevel,
    StatuteSection,
)
from civicpulse.statutes.seed_corpus import load_statutes
from civicpulse.training.prompts import SYSTEM_PROMPT, format_audit_prompt, format_retrieved_context
from civicpulse.verifier.citation_verifier import CitationVerifier

logger = logging.getLogger("civicpulse.auditor")


class ClauseAnalyzer(Protocol):
    """Protocol implemented by local baseline, InLegalBERT, and fine-tuned LLM backends."""

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
        legal_system: str = "India",
    ) -> ClauseFinding: ...


@dataclass(frozen=True)
class _RulePattern:
    name: str
    pattern: re.Pattern[str]
    domains: tuple[str, ...]
    risk_level: RiskLevel
    risk_score: float
    issue_summary: str
    plain_english: str
    indian_citations: tuple[tuple[str, str], ...]
    suggested_redline: str
    abstain_in_legacy_rent_state: bool = False
    indian_only: bool = False
    require_mta_for_mta_cits: bool = True


_AUDIT_RULES: tuple[_RulePattern, ...] = (
    # --- Employment Risks ---
    _RulePattern(
        name="post_employment_non_compete",
        pattern=re.compile(
            r"(?:post[-\s]?termination|after\s+termination|upon\s+separation|following\s+(?:termination|resignation))"
            r".{0,180}(?:non[-\s]?compete|competing|rival|similar\s+business)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.95,
        issue_summary="Post-employment non-compete restriction is void under Section 27.",
        plain_english=(
            "Clauses stopping an employee from joining a competitor after employment ends are void as "
            "an unlawful restraint of trade under Section 27 of the Indian Contract Act."
        ),
        indian_citations=(("Indian Contract Act, 1872", "27"),),
        suggested_redline=(
            "Remove post-termination non-compete bans; rely on confidentiality/NDA protections "
            "and restrict exclusivity to active employment only."
        ),
    ),
    _RulePattern(
        name="arbitrary_training_bond",
        pattern=re.compile(
            r"(?:training\s+bond|service\s+bond|retention\s+liquidated\s+penalty|minimum\s+(?:service\s+)?(?:period\s+)?of\s+\d+\s+months)"
            r".{0,240}(?:penalty|pay\s+rs\.?|forfeit|regardless\s+of\s+actual|even\s+if\s+no\s+external)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.93,
        issue_summary="Arbitrary penalty bond disconnected from actual specialized training costs.",
        plain_english=(
            "Fixed-sum exit penalties disconnected from provable specialized training costs are "
            "unenforceable as penalties under Section 74."
        ),
        indian_citations=(("Indian Contract Act, 1872", "74"),),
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
        risk_score=0.94,
        issue_summary="Blanket forfeiture of earned wages violates wage-deduction protections.",
        plain_english=(
            "Employers cannot arbitrarily forfeit salary already earned; wage deductions are "
            "restricted to legally authorized grounds."
        ),
        indian_citations=(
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
        risk_score=0.90,
        issue_summary="Overbroad IP assignment claims unrelated personal/weekend creations.",
        plain_english=(
            "Employer IP ownership covers works made in the course of employment under Section 17(c), "
            "not unrelated personal projects built off-hours on personal equipment."
        ),
        indian_citations=(("Copyright Act, 1957", "17(c)"),),
        suggested_redline="Scope IP assignment strictly to work created during employment or using Company resources.",
    ),
    _RulePattern(
        name="unilateral_arbitrator",
        pattern=re.compile(
            r"(?:(?:sole\s+arbitrator|arbitrator).{0,140}(?:appointed\s+exclusively|unilaterally\s+nominated|"
            r"nominated\s+unilaterally|nominated\s+by\s+the\s+(?:lessor|landlord|company|managing\s+director)|"
            r"solely\s+by\s+the\s+(?:company|managing\s+director|ceo|landlord|lessor))"
            r"|(?:lessee|tenant).{0,100}bear\s+100%\s+of\s+the\s+arbitrator'?s\s+fees)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("employment", "rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.91,
        issue_summary="Unilateral appointment of sole arbitrator or one-sided arbitration cost shifting.",
        plain_english=(
            "One party cannot unilaterally select the sole arbitrator or force the other party to pay "
            "100% of arbitration and advocate costs while keeping unilateral court remedies."
        ),
        indian_citations=(("Arbitration and Conciliation Act, 1996", "12(5)"),),
        suggested_redline="Provide for mutual appointment of an independent arbitrator and balanced cost allocation.",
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
        risk_score=0.92,
        issue_summary="Restraining access to legal proceedings or shortening limitation is void.",
        plain_english="Contracts cannot bar a party from approaching ordinary courts or shorten statutory limitation.",
        indian_citations=(("Indian Contract Act, 1872", "28"),),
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
        risk_score=0.89,
        issue_summary="Irrevocable bundled personal-data consent conflicts with DPDP Act rights.",
        plain_english=(
            "Personal data consent must be specific, informed, and withdrawable, with erasure rights "
            "once the stated purpose ends."
        ),
        indian_citations=(
            ("Digital Personal Data Protection Act, 2023", "5-6"),
            ("Digital Personal Data Protection Act, 2023", "11-12"),
        ),
        suggested_redline="Provide an itemized purpose notice and allow consent withdrawal and erasure.",
    ),
    # --- Rental & Contractual High-Risk Patterns (Work Across Both Indian & US-Style Leases) ---
    _RulePattern(
        name="auto_renewal_escalation_lockin",
        pattern=re.compile(
            r"(?:auto(?:matically)?\s+(?:stand\s+)?renew(?:ed)?|automatic\s+renewal).{0,260}"
            r"(?:11\d%|1[2-9]\d%|(?:1[5-9]|[2-9]\d)%\s*(?:step-up|hike|increase)|"
            r"(?:fifteen|twenty)\s+percent|increase\s+of\s+(?:1[5-9]|[2-9]\d)%|"
            r"no\s+early\s+(?:exit|termination)|without\s+right\s+to\s+(?:cancel|opt[-\s]?out)|"
            r"full\s+12[-\s]?month|locked-in\s+period)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.93,
        issue_summary="Automatic long-term renewal with steep rent escalation and no early exit lock-in.",
        plain_english=(
            "This clause locks the tenant into a fresh multi-year term with a steep automatic rent hike "
            "(such as 15% step-up or 115%) without allowing early exit or adequate opt-out flexibility."
        ),
        indian_citations=(("Consumer Protection Act, 2019", "2(46)"),),
        suggested_redline=(
            "Convert expired fixed terms to month-to-month tenancy or require explicit written renewal "
            "consent with 30-60 days' prior notice and capped rent revision."
        ),
    ),
    _RulePattern(
        name="asymmetric_lockin_and_forfeiture",
        pattern=re.compile(
            r"(?:mandatory\s+lock-in|lock-in\s+period).{0,420}"
            r"(?:forfeit\s+(?:the\s+)?(?:entire\s+)?security\s+deposit|liquidated\s+damages.{0,120}\d+\s+months)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.94,
        issue_summary="Asymmetric lock-in period with full deposit forfeiture and multi-month exit penalty.",
        plain_english=(
            "Locking only the tenant in while forfeiting the entire security deposit plus months of "
            "liquidated damages—even for emergencies, while the landlord can terminate on 30 days' "
            "notice—is an unfair penalty under Section 74."
        ),
        indian_citations=(
            ("Indian Contract Act, 1872", "74"),
            ("Consumer Protection Act, 2019", "2(46)"),
        ),
        suggested_redline=(
            "Make any lock-in reciprocal with a reasonable notice buyout (e.g., 1 month) and forbid "
            "double penalties combining deposit forfeiture with extra liquidated damages."
        ),
    ),
    _RulePattern(
        name="punitive_holdover_multiplier",
        pattern=re.compile(
            r"(?:holdover|hold(?:ing)?\s+over).{0,180}(?:200%|250%|300%|triple|three\s+times|double)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.94,
        issue_summary="Punitive holdover rent multiplier (200%–300% of monthly rent).",
        plain_english=(
            "Charging 200%–300% of monthly rent for holding over acts as an excessive penalty rather "
            "than reasonable compensation for actual loss."
        ),
        indian_citations=(("Indian Contract Act, 1872", "74"),),
        suggested_redline=(
            "Limit holdover charges to pro-rated daily base rent plus a modest, reasonable administrative "
            "fee (e.g., up to 110%–125% pro-rated)."
        ),
    ),
    _RulePattern(
        name="late_fee_and_rent_acceleration",
        pattern=re.compile(
            r"(?:(?:late|delayed[-\s]?payment)\s+fee.{0,180}(?:per\s+day|/\s*day|daily|compounding)|"
            r"compound\s+interest.{0,120}(?:1[89]|2\d|3\d)%|"
            r"accelerat(?:e|ion)|entire\s+remaining\s+rent|all\s+future\s+rent.{0,80}immediately\s+due)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.95,
        issue_summary="Compounding daily late fee, excessive interest, or full rent acceleration.",
        plain_english=(
            "Daily delayed-payment fees, 24% compounding interest, or accelerating all remaining rent "
            "imposes a disproportionate penalty under Section 74 and traps the tenant in default."
        ),
        indian_citations=(
            ("Indian Contract Act, 1872", "74"),
            ("Consumer Protection Act, 2019", "2(46)"),
        ),
        suggested_redline=(
            "Cap late fees to a modest one-time charge or simple statutory interest after a 5-day grace "
            "period and remove daily compounding penalties."
        ),
    ),
    _RulePattern(
        name="payment_application_waterfall",
        pattern=re.compile(
            r"(?:(?:payments?|funds|mon(?:ey|ies)|amounts?|remittances?|sum\s+received)\s+"
            r"(?:received\s+from\s+(?:tenant|lessee)\s+)?(?:shall\s+be\s+|are\s+|will\s+be\s+)?"
            r"(?:applied|appropriated?)\s+(?:first|initially|prior\s+to)\s+(?:to|toward|towards)\s+"
            r"(?:any\s+)?(?:accrued\s+)?(?:compound\s+interest|daily\s+delay|late\s+fees?|penalt(?:y|ies)|"
            r"administrative\s+(?:fees?|penalt(?:y|ies)|charges?)|interest|charges?|assessments?|reimbursements?)"
            r"|(?:applied|appropriate.{0,40})\s+first\s+toward.{0,160}"
            r"(?:late\s+fees?|delay\s+fees?|compound\s+interest|penalt(?:y|ies)|assessments?|repair\s+bills)"
            r".{0,180}(?:last(?:ly)?\s+(?:to|toward|towards)\s+(?:base\s+)?(?:monthly\s+)?rent|"
            r"residual\s+balance.{0,40}(?:toward|to).{0,30}rent|before\s+(?:base\s+)?rent))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.90,
        issue_summary="Punitive payment allocation applying rent payments to fees and penalties before Monthly Rent.",
        plain_english=(
            "Applying funds first toward interest, delay fees, and disputed repair bills before Monthly "
            "Rent keeps rent artificially unpaid and traps the tenant in perpetual default."
        ),
        indian_citations=(
            ("Indian Contract Act, 1872", "74"),
            ("Consumer Protection Act, 2019", "2(46)"),
        ),
        suggested_redline=(
            "Apply all tenant payments first toward current Monthly Rent and undisputed utilities "
            "before any accrued fees or assessments, and honor payment narrations."
        ),
    ),
    _RulePattern(
        name="arbitrary_deposit_deduction_and_hold",
        pattern=re.compile(
            r"(?:(?:automatic|mandatory),?\s+non-itemized.{0,140}(?:refurbishment|cleaning|painting)\s+deduction|"
            r"refunded\s+(?:without\s+interest\s+)?only\s+(?:within\s+\d+\s+days\s+)?after\s+the\s+(?:lessor|landlord)"
            r".{0,120}(?:inducts|finds|secures)\s+a\s+(?:replacement|new)\s+tenant)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.91,
        issue_summary="Automatic non-itemized deposit deduction and indefinite refund hold tied to replacement tenant.",
        plain_english=(
            "Automatically deducting months of rent for painting/cleaning regardless of condition and "
            "holding the deposit refund for 90+ days until a new tenant pays is unfair and punitive."
        ),
        indian_citations=(
            ("Indian Contract Act, 1872", "74"),
            ("Consumer Protection Act, 2019", "2(46)"),
        ),
        suggested_redline=(
            "Allow deductions strictly for itemized, receipt-backed physical damage beyond normal wear "
            "and tear, and refund the deposit on key handover."
        ),
    ),
    _RulePattern(
        name="structural_repair_shift",
        pattern=re.compile(
            r"(?:(?:as[-\s]?is|(?:tenant|lessee)\s+(?:assumes?|is\s+(?:solely\s+)?responsible\s+for|shall\s+bear))"
            r".{0,320}(?:structural|foundation|roof|hvac|plumbing|concealed\s+plumbing|waterproofing|"
            r"construction\s+defects|structural\s+cracks|major\s+repairs))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.92,
        issue_summary="Shifts structural, roof, foundation, HVAC, or major plumbing repairs onto tenant.",
        plain_english=(
            "Requiring a residential tenant to accept premises 'as-is' and pay for structural, roof, "
            "foundation, HVAC, or plumbing repairs bypasses the landlord's core habitability duty."
        ),
        indian_citations=(("Transfer of Property Act, 1882", "108"),),
        suggested_redline=(
            "Keep structural, roof, foundation, HVAC, plumbing, and latent defect repairs with the "
            "Landlord; limit Tenant responsibility to minor routine upkeep and tenant-caused damage."
        ),
    ),
    _RulePattern(
        name="unannounced_entry_and_privacy_ban",
        pattern=re.compile(
            r"(?:(?:enter|access).{0,140}(?:without\s+(?:any\s+)?(?:prior\s+)?notice|at\s+any\s+(?:hour|time)|24/7)|"
            r"(?:prohibit|ban|not\s+(?:install|change)).{0,100}(?:locks?|deadbolt|security\s+cameras?))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.93,
        issue_summary="Unrestricted entry without notice or ban on tenant security/privacy measures.",
        plain_english=(
            "Allowing landlord entry at any hour without advance notice or barring reasonable locks/privacy "
            "violates quiet enjoyment and tenant safety."
        ),
        indian_citations=(
            ("Model Tenancy Act, 2021", "17"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline=(
            "Require at least 24 hours' prior written notice for non-emergency entry during daytime hours "
            "and permit standard tenant security devices."
        ),
    ),
    _RulePattern(
        name="blanket_indemnity_gross_negligence",
        pattern=re.compile(
            r"(?:(?:indemnif|hold\s+harmless).{0,600}"
            r"(?:(?:landlord'?s|lessor'?s)\s+(?:own\s+|sole\s+)?negligence|"
            r"sole\s+negligence.{0,120}(?:of\s+)?(?:landlord|lessor)|"
            r"gross\s+negligence|structural\s+neglect|willful\s+misconduct|"
            r"even\s+if\s+caused\s+by\s+landlord|any\s+and\s+all\s+claims.{0,60}negligence)"
            r"|(?:irrevocably\s+)?waives?\s+(?:all\s+)?(?:rights?\s+to\s+(?:bring|file|assert)\s+(?:any\s+)?civil\s+claim|"
            r"rent\s+abatement|claims?\s+for\s+(?:personal\s+injury|wrongful\s+death|property\s+damage)"
            r".{0,120}(?:defective\s+conditions?|landlord'?s?\s+negligence)))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "employment", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.96,
        issue_summary=(
            "Blanket indemnification covering Landlord's sole/gross negligence, structural neglect, "
            "willful misconduct, and waiver of injury or rent-abatement claims."
        ),
        plain_english=(
            "Forcing the tenant to indemnify the landlord even for the landlord's sole negligence, "
            "gross negligence, structural neglect, or willful misconduct—and waiving civil injury or "
            "rent-abatement claims for defective conditions—is unconscionable and one-sided."
        ),
        indian_citations=(("Indian Contract Act, 1872", "23"),),
        suggested_redline=(
            "Limit Tenant indemnification strictly to claims caused by Tenant's own negligence or breach, "
            "explicitly excluding Landlord sole/gross negligence, structural neglect, or willful "
            "misconduct, and preserve statutory civil claim and rent-abatement rights."
        ),
    ),
    _RulePattern(
        name="self_help_eviction_and_lockout",
        pattern=re.compile(
            r"(?:disconnect\s+(?:essential\s+)?(?:electricity|water|utilities)|"
            r"(?:utility|utilities|amenity|amenities)\s+disconnection|"
            r"deactivate\s+(?:lift|gate|rfid|access)|change\s+(?:the\s+)?(?:door\s+|smart[-\s]?lock\s+)?(?:locks|passcode)|"
            r"lock\s*out|throw\s+out\s+belongings|shift\s+the\s+(?:lessee|tenant)'?s\s+belongings|"
            r"remove.{0,40}curb|without\s+approaching\s+a\s+civil\s+court|"
            r"(?:48|72)[-\s]?hour.{0,180}(?:evict|possession|locks|utilities|disconnection|terminate))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.98,
        issue_summary="72-hour termination without cause, self-help lockout, utility cutoff, or curb removal.",
        plain_english=(
            "Landlords cannot bypass judicial eviction procedures by terminating without cause on 72 hours' "
            "notice, cutting utilities, changing locks, or putting tenant property on the curb."
        ),
        indian_citations=(
            ("Model Tenancy Act, 2021", "21"),
            ("Transfer of Property Act, 1882", "108"),
        ),
        suggested_redline=(
            "Delete all self-help lockout, utility disconnection, and curb-removal powers; require written "
            "cure notice and lawful court eviction."
        ),
    ),
    _RulePattern(
        name="one_sided_arbitration_carveout",
        pattern=re.compile(
            r"(?:arbitrat.{0,220}(?:carve[-\s]?out|except\s+(?:landlord|eviction)|"
            r"landlord\s+may\s+(?:pursue|file|sue)\s+in\s+court|waiv(?:e|ing)\s+jury|class\s+action)|"
            r"waiv(?:e|es)\s+(?:right\s+to\s+)?(?:a\s+)?jury\s+trial)",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "employment", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.88,
        issue_summary="One-sided arbitration carve-out or blanket jury/class-action waiver.",
        plain_english=(
            "Forcing only the tenant into binding arbitration while letting the landlord sue in court "
            "for eviction or money claims creates an unfair procedural imbalance."
        ),
        indian_citations=(("Arbitration and Conciliation Act, 1996", "12(5)"),),
        suggested_redline=(
            "Make dispute resolution symmetrical, preserve small-claims access for both parties, and "
            "remove one-sided court carve-outs."
        ),
    ),
    _RulePattern(
        name="one_way_attorney_fee_shifting",
        pattern=re.compile(
            r"(?:(?:tenant|lessee|employee).{0,120}(?:shall\s+pay|liable\s+for|reimburse).{0,100}"
            r"(?:landlord'?s|lessor'?s|company'?s)\s+(?:reasonable\s+)?(?:attorney'?s?|legal)\s+fees"
            r"(?!.{0,60}prevailing\s+party\s+shall\s+recover)"
            r"|(?:landlord|lessor|company)\s+(?:shall\s+be\s+entitled\s+to\s+recover|may\s+recover|shall\s+recover)"
            r".{0,140}(?:attorney'?s?|legal)\s+fees.{0,180}"
            r"(?:regardless\s+of\s+(?:which\s+party\s+prevails|who\s+prevails|outcome)|"
            r"under\s+all\s+circumstances|"
            r"(?:whereas|while)\s+(?:tenant|lessee|employee)\s+shall\s+bear\s+"
            r"(?:tenant'?s|lessee'?s|employee'?s|its\s+own)\s+(?:own\s+)?(?:legal|attorney'?s?)\s+fees))",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "employment", "mixed", "general"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.89,
        issue_summary="One-way attorney fee shifting awarding Landlord fees regardless of who prevails.",
        plain_english=(
            "Entitling the landlord to recover all attorney's fees and collection costs regardless of "
            "who prevails on the merits—while forcing the tenant to bear their own legal fees under all "
            "circumstances—is punitive and deters valid tenant defenses."
        ),
        indian_citations=(("Consumer Protection Act, 2019", "2(46)"),),
        suggested_redline=(
            "Replace one-way fee shifting with a mutual prevailing-party clause or let each party bear "
            "its own legal fees unless awarded by a court on the merits."
        ),
    ),
    _RulePattern(
        name="excessive_residential_deposit",
        pattern=re.compile(
            r"(?:security\s+deposit|advance\s+deposit).{0,140}(?:[3-9]|1\d)\s+months['’]?\s+rent",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.90,
        issue_summary="Residential security deposit exceeds the 2-month Model Tenancy Act cap.",
        plain_english=(
            "Under the Model Tenancy Act blueprint, residential security deposits are capped at 2 months' rent."
        ),
        indian_citations=(("Model Tenancy Act, 2021", "11"),),
        suggested_redline="Cap residential security deposit at 2 months' rent.",
        abstain_in_legacy_rent_state=True,
        indian_only=True,
    ),
    _RulePattern(
        name="unregistered_long_lease",
        pattern=re.compile(
            r"(?:24|36|48|60)\s+months.{0,120}unregistered",
            re.IGNORECASE | re.DOTALL,
        ),
        domains=("rental", "mixed"),
        risk_level=RiskLevel.HIGH,
        risk_score=0.91,
        issue_summary="Lease exceeding 12 months requires compulsory registration and due stamping.",
        plain_english=(
            "Leases over one year must be registered and properly stamped to be enforceable as evidence."
        ),
        indian_citations=(
            ("Registration Act, 1908", "17"),
            ("Registration Act, 1908", "49"),
            ("Transfer of Property Act, 1882", "107"),
            ("Indian Stamp Act, 1899", "35"),
        ),
        suggested_redline="Register the lease at the Sub-Registrar office with applicable state stamp duty.",
        indian_only=True,
    ),
    _RulePattern(
        name="state_stamp_duty_claim",
        pattern=re.compile(
            r"rs\.?\s*\d+\s+(?:is\s+the\s+exact\s+statutory\s+stamp\s+duty|stamp\s+paper)",
            re.IGNORECASE,
        ),
        domains=("rental", "employment", "mixed", "general"),
        risk_level=RiskLevel.ABSTAIN,
        risk_score=0.40,
        issue_summary="Exact state stamp duty quantum cannot be verified without the State Stamp schedule.",
        plain_english=(
            "While under-stamped agreements face admissibility restrictions, exact stamp duty rates "
            "depend on State-specific Stamp Act schedules not indexed here."
        ),
        indian_citations=(("Indian Stamp Act, 1899", "35"),),
        suggested_redline="Verify the exact stamp duty slab under the applicable State Stamp Act.",
        indian_only=True,
    ),
)


def _match_clause_rules(
    clause: AgreementClause,
    domain: str,
    detected_state: str | None,
    legal_system: str,
) -> ClauseFinding | None:
    """Match clause text against concrete contractual and statutory red-flag patterns."""
    for rule in _AUDIT_RULES:
        if domain not in rule.domains and domain != "general":
            continue
        if rule.indian_only and legal_system != "India":
            continue

        m = rule.pattern.search(clause.text)
        if not m:
            continue

        matched_snippet = re.sub(r"\s+", " ", m.group(0)).strip()[:120]

        if (
            rule.abstain_in_legacy_rent_state
            and detected_state
            and detected_state.lower() in LEGACY_RENT_STATES
        ):
            legacy_act = LEGACY_RENT_STATES[detected_state.lower()]
            return ClauseFinding(
                clause_id=clause.clause_id,
                page_number=clause.page_number,
                clause_quote=clause.text,
                risk_level=RiskLevel.ABSTAIN,
                risk_score=0.45,
                risk_source="abstention",
                matched_signals=[matched_snippet],
                issue_summary=f"{detected_state.title()} has not adopted the Model Tenancy Act, 2021.",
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

        # Only attach Indian statutory citations when legal_system == "India"
        # and filter out Model Tenancy Act citations in non-MTA legacy states
        cits: list[CitationRef] = []
        if legal_system == "India":
            for act, sec in rule.indian_citations:
                if (
                    act == "Model Tenancy Act, 2021"
                    and detected_state
                    and detected_state.lower() in LEGACY_RENT_STATES
                ):
                    continue
                cits.append(CitationRef(act=act, section=sec))

        risk_source = "statutory" if cits else "contractual"
        return ClauseFinding(
            clause_id=clause.clause_id,
            page_number=clause.page_number,
            clause_quote=clause.text,
            risk_level=rule.risk_level,
            risk_score=rule.risk_score,
            risk_source=risk_source,  # type: ignore[arg-type]
            matched_signals=[matched_snippet],
            issue_summary=rule.issue_summary,
            plain_english=rule.plain_english,
            citations=cits,
            suggested_redline=rule.suggested_redline,
            abstention_reason=rule.issue_summary if rule.risk_level == RiskLevel.ABSTAIN else None,
        )
    return None


def _safe_finding_for_clause(
    clause: AgreementClause,
    is_boilerplate: bool = False,
    citations: list[CitationRef] | None = None,
    risk_score: float = 0.08,
) -> ClauseFinding:
    heading = clause.heading.strip() or clause.clause_id
    if is_boilerplate:
        return ClauseFinding(
            clause_id=clause.clause_id,
            page_number=clause.page_number,
            clause_quote=clause.text,
            risk_level=RiskLevel.SAFE,
            risk_score=0.05,
            risk_source="boilerplate",
            matched_signals=["Standard boilerplate (severability/notices/signature)"],
            issue_summary=f"Standard boilerplate clause ({heading}).",
            plain_english=(
                f"This appears to be routine legal boilerplate ({heading}) with no predatory or "
                "one-sided risk terms detected."
            ),
            citations=[],
            suggested_redline="",
        )
    return ClauseFinding(
        clause_id=clause.clause_id,
        page_number=clause.page_number,
        clause_quote=clause.text,
        risk_level=RiskLevel.SAFE,
        risk_score=round(risk_score, 4),
        risk_source="safe",
        matched_signals=[],
        issue_summary=f"No high-risk terms detected in {clause.clause_id} ({heading}).",
        plain_english=(
            f"Reviewed clause '{heading}' independently; no unfair or unlawful traps were triggered."
        ),
        citations=citations or [],
        suggested_redline="",
    )


class RuleAssistedAnalyzer:
    """Deterministic local CPU analyzer grounded in contractual patterns and Indian statutes."""

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
        legal_system: str = "India",
    ) -> ClauseFinding:
        if is_standard_boilerplate(clause.text):
            return _safe_finding_for_clause(clause, is_boilerplate=True)

        matched = _match_clause_rules(clause, domain, detected_state, legal_system)
        if matched is not None:
            return matched

        default_cits = (
            [CitationRef(act=retrieved_statutes[0].act, section=retrieved_statutes[0].section)]
            if retrieved_statutes and legal_system == "India"
            else []
        )
        return _safe_finding_for_clause(clause, is_boilerplate=False, citations=default_cits)


class InLegalBERTAnalyzer:
    """Local CPU inference backend using fine-tuned law-ai/InLegalBERT with boilerplate calibration."""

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

    @staticmethod
    def _template_matches_clause(tmpl: dict, clause_text: str) -> bool:
        """Prevent reusing canned explanations from unrelated risk clusters."""
        summary_words = {
            w.lower()
            for w in re.findall(r"[a-zA-Z]{4,}", tmpl.get("issue_summary", ""))
            if w.lower() not in {"under", "section", "clause", "indian", "act", "this", "with", "from"}
        }
        clause_lower = clause_text.lower()
        return any(w in clause_lower for w in summary_words)

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
        legal_system: str = "India",
    ) -> ClauseFinding:
        # 1. Calibrate boilerplate first so Severability/Notices/Signatures never false-positive
        if is_standard_boilerplate(clause.text):
            return _safe_finding_for_clause(clause, is_boilerplate=True)

        # 2. Evaluate concrete contractual & statutory rules first (prevents canned cluster mismatches)
        rule_hit = _match_clause_rules(clause, domain, detected_state, legal_system)
        if rule_hit is not None:
            return rule_hit

        # 3. For non-Indian (e.g., US-style) leases where no contractual red flag matched, return grounded SAFE
        if legal_system != "India":
            return _safe_finding_for_clause(clause, is_boilerplate=False, citations=[], risk_score=0.10)

        # 4. Run fine-tuned InLegalBERT on Indian clauses
        text = self._format_input(domain, detected_state, clause.text)
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=int(self.meta.get("max_len", 160)),
            return_tensors="pt",
        )
        with self._torch.no_grad():
            risk_logits, cit_logits = self.model(enc["input_ids"], enc["attention_mask"])
            risk_probs = self._torch.softmax(risk_logits, dim=-1)[0].tolist()
            cit_probs = self._torch.sigmoid(cit_logits)[0].tolist()

        prob_by_label = dict(zip(self.meta["risk_labels"], risk_probs))
        p_high = float(prob_by_label.get("HIGH", 0.0))
        p_abstain = float(prob_by_label.get("ABSTAIN", 0.0))
        risk_idx = int(self._torch.argmax(risk_logits, dim=-1).item())
        raw_label = self.meta["risk_labels"][risk_idx]

        # Calibrated confidence threshold prevents false HIGH on routine clauses (like utilities/pets/boilerplate)
        if raw_label == "HIGH" and p_high < 0.72:
            risk_level = RiskLevel.SAFE
        elif raw_label == "ABSTAIN" and (
            p_abstain < 0.65
            or (detected_state is None)
            or (detected_state.lower() in MTA_ADOPTED_STATES)
        ):
            risk_level = RiskLevel.SAFE
        else:
            risk_level = RiskLevel(raw_label)

        citations: list[CitationRef] = []
        cit_keys: list[str] = []
        if risk_level != RiskLevel.ABSTAIN:
            for lbl, prob in zip(self.meta["citation_labels"], cit_probs):
                if prob >= 0.45:
                    act, sec = lbl.split("::", 1)
                    citations.append(CitationRef(act=act, section=sec))
                    cit_keys.append(lbl)

        if risk_level == RiskLevel.SAFE:
            return _safe_finding_for_clause(
                clause,
                is_boilerplate=False,
                citations=citations[:2],
                risk_score=p_high,
            )

        if risk_level == RiskLevel.ABSTAIN:
            state_label = detected_state.title() if detected_state else "this jurisdiction"
            legacy_act = (
                LEGACY_RENT_STATES.get(detected_state.lower())
                if detected_state
                else None
            )
            detail = (
                f"{state_label} is governed by {legacy_act}, which is not indexed in this starter corpus."
                if legacy_act
                else f"State-specific statutory rules for {state_label} cannot be verified from this corpus."
            )
            return ClauseFinding(
                clause_id=clause.clause_id,
                page_number=clause.page_number,
                clause_quote=clause.text,
                risk_level=RiskLevel.ABSTAIN,
                risk_score=round(p_abstain, 4),
                risk_source="abstention",
                matched_signals=[f"InLegalBERT p(ABSTAIN)={p_abstain:.2f}"],
                issue_summary=f"State-specific statutory check abstained for {state_label}.",
                plain_english=detail,
                citations=[],
                suggested_redline=f"Verify against {legacy_act or 'applicable State law'} before signing.",
                abstention_reason=detail,
            )

        # HIGH risk from InLegalBERT: only use template_bank if topic words genuinely overlap clause_text
        lookup_key = f"HIGH|" + ",".join(sorted(cit_keys))
        bank = self.meta.get("template_bank", {})
        tmpl = bank.get(lookup_key)
        if tmpl is not None and not self._template_matches_clause(tmpl, clause.text):
            tmpl = None

        if tmpl is not None:
            return ClauseFinding(
                clause_id=clause.clause_id,
                page_number=clause.page_number,
                clause_quote=clause.text,
                risk_level=RiskLevel.HIGH,
                risk_score=round(p_high, 4),
                risk_source="statutory" if citations else "contractual",
                matched_signals=[f"InLegalBERT p(HIGH)={p_high:.2f}"],
                issue_summary=tmpl["issue_summary"],
                plain_english=tmpl["plain_english"],
                citations=citations,
                suggested_redline=tmpl["suggested_redline"],
            )

        statute_hint = (
            f" Potentially relevant statute: {citations[0].act} Section {citations[0].section}."
            if citations
            else ""
        )
        return ClauseFinding(
            clause_id=clause.clause_id,
            page_number=clause.page_number,
            clause_quote=clause.text,
            risk_level=RiskLevel.HIGH,
            risk_score=round(p_high, 4),
            risk_source="statutory" if citations else "contractual",
            matched_signals=[f"InLegalBERT p(HIGH)={p_high:.2f}"],
            issue_summary=f"High contractual/statutory risk flagged in '{clause.heading}'.",
            plain_english=(
                f"Clause '{clause.heading}' contains onerous or restrictive obligations flagged by "
                f"InLegalBERT.{statute_hint}"
            ),
            citations=citations,
            suggested_redline="Review and negotiate balanced, mutual terms for this clause.",
        )


def _run_fast_hybrid_gate(
    bert_gate: InLegalBERTAnalyzer | None,
    clause: AgreementClause,
    domain: str,
    detected_state: str | None,
    retrieved_statutes: list[StatuteSection],
    legal_system: str,
) -> ClauseFinding | None:
    """Resolve clear rules, ABSTAIN jurisdictions, and confident InLegalBERT hits in <50ms."""
    rule_hit = _match_clause_rules(clause, domain, detected_state, legal_system)
    if rule_hit is not None:
        return rule_hit
    if bert_gate is None:
        return None
    bert_finding = bert_gate.analyze_clause(
        clause, domain, detected_state, retrieved_statutes, legal_system=legal_system
    )
    if bert_finding.risk_level == RiskLevel.SAFE and bert_finding.risk_score <= 0.55:
        return bert_finding
    if bert_finding.risk_level == RiskLevel.ABSTAIN:
        return bert_finding
    if (
        bert_finding.risk_level == RiskLevel.HIGH
        and bert_finding.risk_score >= 0.85
        and bert_finding.citations
    ):
        return bert_finding
    return None


def _parse_llm_json_finding(raw_reply: str, clause: AgreementClause) -> ClauseFinding | None:
    """Parse strict or truncated JSON returned by Qwen/Ollama into a grounded ClauseFinding."""
    json_match = re.search(r"\{.*", raw_reply, re.DOTALL)
    candidate = json_match.group(0) if json_match else raw_reply
    try:
        full_match = re.search(r"\{.*\}", candidate, re.DOTALL)
        data = json.loads(full_match.group(0) if full_match else candidate)
    except Exception:
        # Attempt partial field extraction when output truncated after risk_level
        risk_m = re.search(r'"risk_level"\s*:\s*"(HIGH|MEDIUM|LOW|SAFE|ABSTAIN)"', candidate)
        if not risk_m:
            return None
        def _field(name: str) -> str:
            m = re.search(rf'"{name}"\s*:\s*"((?:[^"\\]|\\.)*)"', candidate)
            return m.group(1).encode("utf-8").decode("unicode_escape") if m else ""
        data = {
            "risk_level": risk_m.group(1),
            "issue_summary": _field("issue_summary") or f"Reviewed {clause.clause_id}.",
            "plain_english": _field("plain_english") or "Clause evaluated by model.",
            "suggested_redline": _field("suggested_redline"),
            "citations": [],
        }

    try:
        risk_lvl = RiskLevel(data.get("risk_level", "ABSTAIN"))
        return ClauseFinding(
            clause_id=str(data.get("clause_id", clause.clause_id)),
            page_number=clause.page_number,
            clause_quote=clause.text,
            risk_level=risk_lvl,
            risk_score=0.90 if risk_lvl == RiskLevel.HIGH else (0.50 if risk_lvl == RiskLevel.MEDIUM else 0.10),
            risk_source="statutory" if data.get("citations") else "contractual",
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
    except Exception:
        return None


def is_ollama_available(
    base_url: str = "http://127.0.0.1:11434",
    model_name: str = "civicpulse-qwen",
    timeout: float = 1.5,
) -> bool:
    """Return True if local Ollama is reachable and hosts the requested model tag."""
    url = f"{base_url.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        names = {m.get("name", "") for m in payload.get("models", [])}
        return model_name in names or f"{model_name}:latest" in names
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return False


_COMPACT_OLLAMA_SYSTEM_PROMPT = (
    "You are a Legal-Aid Agreement Auditor. Output concise JSON only with keys: "
    '{"risk_level":"HIGH"|"MEDIUM"|"LOW"|"SAFE"|"ABSTAIN","issue_summary":str,'
    '"plain_english":str,"citations":[{"act":str,"section":str}],"suggested_redline":str,"abstention_reason":str|null}. '
    "Keep each text field to 1 short sentence. Cite ONLY acts and sections in Retrieved Statutes (or [] if none apply)."
)


class OllamaAnalyzer:
    """Fast local quantized GGUF backend served over Ollama HTTP API with optional hybrid gating."""

    def __init__(
        self,
        model_name: str = "civicpulse-qwen",
        base_url: str = "http://127.0.0.1:11434",
        fast_hybrid: bool = True,
        timeout: float = 90.0,
    ) -> None:
        from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR

        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.fast_hybrid = fast_hybrid
        self.timeout = timeout
        self._resolved_chat_model: str | None = None
        self._bert_gate: InLegalBERTAnalyzer | None = (
            InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR)
            if fast_hybrid and (DEFAULT_CPU_MODEL_DIR / "model_state.pt").exists()
            else None
        )

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
        legal_system: str = "India",
    ) -> ClauseFinding:
        if is_standard_boilerplate(clause.text):
            return _safe_finding_for_clause(clause, is_boilerplate=True)

        if self.fast_hybrid:
            gated = _run_fast_hybrid_gate(
                self._bert_gate, clause, domain, detected_state, retrieved_statutes, legal_system
            )
            if gated is not None:
                return gated

        ctx = (
            format_retrieved_context(retrieved_statutes[:2], max_chars_per_statute=260)
            if legal_system == "India"
            else "None (non-Indian contract; evaluate contractual fairness only)."
        )
        state_label = detected_state.title() if detected_state else "Not specified"
        user_msg = (
            f"Legal System: {legal_system} | Domain: {domain} | State: {state_label}\n"
            f"Clause ({clause.clause_id}): {clause.text}\n"
            f"Retrieved Statutes:\n{ctx}"
        )
        payload = json.dumps({
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": _COMPACT_OLLAMA_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "format": "json",
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0,
                "num_predict": 135,
                "num_ctx": 1536,
                "num_thread": 8,
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            raw_reply = body.get("message", {}).get("content", "")
            parsed = _parse_llm_json_finding(raw_reply, clause)
            if parsed is not None:
                return parsed
            return _safe_finding_for_clause(clause, is_boilerplate=False, citations=[], risk_score=0.12)
        except Exception as exc:
            return ClauseFinding(
                clause_id=clause.clause_id,
                page_number=clause.page_number,
                clause_quote=clause.text,
                risk_level=RiskLevel.ABSTAIN,
                risk_score=0.40,
                risk_source="abstention",
                issue_summary="Ollama inference failed for this clause.",
                plain_english="Could not reach local Ollama backend; abstaining safely.",
                abstention_reason=f"Ollama error: {exc}",
            )

    def _pick_chat_model(self) -> str:
        """Prefer conversational Qwen2.5-3B-Instruct for free-form RAG prose when installed."""
        if self._resolved_chat_model:
            return self._resolved_chat_model
        if self.model_name.startswith("civicpulse-qwen") and is_ollama_available(
            base_url=self.base_url, model_name="qwen2.5:3b"
        ):
            self._resolved_chat_model = "qwen2.5:3b"
        else:
            self._resolved_chat_model = self.model_name
        return self._resolved_chat_model

    def chat_reply(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> str | None:
        """Generate a conversational legal-aid reply via local Ollama chat endpoint."""
        msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-6:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content[:800]})
        msgs.append({"role": "user", "content": user_prompt})
        payload = json.dumps({
            "model": self._pick_chat_model(),
            "messages": msgs,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": 0.1,
                "num_predict": 380,
                "num_ctx": 2048,
                "num_thread": 8,
            },
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = str(body.get("message", {}).get("content", "")).strip()
            return text or None
        except Exception:
            return None


class HFLoraAnalyzer:
    """Inference backend using fine-tuned Qwen2.5-3B-Instruct + LoRA adapter.

    When ``fast_hybrid=True`` (default on CPU), boilerplate, deterministic rules, and
    high-confidence InLegalBERT predictions resolve in <50ms, and the 3B model is
    lazy-loaded only if an ambiguous clause actually escalates.
    """

    def __init__(
        self,
        adapter_path: str,
        base_model_id: str = BASE_MODEL_ID,
        fast_hybrid: bool = True,
    ) -> None:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        from civicpulse.training.inlegalbert_trainer import DEFAULT_CPU_MODEL_DIR

        self.adapter_path = adapter_path
        self.base_model_id = base_model_id
        self.fast_hybrid = fast_hybrid
        self.tokenizer = None
        self.model = None
        self._load_lock = threading.Lock()
        self._bert_gate: InLegalBERTAnalyzer | None = (
            InLegalBERTAnalyzer(DEFAULT_CPU_MODEL_DIR)
            if fast_hybrid and (DEFAULT_CPU_MODEL_DIR / "model_state.pt").exists()
            else None
        )
        if not fast_hybrid:
            self._ensure_model_loaded()

    def _ensure_model_loaded(self) -> None:
        if self.model is not None and self.tokenizer is not None:
            return
        with self._load_lock:
            if self.model is not None and self.tokenizer is not None:
                return
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            if not use_cuda:
                torch.set_num_threads(min(8, os.cpu_count() or 8))

            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_id)
            model_dtype = torch.float16 if use_cuda else torch.bfloat16
            # Disable accelerate meta-tensor dispatch (`device_map="auto"` / `low_cpu_mem_usage=True`)
            # so tied weights like lm_head never remain on `meta` after `merge_and_unload()`.
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model_id,
                dtype=model_dtype,
                low_cpu_mem_usage=False,
            )
            peft_model = PeftModel.from_pretrained(
                base,
                self.adapter_path,
                low_cpu_mem_usage=False,
            )
            merged = peft_model.merge_and_unload()
            if hasattr(merged, "tie_weights"):
                merged.tie_weights()
            if use_cuda:
                merged = merged.to("cuda:0")
            merged.eval()
            self.model = merged

    def analyze_clause(
        self,
        clause: AgreementClause,
        domain: str,
        detected_state: str | None,
        retrieved_statutes: list[StatuteSection],
        legal_system: str = "India",
    ) -> ClauseFinding:
        import torch

        if is_standard_boilerplate(clause.text):
            return _safe_finding_for_clause(clause, is_boilerplate=True)

        if self.fast_hybrid:
            gated = _run_fast_hybrid_gate(
                self._bert_gate, clause, domain, detected_state, retrieved_statutes, legal_system
            )
            if gated is not None:
                return gated

        self._ensure_model_loaded()
        assert self.tokenizer is not None and self.model is not None

        user_prompt = format_audit_prompt(
            clause_id=clause.clause_id,
            clause_text=clause.text,
            domain=domain,
            detected_state=detected_state,
            statutes=retrieved_statutes[:2],
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        model_device = next(self.model.parameters()).device
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if isinstance(encoded, torch.Tensor):
            gen_inputs = {"input_ids": encoded.to(model_device)}
        else:
            encoded = encoded.to(model_device)
            gen_inputs = dict(encoded)
        prompt_len = gen_inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **gen_inputs,
                max_new_tokens=480,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        raw_reply = self.tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        ).strip()
        parsed = _parse_llm_json_finding(raw_reply, clause)
        if parsed is not None:
            return parsed
        if self._bert_gate is not None:
            return self._bert_gate.analyze_clause(
                clause, domain, detected_state, retrieved_statutes, legal_system=legal_system
            )
        return _safe_finding_for_clause(clause, is_boilerplate=False, citations=[], risk_score=0.12)

    def chat_reply(
        self,
        system_prompt: str,
        user_prompt: str,
        history: list[dict[str, str]] | None = None,
    ) -> str | None:
        """Generate a grounded conversational legal-aid answer using Qwen2.5-3B + LoRA."""
        import torch

        self._ensure_model_loaded()
        assert self.tokenizer is not None and self.model is not None

        msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for turn in (history or [])[-6:]:
            role = turn.get("role", "user")
            content = str(turn.get("content", "")).strip()
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content[:800]})
        msgs.append({"role": "user", "content": user_prompt})

        model_device = next(self.model.parameters()).device
        encoded = self.tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_tensors="pt"
        )
        if isinstance(encoded, torch.Tensor):
            gen_inputs = {"input_ids": encoded.to(model_device)}
        else:
            encoded = encoded.to(model_device)
            gen_inputs = dict(encoded)
        prompt_len = gen_inputs["input_ids"].shape[-1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **gen_inputs,
                max_new_tokens=360,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        text = self.tokenizer.decode(
            output_ids[0][prompt_len:], skip_special_tokens=True
        ).strip()
        return text or None


def _aggregate_page_summaries(
    findings: list[ClauseFinding],
    active_jurisdiction: str,
    rag_source: str,
) -> list[PageAuditSummary]:
    """Max-pool clause risk scores per page so safe clauses never dilute high-risk clauses."""
    by_page: dict[int, list[ClauseFinding]] = {}
    for f in findings:
        if f.page_number is not None:
            by_page.setdefault(f.page_number, []).append(f)

    summaries: list[PageAuditSummary] = []
    for page_num in sorted(by_page):
        p_findings = by_page[page_num]
        max_score = max((f.risk_score for f in p_findings), default=0.0)

        page_risk = RiskLevel.SAFE
        for lvl in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN):
            if any(f.risk_level == lvl for f in p_findings):
                page_risk = lvl
                break

        triggers = [
            f for f in p_findings if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.ABSTAIN)
        ]
        triggers.sort(key=lambda f: f.risk_score, reverse=True)

        summary = PageAuditSummary(
            page_number=page_num,
            overall_risk=page_risk,
            max_risk_score=round(max_score, 4),
            top_trigger_clause_ids=[f.clause_id for f in triggers],
            top_trigger_snippets=[f.clause_quote[:140].replace("\n", " ") for f in triggers[:3]],
            active_jurisdiction=active_jurisdiction,
            rag_source=rag_source,
            clause_scores={f.clause_id: round(f.risk_score, 4) for f in p_findings},
        )
        summaries.append(summary)
        logger.info(
            "Page %d | risk=%s | max_score=%.2f | triggers=%s | jurisdiction=%s | rag=%s",
            page_num,
            page_risk.value,
            max_score,
            summary.top_trigger_clause_ids,
            active_jurisdiction,
            rag_source,
        )
    return summaries


_CHAT_SYSTEM_PROMPT = (
    "You are CivicPulse Legal Assistant, a domain-specific Indian Legal-Aid chatbot strictly for Indian rental agreements, "
    "Indian employment contracts, and the retrieved statutes and clauses below. "
    "Answer naturally in helpful plain English, using ONLY facts explicitly grounded in the Uploaded Agreement Clauses "
    "and Retrieved Indian Statutes provided below. Rules: "
    "(1) Cite ONLY Act names and Section numbers that appear verbatim in Retrieved Indian Statutes or the clause text—NEVER "
    "invent sections, pull in external laws, or cite foreign law. "
    "(2) NEVER cite the Model Tenancy Act, 2021 as governing law if Detected State is a legacy rent-control state "
    "(Maharashtra, Karnataka, Delhi, West Bengal, Gujarat, Telangana). "
    "(3) ONLY discuss Indian rental/employment contracts and the uploaded agreement; refuse off-topic requests. "
    "(4) If the retrieved context does not support an answer, state that it is not covered in CivicPulse's statutes or agreement. "
    "(5) Keep answers clear, concise, and free of emojis."
)


_OUT_OF_SCOPE_LEGAL_RE = re.compile(
    r"\b(gst|cgst|sgst|igst|income\s+tax|itr|tds\s+slab|crypto|bitcoin|divorce|custody|alimony|"
    r"passport|visa|traffic\s+challan|murder|theft|robbery|bail|fir|dowry|patent|trademark|election)\b",
    re.IGNORECASE,
)

_LEGAL_CHAT_TERMS_RE = re.compile(
    r"\b("
    r"clauses?|contracts?|agreements?|deeds?|leases?|rent(?:al|ing|ed)?|tenanc(?:y|ies)|tenants?|lessees?|landlords?|lessors?|"
    r"deposits?|refunds?|deductions?|lock[\s-]?ins?|escalat|renewals?|evict|notices?|cure|terminat|resign|"
    r"employ(?:ee|ees|er|ers|ment)?|salary|salaries|wages|overtime|probation|bonds?|gratuity|severance|retrench|"
    r"non[\s-]?competes?|restraint of trade|ndas?|confidential|intellectual property|"
    r"arbitrat|jurisdiction|courts?|suits?|indemn|liability|waivers?|negligence|habitability|"
    r"repairs?|structural|maintenance|utilit(?:y|ies)|water|electricity|smart[\s-]?locks?|"
    r"inspections?|entry|privacy|sub[\s-]?let|guests?|pets?|late fees?|interest|waterfall|appropriation|"
    r"stamp duty|registration|section\s+\d+|sections?|statutes?|contract act|transfer of property|model tenancy|"
    r"rent control|rent act|consumer protection|arbitration act|counter[\s-]?proposals?|redlines?"
    r")\b",
    re.IGNORECASE,
)


_FOREIGN_OR_HALLUCINATION_RE = re.compile(
    r"\b(california\s+business|civil\s+code\s+of\s+california|fair\s+housing\s+act|gdpr|"
    r"delaware|united\s+kingdom|uk\s+housing\s+act|us\s+common\s+law|state\s+of\s+new\s+york)\b",
    re.IGNORECASE,
)


def _extract_explicit_clause_refs(question: str) -> set[str]:
    """Extract explicit clause references like 'C2.2' or 'Clause 9.2' from a user query."""
    refs: set[str] = set()
    for m in re.finditer(r"\b([cp]\d+(?:\.\d+)?)\b", question, re.IGNORECASE):
        refs.add(m.group(1).upper())
    for m in re.finditer(r"\bclause\s+([cp]?\d+(?:\.\d+)?)\b", question, re.IGNORECASE):
        raw = m.group(1).upper()
        refs.add(raw if raw[0] in ("C", "P") else f"C{raw}")
    return refs


def _verify_chat_grounding(
    answer: str,
    statutes: list[StatuteSection],
    matched_findings: list[ClauseFinding],
    report: AuditReport | None,
    detected_state: str | None,
) -> bool:
    """Reject LLM prose if it fabricates sections, clause IDs, foreign law, or blocked MTA."""
    if not answer.strip():
        return False
    if _FOREIGN_OR_HALLUCINATION_RE.search(answer):
        return False

    allowed_sections = {s.section.lower() for s in statutes}
    for f in matched_findings:
        for cit in f.citations:
            if cit.verified:
                allowed_sections.add(cit.section.lower())
        for sec_m in re.finditer(
            r"\b(?:section|sec\.?)\s*(\d+(?:\([a-z0-9]+\))?)\b",
            f"{f.clause_quote} {f.issue_summary} {f.plain_english}",
            re.IGNORECASE,
        ):
            allowed_sections.add(sec_m.group(1).lower())

    for m in re.finditer(r"\b(?:section|sec\.?)\s*(\d+(?:\([a-z0-9]+\))?)\b", answer, re.IGNORECASE):
        sec_ref = m.group(1).lower()
        base_num = sec_ref.split("(")[0]
        if not any(sec_ref == a or a.startswith(base_num) for a in allowed_sections):
            return False

    if detected_state and detected_state.lower() in LEGACY_RENT_STATES:
        if "model tenancy" in answer.lower():
            mta_allowed = any(s.act == "Model Tenancy Act, 2021" for s in statutes)
            if not mta_allowed and not re.search(
                r"(?:not|rather\s+than|instead\s+of|does\s+not\s+apply|not\s+adopted)[^.\n]{0,60}model\s+tenancy",
                answer,
                re.IGNORECASE,
            ):
                return False

    if report is not None and report.findings:
        valid_ids = {f.clause_id.upper() for f in report.findings}
        for cid_m in re.finditer(r"\b([CP]\d+(?:\.\d+)?)\b", answer):
            if cid_m.group(1).upper() not in valid_ids:
                return False
        for cl_m in re.finditer(r"\bclause\s+(\d+(?:\.\d+)?)\b", answer, re.IGNORECASE):
            cand = f"C{cl_m.group(1)}"
            alt = f"P{cl_m.group(1)}"
            if cand.upper() not in valid_ids and alt.upper() not in valid_ids:
                return False

    return True


def _retrieve_matching_findings(
    question: str,
    report: AuditReport | None,
    top_k: int = 3,
) -> list[ClauseFinding]:
    """Select the audited agreement clauses most relevant to a user chat question."""
    if report is None or not report.findings:
        return []

    q_lower = question.lower()
    explicit_refs = set(
        m.upper()
        for m in re.findall(r"\b(?:clause\s*)?([cp]?\d+(?:\.\d+)?)\b", q_lower)
    )
    q_tokens = set(re.findall(r"[a-z0-9]{2,}", q_lower)) - {
        "what", "does", "clause", "mean", "about", "this", "that", "with",
        "from", "under", "indian", "law", "legal", "risk", "safe", "can",
    }

    wants_risk_summary = any(
        kw in q_lower
        for kw in ("biggest risk", "highest risk", "summary", "summarize", "main risk", "overall", "red flag", "top risk")
    )

    scored: list[tuple[float, ClauseFinding]] = []
    for f in report.findings:
        cid_upper = f.clause_id.upper()
        cid_num = cid_upper.lstrip("CP")
        score = 0.0
        if cid_upper in explicit_refs or cid_num in explicit_refs:
            score += 5.0
        haystack = f"{f.clause_id} {f.issue_summary} {f.plain_english} {f.clause_quote} {f.suggested_redline}".lower()
        f_tokens = set(re.findall(r"[a-z0-9]{2,}", haystack))
        overlap = len(q_tokens & f_tokens)
        score += 0.25 * overlap
        if wants_risk_summary and f.risk_level == RiskLevel.HIGH:
            score += 2.0 + f.risk_score
        elif f.risk_level == RiskLevel.HIGH:
            score += 0.15
        if score > 0.20:
            scored.append((score, f))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored[:top_k]]


def _synthesize_rag_chat_answer(
    question: str,
    matched_findings: list[ClauseFinding],
    statutes: list[StatuteSection],
    detected_state: str | None,
) -> str:
    """Build a deterministic, grounded answer from retrieved clauses and Indian statutes."""
    lines: list[str] = []

    if matched_findings:
        lines.append("From the uploaded agreement:")
        for f in matched_findings[:3]:
            badge = f.risk_level.value
            detail = f.plain_english.strip() or f.issue_summary.strip()
            bullet = f"- **{f.clause_id} ({badge})**: {f.issue_summary} {detail}"
            if f.suggested_redline and f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM):
                bullet += f" Recommended counter-proposal: {f.suggested_redline}"
            lines.append(bullet)

    if detected_state and detected_state.lower() in LEGACY_RENT_STATES:
        state_act = LEGACY_RENT_STATES[detected_state.lower()]
        lines.append(
            f"Jurisdiction note ({detected_state.title()}): governed by the **{state_act}** rather than the Model Tenancy Act, 2021."
        )

    if statutes:
        lines.append("Relevant Indian statutory provisions retrieved by RAG:")
        for sec in statutes[:3]:
            snippet = sec.text[:260].rstrip()
            if len(sec.text) > 260:
                snippet += "..."
            lines.append(f"- **{sec.act}, Section {sec.section} ({sec.title})**: {snippet}")

    return "\n\n".join(lines)


class AgreementAuditor:
    """Orchestrates parsing -> jurisdiction routing -> RAG -> clause analysis -> Layer 4 verification."""

    def __init__(
        self,
        analyzer: ClauseAnalyzer | None = None,
        statutes: list[StatuteSection] | None = None,
        chat_analyzer: object | None = None,
    ) -> None:
        self.statutes = statutes or load_statutes()
        self.retriever = StatuteRetriever(self.statutes)
        self.verifier = CitationVerifier(self.statutes)
        self.analyzer = analyzer or RuleAssistedAnalyzer()
        self.chat_analyzer = chat_analyzer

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
            pages=loaded.pages if loaded.pages else None,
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
        pages: list[str] | None = None,
    ) -> AuditReport:
        """Audit an entire agreement (with optional per-page breakdown) and return a verified AuditReport."""
        is_relevant, relevance_reason = assess_agreement_relevance(agreement_text)
        domain = domain_override or detect_agreement_domain(agreement_text)
        legal_system, system_signals = detect_legal_system(agreement_text)
        if state_override:
            detected_state = state_override.lower()
            legal_system = "India"
        else:
            detected_state = detect_indian_state(agreement_text, legal_system=legal_system)

        if not is_relevant:
            excerpt = agreement_text.strip()[:240]
            return AuditReport(
                agreement_domain=domain,  # type: ignore[arg-type]
                legal_system=legal_system,
                detected_state=detected_state,
                is_relevant_agreement=False,
                relevance_reason=relevance_reason,
                overall_risk=RiskLevel.ABSTAIN,
                findings=[
                    ClauseFinding(
                        clause_id="DOC",
                        clause_quote=excerpt,
                        risk_level=RiskLevel.ABSTAIN,
                        risk_score=0.0,
                        risk_source="abstention",
                        issue_summary="Not recognized as an agreement or contract.",
                        plain_english=relevance_reason
                        or "This document does not appear to be an agreement.",
                        citations=[],
                        suggested_redline="",
                        abstention_reason=relevance_reason,
                        quote_grounded=bool(excerpt),
                    )
                ],
                citation_validity_rate=1.0,
                quote_grounding_rate=1.0,
                disclaimer=LEGAL_DISCLAIMER,
            )

        warnings = get_jurisdiction_warnings(
            domain,
            detected_state,
            legal_system=legal_system,
            system_signals=system_signals,
        )
        active_rag_source = (
            "Contractual Risk Triage (Non-Indian / US-style terms — Indian statutes withheld)"
            if legal_system == "US"
            else (
                f"Indian Central Acts ({detected_state.title()} — MTA withheld)"
                if detected_state and detected_state in LEGACY_RENT_STATES
                else "Indian Central Acts + Model Tenancy Act (2021)"
            )
        )
        active_jurisdiction = (
            f"Non-Indian / US-style ({', '.join(system_signals[:2])})"
            if legal_system == "US"
            else (detected_state.title() if detected_state else "India (Central / Unspecified)")
        )

        clauses = (
            parse_pages_to_clauses(pages)
            if pages
            else parse_agreement_clauses(agreement_text)
        )

        verified_findings: list[ClauseFinding] = []
        total_citations = 0
        valid_citations = 0
        grounded_quotes = 0

        for clause in clauses:
            retrieved = (
                self.retriever.retrieve(
                    query=clause.text,
                    domain=domain,
                    detected_state=detected_state,
                    top_k=4,
                )
                if legal_system != "US"
                else []
            )
            raw_finding = self.analyzer.analyze_clause(
                clause=clause,
                domain=domain,
                detected_state=detected_state,
                retrieved_statutes=retrieved,
                legal_system=legal_system,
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

        # Overall document risk uses clause-max pooling (any HIGH -> HIGH)
        overall = RiskLevel.SAFE
        for level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN):
            if any(f.risk_level == level for f in verified_findings):
                overall = level
                break

        page_summaries = _aggregate_page_summaries(
            verified_findings,
            active_jurisdiction=active_jurisdiction,
            rag_source=active_rag_source,
        )

        citation_rate = (valid_citations / total_citations) if total_citations else 1.0
        quote_rate = (grounded_quotes / len(verified_findings)) if verified_findings else 1.0

        return AuditReport(
            agreement_domain=domain,  # type: ignore[arg-type]
            legal_system=legal_system,
            detected_state=detected_state,
            active_rag_source=active_rag_source,
            active_jurisdiction=active_jurisdiction,
            jurisdiction_warnings=warnings,
            overall_risk=overall,
            page_summaries=page_summaries,
            findings=verified_findings,
            citation_validity_rate=round(citation_rate, 4),
            quote_grounding_rate=round(quote_rate, 4),
            disclaimer=LEGAL_DISCLAIMER,
        )

    def chat(
        self,
        question: str,
        report: AuditReport | None = None,
        history: list[ChatTurn] | None = None,
        domain_override: str | None = None,
        state_override: str | None = None,
        top_k_statutes: int = 4,
        top_k_clauses: int = 3,
    ) -> ChatResponse:
        """Answer a user question grounded in retrieved Indian statutes and optional audit findings."""
        q = question.strip()
        engine_name = type(self.analyzer).__name__.replace("Analyzer", "")
        if not q:
            return ChatResponse(
                answer="Ask a question about Indian rental or employment law, or about any clause in your uploaded agreement.",
                engine=engine_name,
                grounded=False,
                disclaimer=LEGAL_DISCLAIMER,
            )

        domain = domain_override or (
            report.agreement_domain if report is not None else detect_agreement_domain(q)
        )
        detected_state = state_override or (
            report.detected_state if report is not None else detect_indian_state(q)
        )
        if not state_override and report is not None:
            explicit_state = detect_indian_state(q)
            if explicit_state:
                detected_state = explicit_state

        explicit_refs = _extract_explicit_clause_refs(q)
        matched_findings = _retrieve_matching_findings(q, report, top_k=top_k_clauses)
        if explicit_refs and report is not None and report.findings:
            valid_ids = {f.clause_id.upper() for f in report.findings}
            if not (explicit_refs & valid_ids):
                missing_str = ", ".join(sorted(explicit_refs))
                sample_ids = ", ".join(f.clause_id for f in report.findings[:10])
                return ChatResponse(
                    answer=(
                        f"{missing_str} was not found in the uploaded agreement. "
                        f"Available audited clauses include: {sample_ids}."
                    ),
                    engine=engine_name,
                    grounded=False,
                    disclaimer=LEGAL_DISCLAIMER,
                )

        is_out_of_scope = bool(_OUT_OF_SCOPE_LEGAL_RE.search(q)) and not matched_findings
        is_topical = (not is_out_of_scope) and (bool(matched_findings) or bool(_LEGAL_CHAT_TERMS_RE.search(q)))

        query_parts = [q]
        for f in matched_findings[:2]:
            if f.risk_source != "boilerplate":
                query_parts.append(f"{f.issue_summary} {f.clause_quote[:180]}")
        rag_query = " ".join(query_parts)

        if not is_topical or (report is not None and report.legal_system == "US" and not state_override):
            statutes: list[StatuteSection] = []
        else:
            statutes = self.retriever.retrieve(
                query=rag_query,
                domain=domain,
                detected_state=detected_state,
                top_k=top_k_statutes,
            )

        if not statutes and not matched_findings:
            return ChatResponse(
                answer=(
                    "I cannot answer this reliably from CivicPulse's indexed Indian statutes or your active agreement. "
                    "Please ask about Indian rental/employment contract clauses (such as lock-in periods, security deposits, "
                    "eviction notice, late fees, non-compete restrictions, or arbitration), or upload an agreement first."
                ),
                engine=engine_name,
                grounded=False,
                disclaimer=LEGAL_DISCLAIMER,
            )

        clause_context_lines = [
            f"- {f.clause_id} (Page {f.page_number or '?'}, {f.risk_level.value}): {f.issue_summary} | "
            f"Explanation: {f.plain_english} | Quote: \"{f.clause_quote[:320]}\""
            + (f" | Suggested Redline: {f.suggested_redline}" if f.suggested_redline else "")
            for f in matched_findings
        ]
        clause_block = "\n".join(clause_context_lines) if clause_context_lines else "No uploaded agreement clauses matched."
        statute_block = format_retrieved_context(statutes, max_chars_per_statute=450)
        state_label = detected_state.title() if detected_state else "Not specified"

        user_prompt = (
            f"Agreement Domain: {domain}\n"
            f"Detected State: {state_label}\n\n"
            f"Uploaded Agreement Clauses:\n{clause_block}\n\n"
            f"Retrieved Indian Statutes:\n{statute_block}\n\n"
            f"User Question: {q}"
        )
        history_dicts = [{"role": t.role, "content": t.content} for t in (history or [])]

        chat_backend = (
            self.analyzer
            if hasattr(self.analyzer, "chat_reply")
            else (self.chat_analyzer if self.chat_analyzer is not None and hasattr(self.chat_analyzer, "chat_reply") else None)
        )
        if chat_backend is not None and isinstance(chat_backend, OllamaAnalyzer):
            engine_name = f"Qwen ({chat_backend._pick_chat_model()})"
        elif chat_backend is not None:
            engine_name = type(chat_backend).__name__.replace("Analyzer", "")

        answer: str | None = None
        if chat_backend is not None:
            candidate = chat_backend.chat_reply(_CHAT_SYSTEM_PROMPT, user_prompt, history_dicts)
            if candidate and _verify_chat_grounding(
                candidate, statutes, matched_findings, report, detected_state
            ):
                answer = candidate

        if not answer:
            answer = _synthesize_rag_chat_answer(
                question=q,
                matched_findings=matched_findings,
                statutes=statutes,
                detected_state=detected_state,
            )

        citations = [
            CitationRef(
                act=s.act,
                section=s.section,
                verified=True,
                verification_note="Retrieved from CivicPulse statutory index",
            )
            for s in statutes
        ]
        return ChatResponse(
            answer=answer,
            citations=citations,
            matched_clauses=[f.clause_id for f in matched_findings],
            engine=engine_name,
            grounded=True,
            disclaimer=LEGAL_DISCLAIMER,
        )
