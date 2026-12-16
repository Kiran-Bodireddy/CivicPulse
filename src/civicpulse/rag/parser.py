"""Agreement clause segmentation, legal-system/state detection, boilerplate guard, and relevance check."""

from __future__ import annotations

import re
from typing import Literal

from civicpulse.config import LEGACY_RENT_STATES, MTA_ADOPTED_STATES
from civicpulse.schemas import AgreementClause

# Matches: "2.2 Title...", "2.2. Title...", "6.2: Text...", "1. Rent...", "Clause 4: ..."
_CLAUSE_START_RE = re.compile(
    r"(?m)^\s*(?:CLAUSE|SECTION|ARTICLE)?\s*(\d+\.\d+\.?|\d+[.):])\s+(.*)$",
    re.IGNORECASE,
)

_RENTAL_TERMS = (
    "landlord",
    "tenant",
    "lessor",
    "lessee",
    "lease",
    "leave and licence",
    "leave & licence",
    "rent",
    "security deposit",
    "premises",
    "eviction",
    "lock-in",
    "sub-let",
    "sublet",
    "subletting",
    "monthly rent",
    "holdover",
    "habitable",
    "habitability",
    "renewal",
    "utilities",
)

_EMPLOYMENT_TERMS = (
    "employer",
    "employee",
    "employment",
    "salary",
    "wages",
    "probation",
    "notice period",
    "non-compete",
    "non compete",
    "training bond",
    "service bond",
    "appointment",
    "designation",
    "intellectual property",
    "gratuity",
    "resignation",
    "termination of employment",
)

_STATE_AND_CITY_MAP: dict[str, str] = {
    "maharashtra": "maharashtra",
    "mumbai": "maharashtra",
    "pune": "maharashtra",
    "thane": "maharashtra",
    "nagpur": "maharashtra",
    "karnataka": "karnataka",
    "bengaluru": "karnataka",
    "bangalore": "karnataka",
    "mysuru": "karnataka",
    "delhi": "delhi",
    "new delhi": "delhi",
    "uttar pradesh": "uttar pradesh",
    "noida": "uttar pradesh",
    "lucknow": "uttar pradesh",
    "ghaziabad": "uttar pradesh",
    "tamil nadu": "tamil nadu",
    "chennai": "tamil nadu",
    "coimbatore": "tamil nadu",
    "andhra pradesh": "andhra pradesh",
    "visakhapatnam": "andhra pradesh",
    "vijayawada": "andhra pradesh",
    "assam": "assam",
    "guwahati": "assam",
    "telangana": "telangana",
    "hyderabad": "telangana",
    "west bengal": "west bengal",
    "kolkata": "west bengal",
    "gujarat": "gujarat",
    "ahmedabad": "gujarat",
}

_US_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("USD currency ($)", re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?")),
    ("USD/ACH", re.compile(r"\b(?:USD|ACH|HO-4|FDCPA|HUD)\b")),
    ("Lead-based paint (1978)", re.compile(r"\blead[-\s]based\s+paint\b|\b1978\b", re.I)),
    ("US legal fee/jury terms", re.compile(r"\b(?:attorney'?s\s+fees|jury\s+trial|small\s+claims)\b", re.I)),
    ("US state/ZIP", re.compile(r"\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b")),
    (
        "US state name",
        re.compile(
            r"\b(?:California|Texas|New York|Florida|Illinois|Washington|Massachusetts|"
            r"New Jersey|Georgia|Arizona|Colorado|Virginia|North Carolina|Ohio|Pennsylvania|Michigan)\b"
        ),
    ),
)

_INDIA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("INR currency (Rs./₹)", re.compile(r"(?:₹|\bRs\.?\s*\d|\bINR\b|\blakhs?\b|\bcrores?\b)", re.I)),
    ("Indian statutory reference", re.compile(r"\b(?:Indian Contract Act|Transfer of Property Act|Model Tenancy Act|Registration Act|Indian Stamp Act|Code on Wages)\b", re.I)),
    ("Indian tenancy/payment terms", re.compile(r"\b(?:Leave and Licen[cs]e|Sub-Registrar|Aadhaar|UPI|NEFT|Stamp Paper|India)\b", re.I)),
)

_BOILERPLATE_HEADINGS_OR_BODY = re.compile(
    r"(?:\b(?:severability|entire\s+agreement|integration|counterparts|headings\s+are\s+for|"
    r"in\s+witness\s+whereof|executed\s+this\s+agreement|landlord\s+signature|tenant\s+signature|"
    r"signature\s+of\s+(?:lessor|lessee|landlord|tenant)|witness\s*\d+|e-stamp\s+certificate|"
    r"made\s+and\s+executed\s+at|no\s+oral\s+modification|successors\s+and\s+assigns|"
    r"if\s+any\s+provision.{0,40}invalid\s+or\s+unenforceable|"
    r"remaining\s+provisions\s+shall\s+remain\s+in\s+full\s+force|"
    r"notices?\s+shall\s+be\s+(?:deemed\s+)?(?:given|delivered|sent))\b"
    r"|lessor\s*\(owner\)|lessee\s*\(tenant\))",
    re.IGNORECASE | re.DOTALL,
)

_PREDATORY_GUARD_RE = re.compile(
    r"\b(?:attorney'?s\s+fees|advocate\s+fees|prevailing\s+party|unilateral|nominated\s+by|"
    r"lockout|disconnect|disconnection|utility|utilities|without\s+(?:prior\s+)?notice|"
    r"any\s+hour|24/7|as-?is|structural|foundation|roof|hvac|concealed\s+plumbing|"
    r"waterproofing|construction\s+defects|indemnif|gross\s+negligence|willful\s+(?:misconduct|default)|"
    r"holdover|300%|115%|auto[-\s]?renew|automatically\s+stand\s+renewed|step-up|locked-in|"
    r"lock-in|accelerat|late\s+fee|delayed-payment|compound\s+interest|liquidated\s+damages|"
    r"non[-\s]?compete|forfeit|penalty|refurbishment|arbitrat|waiv(?:e|ing)\s+(?:the\s+|any\s+)?right|"
    r"jury|class\s+action|terminate\s+without\s+cause|72[-\s]?hour|48[-\s]?hour|camera|locks?|smart-lock|"
    r"appropriate\s+every\s+sum|applied\s+first)\b",
    re.IGNORECASE,
)


def parse_agreement_clauses(
    raw_text: str, page_number: int | None = None
) -> list[AgreementClause]:
    """Segment agreement text into granular numbered clauses (never merging distinct sub-clauses)."""
    text = raw_text.strip()
    if not text:
        return []

    matches = list(_CLAUSE_START_RE.finditer(text))
    if not matches:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if len(p.strip()) >= 15]
        if not paragraphs:
            paragraphs = [text]
        return [
            AgreementClause(
                clause_id=f"P{page_number}.{i + 1}" if page_number else f"P{i + 1}",
                heading=para[:60].splitlines()[0],
                text=para,
                page_number=page_number,
            )
            for i, para in enumerate(paragraphs)
        ]

    clauses: list[AgreementClause] = []
    # Preserve leading preamble only if substantial/multi-line (ignore 1-line document headers)
    if matches[0].start() > 40:
        preamble = text[: matches[0].start()].strip()
        if len(preamble) >= 120 or "\n" in preamble:
            clauses.append(
                AgreementClause(
                    clause_id=f"P{page_number}.0" if page_number else "P0",
                    heading=preamble[:60].splitlines()[0],
                    text=preamble,
                    page_number=page_number,
                )
            )

    for idx, match in enumerate(matches):
        clause_num = match.group(1).strip().rstrip(".) :")
        first_line = match.group(2).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        # Skip standalone ALL-CAPS numbered section dividers (e.g. "2. TENURE, LOCK-IN PERIOD...")
        if (
            "\n" not in block
            and len(block) < 110
            and "." not in first_line
            and block == block.upper()
            and re.match(r"^\d+[.):]?\s+[A-Z0-9\s,&/'-]+$", block)
        ):
            continue
        heading = first_line.split(":")[0].split(".")[0][:80].strip() or f"Clause {clause_num}"
        clauses.append(
            AgreementClause(
                clause_id=f"C{clause_num}",
                heading=heading,
                text=block,
                page_number=page_number,
            )
        )
    return clauses


def parse_pages_to_clauses(
    pages: list[str],
) -> list[AgreementClause]:
    """Parse multi-page PDF text page-by-page so every clause retains exact page_number."""
    all_clauses: list[AgreementClause] = []
    for idx, page_text in enumerate(pages, start=1):
        if not page_text.strip():
            continue
        all_clauses.extend(parse_agreement_clauses(page_text, page_number=idx))
    return all_clauses


def detect_agreement_domain(
    raw_text: str,
) -> Literal["rental", "employment", "mixed", "general"]:
    """Infer whether an agreement is rental, employment, mixed, or general."""
    lower = raw_text.lower()
    rental_hits = sum(1 for term in _RENTAL_TERMS if term in lower)
    emp_hits = sum(1 for term in _EMPLOYMENT_TERMS if term in lower)

    if rental_hits >= 2 and emp_hits >= 2:
        return "mixed"
    if rental_hits >= 2 and rental_hits >= emp_hits:
        return "rental"
    if emp_hits >= 2 and emp_hits > rental_hits:
        return "employment"
    return "general"


def detect_legal_system(
    raw_text: str,
) -> tuple[Literal["India", "US", "Other", "Unknown"], list[str]]:
    """Detect whether contract is Indian, US-style, or unknown before applying Indian statutes."""
    us_signals = [label for label, pat in _US_PATTERNS if pat.search(raw_text)]
    india_signals = [label for label, pat in _INDIA_PATTERNS if pat.search(raw_text)]

    lower = raw_text.lower()
    indian_state_hits = [
        tok for tok in _STATE_AND_CITY_MAP if re.search(rf"\b{re.escape(tok)}\b", lower)
    ]
    if indian_state_hits:
        india_signals.append(f"Indian location ({indian_state_hits[0].title()})")

    if len(us_signals) >= 2 and len(us_signals) > len(india_signals):
        return "US", us_signals
    if us_signals and not india_signals:
        return "US", us_signals
    return "India", india_signals


def detect_indian_state(
    raw_text: str, legal_system: str | None = None
) -> str | None:
    """Detect the governing Indian state only when document is Indian (or unknown with explicit state)."""
    if legal_system == "US":
        return None

    lower = raw_text.lower()
    jurisdiction_match = re.search(
        r"(?:jurisdiction|courts\s+(?:at|in)|state\s+of|situated\s+at|situated\s+in)\s+([a-z\s]{3,30})",
        lower,
    )
    if jurisdiction_match:
        snippet = jurisdiction_match.group(1)
        for token, state in _STATE_AND_CITY_MAP.items():
            if re.search(rf"\b{re.escape(token)}\b", snippet):
                return state

    for token, state in _STATE_AND_CITY_MAP.items():
        if re.search(rf"\b{re.escape(token)}\b", lower):
            return state
    return None


def is_standard_boilerplate(clause_text: str) -> bool:
    """Return True for routine boilerplate (severability, notices, signatures) lacking predatory triggers."""
    if not _BOILERPLATE_HEADINGS_OR_BODY.search(clause_text):
        return False
    if _PREDATORY_GUARD_RE.search(clause_text):
        return False
    return True


_AGREEMENT_SIGNAL_TERMS = (
    *_RENTAL_TERMS,
    *_EMPLOYMENT_TERMS,
    "agreement",
    "contract",
    "deed",
    "covenant",
    "indemnity",
    "indemnify",
    "indemnification",
    "arbitration",
    "arbitrator",
    "confidential",
    "confidentiality",
    "intellectual property",
    "stamp duty",
    "registration",
    "registered",
    "unregistered",
    "jurisdiction",
    "termination",
    "severance",
    "severability",
    "forfeit",
    "liquidated damages",
    "penalty",
    "late fee",
    "acceleration",
    "waiver",
    "consent",
    "biometric",
    "personal data",
    "compensation",
    "whereas",
    "hereby",
    "party",
    "parties",
    "witnesseth",
)


def assess_agreement_relevance(raw_text: str) -> tuple[bool, str | None]:
    """Check whether input text appears to be an agreement/contract rather than unrelated content."""
    stripped = raw_text.strip()
    if len(stripped) < 15:
        return False, "Input is too short or empty to contain an agreement clause."

    lower = stripped.lower()
    hits = {term for term in _AGREEMENT_SIGNAL_TERMS if re.search(rf"\b{re.escape(term)}\b", lower)}

    has_clause_numbering = bool(_CLAUSE_START_RE.search(stripped))
    if len(hits) >= 2:
        return True, None
    if len(hits) == 1 and (has_clause_numbering or len(stripped.split()) <= 45):
        return True, None

    return (
        False,
        "Uploaded content does not appear to be an Indian rental, lease, employment, or commercial "
        "agreement (no contractual, tenancy, or employment terms detected). Refusing to guess.",
    )


def get_jurisdiction_warnings(
    domain: str,
    detected_state: str | None,
    legal_system: str = "India",
    system_signals: list[str] | None = None,
) -> list[str]:
    """Return explicit warnings about governing legal system and Indian state-act applicability."""
    warnings: list[str] = []
    if legal_system == "US":
        sig_str = ", ".join(system_signals or ["USD/US terms"])
        warnings.append(
            f"Non-Indian (US-style) lease signals detected ({sig_str}). Indian state Rent Control "
            "and Model Tenancy Act rules are withheld; clauses are evaluated for contractual risk."
        )
        return warnings

    if domain in ("rental", "mixed"):
        if detected_state is None:
            if legal_system == "India":
                warnings.append(
                    "No Indian state detected. Rent control and stamp duty are State subjects; "
                    "Model Tenancy Act (2021) rules are shown as a Central blueprint only."
                )
        elif detected_state in MTA_ADOPTED_STATES:
            warnings.append(
                f"Detected state '{detected_state.title()}' has aligned with the Model Tenancy Act "
                "framework; verify exact state-notified rules and stamp duty."
            )
        elif detected_state in LEGACY_RENT_STATES:
            legacy_act = LEGACY_RENT_STATES[detected_state]
            warnings.append(
                f"Detected state '{detected_state.title()}' has NOT adopted the Model Tenancy Act, 2021. "
                f"State tenancy is governed by '{legacy_act}' (not yet indexed in this starter corpus), "
                "so Model Tenancy Act caps are withheld to avoid false legal claims."
            )
        else:
            warnings.append(
                f"Detected state '{detected_state.title()}' is outside the indexed state-specific "
                "tenancy corpus; only Central Acts apply reliably here."
            )
    return warnings
