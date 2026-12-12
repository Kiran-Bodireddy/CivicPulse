"""Agreement clause segmentation, domain classification, and Indian state detection."""

from __future__ import annotations

import re
from typing import Literal

from civicpulse.config import LEGACY_RENT_STATES, MTA_ADOPTED_STATES
from civicpulse.schemas import AgreementClause

_CLAUSE_START_RE = re.compile(
    r"(?m)^(?:\s*(?:CLAUSE|SECTION)\s+)?(\d+(?:\.\d+)?)[.):]\s+(.*)$",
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
    "monthly rent",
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


def parse_agreement_clauses(raw_text: str) -> list[AgreementClause]:
    """Segment raw agreement text into clean numbered clauses."""
    text = raw_text.strip()
    if not text:
        return []

    matches = list(_CLAUSE_START_RE.finditer(text))
    if not matches:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        return [
            AgreementClause(
                clause_id=f"P{i + 1}",
                heading=para[:60].splitlines()[0],
                text=para,
            )
            for i, para in enumerate(paragraphs)
        ]

    clauses: list[AgreementClause] = []
    for idx, match in enumerate(matches):
        clause_num = match.group(1).strip()
        first_line = match.group(2).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        block = text[start:end].strip()
        heading = first_line.split(":")[0].split(".")[0][:80].strip() or f"Clause {clause_num}"
        clauses.append(
            AgreementClause(
                clause_id=f"C{clause_num}",
                heading=heading,
                text=block,
            )
        )
    return clauses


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


def detect_indian_state(raw_text: str) -> str | None:
    """Detect the governing Indian state from jurisdiction/city mentions."""
    lower = raw_text.lower()
    # Prefer explicit "courts at <city>" or "state of <state>" phrases first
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


def get_jurisdiction_warnings(
    domain: str, detected_state: str | None
) -> list[str]:
    """Return explicit warnings when state-specific laws override Central-Model rules."""
    warnings: list[str] = []
    if domain in ("rental", "mixed"):
        if detected_state is None:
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
