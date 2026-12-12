"""Layer 4 deterministic verifier: prevents fabricated statutes, bad quotes, and state mixups."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from civicpulse.config import LEGACY_RENT_STATES
from civicpulse.schemas import CitationRef, ClauseFinding, RiskLevel, StatuteSection


def _norm_act(name: str) -> str:
    cleaned = re.sub(r"\bthe\b", "", name.lower())
    return re.sub(r"[^a-z0-9]+", " ", cleaned).strip()


def _norm_section(sec: str) -> str:
    cleaned = re.sub(r"^(?:sec(?:tion)?\.?\s*)", "", sec.strip(), flags=re.IGNORECASE)
    return re.sub(r"\s+", "", cleaned.lower())


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


class CitationVerifier:
    """Verifies every emitted citation and quote against ground-truth Indian statutes."""

    def __init__(self, statutes: list[StatuteSection]) -> None:
        self._index: dict[tuple[str, str], StatuteSection] = {}
        self._by_act: dict[str, list[StatuteSection]] = {}
        for sec in statutes:
            act_key = _norm_act(sec.act)
            sec_key = _norm_section(sec.section)
            self._index[(act_key, sec_key)] = sec
            self._by_act.setdefault(act_key, []).append(sec)

    def lookup(self, act: str, section: str) -> StatuteSection | None:
        """Resolve an (Act, Section) pair against the indexed statutory corpus."""
        act_key = _norm_act(act)
        sec_key = _norm_section(section)
        if (act_key, sec_key) in self._index:
            return self._index[(act_key, sec_key)]

        # Match range sections like "14-16" when citing "14" or "16"
        for candidate in self._by_act.get(act_key, []):
            c_sec = _norm_section(candidate.section)
            if "-" in c_sec:
                parts = c_sec.split("-", 1)
                if parts[0].isdigit() and parts[1].isdigit() and sec_key.isdigit():
                    if int(parts[0]) <= int(sec_key) <= int(parts[1]):
                        return candidate
        return None

    @staticmethod
    def is_quote_grounded(quote: str, source_clause_text: str) -> bool:
        """Check whether the emitted quote exists in the clause text."""
        nq = _norm_text(quote)
        ns = _norm_text(source_clause_text)
        if not nq:
            return False
        if nq in ns:
            return True
        if len(nq) >= 16:
            matcher = SequenceMatcher(None, nq, ns)
            match = matcher.find_longest_match(0, len(nq), 0, len(ns))
            return (match.size / len(nq)) >= 0.85
        return False

    def verify_finding(
        self,
        finding: ClauseFinding,
        source_clause_text: str,
        retrieved_statutes: list[StatuteSection],
        detected_state: str | None = None,
    ) -> ClauseFinding:
        """Verify citations, jurisdiction validity, and quote grounding for one finding."""
        retrieved_ids = {s.id for s in retrieved_statutes}
        verified_citations: list[CitationRef] = []

        for cit in finding.citations:
            matched = self.lookup(cit.act, cit.section)
            if matched is None:
                verified_citations.append(
                    CitationRef(
                        act=cit.act,
                        section=cit.section,
                        verified=False,
                        verification_note="Rejected: Act/Section not found in verified Indian statutory index.",
                    )
                )
                continue

            if (
                matched.jurisdiction == "Central-Model"
                and detected_state
                and detected_state.lower() in LEGACY_RENT_STATES
            ):
                verified_citations.append(
                    CitationRef(
                        act=matched.act,
                        section=matched.section,
                        verified=False,
                        verification_note=(
                            f"Rejected: Model Tenancy Act does not apply in '{detected_state.title()}' "
                            f"({LEGACY_RENT_STATES[detected_state.lower()]} governs)."
                        ),
                    )
                )
                continue

            in_context = matched.id in retrieved_ids
            note = (
                "Verified in retrieved statutory context."
                if in_context
                else "Verified in statutory index (outside top-k retrieval context)."
            )
            verified_citations.append(
                CitationRef(
                    act=matched.act,
                    section=matched.section,
                    verified=True,
                    verification_note=note,
                )
            )

        quote_ok = self.is_quote_grounded(finding.clause_quote, source_clause_text)
        updated = finding.model_copy(
            update={
                "citations": verified_citations,
                "quote_grounded": quote_ok,
            }
        )

        # If a non-SAFE, non-ABSTAIN finding made legal claims with 0 valid citations, enforce abstention
        if updated.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW):
            valid_count = sum(1 for c in verified_citations if c.verified)
            if valid_count == 0 and verified_citations:
                updated = updated.model_copy(
                    update={
                        "risk_level": RiskLevel.ABSTAIN,
                        "abstention_reason": (
                            "All emitted statutory citations failed deterministic verification; "
                            "downgraded to ABSTAIN to prevent unverified legal claims."
                        ),
                    }
                )
        return updated
