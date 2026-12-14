"""Shared system and user prompt templates for SFT, DPO, and inference."""

from __future__ import annotations

from civicpulse.schemas import StatuteSection

SYSTEM_PROMPT = (
    "You are an Indian Legal-Aid Agreement Auditor. Analyze the given contract clause "
    "strictly using ONLY the Retrieved Indian Statutes provided in the prompt.\n"
    "Rules:\n"
    "1. Output valid JSON matching the schema: "
    '{"clause_id": str, "clause_quote": str, "risk_level": "HIGH"|"MEDIUM"|"LOW"|"SAFE"|"ABSTAIN", '
    '"issue_summary": str, "plain_english": str, "citations": [{"act": str, "section": str}], '
    '"suggested_redline": str, "abstention_reason": str|null}.\n'
    "2. Copy `clause_quote` verbatim from the input clause.\n"
    "3. Cite ONLY Acts and Sections present in the Retrieved Indian Statutes. Never invent sections or cite foreign law.\n"
    "4. If the clause depends on missing state-specific law (e.g., State Rent Control Act or State Stamp Duty rate) "
    "or no retrieved statute covers it reliably, set `risk_level` to `ABSTAIN` and explain in `abstention_reason`."
)


def format_retrieved_context(statutes: list[StatuteSection], max_chars_per_statute: int = 600) -> str:
    """Render retrieved statutes in a deterministic, bounded citable block."""
    if not statutes:
        return "None retrieved."
    lines: list[str] = []
    for sec in statutes:
        snippet = sec.text[:max_chars_per_statute].rstrip()
        if len(sec.text) > max_chars_per_statute:
            snippet += "..."
        lines.append(
            f"- [{sec.act} | Section {sec.section} | Jurisdiction: {sec.jurisdiction}] "
            f"{sec.title}: {snippet}"
        )
    return "\n".join(lines)


def format_audit_prompt(
    clause_id: str,
    clause_text: str,
    domain: str,
    detected_state: str | None,
    statutes: list[StatuteSection],
) -> str:
    """Format the user prompt shared identically across training and inference."""
    state_label = detected_state.title() if detected_state else "Not specified (Central + Model blueprint)"
    context_block = format_retrieved_context(statutes)
    return (
        f"Agreement Domain: {domain}\n"
        f"Detected State: {state_label}\n"
        f"Clause ID: {clause_id}\n\n"
        f"Clause Text:\n\"\"\"\n{clause_text}\n\"\"\"\n\n"
        f"Retrieved Indian Statutes:\n{context_block}\n\n"
        "Respond with JSON only."
    )
