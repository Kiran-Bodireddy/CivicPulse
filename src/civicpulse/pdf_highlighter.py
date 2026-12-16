"""Render uploaded PDFs with crimson/amber visual highlights on flagged high-risk clauses."""

from __future__ import annotations

import re

import pymupdf

from civicpulse.schemas import ClauseFinding, RiskLevel

_HIGHLIGHT_RGB = {
    RiskLevel.HIGH: (0.94, 0.23, 0.18),     # Crimson red
    RiskLevel.MEDIUM: (0.96, 0.68, 0.08),   # Amber gold
    RiskLevel.LOW: (0.96, 0.78, 0.20),
    RiskLevel.ABSTAIN: (0.10, 0.62, 0.98),  # Cobalt blue
}


def _candidate_phrases(clause_quote: str) -> list[str]:
    """Extract clean multi-word search phrases that survive PDF line wrapping."""
    cleaned = re.sub(r"\s+", " ", clause_quote).strip()
    if not cleaned:
        return []

    # Strip leading numbering/heading prefix like "8.2 Indemnification:" so body words match
    body = re.sub(r"^\d+(?:\.\d+)*[.)]?\s*(?:[A-Z][A-Za-z0-9 &/'-]{1,40}:)?\s*", "", cleaned)
    phrases: list[str] = []
    for source in (cleaned, body):
        words = source.split()
        if len(words) >= 4:
            for start in range(0, min(len(words) - 3, 28), 4):
                phrases.append(" ".join(words[start : start + 5]))
        elif source:
            phrases.append(source)
    return list(dict.fromkeys(p for p in phrases if len(p) >= 12))


def annotate_pdf_risks(
    pdf_bytes: bytes,
    findings: list[ClauseFinding],
) -> tuple[bytes, dict[int, int]]:
    """Annotate flagged clauses directly on PDF pages and return (pdf_bytes, hits_per_page)."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    hits_per_page: dict[int, int] = {i + 1: 0 for i in range(len(doc))}

    flagged = [
        f
        for f in findings
        if f.risk_level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW, RiskLevel.ABSTAIN)
    ]

    by_page: dict[int, list[ClauseFinding]] = {}
    for finding in flagged:
        pno = finding.page_number or 1
        if 1 <= pno <= len(doc):
            by_page.setdefault(pno, []).append(finding)

    for pno, page_findings in by_page.items():
        page = doc[pno - 1]
        page_hits = 0
        tagged_ids: list[str] = []

        for finding in page_findings:
            color = _HIGHLIGHT_RGB.get(finding.risk_level, (0.94, 0.23, 0.18))
            matched_rects: list[pymupdf.Rect] = []
            for phrase in _candidate_phrases(finding.clause_quote):
                rects = page.search_for(phrase)
                if rects:
                    matched_rects.extend(rects)

            if matched_rects:
                # Draw subtle filled crimson tint + highlight annot + left margin marker bar
                union_y0 = min(r.y0 for r in matched_rects)
                union_y1 = max(r.y1 for r in matched_rects)
                for rect in matched_rects:
                    annot = page.add_highlight_annot(rect)
                    annot.set_colors(stroke=color)
                    annot.set_opacity(0.42)
                    annot.update()
                margin_bar = pymupdf.Rect(16, union_y0, 22, union_y1)
                page.draw_rect(margin_bar, color=color, fill=color)
                page.insert_text(
                    pymupdf.Point(25, max(18, union_y0 + 8)),
                    f"{finding.clause_id} [{finding.risk_level.value}]",
                    fontsize=7,
                    color=color,
                )
                page_hits += len(matched_rects)
                tagged_ids.append(f"{finding.clause_id} ({finding.risk_level.value})")
            else:
                tagged_ids.append(f"{finding.clause_id} ({finding.risk_level.value})")

        # If a scanned/OCR page had no selectable text rects, place a visible red flag strip at top
        if page_hits == 0 and tagged_ids:
            banner_rect = pymupdf.Rect(24, 12, page.rect.width - 24, 30)
            banner_color = (0.94, 0.23, 0.18)
            page.draw_rect(banner_rect, color=banner_color, fill=(0.99, 0.90, 0.89), width=1.2)
            page.insert_text(
                pymupdf.Point(32, 24),
                f"FLAGGED ON PAGE {pno}: " + ", ".join(tagged_ids[:5]),
                fontsize=8,
                color=banner_color,
            )
            page_hits = len(tagged_ids)

        hits_per_page[pno] = page_hits

    annotated = doc.tobytes(deflate=True)
    doc.close()
    return annotated, hits_per_page


def render_pdf_pages_png(pdf_bytes: bytes, dpi: int = 145) -> list[bytes]:
    """Rasterize each page of a PDF into PNG bytes for inline UI preview."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    images: list[bytes] = []
    try:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            images.append(pix.tobytes("png"))
    finally:
        doc.close()
    return images
