"""Ingest official Bare Act PDFs, Gazette PDFs, and open-laws Parquet into JSONL."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

from civicpulse.config import RAW_STATUTES_DIR, STATUTES_JSONL
from civicpulse.rag.loader import load_document
from civicpulse.schemas import StatuteSection
from civicpulse.statutes.seed_corpus import get_seed_sections

# Matches TOC entries in "ARRANGEMENT OF SECTIONS/CLAUSES": e.g. "18. Deductions which may be made..."
_TOC_LINE_RE = re.compile(r"(?m)^\s*(\d+[A-Z]?)\.\s+([^\n]{4,140}?)\s*\.?\s*$")

# Matches section start in Bare Act / Gazette body: e.g. "27. Agreement..." or "4. (1) A person..."
_BODY_SECTION_RE = re.compile(r"(?m)^(\d+[A-Z]?)\.\s+(?=\(\d+\)|[A-Z“\"\[])")

_GAZETTE_NOISE_RE = re.compile(
    r"(?m)^(?:\d+\s+THE GAZETTE OF INDIA EXTRAORDINARY.*|SEC\.\s*\d+\]\s*THE GAZETTE OF INDIA.*|"
    r"\[PART II—.*|AS INTRODUCED IN LOK SABHA.*|Bill No\.\s*\d+\s*of\s*\d+|^\s*\d+\s*$)"
)


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from a Bare Act PDF (with automatic OCR fallback on scanned pages)."""
    return load_document(pdf_path).text


def _extract_toc_titles(preamble_text: str) -> dict[str, str]:
    titles: dict[str, str] = {}
    for match in _TOC_LINE_RE.finditer(preamble_text):
        sec_num = match.group(1).strip()
        title = re.sub(r"\s+", " ", match.group(2)).strip(" .—–-")
        if sec_num not in titles and len(title) >= 4:
            titles[sec_num] = title
    return titles


def parse_sections_from_text(
    raw_text: str,
    act: str,
    year: int,
    jurisdiction: str = "Central",
    state: str | None = None,
    domains: list[str] | None = None,
    source_url: str = "https://www.indiacode.nic.in",
) -> list[StatuteSection]:
    """Split a raw Bare Act / Gazette PDF text into section-level StatuteSection objects."""
    enacted_match = re.search(r"BE\s+it\s+enacted\s+by\s+Parliament", raw_text, re.IGNORECASE)
    if enacted_match:
        preamble = raw_text[: enacted_match.start()]
        body_text = raw_text[enacted_match.end() :]
        toc_titles = _extract_toc_titles(preamble)
    else:
        body_text = raw_text
        toc_titles = {}

    cleaned_body = _GAZETTE_NOISE_RE.sub("", body_text)
    raw_matches = list(_BODY_SECTION_RE.finditer(cleaned_body))
    if not raw_matches:
        return []

    # Filter to monotonically progressing section numbers to avoid stray list numbers in illustrations
    matches: list[re.Match[str]] = []
    last_num = 0
    for m in raw_matches:
        num_digits = re.match(r"(\d+)", m.group(1))
        val = int(num_digits.group(1)) if num_digits else 0
        if not matches:
            matches.append(m)
            last_num = val
        elif val >= last_num and val <= last_num + 25:
            matches.append(m)
            last_num = val

    slug = re.sub(r"[^a-z0-9]+", "_", act.lower()).strip("_")
    target_domains = domains or ["general"]
    parsed: list[StatuteSection] = []

    for idx, match in enumerate(matches):
        sec_num = match.group(1).strip()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned_body)
        chunk = re.sub(r"\s+", " ", cleaned_body[start:end]).strip()
        if len(chunk) < 20:
            continue

        title = toc_titles.get(sec_num, "")
        if not title:
            title_split = re.match(r"^([^.—–-]{4,90})\.—", chunk)
            if title_split and not chunk.startswith("("):
                title = title_split.group(1).strip()
            else:
                title = f"Section {sec_num}"

        sec_id = f"{slug}_s{sec_num.lower()}"
        parsed.append(
            StatuteSection(
                id=sec_id,
                act=act,
                year=year,
                section=sec_num,
                title=title,
                text=chunk[:4000],
                jurisdiction=jurisdiction,  # type: ignore[arg-type]
                state=state,
                domains=target_domains,
                source_url=source_url,
            )
        )
    return parsed


def ingest_bare_act_file(
    file_path: Path,
    act: str,
    year: int,
    jurisdiction: str = "Central",
    state: str | None = None,
    domains: list[str] | None = None,
    output_jsonl: Path = STATUTES_JSONL,
    source_url: str = "https://www.indiacode.nic.in",
) -> int:
    """Parse a PDF, Word, image, or .txt Bare Act and upsert its sections into the JSONL store."""
    text = load_document(file_path).text

    new_sections = parse_sections_from_text(
        raw_text=text,
        act=act,
        year=year,
        jurisdiction=jurisdiction,
        state=state,
        domains=domains,
        source_url=source_url,
    )
    if not new_sections:
        return 0

    existing = _load_existing_map(output_jsonl)
    for sec in new_sections:
        _upsert_section(existing, sec)

    _write_sections_map(existing, output_jsonl)
    return len(new_sections)


def ingest_kanoonhq_parquet(
    parquet_path: Path,
    act_configs: list[dict],
    output_jsonl: Path = STATUTES_JSONL,
) -> dict[str, int]:
    """Ingest selected Central Acts from kanoonhq/open-laws sections Parquet."""
    df = pd.read_parquet(parquet_path)
    cfg_by_id = {c["act_id"]: c for c in act_configs}
    filtered = df[df["act_id"].isin(cfg_by_id.keys())]

    existing = _load_existing_map(output_jsonl)
    counts: dict[str, int] = {}

    for _, row in filtered.iterrows():
        cfg = cfg_by_id[row["act_id"]]
        act_name = cfg["act"]
        slug = re.sub(r"[^a-z0-9]+", "_", act_name.lower()).strip("_")

        raw_sec = str(row.get("slug") or row.get("section_number") or "").strip()
        sec_num = re.sub(r"^Section\s+", "", raw_sec, flags=re.IGNORECASE).strip(" .")
        body = re.sub(r"\s+", " ", str(row.get("full_text") or "")).strip()
        heading = re.sub(r"\s+", " ", str(row.get("heading") or f"Section {sec_num}")).strip(" .")
        if not sec_num or len(body) < 10:
            continue

        sec = StatuteSection(
            id=f"{slug}_s{sec_num.lower()}",
            act=act_name,
            year=int(cfg["year"]),
            section=sec_num,
            title=heading,
            text=body[:4000],
            jurisdiction="Central",
            domains=list(cfg.get("domains", ["general"])),
            source_url="https://www.indiacode.nic.in",
        )
        _upsert_section(existing, sec)
        counts[act_name] = counts.get(act_name, 0) + 1

    _write_sections_map(existing, output_jsonl)
    return counts


def ingest_all_from_manifest(
    sources_path: Path | None = None,
    raw_dir: Path = RAW_STATUTES_DIR,
    output_jsonl: Path = STATUTES_JSONL,
) -> dict[str, int]:
    """Build the complete statutory RAG JSONL from seed corpus + Parquet + downloaded PDFs."""
    manifest_path = sources_path or (raw_dir / "sources.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Start fresh from curated seed sections (preserves Model Tenancy Act + rich keywords)
    existing: dict[str, StatuteSection] = {}
    for sec in get_seed_sections():
        key = f"{sec.act.lower()}::{sec.section.lower()}"
        existing[key] = sec
    _write_sections_map(existing, output_jsonl)

    summary: dict[str, int] = {}

    khq = manifest.get("kanoonhq_open_laws")
    if khq:
        pq_path = raw_dir / khq["local_file"]
        if pq_path.exists():
            pq_counts = ingest_kanoonhq_parquet(
                parquet_path=pq_path,
                act_configs=khq["acts"],
                output_jsonl=output_jsonl,
            )
            summary.update(pq_counts)

    for entry in manifest.get("sources", []):
        pdf_path = raw_dir / f"{entry['slug']}.pdf"
        if pdf_path.exists():
            cnt = ingest_bare_act_file(
                file_path=pdf_path,
                act=entry["act"],
                year=int(entry["year"]),
                jurisdiction=entry.get("jurisdiction", "Central"),
                domains=entry.get("domain", ["general"]),
                output_jsonl=output_jsonl,
                source_url=entry.get("official_portal", "https://www.indiacode.nic.in"),
            )
            summary[entry["act"]] = cnt

    return summary


def _section_key(sec: StatuteSection) -> str:
    return f"{sec.act.lower()}::{sec.section.lower()}"


def _load_existing_map(output_jsonl: Path) -> dict[str, StatuteSection]:
    existing: dict[str, StatuteSection] = {}
    if output_jsonl.exists():
        with output_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    item = StatuteSection(**json.loads(line))
                    existing[_section_key(item)] = item
    return existing


def _upsert_section(existing: dict[str, StatuteSection], sec: StatuteSection) -> None:
    key = _section_key(sec)
    if key in existing:
        prev = existing[key]
        # Preserve curated keywords and domain tags while upgrading to full official statutory text
        merged_keywords = list(dict.fromkeys(prev.keywords + sec.keywords))
        merged_domains = list(dict.fromkeys(prev.domains + sec.domains))
        existing[key] = sec.model_copy(
            update={
                "id": prev.id,
                "keywords": merged_keywords,
                "domains": merged_domains,
            }
        )
    else:
        existing[key] = sec


def _write_sections_map(existing: dict[str, StatuteSection], output_jsonl: Path) -> None:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for sec in existing.values():
            fh.write(sec.model_dump_json() + "\n")
