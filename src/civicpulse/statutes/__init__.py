"""Statutory corpus management and Bare Act ingestion."""

from .ingest import ingest_bare_act_file, parse_sections_from_text
from .seed_corpus import export_seed_corpus, get_seed_sections, load_statutes

__all__ = [
    "export_seed_corpus",
    "get_seed_sections",
    "ingest_bare_act_file",
    "load_statutes",
    "parse_sections_from_text",
]
