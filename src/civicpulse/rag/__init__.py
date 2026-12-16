"""Agreement parsing, domain/state detection, and statutory retrieval."""

from .loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    load_bytes,
    load_document,
)
from .parser import (
    assess_agreement_relevance,
    detect_agreement_domain,
    detect_indian_state,
    detect_legal_system,
    get_jurisdiction_warnings,
    is_standard_boilerplate,
    parse_agreement_clauses,
    parse_pages_to_clauses,
)
from .retriever import StatuteRetriever

__all__ = [
    "LoadedDocument",
    "SUPPORTED_EXTENSIONS",
    "StatuteRetriever",
    "assess_agreement_relevance",
    "detect_agreement_domain",
    "detect_indian_state",
    "detect_legal_system",
    "get_jurisdiction_warnings",
    "is_standard_boilerplate",
    "load_bytes",
    "load_document",
    "parse_agreement_clauses",
    "parse_pages_to_clauses",
]
