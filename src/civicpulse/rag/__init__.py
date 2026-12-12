"""Agreement parsing, domain/state detection, and statutory retrieval."""

from .loader import (
    SUPPORTED_EXTENSIONS,
    LoadedDocument,
    load_bytes,
    load_document,
)
from .parser import (
    detect_agreement_domain,
    detect_indian_state,
    get_jurisdiction_warnings,
    parse_agreement_clauses,
)
from .retriever import StatuteRetriever

__all__ = [
    "LoadedDocument",
    "SUPPORTED_EXTENSIONS",
    "StatuteRetriever",
    "detect_agreement_domain",
    "detect_indian_state",
    "get_jurisdiction_warnings",
    "load_bytes",
    "load_document",
    "parse_agreement_clauses",
]
