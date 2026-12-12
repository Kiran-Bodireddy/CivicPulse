"""Tests for statutory corpus, Bare Act ingestion, and jurisdiction-filtered RAG."""

from civicpulse.rag.parser import (
    detect_agreement_domain,
    detect_indian_state,
    get_jurisdiction_warnings,
    parse_agreement_clauses,
)
from civicpulse.rag.retriever import StatuteRetriever
from civicpulse.statutes.ingest import parse_sections_from_text
from civicpulse.statutes.seed_corpus import get_seed_sections


def test_seed_corpus_has_core_acts() -> None:
    sections = get_seed_sections()
    acts = {s.act for s in sections}
    assert "Indian Contract Act, 1872" in acts
    assert "Model Tenancy Act, 2021" in acts
    assert "Code on Wages, 2019" in acts
    assert "Digital Personal Data Protection Act, 2023" in acts


def test_parse_bare_act_sections() -> None:
    sample_act = (
        "27. Agreement in restraint of trade, void.—Every agreement by which any one is "
        "restrained from exercising a lawful profession, trade or business of any kind, is to that extent void.\n"
        "28. Agreements in restraint of legal proceedings, void.—Every agreement by which any party "
        "is restricted absolutely from enforcing his rights under any contract is void to that extent."
    )
    parsed = parse_sections_from_text(
        sample_act,
        act="Indian Contract Act, 1872",
        year=1872,
        domains=["employment", "general"],
    )
    assert len(parsed) == 2
    assert parsed[0].section == "27"
    assert parsed[1].section == "28"


def test_domain_and_state_detection() -> None:
    rental_text = "This Leave and Licence agreement for premises in Mumbai, Maharashtra has monthly rent Rs. 35,000."
    assert detect_agreement_domain(rental_text) == "rental"
    assert detect_indian_state(rental_text) == "maharashtra"

    emp_text = "Appointment letter for Employee in Bengaluru: salary Rs. 80,000, notice period 60 days, non-compete."
    assert detect_agreement_domain(emp_text) == "employment"
    assert detect_indian_state(emp_text) == "karnataka"


def test_retriever_blocks_mta_in_legacy_rent_states() -> None:
    retriever = StatuteRetriever(get_seed_sections())
    mh_results = retriever.retrieve(
        "security deposit residential 10 months rent",
        domain="rental",
        detected_state="maharashtra",
        top_k=5,
    )
    assert all(s.act != "Model Tenancy Act, 2021" for s in mh_results)

    up_results = retriever.retrieve(
        "security deposit residential 10 months rent",
        domain="rental",
        detected_state="uttar pradesh",
        top_k=5,
    )
    assert any(s.act == "Model Tenancy Act, 2021" and s.section == "11" for s in up_results)


def test_clause_parser_and_warnings() -> None:
    text = "1. Rent: Tenant pays Rs. 20,000.\n\n2. Deposit: Tenant pays 6 months rent."
    clauses = parse_agreement_clauses(text)
    assert len(clauses) == 2
    assert clauses[0].clause_id == "C1"
    warnings = get_jurisdiction_warnings("rental", "karnataka")
    assert any("Karnataka Rent Act, 2001" in w for w in warnings)
