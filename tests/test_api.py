"""Tests for FastAPI REST endpoints (/health, /audit/text, /audit/file, /statutes/search)."""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient

from civicpulse.app_api import app

client = TestClient(app)


def test_health_endpoint() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["statutes_indexed"] >= 1700
    assert ".pdf" in data["supported_extensions"]
    assert ".docx" in data["supported_extensions"]


def test_audit_text_endpoint() -> None:
    resp = client.post(
        "/audit/text",
        json={
            "text": "1. Post-Termination Non-Compete: Employee shall not join any competing firm for 24 months.",
            "domain": "employment",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["overall_risk"] == "HIGH"
    assert body["citation_validity_rate"] == 1.0
    assert body["findings"][0]["citations"][0]["act"] == "Indian Contract Act, 1872"


def test_audit_file_endpoint_docx_and_errors() -> None:
    buf = io.BytesIO()
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>1. Security Deposit: 6 months' rent in Noida, Uttar Pradesh.</w:t></w:r></w:p></w:body>"
        "</w:document>"
    )
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)

    resp = client.post(
        "/audit/file",
        files={"file": ("lease.docx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["source_format"] == "docx"
    assert data["overall_risk"] == "HIGH"

    bad = client.post(
        "/audit/file",
        files={"file": ("legacy.doc", b"\xd0\xcf\x11\xe0", "application/msword")},
    )
    assert bad.status_code == 400


def test_statutes_search_endpoint() -> None:
    resp = client.post(
        "/statutes/search",
        json={"query": "restraint of trade non-compete", "domain": "employment", "top_k": 3},
    )
    assert resp.status_code == 200
    hits = resp.json()
    assert len(hits) >= 1
    assert any(h["act"] == "Indian Contract Act, 1872" and h["section"] == "27" for h in hits)


def test_chat_endpoint_with_agreement_and_statutes() -> None:
    resp = client.post(
        "/chat",
        json={
            "question": "Explain clause 1 and whether a post-termination non-compete is enforceable.",
            "agreement_text": "1. Non-Compete: Employee shall not join any competitor for 12 months.",
            "domain": "employment",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["grounded"] is True
    assert "C1" in body["matched_clauses"]
    assert any(c["act"] == "Indian Contract Act, 1872" and c["section"] == "27" for c in body["citations"])
