"""Tests for multi-format agreement loading (PDF, scanned PDF/OCR, images, DOCX, ODT, RTF, HTML, JSON, raw text)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw, ImageFont

from civicpulse.auditor import AgreementAuditor
from civicpulse.rag.loader import load_bytes, load_document
from civicpulse.schemas import RiskLevel


def _render_clause_png(text: str) -> bytes:
    img = Image.new("RGB", (1400, 260), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 32)
    except OSError:
        font = ImageFont.load_default(size=28)
    draw.text((40, 90), text, fill="black", font=font)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_load_raw_text_and_txt_file(tmp_path: Path) -> None:
    raw = "1. Rent: Monthly rent is Rs. 20,000 in Noida, Uttar Pradesh."
    loaded_raw = load_document(raw)
    assert loaded_raw.source_format == "raw_text"
    assert "Noida" in loaded_raw.text

    txt_file = tmp_path / "lease.txt"
    txt_file.write_text(raw, encoding="utf-8")
    loaded_file = load_document(txt_file)
    assert loaded_file.source_format == "txt"
    assert "Noida" in loaded_file.text


def test_load_and_audit_digital_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "offer.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "EMPLOYMENT AGREEMENT (BENGALURU)\n\n"
        "1. Post-Termination Non-Compete: For 24 months after termination, the Employee "
        "shall not join any competing software company anywhere in India.",
        fontsize=11,
    )
    doc.save(str(pdf_path))
    doc.close()

    report = AgreementAuditor().audit_file(pdf_path)
    assert report.source_format == "pdf"
    assert report.agreement_domain == "employment"
    assert report.detected_state == "karnataka"
    assert report.overall_risk == RiskLevel.HIGH
    assert report.findings[0].citations[0].act == "Indian Contract Act, 1872"
    assert report.findings[0].citations[0].section == "27"


def test_load_and_audit_image_via_ocr(tmp_path: Path) -> None:
    png_bytes = _render_clause_png(
        "4. Post-Termination Non-Compete: Employee shall not join any competing company."
    )
    img_path = tmp_path / "clause.png"
    img_path.write_bytes(png_bytes)

    loaded = load_document(img_path)
    assert loaded.source_format == "image"
    assert loaded.pages_ocr == 1
    assert "competing" in loaded.text.lower()

    report = AgreementAuditor().audit_file(img_path, domain_override="employment")
    assert report.source_format == "image"
    assert report.overall_risk == RiskLevel.HIGH
    assert report.citation_validity_rate == 1.0


def test_load_and_audit_scanned_pdf_via_ocr_fallback(tmp_path: Path) -> None:
    png_bytes = _render_clause_png(
        "3. Post-Termination Non-Compete: Employee shall not join any competing company."
    )
    scanned_pdf = tmp_path / "scanned.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=1400, height=400)
    page.insert_image(pymupdf.Rect(0, 60, 1400, 320), stream=png_bytes)
    doc.save(str(scanned_pdf))
    doc.close()

    loaded = load_document(scanned_pdf)
    assert loaded.source_format == "pdf"
    assert loaded.pages_ocr == 1
    assert "non-compete" in loaded.text.lower() or "competing" in loaded.text.lower()


def test_load_and_audit_docx(tmp_path: Path) -> None:
    docx_path = tmp_path / "agreement.docx"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>RESIDENTIAL LEASE (NOIDA, UTTAR PRADESH)</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>1. Security Deposit: Tenant shall pay 6 months' rent as security deposit.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)

    report = AgreementAuditor().audit_file(docx_path)
    assert report.source_format == "docx"
    assert report.agreement_domain == "rental"
    assert report.detected_state == "uttar pradesh"
    assert report.overall_risk == RiskLevel.HIGH
    assert report.findings[0].citations[0].act == "Model Tenancy Act, 2021"


def test_load_odt_rtf_html_json_and_doc_error() -> None:
    # ODT
    odt_buf = io.BytesIO()
    odt_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
        'xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
        "<office:body><office:text><text:p>1. Rent is Rs. 15,000.</text:p></office:text></office:body>"
        "</office:document-content>"
    )
    with zipfile.ZipFile(odt_buf, "w") as zf:
        zf.writestr("content.xml", odt_xml)
    assert "15,000" in load_bytes(odt_buf.getvalue(), "lease.odt").text

    # RTF
    rtf = r"{\rtf1\ansi {\fonttbl{\f0 Arial;}} 1. Salary is Rs. 50,000.\par}"
    assert "50,000" in load_bytes(rtf.encode("utf-8"), "offer.rtf").text

    # HTML
    html = "<html><style>body{}</style><body><p>1. Notice period is 30 days.</p></body></html>"
    assert "30 days" in load_bytes(html.encode("utf-8"), "terms.html").text

    # JSON
    payload = json.dumps({"agreement_text": "1. Rent is Rs. 18,000."}).encode("utf-8")
    assert "18,000" in load_bytes(payload, "terms.json").text

    # Legacy .doc raises helpful error
    with pytest.raises(ValueError, match="Legacy binary .doc"):
        load_bytes(b"\xd0\xcf\x11\xe0", "old.doc")
