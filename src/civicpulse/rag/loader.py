"""Unified multi-format agreement loader (raw text, PDF, scanned PDF/OCR, DOCX, ODT, RTF, HTML, images)."""

from __future__ import annotations

import io
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from bs4 import BeautifulSoup
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"})
TEXT_EXTENSIONS = frozenset({".txt", ".md", ".log", ".csv"})
SUPPORTED_EXTENSIONS = (
    IMAGE_EXTENSIONS
    | TEXT_EXTENSIONS
    | frozenset({".pdf", ".docx", ".odt", ".rtf", ".html", ".htm", ".json"})
)


@dataclass
class LoadedDocument:
    """Extracted text plus ingestion provenance metadata and per-page text."""

    text: str
    source_format: str
    pages_total: int = 1
    pages_ocr: int = 0
    pages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@lru_cache(maxsize=1)
def _get_ocr_engine():
    """Lazily initialize RapidOCR once per process."""
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _ocr_rgb_array(rgb_array: np.ndarray) -> list[str]:
    """Run RapidOCR on an RGB numpy array and return reading-order text lines."""
    ocr = _get_ocr_engine()
    bgr = rgb_array[:, :, ::-1]
    result, _ = ocr(bgr)
    if not result:
        result, _ = ocr(bgr, box_thresh=0.15, text_score=0.3, unclip_ratio=2.0)
    if not result:
        return []

    # Sort detections top-to-bottom (bucketed by ~14px line height), then left-to-right
    def sort_key(item) -> tuple[int, float]:
        box = item[0]
        top_y = min(pt[1] for pt in box)
        left_x = min(pt[0] for pt in box)
        return (int(top_y // 14), left_x)

    ordered = sorted(result, key=sort_key)
    return [str(entry[1]).strip() for entry in ordered if len(entry) >= 2 and str(entry[1]).strip()]


def _load_image_bytes(data: bytes) -> LoadedDocument:
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img).convert("RGB")
    lines = _ocr_rgb_array(np.array(img))
    notes = ["Extracted text from image using offline RapidOCR."]
    if not lines:
        notes.append("OCR detected no readable text in image.")
    return LoadedDocument(
        text="\n".join(lines),
        source_format="image",
        pages_total=1,
        pages_ocr=1,
        pages=["\n".join(lines)],
        notes=notes,
    )


def _load_pdf_bytes(data: bytes) -> LoadedDocument:
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    page_texts: list[str] = []
    ocr_pages = 0

    for page in doc:
        raw = (page.get_text("text") or "").strip()
        if len(re.sub(r"\s+", "", raw)) >= 40:
            page_texts.append(raw)
            continue

        # Scanned or image-only PDF page -> render at 200 DPI and run OCR
        pix = page.get_pixmap(dpi=200, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        ocr_lines = _ocr_rgb_array(rgb)
        if ocr_lines:
            ocr_pages += 1
            page_texts.append("\n".join(ocr_lines))
        elif raw:
            page_texts.append(raw)
        else:
            page_texts.append("")

    notes: list[str] = []
    if ocr_pages:
        notes.append(f"Applied offline OCR to {ocr_pages}/{len(doc)} scanned PDF page(s).")
    non_empty = [p for p in page_texts if p.strip()]
    return LoadedDocument(
        text="\n\n".join(non_empty).strip(),
        source_format="pdf",
        pages_total=len(doc),
        pages_ocr=ocr_pages,
        pages=page_texts,
        notes=notes,
    )


def _load_docx_bytes(data: bytes) -> LoadedDocument:
    """Extract paragraphs and tables from a .docx OOXML archive without external deps."""
    paragraphs: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        xml_targets = [
            name
            for name in ("word/document.xml",)
            if name in zf.namelist()
        ]
        if not xml_targets:
            raise ValueError("Invalid .docx file: missing word/document.xml")

        root = ET.fromstring(zf.read("word/document.xml"))
        ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for p in root.findall(".//w:p", ns):
            runs = [t.text for t in p.findall(".//w:t", ns) if t.text]
            line = "".join(runs).strip()
            if line:
                paragraphs.append(line)

    return LoadedDocument(
        text="\n\n".join(paragraphs),
        source_format="docx",
        pages_total=1,
        pages_ocr=0,
        notes=[f"Extracted {len(paragraphs)} paragraph(s) from DOCX."],
    )


def _load_odt_bytes(data: bytes) -> LoadedDocument:
    """Extract paragraphs from an OpenDocument (.odt) archive."""
    paragraphs: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "content.xml" not in zf.namelist():
            raise ValueError("Invalid .odt file: missing content.xml")
        root = ET.fromstring(zf.read("content.xml"))
        for elem in root.iter():
            if elem.tag.endswith("}p") or elem.tag.endswith("}h"):
                text = "".join(elem.itertext()).strip()
                if text:
                    paragraphs.append(text)
    return LoadedDocument(
        text="\n\n".join(paragraphs),
        source_format="odt",
        notes=[f"Extracted {len(paragraphs)} paragraph(s) from ODT."],
    )


def _load_rtf_text(raw: str) -> LoadedDocument:
    """Lightweight RTF control-word stripper for plain RTF agreements."""
    # Remove destination groups like {\fonttbl ...}, {\colortbl ...}, {\stylesheet ...}
    cleaned = re.sub(
        r"\{\\(?:fonttbl|colortbl|stylesheet|info|pict|object)[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        "",
        raw,
        flags=re.DOTALL,
    )
    cleaned = cleaned.replace("\\par", "\n").replace("\\line", "\n").replace("\\tab", "\t")
    cleaned = re.sub(r"\\'[0-9a-fA-F]{2}", " ", cleaned)
    cleaned = re.sub(r"\\[a-zA-Z]+-?\d* ?", "", cleaned)
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return LoadedDocument(text=cleaned, source_format="rtf")


def _load_html_text(raw: str) -> LoadedDocument:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    text = re.sub(r"\n{3,}", "\n\n", soup.get_text("\n")).strip()
    return LoadedDocument(text=text, source_format="html")


def _load_json_text(raw: str) -> LoadedDocument:
    obj = json.loads(raw)
    if isinstance(obj, dict):
        for key in ("text", "agreement_text", "content", "body"):
            if isinstance(obj.get(key), str):
                return LoadedDocument(text=obj[key], source_format="json")
        return LoadedDocument(
            text="\n".join(str(v) for v in obj.values() if isinstance(v, (str, int, float))),
            source_format="json",
        )
    if isinstance(obj, list):
        return LoadedDocument(
            text="\n\n".join(str(x) for x in obj),
            source_format="json",
        )
    return LoadedDocument(text=str(obj), source_format="json")


def _decode_text_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def load_bytes(data: bytes, filename: str = "input.txt") -> LoadedDocument:
    """Load agreement text from raw bytes using filename extension dispatch."""
    ext = Path(filename).suffix.lower()

    if ext == ".pdf" or data.startswith(b"%PDF-"):
        return _load_pdf_bytes(data)
    if ext == ".docx":
        return _load_docx_bytes(data)
    if ext == ".odt":
        return _load_odt_bytes(data)
    if ext in IMAGE_EXTENSIONS:
        return _load_image_bytes(data)
    if ext == ".doc":
        raise ValueError(
            "Legacy binary .doc format is not supported directly. "
            "Please save/export as .docx, .pdf, or .txt."
        )

    decoded = _decode_text_bytes(data)
    if ext == ".rtf" or decoded.lstrip().startswith("{\\rtf"):
        return _load_rtf_text(decoded)
    if ext in (".html", ".htm"):
        return _load_html_text(decoded)
    if ext == ".json":
        return _load_json_text(decoded)
    return LoadedDocument(text=decoded, source_format=ext.lstrip(".") or "text")


def load_document(source: str | Path) -> LoadedDocument:
    """Load agreement text from a file path (PDF, DOCX, ODT, RTF, HTML, image, or text) or raw text."""
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and len(source) < 260):
        candidate = Path(source)
        if candidate.exists() and candidate.is_file():
            return load_bytes(candidate.read_bytes(), filename=candidate.name)

    if isinstance(source, Path):
        raise FileNotFoundError(f"Agreement file not found: {source}")

    return LoadedDocument(text=source, source_format="raw_text")
