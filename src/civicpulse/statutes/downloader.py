"""Downloader for official Indian Bare Act PDFs and open-laws Parquet corpus."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin

import requests

from civicpulse.config import RAW_STATUTES_DIR

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Encoding": "gzip, deflate",
}

_PDF_HREF_RE = re.compile(r'href=["\']([^"\']+\.pdf[^"\']*)["\']', re.IGNORECASE)


@dataclass
class DownloadResult:
    slug: str
    act: str
    status: str  # "downloaded" | "cached" | "failed"
    path: Path | None
    resolved_url: str | None
    error: str | None = None


def _is_valid_pdf(data: bytes) -> bool:
    return data.startswith(b"%PDF-") and len(data) > 1024


def _resolve_pdf_url(
    session: requests.Session, portal_url: str, timeout: tuple[int, int] = (8, 25)
) -> str | None:
    if portal_url.lower().endswith(".pdf"):
        return portal_url
    resp = session.get(portal_url, headers=_HEADERS, timeout=timeout, allow_redirects=True)
    resp.raise_for_status()
    if _is_valid_pdf(resp.content):
        return resp.url
    pdf_match = _PDF_HREF_RE.search(resp.text)
    if pdf_match:
        return urljoin(resp.url, pdf_match.group(1))
    return None


def download_all_statutes(
    sources_path: Path | None = None,
    output_dir: Path = RAW_STATUTES_DIR,
    overwrite: bool = False,
    timeout: tuple[int, int] = (8, 30),
) -> list[DownloadResult]:
    """Download kanoonhq/open-laws Parquet + all Act PDFs defined in sources.json."""
    manifest_path = sources_path or (RAW_STATUTES_DIR / "sources.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[DownloadResult] = []
    session = requests.Session()

    # 1. Download open-laws Parquet bundle (12 Central Acts, 1,191 sections)
    khq = manifest.get("kanoonhq_open_laws")
    if khq:
        pq_dest = output_dir / khq["local_file"]
        pq_url = khq["parquet_url"]
        if pq_dest.exists() and not overwrite and pq_dest.stat().st_size > 100_000:
            results.append(
                DownloadResult(
                    slug="kanoonhq_central_sections",
                    act="kanoonhq/open-laws (12 Central Acts Parquet)",
                    status="cached",
                    path=pq_dest,
                    resolved_url=pq_url,
                )
            )
        else:
            try:
                resp = session.get(pq_url, headers=_HEADERS, timeout=(10, 60))
                resp.raise_for_status()
                pq_dest.write_bytes(resp.content)
                results.append(
                    DownloadResult(
                        slug="kanoonhq_central_sections",
                        act="kanoonhq/open-laws (12 Central Acts Parquet)",
                        status="downloaded",
                        path=pq_dest,
                        resolved_url=pq_url,
                    )
                )
            except Exception as exc:
                results.append(
                    DownloadResult(
                        slug="kanoonhq_central_sections",
                        act="kanoonhq/open-laws (12 Central Acts Parquet)",
                        status="failed",
                        path=None,
                        resolved_url=pq_url,
                        error=str(exc),
                    )
                )

    # 2. Download individual Act PDFs (DPDP Act 2023 + 4 Labour Codes)
    for entry in manifest["sources"]:
        slug = entry["slug"]
        act = entry["act"]
        portal_url = entry["official_portal"]
        dest = output_dir / f"{slug}.pdf"

        if dest.exists() and not overwrite and dest.stat().st_size > 1024:
            results.append(
                DownloadResult(
                    slug=slug,
                    act=act,
                    status="cached",
                    path=dest,
                    resolved_url=portal_url,
                )
            )
            continue

        try:
            pdf_url = _resolve_pdf_url(session, portal_url, timeout=timeout)
            if not pdf_url:
                results.append(
                    DownloadResult(
                        slug=slug,
                        act=act,
                        status="failed",
                        path=None,
                        resolved_url=portal_url,
                        error="Could not find direct PDF link on portal page.",
                    )
                )
                continue

            pdf_resp = session.get(pdf_url, headers=_HEADERS, timeout=timeout, allow_redirects=True)
            pdf_resp.raise_for_status()
            if not _is_valid_pdf(pdf_resp.content):
                results.append(
                    DownloadResult(
                        slug=slug,
                        act=act,
                        status="failed",
                        path=None,
                        resolved_url=pdf_url,
                        error=f"Response was not a valid PDF ({pdf_resp.headers.get('Content-Type')}).",
                    )
                )
                continue

            dest.write_bytes(pdf_resp.content)
            results.append(
                DownloadResult(
                    slug=slug,
                    act=act,
                    status="downloaded",
                    path=dest,
                    resolved_url=pdf_url,
                )
            )
        except Exception as exc:
            results.append(
                DownloadResult(
                    slug=slug,
                    act=act,
                    status="failed",
                    path=None,
                    resolved_url=portal_url,
                    error=str(exc),
                )
            )

    return results
