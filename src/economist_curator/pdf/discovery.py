"""Read-only PDF issue discovery, date extraction, and SHA-256 hashing."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
from pathlib import Path
import re

import pymupdf

_MONTHS: dict[str, int] = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_MONTH_ALT = "|".join(sorted(_MONTHS.keys(), key=len, reverse=True))

# ISO date in filename: 2026-11-14 or 2026_11_14
_ISO_DATE_IN_NAME_RE = re.compile(r"(?<!\d)(\d{4})[-_](\d{2})[-_](\d{2})(?!\d)")

# Day Month Year in filename: 14_November_2026, 5-September-2026, 14th November 2026
_DMY_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?[\s_-]+({_MONTH_ALT})[\s_,-]+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)

# Month Day Year in filename or header: November 14th 2026, Nov_14_2026
_MDY_RE = re.compile(
    rf"\b({_MONTH_ALT})[\s_-]+(\d{{1,2}})(?:st|nd|rd|th)?[\s_,-]+(\d{{4}})(?!\d)",
    re.IGNORECASE,
)

# Running header pattern on editorial pages: "The Economist November 14th 2026"
EDITORIAL_HEADER_DATE_RE = re.compile(
    rf"The\s+Economist\s+({_MONTH_ALT})\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b",
    re.IGNORECASE,
)


class PdfDiscoveryError(Exception):
    """Raised when a PDF issue cannot be discovered, opened, or dated."""


@dataclass(frozen=True)
class DiscoveredIssue:
    """Metadata for one discovered Economist weekly PDF in the inbox."""

    path: Path
    filename: str
    issue_date: str
    source_sha256: str
    page_count: int


@dataclass(frozen=True)
class DiscoveryFailure:
    """Recorded failure for a single corrupt or unreadable PDF during directory scan."""

    path: Path
    error: str


@dataclass(frozen=True)
class DiscoveryResult:
    """Chronologically ordered issues plus non-fatal per-file discovery errors."""

    issues: list[DiscoveredIssue] = field(default_factory=list)
    errors: list[DiscoveryFailure] = field(default_factory=list)


def _format_valid_date(year: int, month: int, day: int) -> str | None:
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def parse_date_from_filename(filename: str) -> str | None:
    """Extract an ISO issue date (YYYY-MM-DD) from a PDF filename, or return None."""
    stem = Path(filename).stem

    iso_match = _ISO_DATE_IN_NAME_RE.search(stem)
    if iso_match:
        return _format_valid_date(
            int(iso_match.group(1)),
            int(iso_match.group(2)),
            int(iso_match.group(3)),
        )

    dmy_match = _DMY_RE.search(stem)
    if dmy_match:
        day = int(dmy_match.group(1))
        month = _MONTHS[dmy_match.group(2).lower()]
        year = int(dmy_match.group(3))
        return _format_valid_date(year, month, day)

    mdy_match = _MDY_RE.search(stem)
    if mdy_match:
        month = _MONTHS[mdy_match.group(1).lower()]
        day = int(mdy_match.group(2))
        year = int(mdy_match.group(3))
        return _format_valid_date(year, month, day)

    return None


def parse_date_from_header_text(text: str) -> str | None:
    """Extract an ISO issue date from a running editorial header line."""
    match = EDITORIAL_HEADER_DATE_RE.search(text)
    if not match:
        return None
    month = _MONTHS[match.group(1).lower()]
    day = int(match.group(2))
    year = int(match.group(3))
    return _format_valid_date(year, month, day)


def compute_sha256(path: Path) -> str:
    """Stream-compute the lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _extract_date_from_pdf_headers(doc: pymupdf.Document, max_pages: int = 16) -> str | None:
    limit = min(len(doc), max_pages)
    for page_idx in range(limit):
        page = doc[page_idx]
        top_cutoff = page.rect.height * 0.14
        top_parts: list[str] = []
        for block in page.get_text("dict").get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                if line["bbox"][1] <= top_cutoff:
                    line_text = "".join(span["text"] for span in line.get("spans", []))
                    if line_text.strip():
                        top_parts.append(line_text.strip())
        parsed = parse_date_from_header_text(" ".join(top_parts))
        if parsed is not None:
            return parsed
    return None


def discover_issue(pdf_path: Path | str) -> DiscoveredIssue:
    """Inspect a single PDF file read-only and return its DiscoveredIssue metadata."""
    path = Path(pdf_path).expanduser()
    if not path.is_file():
        raise PdfDiscoveryError(f"PDF file not found: {path}")

    try:
        doc = pymupdf.open(path)
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        raise PdfDiscoveryError(f"Unreadable or corrupt PDF '{path.name}': {exc}") from exc

    try:
        page_count = len(doc)
        if page_count < 1:
            raise PdfDiscoveryError(f"PDF '{path.name}' contains 0 pages")

        issue_date = parse_date_from_filename(path.name)
        if issue_date is None:
            issue_date = _extract_date_from_pdf_headers(doc)
        if issue_date is None:
            raise PdfDiscoveryError(
                f"Could not determine issue date from filename or headers for '{path.name}'"
            )
    finally:
        doc.close()

    source_sha256 = compute_sha256(path)
    return DiscoveredIssue(
        path=path,
        filename=path.name,
        issue_date=issue_date,
        source_sha256=source_sha256,
        page_count=page_count,
    )


def discover_inbox(target: Path | str) -> DiscoveryResult:
    """Discover a single PDF or all top-level *.pdf files in a directory, sorted by date.

    Never moves, modifies, or creates files in the target directory.
    Corrupt or unreadable PDFs are collected in ``result.errors`` instead of
    aborting the batch.
    """
    resolved = Path(target).expanduser()
    if not resolved.exists():
        raise PdfDiscoveryError(f"Target path not found: {resolved}")

    if resolved.is_file():
        pdf_paths = [resolved]
    elif resolved.is_dir():
        pdf_paths = sorted(
            p for p in resolved.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"
        )
    else:
        raise PdfDiscoveryError(f"Unsupported target path: {resolved}")

    issues: list[DiscoveredIssue] = []
    errors: list[DiscoveryFailure] = []

    for pdf_path in pdf_paths:
        try:
            issues.append(discover_issue(pdf_path))
        except PdfDiscoveryError as exc:
            errors.append(DiscoveryFailure(path=pdf_path, error=str(exc)))

    issues.sort(key=lambda item: (item.issue_date, item.filename))
    return DiscoveryResult(issues=issues, errors=errors)
