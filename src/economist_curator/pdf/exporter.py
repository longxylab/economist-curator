"""Lossless full-page PDF export, filename sanitization, collision handling, and pruning."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
import re

import pymupdf

from economist_curator.models import ArticleRecord, IssueRecord
from economist_curator.storage.store import atomic_write_bytes

_WHITESPACE_CTRL_RE = re.compile(r"[\r\n\t\v\f\u00a0]+")
_OTHER_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r'[\\/:*?"<>|]+')
_MULTI_SPACE_RE = re.compile(r" {2,}")


class PdfExportError(Exception):
    """Raised when extracting or writing a standalone article PDF fails."""


def _sanitize_stem(raw: str, *, max_length: int = 180) -> str:
    text = _WHITESPACE_CTRL_RE.sub(" ", raw)
    text = _OTHER_CTRL_RE.sub("", text)
    text = _UNSAFE_FILENAME_CHARS_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = text.strip(" .")
    if len(text) > max_length:
        text = text[:max_length].strip(" .")
    return text


def sanitize_pdf_filename(
    headline: str,
    *,
    fallback: str = "article",
    max_length: int = 180,
) -> str:
    """Convert an article headline into a clean, cross-platform-safe `.pdf` filename.

    Preserves readable spacing and benign punctuation (e.g. commas, hyphens) while
    stripping filesystem-unsafe characters (`/ \\ : * ? " < > |`) and control chars.
    """
    stem = _sanitize_stem(headline, max_length=max_length)
    if not stem:
        stem = _sanitize_stem(fallback, max_length=max_length) or "article"
    return f"{stem}.pdf"


def build_exported_pdf_ownership(issues: Sequence[IssueRecord]) -> dict[str, str]:
    """Map tracked `exported_pdf` filenames to their owning `article_id` across issues."""
    ownership: dict[str, str] = {}
    for issue in issues:
        for article in issue.articles:
            if article.exported_pdf:
                ownership[article.exported_pdf] = article.article_id
    return ownership


def resolve_export_filename(
    headline: str,
    *,
    article_id: str,
    issue_date: str,
    printed_page_start: int,
    output_dir: Path | str,
    existing_owners: Mapping[str, str] | None = None,
) -> str:
    """Resolve a collision-free export filename for an article inside ``output_dir``.

    Collision progression:
        1. ``<Title>.pdf``
        2. ``<Title> (<YYYY-MM-DD>).pdf``
        3. ``<Title> (<YYYY-MM-DD> p<page>).pdf``
        4. ``<Title> (<YYYY-MM-DD> p<page> #<n>).pdf``
    """
    out_dir = Path(output_dir).expanduser()
    base_filename = sanitize_pdf_filename(headline, fallback=article_id)
    stem = base_filename[:-4] if base_filename.lower().endswith(".pdf") else base_filename

    owners_ci: dict[str, tuple[str, str]] = {
        name.casefold(): (name, owner_id)
        for name, owner_id in (existing_owners or {}).items()
    }

    existing_disk_ci: set[str] = set()
    if out_dir.is_dir():
        for entry in out_dir.iterdir():
            existing_disk_ci.add(entry.name.casefold())

    def _is_available(candidate: str) -> bool:
        key = candidate.casefold()
        if key in owners_ci:
            _, owner_id = owners_ci[key]
            return owner_id == article_id
        # Do not overwrite an untracked user file already present in output_dir
        if (out_dir / candidate).exists() or key in existing_disk_ci:
            return False
        return True

    initial_candidates = [
        f"{stem}.pdf",
        f"{stem} ({issue_date}).pdf",
        f"{stem} ({issue_date} p{printed_page_start}).pdf",
    ]
    for candidate in initial_candidates:
        if _is_available(candidate):
            key = candidate.casefold()
            if key in owners_ci and owners_ci[key][1] == article_id:
                return owners_ci[key][0]
            return candidate

    suffix_num = 2
    while True:
        candidate = f"{stem} ({issue_date} p{printed_page_start} #{suffix_num}).pdf"
        if _is_available(candidate):
            return candidate
        suffix_num += 1


def _contiguous_zero_based_runs(pages_1based: Sequence[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start = prev = pages_1based[0] - 1
    for pno in pages_1based[1:]:
        idx = pno - 1
        if idx == prev + 1:
            prev = idx
        else:
            runs.append((start, prev))
            start = prev = idx
    runs.append((start, prev))
    return runs


def export_article_pdf(
    source_pdf: Path | str | pymupdf.Document,
    article: ArticleRecord,
    *,
    issue_date: str,
    output_dir: Path | str,
    existing_owners: MutableMapping[str, str] | None = None,
) -> str:
    """Losslessly extract the full magazine pages for ``article`` into ``output_dir``.

    Uses ``article.resolved_pdf_pages`` so mid-article advertisement pages are never
    included. Writes atomically and returns the exported filename (relative to ``output_dir``).
    """
    out_dir = Path(output_dir).expanduser()
    pages = article.resolved_pdf_pages
    if not pages:
        raise PdfExportError(f"Article '{article.article_id}' has no PDF pages to export")

    opened_locally = False
    if isinstance(source_pdf, pymupdf.Document):
        src_doc = source_pdf
    else:
        src_path = Path(source_pdf).expanduser()
        if not src_path.is_file():
            raise PdfExportError(f"Source PDF not found: {src_path}")
        try:
            src_doc = pymupdf.open(src_path)
            opened_locally = True
        except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
            raise PdfExportError(f"Failed to open source PDF '{src_path}': {exc}") from exc

    try:
        total_pages = len(src_doc)
        invalid_pages = [p for p in pages if p < 1 or p > total_pages]
        if invalid_pages:
            raise PdfExportError(
                f"Article '{article.article_id}' references out-of-range PDF page(s) "
                f"{invalid_pages} for document with {total_pages} page(s)"
            )

        filename = resolve_export_filename(
            article.display_headline,
            article_id=article.article_id,
            issue_date=issue_date,
            printed_page_start=article.printed_page_start,
            output_dir=out_dir,
            existing_owners=existing_owners,
        )

        out_doc = pymupdf.open()
        try:
            for from_idx, to_idx in _contiguous_zero_based_runs(pages):
                out_doc.insert_pdf(src_doc, from_page=from_idx, to_page=to_idx)
            pdf_bytes = out_doc.tobytes()
        finally:
            out_doc.close()
    except PdfExportError:
        raise
    except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
        raise PdfExportError(
            f"Failed to extract PDF pages {pages} for '{article.article_id}': {exc}"
        ) from exc
    finally:
        if opened_locally:
            src_doc.close()

    try:
        atomic_write_bytes(out_dir / filename, pdf_bytes)
    except OSError as exc:
        raise PdfExportError(
            f"Failed to write exported PDF '{out_dir / filename}': {exc}"
        ) from exc

    if existing_owners is not None:
        existing_owners[filename] = article.article_id
    return filename


def prune_unselected_pdfs(
    issues: Sequence[IssueRecord],
    output_dir: Path | str,
) -> list[str]:
    """Delete previously exported PDFs for articles that are no longer selected.

    Only deletes files explicitly tracked via ``article.exported_pdf`` inside
    ``issues`` — never removes unrelated user files or files still owned by a
    currently selected article.
    """
    out_dir = Path(output_dir).expanduser()
    resolved_out_dir = out_dir.resolve() if out_dir.exists() else None

    active_selected_files = {
        article.exported_pdf.casefold()
        for issue in issues
        for article in issue.articles
        if article.selected and article.exported_pdf
    }

    removed: list[str] = []
    removed_set: set[str] = set()

    for issue in issues:
        for article in issue.articles:
            if article.selected or not article.exported_pdf:
                continue
            filename = article.exported_pdf
            article.exported_pdf = None

            # Refuse any unsafe relative path or path traversal
            if Path(filename).name != filename or filename in {".", ".."}:
                continue
            if filename.casefold() in active_selected_files:
                continue
            if resolved_out_dir is None:
                continue

            candidate = out_dir / filename
            try:
                if candidate.is_file() and candidate.resolve().parent == resolved_out_dir:
                    candidate.unlink()
                    if filename not in removed_set:
                        removed.append(filename)
                        removed_set.add(filename)
            except OSError:
                continue

    return removed
