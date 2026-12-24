"""Unit tests for read-only PDF issue discovery, date parsing, and SHA-256 hashing."""

from __future__ import annotations

from pathlib import Path
import pymupdf
import pytest

from economist_curator.pdf.discovery import (
    PdfDiscoveryError,
    compute_sha256,
    discover_inbox,
    discover_issue,
    parse_date_from_filename,
    parse_date_from_header_text,
)


def _create_minimal_pdf(
    path: Path,
    *,
    pages: list[str] | None = None,
) -> Path:
    doc = pymupdf.open()
    for text in pages or ["Cover page"]:
        page = doc.new_page(width=566.9, height=756.8)
        if text:
            page.insert_text((31.5, 24.3), text, fontsize=8.0)
    doc.save(path)
    doc.close()
    return path


class TestDateParsing:
    @pytest.mark.parametrize(
        "filename,expected",
        [
            ("The_Economist_Asia_Edition_-_14_November_2026.pdf", "2026-11-14"),
            ("The_Economist_Asia_Edition_-_5_September_2026.pdf", "2026-09-05"),
            ("The_Economist_2026-11-14.pdf", "2026-11-14"),
            ("2026-09-05.pdf", "2026-09-05"),
            ("The Economist November 14th 2026.pdf", "2026-11-14"),
            ("The_Economist_12_Sep_2026.pdf", "2026-09-12"),
            ("economist-24-October-2026.pdf", "2026-10-24"),
        ],
    )
    def test_parse_date_from_filename_variants(self, filename: str, expected: str) -> None:
        assert parse_date_from_filename(filename) == expected

    @pytest.mark.parametrize(
        "filename",
        [
            "random_magazine.pdf",
            "The_Economist_31_February_2026.pdf",
            "2026-13-45.pdf",
        ],
    )
    def test_parse_date_from_filename_returns_none_for_invalid(self, filename: str) -> None:
        assert parse_date_from_filename(filename) is None

    @pytest.mark.parametrize(
        "header,expected",
        [
            ("The Economist November 14th 2026", "2026-11-14"),
            ("The Economist  September 5th 2026", "2026-09-05"),
            ("The Economist October 1st 2026", "2026-10-01"),
            ("The Economist August 22nd 2026", "2026-08-22"),
            ("The Economist July 3rd 2026", "2026-07-03"),
            ("The Economist December 12 2026", "2026-12-12"),
        ],
    )
    def test_parse_date_from_header_text(self, header: str, expected: str) -> None:
        assert parse_date_from_header_text(header) == expected


class TestDiscoverIssueAndInbox:
    def test_discover_issue_uses_filename_and_computes_sha256(self, tmp_path: Path) -> None:
        pdf_path = _create_minimal_pdf(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            pages=["Cover", "The Economist November 14th 2026"],
        )
        original_stat = pdf_path.stat()
        original_bytes = pdf_path.read_bytes()

        issue = discover_issue(pdf_path)
        assert issue.path == pdf_path
        assert issue.filename == pdf_path.name
        assert issue.issue_date == "2026-11-14"
        assert issue.page_count == 2
        assert issue.source_sha256 == compute_sha256(pdf_path)
        assert len(issue.source_sha256) == 64

        # Read-only guarantee: file contents and mtime untouched
        assert pdf_path.read_bytes() == original_bytes
        assert pdf_path.stat().st_mtime_ns == original_stat.st_mtime_ns

    def test_discover_issue_falls_back_to_pdf_header_date(self, tmp_path: Path) -> None:
        pdf_path = _create_minimal_pdf(
            tmp_path / "weekly_download.pdf",
            pages=["Cover", "", "The Economist October 24th 2026"],
        )
        issue = discover_issue(pdf_path)
        assert issue.issue_date == "2026-10-24"
        assert issue.page_count == 3

    def test_sha256_changes_when_pdf_content_changes(self, tmp_path: Path) -> None:
        pdf_path = _create_minimal_pdf(
            tmp_path / "2026-09-05.pdf",
            pages=["Version 1"],
        )
        sha1 = discover_issue(pdf_path).source_sha256

        _create_minimal_pdf(pdf_path, pages=["Version 2 with extra page", "Page 2"])
        sha2 = discover_issue(pdf_path).source_sha256
        assert sha1 != sha2

    def test_discover_inbox_sorts_chronologically_and_ignores_subdirs_and_non_pdfs(
        self, tmp_path: Path
    ) -> None:
        _create_minimal_pdf(tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf")
        _create_minimal_pdf(tmp_path / "The_Economist_Asia_Edition_-_5_September_2026.pdf")
        _create_minimal_pdf(tmp_path / "The_Economist_Asia_Edition_-_24_October_2026.pdf")
        (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

        subdir = tmp_path / "nested"
        subdir.mkdir()
        _create_minimal_pdf(subdir / "The_Economist_Asia_Edition_-_1_January_2026.pdf")

        result = discover_inbox(tmp_path)
        assert result.errors == []
        assert [item.issue_date for item in result.issues] == [
            "2026-09-05",
            "2026-10-24",
            "2026-11-14",
        ]
        # Verify inbox untouched
        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            "The_Economist_Asia_Edition_-_24_October_2026.pdf",
            "The_Economist_Asia_Edition_-_5_September_2026.pdf",
            "nested",
            "notes.txt",
        ]

    def test_discover_inbox_records_corrupt_pdf_without_crashing_batch(
        self, tmp_path: Path
    ) -> None:
        _create_minimal_pdf(tmp_path / "The_Economist_Asia_Edition_-_5_September_2026.pdf")
        corrupt = tmp_path / "The_Economist_Asia_Edition_-_12_September_2026.pdf"
        corrupt.write_bytes(b"not a valid pdf file at all")

        result = discover_inbox(tmp_path)
        assert [item.issue_date for item in result.issues] == ["2026-09-05"]
        assert len(result.errors) == 1
        assert result.errors[0].path == corrupt

    def test_discover_issue_raises_on_corrupt_or_missing_or_undated_pdf(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(PdfDiscoveryError):
            discover_issue(tmp_path / "missing.pdf")

        corrupt = tmp_path / "broken.pdf"
        corrupt.write_bytes(b"corrupt")
        with pytest.raises(PdfDiscoveryError):
            discover_issue(corrupt)

        undated = _create_minimal_pdf(tmp_path / "mystery.pdf", pages=["No date here"])
        with pytest.raises(PdfDiscoveryError, match="issue date"):
            discover_issue(undated)
