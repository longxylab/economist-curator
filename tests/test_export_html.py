"""Unit tests for full-page PDF export, filename collision handling, and static HTML catalog."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import re

import pymupdf
import pytest

from economist_curator.models import (
    ArticleRecord,
    ArticleStatus,
    Catalog,
    ConfigSnapshot,
    IssueRecord,
    IssueStatus,
    RubricScores,
    Stage2Result,
)
from economist_curator.pdf.discovery import compute_sha256
from economist_curator.pdf.exporter import (
    PdfExportError,
    build_exported_pdf_ownership,
    export_article_pdf,
    prune_unselected_pdfs,
    resolve_export_filename,
    sanitize_pdf_filename,
)
from economist_curator.storage.html_render import render_index_html, write_index_html


def _make_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for idx, text in enumerate(page_texts, start=1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), f"PAGE {idx}: {text}", fontsize=14)
    doc.save(path)
    doc.close()
    return path


def _make_selected_article(
    *,
    article_id: str,
    headline: str,
    section: str = "International",
    kicker: str | None = "Election polls",
    is_supplement: bool = False,
    printed_start: int = 71,
    printed_end: int = 73,
    pdf_start: int = 1,
    pdf_end: int = 3,
    pdf_pages: list[int] | None = None,
    scores: tuple[float, float, float, float] = (3.0, 3.0, 2.0, 1.5),
    standout: str = "用 49 个国家的 469 场选举检验民调，框架严谨。",
    weakness: str = "对发展中国家民调样本偏差讨论偏简略。",
    reason: str = "把民调误差、投票率估计和胜负预测误差拆开讲清楚。",
    exported_pdf: str | None = None,
) -> ArticleRecord:
    stage2 = Stage2Result(
        confirmed_headline=headline,
        scores=RubricScores(
            info_gain=scores[0],
            evidence_argument=scores[1],
            long_term_value=scores[2],
            reading_roi=scores[3],
        ),
        has_irreplaceable_strength=True,
        standout_strength=standout,
        main_weakness=weakness,
        worth_full_read=True,
        recommendation_reason=reason,
    )
    return ArticleRecord(
        article_id=article_id,
        section=section,
        toc_label=headline,
        kicker=kicker,
        headline=headline,
        is_supplement=is_supplement,
        printed_page_start=printed_start,
        printed_page_end=printed_end,
        pdf_page_start=pdf_start,
        pdf_page_end=pdf_end,
        pdf_pages=pdf_pages,
        word_count=1800,
        status=ArticleStatus.JUDGED,
        stage2=stage2,
        selected=True,
        exported_pdf=exported_pdf,
    )


def _make_issue(issue_date: str, articles: list[ArticleRecord]) -> IssueRecord:
    return IssueRecord(
        issue_date=issue_date,
        source_filename=f"The_Economist_{issue_date}.pdf",
        source_sha256="deadbeef",
        page_count=88,
        status=IssueStatus.COMPLETED,
        processed_at=datetime(2026, 12, 24, 16, 30, tzinfo=timezone.utc),
        config_snapshot=ConfigSnapshot(
            stage1_model="gemini-2.5-flash",
            stage2_model="gemini-2.5-pro",
            stage1_cutoff=7.5,
            threshold=9.0,
        ),
        articles=articles,
    )


class TestFilenameSanitizationAndCollisions:
    def test_sanitize_preserves_readable_punctuation_and_strips_unsafe_chars(self) -> None:
        assert sanitize_pdf_filename("After drought, the deluge") == "After drought, the deluge.pdf"
        assert sanitize_pdf_filename("Turning-point") == "Turning-point.pdf"
        assert sanitize_pdf_filename("Shock, shocked?") == "Shock, shocked.pdf"
        assert (
            sanitize_pdf_filename('US/China: Trade* <2026>|"New"\\Deal')
            == "USChina Trade 2026NewDeal.pdf"
        )
        assert sanitize_pdf_filename("  ..Trailing   dots...\n\t") == "Trailing dots.pdf"
        assert sanitize_pdf_filename("???", fallback="2026-11-14_p071_01") == "2026-11-14_p071_01.pdf"

    def test_cross_issue_and_same_issue_collision_disambiguation(self, tmp_path: Path) -> None:
        ownership: dict[str, str] = {}

        # First article claims base filename
        name1 = resolve_export_filename(
            headline="Turning-point",
            article_id="2026-09-05_p010_01",
            issue_date="2026-09-05",
            printed_page_start=10,
            output_dir=tmp_path,
            existing_owners=ownership,
        )
        assert name1 == "Turning-point.pdf"
        ownership[name1] = "2026-09-05_p010_01"

        # Same article re-exporting is idempotent
        name1_again = resolve_export_filename(
            headline="Turning-point",
            article_id="2026-09-05_p010_01",
            issue_date="2026-09-05",
            printed_page_start=10,
            output_dir=tmp_path,
            existing_owners=ownership,
        )
        assert name1_again == "Turning-point.pdf"

        # Different issue with same headline disambiguates with (YYYY-MM-DD)
        name2 = resolve_export_filename(
            headline="Turning-point",
            article_id="2026-11-14_p022_01",
            issue_date="2026-11-14",
            printed_page_start=22,
            output_dir=tmp_path,
            existing_owners=ownership,
        )
        assert name2 == "Turning-point (2026-11-14).pdf"
        ownership[name2] = "2026-11-14_p022_01"

        # Another article in the same issue with same headline disambiguates with p<page>
        name3 = resolve_export_filename(
            headline="Turning-point",
            article_id="2026-11-14_p045_01",
            issue_date="2026-11-14",
            printed_page_start=45,
            output_dir=tmp_path,
            existing_owners=ownership,
        )
        assert name3 == "Turning-point (2026-11-14 p45).pdf"

    def test_untracked_existing_file_on_disk_is_not_clobbered(self, tmp_path: Path) -> None:
        (tmp_path / "Billion-dollar baby.pdf").write_bytes(b"user file")
        name = resolve_export_filename(
            headline="Billion-dollar baby",
            article_id="2026-09-05_p076_01",
            issue_date="2026-09-05",
            printed_page_start=76,
            output_dir=tmp_path,
            existing_owners={},
        )
        assert name == "Billion-dollar baby (2026-09-05).pdf"


class TestPdfExportAndPruning:
    def test_export_extracts_exact_pages_and_skips_mid_article_ad_pages(self, tmp_path: Path) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        src_pdf = _make_sample_pdf(
            inbox / "issue.pdf",
            [
                "Cover",
                "Editorial part 1",
                "FULL PAGE ADVERTISEMENT",
                "Editorial part 2",
                "Next article",
            ],
        )
        sha_before = compute_sha256(src_pdf)

        out_dir = tmp_path / "output"
        article = _make_selected_article(
            article_id="2026-11-14_p024_01",
            headline="Meet the hachikin?",
            pdf_start=2,
            pdf_end=4,
            pdf_pages=[2, 4],
            printed_start=24,
            printed_end=26,
        )

        ownership: dict[str, str] = {}
        exported_name = export_article_pdf(
            source_pdf=src_pdf,
            article=article,
            issue_date="2026-11-14",
            output_dir=out_dir,
            existing_owners=ownership,
        )
        assert exported_name == "Meet the hachikin.pdf"
        exported_path = out_dir / exported_name
        assert exported_path.is_file()
        assert list(out_dir.glob("*.tmp")) == []
        assert compute_sha256(src_pdf) == sha_before

        with pymupdf.open(exported_path) as exported_doc:
            assert len(exported_doc) == 2
            full_text = "\n".join(page.get_text("text") for page in exported_doc)
            assert "Editorial part 1" in full_text
            assert "Editorial part 2" in full_text
            assert "FULL PAGE ADVERTISEMENT" not in full_text
            assert "Next article" not in full_text

    def test_export_raises_for_out_of_range_pages(self, tmp_path: Path) -> None:
        src_pdf = _make_sample_pdf(tmp_path / "short.pdf", ["Only page 1", "Only page 2"])
        article = _make_selected_article(
            article_id="2026-11-14_p005_01",
            headline="Too far",
            pdf_start=2,
            pdf_end=5,
        )
        with pytest.raises(PdfExportError):
            export_article_pdf(
                source_pdf=src_pdf,
                article=article,
                issue_date="2026-11-14",
                output_dir=tmp_path / "out",
            )

    def test_prune_unselected_removes_only_tracked_unselected_pdfs(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "Dropped.pdf").write_bytes(b"stale")
        (out_dir / "Kept.pdf").write_bytes(b"keep")
        (out_dir / "User Notes.pdf").write_bytes(b"unrelated user file")

        dropped = _make_selected_article(
            article_id="2026-11-14_p010_01",
            headline="Dropped",
            scores=(2.5, 2.5, 2.0, 1.5),  # 8.5
            exported_pdf="Dropped.pdf",
        )
        dropped.selected = False

        kept = _make_selected_article(
            article_id="2026-11-14_p020_01",
            headline="Kept",
            scores=(3.0, 3.0, 2.0, 1.5),  # 9.5
            exported_pdf="Kept.pdf",
        )
        issue = _make_issue("2026-11-14", [dropped, kept])

        owners = build_exported_pdf_ownership([issue])
        assert owners == {"Dropped.pdf": "2026-11-14_p010_01", "Kept.pdf": "2026-11-14_p020_01"}

        removed = prune_unselected_pdfs([issue], out_dir)
        assert removed == ["Dropped.pdf"]
        assert dropped.exported_pdf is None
        assert kept.exported_pdf == "Kept.pdf"
        assert not (out_dir / "Dropped.pdf").exists()
        assert (out_dir / "Kept.pdf").is_file()
        assert (out_dir / "User Notes.pdf").is_file()

    def test_prune_ignores_path_traversal_and_shared_active_filenames(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside.pdf"
        outside.write_bytes(b"do not delete")
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        (out_dir / "Shared.pdf").write_bytes(b"active")

        traversal_article = _make_selected_article(
            article_id="2026-11-14_p010_01",
            headline="Bad",
            exported_pdf="../outside.pdf",
        )
        traversal_article.selected = False

        unselected_dup = _make_selected_article(
            article_id="2026-11-14_p020_01",
            headline="Shared",
            exported_pdf="Shared.pdf",
        )
        unselected_dup.selected = False

        active_owner = _make_selected_article(
            article_id="2026-11-14_p030_01",
            headline="Shared",
            exported_pdf="Shared.pdf",
        )
        issue = _make_issue("2026-11-14", [traversal_article, unselected_dup, active_owner])

        removed = prune_unselected_pdfs([issue], out_dir)
        assert removed == []
        assert outside.is_file()
        assert (out_dir / "Shared.pdf").is_file()
        assert traversal_article.exported_pdf is None
        assert unselected_dup.exported_pdf is None
        assert active_owner.exported_pdf == "Shared.pdf"


class TestHtmlCatalogRenderer:
    def test_renders_self_contained_html_with_escaping_rubric_details_and_controls(
        self,
        tmp_path: Path,
    ) -> None:
        a_high = _make_selected_article(
            article_id="2026-11-14_p071_01",
            headline='Surveying the surveys <script>alert("xss")</script>',
            section="International",
            printed_start=71,
            printed_end=73,
            scores=(3.0, 3.0, 2.0, 1.5),  # 9.5 -> <strong>
            standout="<b>一手跨国数据</b> 拆解误差来源。",
            weakness='对样本偏差讨论偏少 & "边缘案例"未展开。',
            reason="用 49 个国家的 469 场选举检验民调 <img src=x onerror=alert(1)>。",
            exported_pdf="Surveying the surveys #1.pdf",
        )
        a_supp = _make_selected_article(
            article_id="2025-10-04_p003_01",
            headline="After drought, the deluge",
            section="Special report",
            is_supplement=True,
            printed_start=3,
            printed_end=5,
            scores=(3.0, 2.5, 2.0, 1.5),  # 9.0 -> not <strong>
            standout="气候基础设施投资的系统账本。",
            weakness="个别区域预测缺乏敏感性分析。",
            reason="系统梳理水资源与电网资本开支周期。",
            exported_pdf="After drought, the deluge.pdf",
        )

        issue_2026 = _make_issue("2026-11-14", [a_high])
        issue_2025 = _make_issue("2025-10-04", [a_supp])
        catalog = Catalog.from_issues(
            [issue_2025, issue_2026],
            generated_at=datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc),
        )

        html_out = render_index_html(catalog)

        # Self-contained: no external CDN/network URLs in src/href
        assert "http://" not in html_out
        assert "https://" not in html_out

        # XSS payloads must be HTML-escaped everywhere
        assert '<script>alert("xss")</script>' not in html_out
        assert "<img src=x onerror=alert(1)>" not in html_out
        assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_out
        assert "&lt;b&gt;一手跨国数据&lt;/b&gt;" in html_out

        # Properly URL-encoded relative hrefs (space -> %20, # -> %23)
        assert 'href="Surveying%20the%20surveys%20%231.pdf"' in html_out
        assert 'href="After%20drought%2C%20the%20deluge.pdf"' in html_out

        # Valid row data attributes
        assert 'data-date="2026-11-14"' in html_out
        assert 'data-year="2026"' in html_out
        assert 'data-date="2025-10-04"' in html_out
        assert 'data-year="2025"' in html_out
        assert 'data-article-id="2026-11-14_p071_01"' in html_out

        # <strong> emphasis for >= 9.5 only
        assert "<strong>9.5</strong>" in html_out
        assert "<strong>9.0</strong>" not in html_out
        assert ">9.0<" in html_out

        # Supplement label rendered for is_supplement=True
        assert "增刊" in html_out

        # Expandable rubric details: section tag, 4 sub-score badges, strength & weakness
        assert "<details" in html_out
        assert "信息增量 3/3" in html_out
        assert "证据与论证 3/3" in html_out
        assert "长期价值 2/2" in html_out
        assert "阅读回报 1.5/2" in html_out
        assert "最突出长处" in html_out
        assert "最明显短板" in html_out
        assert "Special report" in html_out
        assert "International" in html_out

        # Year navigation, prev/next buttons, section filter, search, sortable columns, read/unread
        assert "全部" in html_out
        assert "2026" in html_out
        assert "2025" in html_out
        assert "2025-10-04 至 2026-11-14" in html_out
        assert "分数" in html_out
        assert "文章" in html_out
        assert "期号与原刊页码" in html_out
        assert "未读" in html_out
        assert "localStorage" in html_out

        # Atomic file write helper
        out_path = tmp_path / "index.html"
        write_index_html(catalog, out_path)
        assert out_path.read_text(encoding="utf-8") == html_out
        assert list(tmp_path.glob("*.tmp")) == []

    def test_empty_catalog_renders_valid_html(self) -> None:
        empty_issue = _make_issue("2026-09-05", [])
        catalog = Catalog.from_issues([empty_issue])
        html_out = render_index_html(catalog)
        assert "<!DOCTYPE html>" in html_out
        assert "共 0 篇" in html_out
        assert re.search(r"data-article-id=", html_out) is None

    def test_missing_exported_pdf_renders_plain_title_without_broken_link(self) -> None:
        art = _make_selected_article(
            article_id="2026-11-14_p071_01",
            headline="Unexported Gem",
            exported_pdf=None,
        )
        catalog = Catalog.from_issues([_make_issue("2026-11-14", [art])])
        html_out = render_index_html(catalog)
        assert "Unexported Gem" in html_out
        assert "PDF 未导出" in html_out
        assert 'href="None"' not in html_out

    def test_public_mode_omits_pdf_links_and_preserves_all_other_markup(
        self,
        tmp_path: Path,
    ) -> None:
        a_high = _make_selected_article(
            article_id="2026-11-14_p071_01",
            headline='Surveying the surveys <script>alert("xss")</script>',
            section="International",
            printed_start=71,
            printed_end=73,
            scores=(3.0, 3.0, 2.0, 1.5),
            standout="一手跨国数据拆解误差来源。",
            weakness="对发展中国家样本偏差讨论偏少。",
            reason="用 49 个国家的 469 场选举检验民调。",
            exported_pdf="Surveying the surveys #1.pdf",
        )
        a_no_pdf = _make_selected_article(
            article_id="2025-10-04_p003_01",
            headline="After drought, the deluge",
            section="Special report",
            is_supplement=True,
            printed_start=3,
            printed_end=5,
            scores=(3.0, 2.5, 2.0, 1.5),
            standout="气候基础设施投资的系统账本。",
            weakness="个别区域预测缺乏敏感性分析。",
            reason="系统梳理水资源与电网资本开支周期。",
            exported_pdf="After drought, the deluge.pdf",
        )
        a_unexported = _make_selected_article(
            article_id="2025-09-05_p010_01",
            headline="Unexported Public Gem",
            section="Business",
            printed_start=10,
            printed_end=12,
            scores=(3.0, 3.0, 1.5, 1.5),
            standout="深度产业分析。",
            weakness="样本集中在北美。",
            reason="剖析供应链重构的财务影响。",
            exported_pdf=None,
        )

        catalog_with_pdfs = Catalog.from_issues(
            [_make_issue("2025-10-04", [a_no_pdf]), _make_issue("2026-11-14", [a_high])],
            generated_at=datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc),
        )
        local_html = render_index_html(catalog_with_pdfs, include_pdf_links=True)
        public_html = render_index_html(catalog_with_pdfs, include_pdf_links=False)

        # Public HTML uses .article-title-plain with no .article-link, no .pdf href, no missing note
        assert (
            '<span class="article-title-plain">'
            'Surveying the surveys &lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;'
            "</span>"
        ) in public_html
        assert '<span class="article-title-plain">After drought, the deluge</span>' in public_html
        assert 'class="article-link"' not in public_html
        public_body = public_html.split("<body>", 1)[1]
        assert ".pdf" not in public_body.lower()
        assert re.search(r'href="[^"]*\.pdf"', public_html, re.IGNORECASE) is None
        assert 'class="pdf-missing-note"' not in public_body
        assert "PDF 未导出" not in public_body

        # Public HTML includes source repo attribution link in footer; local HTML stays strictly offline
        assert "https://github.com/longxylab/economist-curator" in public_html
        assert "Powered by" in public_html
        assert "https://" not in local_html
        assert "纯本地静态归档" in local_html

        # Aside from replacing local PDF links with .article-title-plain and the public footer link,
        # all styles, scores, reasons, details panels, and search/sort JS stay byte-for-byte identical.
        expected_public = re.sub(
            r'<a class="article-link" href="[^"]+" target="_blank" rel="noopener">(.*?)</a>',
            r'<span class="article-title-plain">\1</span>',
            local_html,
        ).replace(
            "Economist Curator · 纯本地静态归档（离线可打开）",
            'Powered by <a href="https://github.com/longxylab/economist-curator" '
            'target="_blank" rel="noopener noreferrer">economist-curator</a>',
        )
        assert public_html == expected_public

        # Even when exported_pdf is None, public mode omits the "(PDF 未导出)" note
        catalog_unexported = Catalog.from_issues(
            [_make_issue("2025-09-05", [a_unexported])],
            generated_at=datetime(2026, 12, 24, 18, 0, tzinfo=timezone.utc),
        )
        public_unexported = render_index_html(catalog_unexported, include_pdf_links=False)
        public_unexported_body = public_unexported.split("<body>", 1)[1]
        assert '<span class="article-title-plain">Unexported Public Gem</span>' in public_unexported_body
        assert "PDF 未导出" not in public_unexported_body
        assert 'class="pdf-missing-note"' not in public_unexported_body

        # write_index_html forwards include_pdf_links=False atomically
        out_path = tmp_path / "public" / "index.html"
        write_index_html(catalog_with_pdfs, out_path, include_pdf_links=False)
        assert out_path.read_text(encoding="utf-8") == public_html
        assert list(out_path.parent.glob("*.tmp")) == []
