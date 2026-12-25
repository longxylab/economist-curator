"""Unit tests for PDF page classification, Contents parsing, and article slicing."""

from __future__ import annotations

from pathlib import Path
import pymupdf

from economist_curator.config import SectionsConfig
from economist_curator.pdf.parser import (
    TocEntry,
    clean_text,
    dehyphenate_lines,
    parse_issue,
)

PAGE_W = 566.9
PAGE_H = 756.8
RED = (0.89, 0.0, 0.06)  # #e3000f
INK = (0.1, 0.1, 0.09)
_UNICODE_FONT_FILE = "/usr/share/fonts/gdouros-symbola/Symbola.ttf"


def _put_text(
    page: pymupdf.Page,
    pos: tuple[float, float],
    text: str,
    *,
    fontsize: float = 9.0,
    color: tuple[float, float, float] = INK,
    fontname: str | None = None,
) -> None:
    """Insert text into a synthetic PDF page, preserving Unicode glyphs when present."""
    if fontname is not None:
        page.insert_text(pos, text, fontsize=fontsize, fontname=fontname, color=color)
        return
    if any(ord(ch) > 127 for ch in text) and Path(_UNICODE_FONT_FILE).is_file():
        page.insert_text(
            pos,
            text,
            fontsize=fontsize,
            fontname="uni",
            fontfile=_UNICODE_FONT_FILE,
            color=color,
        )
    else:
        page.insert_text(pos, text, fontsize=fontsize, color=color)


def _add_running_header(
    page: pymupdf.Page,
    *,
    printed_page: int,
    date_label: str = "November 14th 2026",
    section: str | None = None,
) -> None:
    is_even = printed_page % 2 == 0
    if is_even:
        page.insert_text((31.5, 24.3), str(printed_page), fontsize=8.0, color=INK)
        if section:
            page.insert_text((49.5, 24.3), section, fontsize=8.0, color=INK)
        page.insert_text((421.0, 24.3), f"The Economist {date_label}", fontsize=8.0, color=INK)
    else:
        page.insert_text((31.5, 24.3), f"The Economist {date_label}", fontsize=8.0, color=INK)
        if section:
            page.insert_text((455.0, 24.3), section, fontsize=8.0, color=INK)
        page.insert_text((527.0, 24.3), str(printed_page), fontsize=8.0, color=INK)


def _add_contents_page_1(
    page: pymupdf.Page,
    *,
    printed_page: int,
    col1_sections: list[tuple[str, list[tuple[int, list[str]]]]],
    col2_sections: list[tuple[str, list[tuple[int, list[str]]]]],
    date_label: str = "November 14th 2026",
) -> None:
    _add_running_header(page, printed_page=printed_page, date_label=date_label)
    page.insert_text((31.5, 46.7), "Contents", fontsize=18.0, color=RED)

    # Left column: On the cover promo box (must be ignored)
    page.insert_text((31.5, 242.9), "On the cover", fontsize=9.0, color=RED)
    page.insert_text((31.5, 255.0), "Big cover story summary, page 11.", fontsize=9.0, color=INK)
    page.insert_text((31.5, 692.8), "-> Download The Economist app", fontsize=9.0, color=RED)

    for col_x, sections in ((178.5, col1_sections), (307.5, col2_sections)):
        y = 93.2
        num_x = col_x - 12.0
        for sec_name, entries in sections:
            _put_text(page, (col_x, y), sec_name, fontsize=9.0, color=RED)
            y += 12.7
            for pnum, lines in entries:
                _put_text(page, (num_x, y), f"{pnum} {lines[0]}", fontsize=9.0, color=INK)
                y += 10.0
                for cont in lines[1:]:
                    _put_text(page, (col_x, y), cont, fontsize=9.0, color=INK)
                    y += 10.0
                y += 2.5
            y += 15.0

    # Bottom promo callout (no leading page number, huge vertical gap — must be ignored)
    page.insert_text((177.2, 580.0), "The World Ahead 2027", fontsize=9.0, color=INK)
    page.insert_text((177.2, 590.0), "Our annual guide, after page 15", fontsize=9.0, color=INK)

    # Footer continuation notice (must be ignored)
    page.insert_text((429.5, 722.9), "Contents continues overleaf", fontsize=9.0, color=RED)


def _add_contents_page_2(
    page: pymupdf.Page,
    *,
    printed_page: int,
    col1_sections: list[tuple[str, list[tuple[int, list[str]]]]],
    col2_sections: list[tuple[str, list[tuple[int, list[str]]]]],
    date_label: str = "November 14th 2026",
) -> None:
    _add_running_header(page, printed_page=printed_page, date_label=date_label)
    page.insert_text((31.5, 46.6), "Contents", fontsize=18.0, color=RED)

    for col_x, sections in ((49.5, col1_sections), (307.5, col2_sections)):
        y = 93.2
        num_x = col_x - 13.0
        for sec_name, entries in sections:
            _put_text(page, (col_x, y), sec_name, fontsize=9.0, color=RED)
            y += 12.7
            for pnum, lines in entries:
                _put_text(page, (num_x, y), f"{pnum} {lines[0]}", fontsize=9.0, color=INK)
                y += 10.0
                for cont in lines[1:]:
                    _put_text(page, (col_x, y), cont, fontsize=9.0, color=INK)
                    y += 10.0
                y += 2.5
            y += 15.0

    # Masthead / copyright boilerplate at bottom (must be ignored)
    page.insert_text((37.5, 584.4), "Volume 461 Number 9525", fontsize=6.0, color=RED)
    page.insert_text((160.5, 584.4), "Subscription service", fontsize=6.0, color=RED)
    page.insert_text((31.5, 699.5), "© 2026 The Economist Newspaper Limited.", fontsize=5.5, color=INK)


def _build_comprehensive_synthetic_issue(
    pdf_path: Path,
    *,
    contents_start: int = 5,
) -> Path:
    """Build a realistic multi-section Economist synthetic PDF exercising all edge cases."""
    doc = pymupdf.open()

    # Front cover + ad spreads before Contents
    cover = doc.new_page(width=PAGE_W, height=PAGE_H)
    cover.insert_text((40, 80), "Cover headline", fontsize=22.0)
    for _ in range(contents_start - 2):
        ad = doc.new_page(width=PAGE_W, height=PAGE_H)
        ad.insert_text((230, 20), "ADVERTISEMENT", fontsize=11.0)

    # Contents page 1 (pdf = contents_start)
    c1 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_contents_page_1(
        c1,
        printed_page=contents_start,
        col1_sections=[
            ("The world this week", [(7, ["A summary of political", "and business news"])]),
            ("Leaders", [(8, ["AI and markets", "Lessons of manias past"])]),
            ("Letters", [(9, ["On punctuation and cheese"])]),
            ("Brie\ufb01ng", [(10, ["Is the AI boom sustainable?"])]),
        ],
        col2_sections=[
            (
                "Asia",
                [
                    (11, ["Eight-testicle women"]),
                    (11, ["How to end the China-", "Japan deep freeze"]),
                ],
            ),
            ("China", [(12, ["Chaguan Xi’s plans for", "the world"])]),
            ("United States", [(17, ["Ending the tariff war"])]),
        ],
    )

    # Contents page 2 (pdf = contents_start + 1)
    c2 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_contents_page_2(
        c2,
        printed_page=contents_start + 1,
        col1_sections=[
            ("International", [(18, ["The wisdom of pollsters"])]),
            ("Culture", [(21, ["The Bayeux Tapestry"]), (23, ["Funding the arts"])]),
        ],
        col2_sections=[
            (
                "Finance & economics",
                [(24, ["What next for", "Trumponomics"]), (26, ["Buttonwood Hedge funds"])],
            ),
            ("Economic & \ufb01nancial indicators", [(27, ["Statistics on 42 economies"])]),
            ("Crossword", [(28, ["Prize crossword"])]),
            ("Obituary", [(29, ["Jack Preger, pavement doctor"])]),
        ],
    )

    # Ensure pages align with printed numbers up to p. 7
    while len(doc) < 6:
        doc.new_page(width=PAGE_W, height=PAGE_H)

    # p. 7: The world this week (excluded)
    p7 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p7, printed_page=7, section="The world this week")
    p7.insert_text((31.5, 70), "Politics this week", fontsize=18.0, color=INK)

    # p. 8: Leaders
    p8 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p8, printed_page=8, section="Leaders")
    _put_text(p8, (250.0, 52.5), "AI and markets", fontsize=9.5, color=RED)
    _put_text(p8, (90.0, 72.0), "The lessons of manias past", fontsize=24.0, color=INK)
    _put_text(p8, (31.5, 130.0), "History suggests an AI crash is likely.", fontsize=9.5, color=INK)
    _put_text(p8, (31.5, 720.0), "A financial crash probably won't. \u25a0", fontsize=9.5, color=INK)

    # p. 9: Letters (excluded)
    p9 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p9, printed_page=9, section="Letters")
    _put_text(p9, (31.5, 70), "Letters", fontsize=15.0, color=INK)

    # p. 10: Briefing
    p10 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p10, printed_page=10)
    _put_text(p10, (39.5, 47.1), "Briefing Artificial intelligence", fontsize=18.0, fontname="helv", color=(1, 1, 1))
    _put_text(p10, (31.5, 406.0), "Anticipating roaring revenue", fontsize=18.0, color=INK)
    _put_text(p10, (31.5, 460.0), "Booming datacentres require enormous returns. \u25a0", fontsize=9.0, color=INK)

    # p. 11: Asia — SHARED PAGE with 2 articles!
    p11 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p11, printed_page=11, section="Asia")
    # Article 1 (left column)
    _put_text(p11, (37.5, 62.8), "Japan", fontsize=9.0, color=RED)
    _put_text(p11, (37.5, 78.0), "Meet the hachikin", fontsize=18.0, color=INK)
    _put_text(p11, (37.5, 118.0), "Eight-testicle women outdo men in rural Susaki.", fontsize=9.0, color=INK)
    _put_text(p11, (37.5, 140.0), "First article body text in column one. \u25a0", fontsize=9.0, color=INK)
    # Article 2 (middle/right columns)
    _put_text(p11, (203.5, 52.9), "China and Japan", fontsize=9.0, color=RED)
    _put_text(p11, (203.5, 68.0), "Getting out of", fontsize=18.0, color=INK)
    _put_text(p11, (203.5, 88.0), "the deep freeze", fontsize=18.0, color=INK)
    _put_text(p11, (203.5, 128.0), "Diplomatic relations between China and Japan remain chilly. \u25a0", fontsize=9.0, color=INK)

    # p. 12: China — Named column (CHAGUAN) right BEFORE 4-page SPECIAL ADVERTISEMENT SUPPLEMENT!
    p12 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p12, printed_page=12, section="China")
    _put_text(p12, (241.7, 56.4), "CHAGUAN", fontsize=18.0, color=INK)
    _put_text(p12, (194.8, 76.3), "Back to the shared future", fontsize=18.0, fontname="tiit", color=INK)
    _put_text(p12, (31.5, 130.0), "China will modernise its economy and speak of a shared future. \u25a0", fontsize=9.0, color=INK)

    # pp. 13-16: 4-page SPECIAL ADVERTISEMENT SUPPLEMENT (must NEVER leak into China!)
    for idx in range(4):
        supp_ad = doc.new_page(width=PAGE_W, height=PAGE_H)
        if idx < 3:
            _put_text(supp_ad, (171.3, 18.2), "SPECIAL ADVERTISEMENT SUPPLEMENT", fontsize=11.0, color=INK)
        _put_text(supp_ad, (31.5, 100.0), f"Sponsored advertorial body page {idx + 1}", fontsize=10.0, color=INK)

    # p. 17: United States (starts after advertorial)
    p17 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p17, printed_page=17)
    _put_text(p17, (39.5, 58.0), "United States", fontsize=18.0, fontname="hebo", color=INK)
    _put_text(p17, (31.5, 100.0), "Trade policy", fontsize=9.0, color=RED)
    _put_text(p17, (31.5, 120.0), "Truce on tariffs", fontsize=18.0, color=INK)
    _put_text(p17, (31.5, 160.0), "Voters pushed back against steep import duties. \u25a0", fontsize=9.0, color=INK)

    # pp. 18-20: International — 3-page article ("Surveying the surveys", TOC label "The wisdom of pollsters")
    p18 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p18, printed_page=18)
    _put_text(p18, (39.5, 58.0), "International", fontsize=18.0, fontname="hebo", color=INK)
    _put_text(p18, (31.5, 420.0), "Election polls", fontsize=9.0, color=RED)
    _put_text(p18, (31.5, 440.0), "Surveying the surveys", fontsize=18.0, color=INK)
    _put_text(p18, (31.5, 490.0), "Pollsters underestimat-", fontsize=9.0, color=INK)
    _put_text(p18, (31.5, 502.0), "ed turnout across 49 countries.", fontsize=9.0, color=INK)
    _put_text(p18, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

    p19 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p19, printed_page=19, section="International")
    _put_text(p19, (22.5, 53.1), "\u25b8", fontsize=9.0, color=RED)
    _put_text(p19, (31.5, 53.1), "A polling \ufb01rm decomposed sampling and turnout errors.", fontsize=9.0, color=INK)
    _put_text(p19, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

    p20 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p20, printed_page=20, section="International")
    _put_text(p20, (22.5, 53.1), "\u25b8", fontsize=9.0, color=RED)
    _put_text(p20, (31.5, 53.1), "Polls look better than the alternatives, though not infallible. \u25a0", fontsize=9.0, color=INK)

    # pp. 21-23: Culture — "Billion-dollar baby" continues onto p. 23, which ALSO starts "Patronise me. Please"!
    p21 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p21, printed_page=21)
    _put_text(p21, (39.5, 58.0), "Culture", fontsize=18.0, fontname="hebo", color=INK)
    _put_text(p21, (31.5, 450.0), "Medieval art", fontsize=9.0, color=RED)
    _put_text(p21, (31.5, 468.0), "Billion-dollar baby", fontsize=18.0, color=INK)
    _put_text(p21, (31.5, 510.0), "The Bayeux Tapestry prepares for a rare voyage.", fontsize=9.0, color=INK)
    _put_text(p21, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

    p22 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p22, printed_page=22, section="Culture")
    _put_text(p22, (22.5, 53.1), "\u25b8", fontsize=9.0, color=RED)
    _put_text(p22, (31.5, 53.1), "Restorers took creative liberties over the centuries.", fontsize=9.0, color=INK)
    _put_text(p22, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

    p23 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p23, printed_page=23, section="Culture")
    _put_text(p23, (22.5, 52.8), "\u25b8", fontsize=9.0, color=RED)
    _put_text(p23, (31.5, 52.8), "Now Emmanuel Macron hopes to lend the tapestry. \u25a0", fontsize=9.0, color=INK)
    _put_text(p23, (209.5, 62.9), "Funding culture", fontsize=9.0, color=RED)
    _put_text(p23, (209.5, 78.0), "Patronise me. Please", fontsize=18.0, color=INK)
    _put_text(p23, (209.5, 130.0), "Museums struggle as public budgets tighten. \u25a0", fontsize=9.0, color=INK)

    # pp. 24, [ad 25], 26: Finance & economics — article jumps over 1-page ad!
    p24 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p24, printed_page=24)
    _put_text(p24, (39.5, 58.0), "Finance & economics", fontsize=18.0, fontname="hebo", color=INK)
    _put_text(p24, (31.5, 100.0), "Economic policy", fontsize=9.0, color=RED)
    _put_text(p24, (31.5, 120.0), "What next for Trumponomics?", fontsize=18.0, color=INK)
    _put_text(p24, (31.5, 160.0), "Part one before the inserted full-page ad.", fontsize=9.0, color=INK)
    _put_text(p24, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

    p25_ad = doc.new_page(width=PAGE_W, height=PAGE_H)
    _put_text(p25_ad, (235.0, 21.5), "ADVERTISEMENT", fontsize=11.0, color=INK)
    _put_text(p25_ad, (31.5, 100.0), "BUY THIS LUXURY WATCH AD TEXT", fontsize=14.0, color=INK)

    p26 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p26, printed_page=26, section="Finance & economics")
    _put_text(p26, (22.5, 52.8), "\u25b8", fontsize=9.0, color=RED)
    _put_text(p26, (31.5, 52.8), "Part two concluding Trumponomics after the ad. \u25a0", fontsize=9.0, color=INK)
    _put_text(p26, (222.3, 191.8), "BUTTONWOOD", fontsize=18.0, color=INK)
    _put_text(p26, (214.8, 210.9), "Hope and exchange", fontsize=18.0, fontname="tiit", color=INK)
    _put_text(p26, (31.5, 260.0), "Hedge funds have adapted to higher interest rates. \u25a0", fontsize=9.0, color=INK)

    # p. 27: Economic & financial indicators (excluded)
    p27 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p27, printed_page=27, section="Economic & financial indicators")
    _put_text(p27, (31.5, 80.0), "GDP growth table", fontsize=9.0, color=INK)

    # p. 28: Crossword (excluded)
    p28 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p28, printed_page=28, section="Crossword")

    # p. 29: Obituary
    p29 = doc.new_page(width=PAGE_W, height=PAGE_H)
    _add_running_header(p29, printed_page=29)
    _put_text(p29, (240.7, 56.4), "OBITUARY", fontsize=18.0, color=INK)
    _put_text(p29, (241.2, 76.3), "Jack Preger", fontsize=18.0, fontname="tiit", color=INK)
    _put_text(p29, (31.5, 130.0), "The pavement doctor of Kolkata died aged 96. \u25a0", fontsize=9.0, color=INK)

    # p. 30: Back cover ad
    doc.new_page(width=PAGE_W, height=PAGE_H)

    doc.save(pdf_path)
    doc.close()
    return pdf_path


class TestTextCleaning:
    def test_clean_text_normalizes_ligatures_and_spaces(self) -> None:
        assert clean_text("Brie\ufb01ng & \ufb01nancial \ufb02ows") == "Briefing & financial flows"
        assert clean_text("o\ufb00er o\ufb03ce ba\ufb04e") == "offer office baffle"
        assert clean_text("hello\u00a0world\u00ad!") == "hello world!"

    def test_dehyphenate_lines_preserves_compounds_and_joins_wraps(self) -> None:
        text = dehyphenate_lines(
            [
                "Pollsters underestimat-",
                "ed turnout in China-",
                "Japan relations.",
            ]
        )
        assert text == "Pollsters underestimated turnout in China-Japan relations."


class TestSyntheticFullIssueParsing:
    def test_contents_pages_3_4_and_5_6_detected_dynamically(self, tmp_path: Path) -> None:
        p34 = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_5_September_2026.pdf",
            contents_start=3,
        )
        parsed_34 = parse_issue(p34)
        assert parsed_34.contents_pages == [3, 4]

        p56 = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        parsed_56 = parse_issue(p56)
        assert parsed_56.contents_pages == [5, 6]
        assert parsed_56.needs_toc_llm_fallback is False

    def test_excluded_sections_filtered_and_custom_sections_supported(
        self, tmp_path: Path
    ) -> None:
        pdf = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        parsed = parse_issue(pdf)

        sections = {a.record.section for a in parsed.articles}
        assert "The world this week" not in sections
        assert "Letters" not in sections
        assert "Economic & financial indicators" not in sections
        assert "Crossword" not in sections
        assert {"Leaders", "Briefing", "Asia", "China", "United States", "International", "Culture", "Finance & economics", "Obituary"} <= sections

        excluded_sections = {e.section for e in parsed.excluded_toc_entries}
        assert excluded_sections == {
            "The world this week",
            "Letters",
            "Economic & financial indicators",
            "Crossword",
        }

        # Custom allowlist keeps only specified section
        restricted = parse_issue(
            pdf,
            sections_config=SectionsConfig(include=["International"], exclude=[]),
        )
        assert [a.record.section for a in restricted.articles] == ["International"]

    def test_advertorial_supplement_never_leaks_into_preceding_article(
        self, tmp_path: Path
    ) -> None:
        pdf = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        parsed = parse_issue(pdf)

        # Verify pp. 13-16 classified as ads/advertorials
        for pno in (13, 14, 15, 16):
            pc = parsed.pages[pno - 1]
            assert pc.is_ad_or_advertorial is True
            assert pc.has_editorial_header is False

        chaguan = next(a for a in parsed.articles if a.record.section == "China")
        assert chaguan.record.printed_page_start == 12
        assert chaguan.record.printed_page_end == 12
        assert chaguan.record.pdf_page_start == 12
        assert chaguan.record.pdf_page_end == 12
        assert chaguan.record.resolved_pdf_pages == [12]
        assert chaguan.record.kicker == "CHAGUAN"
        assert chaguan.record.headline == "Back to the shared future"
        assert "Sponsored advertorial" not in chaguan.body_text

        us_art = next(a for a in parsed.articles if a.record.section == "United States")
        assert us_art.record.pdf_page_start == 17
        assert us_art.record.pdf_page_end == 17
        assert us_art.record.headline == "Truce on tariffs"

    def test_headline_resolution_continuations_and_shared_pages(
        self, tmp_path: Path
    ) -> None:
        pdf = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        parsed = parse_issue(pdf)

        # 1. TOC label ("The wisdom of pollsters") -> real headline ("Surveying the surveys")
        polls = next(a for a in parsed.articles if a.record.section == "International")
        assert polls.record.toc_label == "The wisdom of pollsters"
        assert polls.record.headline == "Surveying the surveys"
        assert polls.record.kicker == "Election polls"
        assert polls.record.printed_page_start == 18
        assert polls.record.printed_page_end == 20
        assert polls.record.pdf_page_start == 18
        assert polls.record.pdf_page_end == 20
        assert "underestimated turnout" in polls.body_text
        assert "polling firm" in polls.body_text
        assert "\ufb01" not in polls.body_text

        # 2. Shared start page (Asia p. 11: two articles on same page)
        asia = [a for a in parsed.articles if a.record.section == "Asia"]
        assert len(asia) == 2
        assert [a.record.article_id for a in asia] == [
            "2026-11-14_p011_01",
            "2026-11-14_p011_02",
        ]
        assert all(a.shared_start_page for a in asia)
        assert asia[0].record.headline == "Meet the hachikin"
        assert asia[0].record.kicker == "Japan"
        assert asia[0].record.pdf_page_end == 11
        assert asia[1].record.headline == "Getting out of the deep freeze"
        assert asia[1].record.kicker == "China and Japan"
        assert asia[1].record.pdf_page_end == 11

        # 3. Continuation onto shared end page (Culture pp. 21-23 + second article on p. 23)
        culture = [a for a in parsed.articles if a.record.section == "Culture"]
        assert len(culture) == 2
        assert culture[0].record.headline == "Billion-dollar baby"
        assert culture[0].record.printed_page_start == 21
        assert culture[0].record.printed_page_end == 23
        assert culture[1].record.headline == "Patronise me. Please"
        assert culture[1].record.printed_page_start == 23
        assert culture[1].record.printed_page_end == 23

    def test_mid_article_ad_skip_preserves_continuation_without_ad_leakage(
        self, tmp_path: Path
    ) -> None:
        pdf = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        parsed = parse_issue(pdf)

        fin = [a for a in parsed.articles if a.record.section == "Finance & economics"]
        assert len(fin) == 2

        trump = fin[0]
        assert trump.record.headline == "What next for Trumponomics?"
        assert trump.record.printed_page_start == 24
        assert trump.record.printed_page_end == 26
        assert trump.record.resolved_pdf_pages == [24, 26]
        assert "Part one before" in trump.body_text
        assert "Part two concluding" in trump.body_text
        assert "LUXURY WATCH" not in trump.body_text

        buttonwood = fin[1]
        assert buttonwood.record.kicker == "BUTTONWOOD"
        assert buttonwood.record.headline == "Hope and exchange"
        assert buttonwood.record.resolved_pdf_pages == [26]


class TestSupplementAndOffsetEdgeCases:
    def test_embedded_annual_supplement_offset_and_special_report_flag(
        self, tmp_path: Path
    ) -> None:
        """Handles both a non-weekly insert shifting PDF offsets AND a Special Report (增刊)."""
        pdf_path = tmp_path / "The_Economist_Asia_Edition_-_21_November_2026.pdf"
        doc = pymupdf.open()

        # p. 1 cover, p. 2 ad
        doc.new_page(width=PAGE_W, height=PAGE_H)
        doc.new_page(width=PAGE_W, height=PAGE_H)

        # pp. 3-4 Contents
        c1 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_1(
            c1,
            printed_page=3,
            date_label="November 21st 2026",
            col1_sections=[
                ("Middle East & Africa", [(5, ["Dual-use rules"])]),
            ],
            col2_sections=[
                ("Europe", [(6, ["Outsourcing asylum"])]),
            ],
        )
        c2 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_2(
            c2,
            printed_page=4,
            date_label="November 21st 2026",
            col1_sections=[
                ("Special report", [(1, ["The future of energy"])]),
            ],
            col2_sections=[],
        )

        # pdf p. 5 = printed p. 5 (Middle East & Africa)
        p5 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(
            p5, printed_page=5, date_label="November 21st 2026", section="Middle East & Africa"
        )
        p5.insert_text((31.5, 70.0), "The tyranny of dual use", fontsize=18.0, color=INK)
        p5.insert_text((31.5, 110.0), "Article ends before annual insert. \u25a0", fontsize=9.0, color=INK)

        # pdf pp. 6-9 = 4-page "The World Ahead 2027" insert (no "The Economist <date>" header!)
        for idx in range(4):
            ins = doc.new_page(width=PAGE_W, height=PAGE_H)
            ins.insert_text((31.5, 24.3), str(idx + 1), fontsize=8.0, color=INK)
            ins.insert_text((49.5, 24.3), "The World Ahead 2027", fontsize=8.0, color=INK)
            ins.insert_text((31.5, 100.0), "Annual supplement page", fontsize=10.0, color=INK)

        # pdf p. 10 = printed p. 6 (Europe — offset is now +4!)
        p10 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p10, printed_page=6, date_label="November 21st 2026")
        p10.insert_text((39.5, 47.1), "Europe", fontsize=18.0, fontname="hebo", color=INK)
        p10.insert_text((31.5, 90.0), "Outsourcing asylum", fontsize=18.0, color=INK)
        p10.insert_text((31.5, 130.0), "European governments eye return hubs. \u25a0", fontsize=9.0, color=INK)

        # pdf pp. 11-12 = Special report (增刊) with restarted printed pages 1-2!
        sr1 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(
            sr1, printed_page=1, date_label="November 21st 2026", section="Special report"
        )
        _put_text(sr1, (31.5, 80.0), "Power shift", fontsize=18.0, color=INK)
        _put_text(sr1, (31.5, 120.0), "Grid investments are surging worldwide.", fontsize=9.0, color=INK)
        _put_text(sr1, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

        sr2 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(
            sr2, printed_page=2, date_label="November 21st 2026", section="Special report"
        )
        _put_text(sr2, (22.5, 53.1), "\u25b8", fontsize=9.0, color=RED)
        _put_text(sr2, (31.5, 53.1), "Batteries and transmission lines complete the picture. \u25a0", fontsize=9.0, color=INK)

        doc.save(pdf_path)
        doc.close()

        parsed = parse_issue(pdf_path)
        # Only 3 raw TOC entries -> triggers fallback flag for Phase 4
        assert parsed.needs_toc_llm_fallback is True

        mea = next(a for a in parsed.articles if a.record.section == "Middle East & Africa")
        assert mea.record.printed_page_start == 5
        assert mea.record.pdf_page_start == 5
        assert mea.record.pdf_page_end == 5

        eur = next(a for a in parsed.articles if a.record.section == "Europe")
        assert eur.record.printed_page_start == 6
        assert eur.record.pdf_page_start == 10
        assert eur.record.pdf_page_end == 10
        assert eur.record.is_supplement is False

        sr = next(a for a in parsed.articles if a.record.section == "Special report")
        assert sr.record.is_supplement is True
        assert sr.record.printed_page_start == 1
        assert sr.record.printed_page_end == 2
        assert sr.record.pdf_page_start == 11
        assert sr.record.pdf_page_end == 12
        assert sr.record.headline == "Power shift"

    def test_toc_override_bypasses_heuristic_contents_parsing(self, tmp_path: Path) -> None:
        pdf_path = tmp_path / "The_Economist_Asia_Edition_-_7_November_2026.pdf"
        doc = pymupdf.open()
        # No Contents pages at all!
        p1 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p1, printed_page=10, date_label="November 7th 2026", section="Leaders")
        p1.insert_text((31.5, 80.0), "Fallback leader headline", fontsize=24.0, color=INK)
        p1.insert_text((31.5, 130.0), "Body text parsed via TOC override. \u25a0", fontsize=9.5, color=INK)
        doc.save(pdf_path)
        doc.close()

        without_override = parse_issue(pdf_path)
        assert without_override.contents_pages == []
        assert without_override.needs_toc_llm_fallback is True
        assert without_override.articles == []

        with_override = parse_issue(
            pdf_path,
            toc_override=[
                TocEntry(
                    section="Leaders",
                    toc_label="Fallback leader",
                    printed_start_page=10,
                )
            ],
        )
        assert len(with_override.articles) == 1
        assert with_override.articles[0].record.headline == "Fallback leader headline"

    def test_real_data_regression_dropcap_map_halos_low_continuation_and_toc_hyphen(
        self, tmp_path: Path
    ) -> None:
        """Regression tests for 4 layout subtleties found during 9-issue real-data audit."""
        pdf_path = tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        doc = pymupdf.open()

        # p. 1 cover, p. 2 ad
        doc.new_page(width=PAGE_W, height=PAGE_H)
        doc.new_page(width=PAGE_W, height=PAGE_H)

        # pp. 3-4 Contents with hyphenated lowercase compound ("Personalised-" + "pricing panic")
        c1 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_1(
            c1,
            printed_page=3,
            col1_sections=[
                ("Business", [(5, ["Bartleby Personalised-", "pricing panic"])]),
            ],
            col2_sections=[
                ("Business", [(7, ["Next business piece"])]),
            ],
        )
        c2 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_2(c2, printed_page=4, col1_sections=[], col2_sections=[])

        # p. 5: Business article with wide drop cap ("W") + vector-map halo duplicates + ⏩
        p5 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p5, printed_page=5, section="Business")
        _put_text(p5, (31.5, 90.0), "Price war", fontsize=18.0, color=INK)
        # Wide drop cap "W" whose x1 is ~61, adjacent line starts at x=62.5 (dx > 30 from x0!)
        _put_text(p5, (30.5, 160.0), "\u201cW", fontsize=21.0, color=INK)
        _put_text(p5, (62.5, 152.0), "E SHOULD ALWAYS check pricing.", fontsize=9.0, color=INK)
        # Simulate 40 overlapping vector-map halo stroke copies at size 7.0
        for offset in range(40):
            dx = (offset % 4) * 0.2
            dy = (offset // 4) * 0.05
            _put_text(p5, (283.0 + dx, 240.0 + dy), "Chad", fontsize=7.0, color=INK)
            _put_text(p5, (289.0 + dx, 240.0 + dy), "ad", fontsize=7.0, color=INK)
        _put_text(p5, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

        # p. 6: Full-page ad
        p6 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _put_text(p6, (235.0, 21.5), "ADVERTISEMENT", fontsize=11.0, color=INK)

        # p. 7: Continuation below a top photo (▸ at y=233, below 16% height!) + next article
        p7 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p7, printed_page=7, section="Business")
        _put_text(p7, (22.5, 233.1), "\u25b8", fontsize=9.0, color=RED)
        _put_text(p7, (31.5, 233.1), "Global sales rose after the ad gap. \u25a0", fontsize=9.0, color=INK)
        _put_text(p7, (203.5, 250.0), "Second piece headline", fontsize=18.0, color=INK)
        _put_text(p7, (203.5, 290.0), "Second piece body. \u25a0", fontsize=9.0, color=INK)

        doc.save(pdf_path)
        doc.close()

        parsed = parse_issue(pdf_path)
        assert len(parsed.articles) == 2

        first = parsed.articles[0]
        # 1. TOC compound hyphen preserved
        assert first.record.toc_label == "Bartleby Personalised-pricing panic"
        # 2. Mid-article ad skipped even though ▸ sits at y=233 below top photo
        assert first.record.resolved_pdf_pages == [5, 7]
        assert "Global sales rose after the ad gap." in first.body_text
        # 3. Wide drop cap reattached cleanly
        assert "\u201cWE SHOULD ALWAYS check pricing." in first.body_text
        # 4. Overlapping 7pt vector-map halo copies collapsed (not repeated 40 times)
        assert first.body_text.count("Chad") == 1
        assert first.record.word_count < 40

    def test_shared_page_column_order_no_headline_teleport_and_anchor_slicing(
        self, tmp_path: Path
    ) -> None:
        """Regression for 2026-11-28: Col 2/3 headlines must not teleport to char 0,
        centered standfirsts must stay with their opener, and shared-page body_text
        must be sliced to target article boundaries (excluding neighbor captions)."""
        pdf_path = tmp_path / "The_Economist_Asia_Edition_-_28_November_2026.pdf"
        doc = pymupdf.open()

        # p. 1 cover, p. 2 ad
        doc.new_page(width=PAGE_W, height=PAGE_H)
        doc.new_page(width=PAGE_W, height=PAGE_H)

        # pp. 3-4 Contents
        c1 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_1(
            c1,
            printed_page=3,
            date_label="November 28th 2026",
            col1_sections=[
                ("The Americas", [(5, ["A Mexican narco falls"]), (6, ["Colombia's fragile peace"])]),
                ("Europe", [(7, ["Blinding Ukraine's drones"]), (8, ["The joys of Dutch taxes"])]),
            ],
            col2_sections=[
                ("Business", [(9, ["Schumpeter AI's first bail-out"])]),
                ("Leaders", [(10, ["First leader"]), (10, ["Second leader"])]),
            ],
        )
        c2 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_contents_page_2(
            c2,
            printed_page=4,
            date_label="November 28th 2026",
            col1_sections=[],
            col2_sections=[],
        )

        # p. 5: Start of Mexico article ("The long war"), continues onto p. 6 Col 1 + Col 2 top
        p5 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p5, printed_page=5, date_label="November 28th 2026", section="The Americas")
        _put_text(p5, (31.5, 52.0), "Violence in Mexico", fontsize=9.0, color=RED)
        _put_text(p5, (31.5, 66.0), "The long war", fontsize=18.0, color=INK)
        for i in range(8):
            _put_text(
                p5,
                (31.5, 110.0 + i * 14.0),
                f"Sinaloa security paragraph line {i} discusses cartel violence and policing across rural Mexico.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p5, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

        # p. 6: Shared page — Col 1 continues Mexico article; Col 2 starts Colombia ("Not a done deal")
        p6 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p6, printed_page=6, date_label="November 28th 2026", section="The Americas")
        _put_text(p6, (22.5, 52.8), "\u25b8", fontsize=9.0, color=RED)
        for i in range(6):
            _put_text(
                p6,
                (31.5, 52.8 + i * 14.0),
                f"Sinaloa continuation line {i} explains why gang murders in Culiacan remain stubbornly high.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p6, (31.5, 150.0), "Few have faith justice will run its course in Sinaloa. \u25a0", fontsize=9.0, color=INK)
        # Col 2: Colombia article starts mid-column!
        _put_text(p6, (203.5, 222.9), "Colombia", fontsize=9.0, color=RED)
        _put_text(p6, (203.5, 236.3), "Not a done deal", fontsize=18.0, color=INK)
        _put_text(p6, (203.5, 283.5), "AGUA BONITA", fontsize=5.0, color=INK)
        _put_text(
            p6,
            (203.5, 298.0),
            "Ten years after an accord with the FARC, violence is rising again",
            fontsize=9.0,
            fontname="tibo",
            color=INK,
        )
        for i in range(8):
            _put_text(
                p6,
                (203.5, 325.0 + i * 14.0),
                f"Dance music blares in Agua Bonita line {i} where former FARC fighters monitor peace accord gaps.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p6, (375.5, 120.0), "Colombia peace implementation continues in column three with Kroc data. \u25a0", fontsize=9.0, color=INK)

        # p. 7: Ukraine drones starts, continues onto p. 8 Col 1 with photo caption "A need for speed"
        p7 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p7, printed_page=7, date_label="November 28th 2026", section="Europe")
        _put_text(p7, (31.5, 52.0), "Ukraine's Starshield", fontsize=9.0, color=RED)
        _put_text(p7, (31.5, 66.0), "Who pulled the kill switch?", fontsize=18.0, color=INK)
        for i in range(6):
            _put_text(
                p7,
                (31.5, 110.0 + i * 14.0),
                f"Starshield drone line {i} tracks SpaceX terminal speed limits over occupied Ukraine.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p7, (540.5, 723.2), "\u23e9", fontsize=9.0, color=RED)

        # p. 8: Shared page — Col 1 finishes Ukraine + photo caption "A need for speed"; Col 2 starts Dutch taxes
        p8 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p8, printed_page=8, date_label="November 28th 2026", section="Europe")
        _put_text(p8, (22.5, 52.8), "\u25b8", fontsize=9.0, color=RED)
        for i in range(5):
            _put_text(
                p8,
                (31.5, 52.8 + i * 14.0),
                f"Ukrainian drone commander line {i} discusses Starshield connectivity and cast-iron trainers.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p8, (31.5, 482.8), "says a Ukrainian military source. \u25a0", fontsize=9.0, color=INK)
        _put_text(p8, (31.5, 722.9), "A need for speed", fontsize=9.0, fontname="hebo", color=INK)
        # Col 2: Dutch taxes
        _put_text(p8, (203.5, 52.9), "The Netherlands", fontsize=9.0, color=RED)
        _put_text(p8, (203.5, 66.2), "Rich-people", fontsize=18.0, color=INK)
        _put_text(p8, (203.5, 86.2), "problems", fontsize=18.0, color=INK)
        _put_text(
            p8,
            (203.5, 128.0),
            "The Dutch try to perfect taxing investment income, and fail",
            fontsize=9.0,
            fontname="tibo",
            color=INK,
        )
        for i in range(8):
            _put_text(
                p8,
                (203.5, 155.0 + i * 14.0),
                f"Dutch Box 3 wealth tax line {i} explains unrealized capital gains taxation in Amsterdam.",
                fontsize=9.0,
                color=INK,
            )
        _put_text(p8, (375.5, 120.0), "Dutch parliament still faces a 22bn euro fiscal shortfall. \u25a0", fontsize=9.0, color=INK)

        # p. 9: Centered column opener (SCHUMPETER) where standfirst sits strictly above all body columns
        p9 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p9, printed_page=9, date_label="November 28th 2026", section="Business")
        _put_text(p9, (226.4, 46.4), "SCHUMPETER", fontsize=18.0, color=INK)
        _put_text(p9, (233.8, 66.4), "G-SIB Jensen", fontsize=18.0, fontname="tiit", color=INK)
        _put_text(
            p9,
            (196.1, 117.5),
            "The great-man theory of corporate bail-outs",
            fontsize=10.0,
            fontname="tiit",
            color=INK,
        )
        for i in range(6):
            _put_text(
                p9,
                (31.5, 362.8 + i * 14.0),
                f"Column one Walter Bagehot bail-out paragraph line {i} sets out central bank lending rules.",
                fontsize=9.0,
                color=INK,
            )
        for i in range(6):
            _put_text(
                p9,
                (289.5, 142.8 + i * 14.0),
                f"Column two destruction factor paragraph line {i} examines CEO governance and market intervention.",
                fontsize=9.0,
                color=INK,
            )

        # p. 10: Horizontally stacked 2-column Leaders page
        p10 = doc.new_page(width=PAGE_W, height=PAGE_H)
        _add_running_header(p10, printed_page=10, date_label="November 28th 2026", section="Leaders")
        _put_text(p10, (250.0, 52.5), "Nvidia", fontsize=9.5, color=RED)
        _put_text(p10, (177.1, 63.7), "The age of impunity", fontsize=24.0, color=INK)
        for i in range(6):
            _put_text(p10, (31.5, 129.4 + i * 14.0), f"First leader col1 line {i} about Silicon Valley governance.", fontsize=9.5, color=INK)
            _put_text(p10, (289.5, 129.4 + i * 14.0), f"First leader col2 line {i} about board oversight.", fontsize=9.5, color=INK)
        _put_text(p10, (289.5, 240.0), "It is no way to run an economy. \u25a0", fontsize=9.5, color=INK)

        _put_text(p10, (244.2, 536.5), "Red tape in America", fontsize=9.5, color=RED)
        _put_text(p10, (158.7, 547.7), "A bureaucratic Odyssey", fontsize=24.0, color=INK)
        for i in range(6):
            _put_text(p10, (31.5, 613.6 + i * 14.0), f"Second leader col1 line {i} about permitting reform bills.", fontsize=9.5, color=INK)
            _put_text(p10, (289.5, 613.6 + i * 14.0), f"Second leader col2 line {i} about energy infrastructure.", fontsize=9.5, color=INK)

        doc.save(pdf_path)
        doc.close()

        parsed = parse_issue(pdf_path)
        by_hl = {a.record.headline: a for a in parsed.articles}

        # 1. Colombia ("Not a done deal") must NOT include preceding Sinaloa continuation,
        #    and its headline must sit directly next to Colombia / Agua Bonita / standfirst.
        colombia = by_hl["Not a done deal"]
        assert "Not a done deal" in colombia.body_text
        assert "Dance music blares in Agua Bonita" in colombia.body_text
        assert "Sinaloa continuation" not in colombia.body_text
        assert colombia.body_text.index("Not a done deal") < colombia.body_text.index("Dance music blares")
        assert "Not a done deal" in colombia.page_display_headlines

        # Mexico ("The long war") must NOT leak into Colombia's text on p. 6
        mexico = by_hl["The long war"]
        assert "Sinaloa continuation" in mexico.body_text
        assert "Dance music blares" not in mexico.body_text

        # 2. Dutch taxes ("Rich-people problems") must NOT contain neighboring Ukraine text or
        #    its photo caption "A need for speed"!
        dutch = by_hl["Rich-people problems"]
        assert "Rich-people problems" in dutch.body_text
        assert "Dutch Box 3 wealth tax" in dutch.body_text
        assert "A need for speed" not in dutch.body_text
        assert "Ukrainian drone commander" not in dutch.body_text
        assert "Rich-people problems" in dutch.page_display_headlines

        # 3. Centered SCHUMPETER standfirst must appear BEFORE Column 1/Column 2 body (not mid-sentence)
        schumpeter = by_hl["G-SIB Jensen"]
        assert schumpeter.body_text.index("The great-man theory of corporate bail-outs") < schumpeter.body_text.index(
            "Column one Walter Bagehot"
        )
        assert schumpeter.body_text.index("Column one Walter Bagehot") < schumpeter.body_text.index(
            "Column two destruction factor"
        )

        # 4. Horizontally stacked Leaders must cleanly separate top and bottom articles
        leader1 = by_hl["The age of impunity"]
        leader2 = by_hl["A bureaucratic Odyssey"]
        assert "First leader col1" in leader1.body_text
        assert "Second leader col1" not in leader1.body_text
        assert "A bureaucratic Odyssey" in leader2.body_text
        assert "Second leader col1" in leader2.body_text
        assert "First leader col1" not in leader2.body_text
