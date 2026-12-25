"""PDF page classification, dynamic Contents parsing, and ad-safe article slicing."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import permutations
from pathlib import Path
import re

from pydantic import BaseModel, Field
import pymupdf

from economist_curator.config import SectionsConfig
from economist_curator.models import ArticleRecord
from economist_curator.pdf.discovery import (
    EDITORIAL_HEADER_DATE_RE,
    DiscoveredIssue,
    discover_issue,
)

_LIGATURES: dict[str, str] = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u00a0": " ",
    "\u2009": " ",
    "\u200a": " ",
    "\u200b": "",
    "\u00ad": "",
}
_LIGATURE_TABLE = str.maketrans(_LIGATURES)

_AD_KEYWORDS = (
    "SPECIAL ADVERTISEMENT SUPPLEMENT",
    "ADVERTISEMENT",
    "EXECUTIVE FOCUS",
    "THE ECONOMIST'S CHRISTMAS APPEAL",
    "THE ECONOMIST’S CHRISTMAS APPEAL",
    "ECONOMIST ENTERPRISE IS THE COMMERCIAL ARM",
)

_STANDALONE_NON_EDITORIAL_HEADERS = frozenset(
    {
        "ADVERTISEMENT",
        "SPECIAL ADVERTISEMENT SUPPLEMENT",
        "EXECUTIVE FOCUS",
        "PROPERTY",
        "CLASSIFIED",
    }
)

_TOC_ENTRY_START_RE = re.compile(r"^(\d{1,3})\s+(.+)$")
_TOC_PROMO_PAGE_REF_RE = re.compile(r"(?:\bafter\s+)?\bpage\s+\d+\s*\.?$", re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "into",
        "over",
        "how",
        "why",
        "what",
        "who",
        "are",
        "has",
        "have",
        "its",
        "new",
        "not",
        "but",
        "out",
        "about",
    }
)

_KNOWN_COLUMN_KICKERS = frozenset(
    {
        "CHAGUAN",
        "LEXINGTON",
        "CHARLEMAGNE",
        "BAGEHOT",
        "BARTLEBY",
        "SCHUMPETER",
        "BUTTONWOOD",
        "FREE EXCHANGE",
        "THE TELEGRAM",
        "ASHOKA",
        "BY INVITATION",
        "OBITUARY",
        "WELL INFORMED",
        "BACK STORY",
    }
)

_TOC_MIN_ENTRIES_FOR_HEURISTIC = 15


class PageClassification(BaseModel):
    """Editorial vs. ad/advertorial classification and markers for one PDF page."""

    pdf_page: int = Field(ge=1)
    printed_page: int | None = None
    has_editorial_header: bool = False
    is_ad_or_advertorial: bool = False
    is_contents_page: bool = False
    is_supplement: bool = False
    section_header: str | None = None
    has_continuation_in: bool = False
    has_continuation_out: bool = False
    has_end_marker: bool = False


class TocEntry(BaseModel):
    """Single article entry parsed from printed Contents pages (or LLM fallback)."""

    section: str
    toc_label: str
    printed_start_page: int = Field(ge=1)
    is_supplement: bool = False


class ExtractedArticle(BaseModel):
    """Sliced article metadata plus extracted clean body text for judging."""

    record: ArticleRecord
    body_text: str = ""
    shared_start_page: bool = False
    page_display_headlines: list[str] = Field(default_factory=list)


class ParsedIssue(BaseModel):
    """Full structural parse of one weekly Economist PDF issue."""

    issue_date: str
    source_filename: str
    source_sha256: str
    page_count: int = Field(ge=1)
    contents_pages: list[int] = Field(default_factory=list)
    pages: list[PageClassification] = Field(default_factory=list)
    raw_toc_entries: list[TocEntry] = Field(default_factory=list)
    excluded_toc_entries: list[TocEntry] = Field(default_factory=list)
    articles: list[ExtractedArticle] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    needs_toc_llm_fallback: bool = False


@dataclass(frozen=True)
class _SpanInfo:
    text: str
    font: str
    size: float
    color: int


@dataclass(frozen=True)
class _LineInfo:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    max_size: float
    min_size: float
    spans: tuple[_SpanInfo, ...]

    @property
    def has_red(self) -> bool:
        return any(_is_red_color(span.color) for span in self.spans)

    @property
    def is_white(self) -> bool:
        return bool(self.spans) and all(_is_white_color(span.color) for span in self.spans)

    @property
    def font_names(self) -> tuple[str, ...]:
        return tuple(span.font for span in self.spans)

    @property
    def is_italic(self) -> bool:
        return bool(self.spans) and all(
            ("ital" in span.font.lower() or span.font.lower().endswith("it"))
            for span in self.spans
        )

    @property
    def is_sans(self) -> bool:
        return bool(self.spans) and all(
            any(tok in span.font.lower() for tok in ("sans", "helv", "hebo", "arial"))
            for span in self.spans
        )


@dataclass(frozen=True)
class _ArticleAnchor:
    kicker: str | None
    headline: str
    standfirst: str | None
    x0: float
    y0: float
    start_y0: float | None = None

    @property
    def effective_start_y0(self) -> float:
        return self.start_y0 if self.start_y0 is not None else self.y0


def clean_text(text: str) -> str:
    """Normalize ligatures, non-breaking spaces, and soft hyphens."""
    return text.translate(_LIGATURE_TABLE)


def _decode_pua_ascii(text: str) -> str:
    """Decode Symbol/PUA-shifted Latin characters (U+F020..U+F07E) for ad detection."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0xF020 <= code <= 0xF07E:
            out.append(chr(code - 0xF000))
        else:
            out.append(ch)
    return "".join(out)


def _is_red_color(color_int: int) -> bool:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r >= 170 and g <= 70 and b <= 70


def _is_white_color(color_int: int) -> bool:
    r = (color_int >> 16) & 0xFF
    g = (color_int >> 8) & 0xFF
    b = color_int & 0xFF
    return r >= 240 and g >= 240 and b >= 240


def _is_supplement_section(section: str) -> bool:
    low = clean_text(section).strip().lower()
    return low.startswith("special report") or low.startswith("technology quarterly")


def _normalize_section_key(section: str) -> str:
    cleaned = clean_text(section).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned.startswith("briefing"):
        return "briefing"
    if cleaned.startswith("1843"):
        return "1843"
    if cleaned.startswith("special report"):
        return "special report"
    if cleaned.startswith("technology quarterly"):
        return "technology quarterly"
    return cleaned


def _sections_compatible(entry_section: str, page_section: str | None) -> bool:
    if not page_section:
        return True
    return _normalize_section_key(entry_section) == _normalize_section_key(page_section)


def _canonicalize_banner_section(raw: str) -> str:
    cleaned = re.sub(r"\s+", " ", clean_text(raw)).strip()
    low = cleaned.lower()
    if low.startswith("briefing"):
        return "Briefing"
    if low == "1843" or low.startswith("1843 "):
        return "1843"
    if low == "by invitation":
        return "By Invitation"
    if low == "obituary":
        return "Obituary"
    if low.startswith("special report"):
        return "Special report"
    if low.startswith("technology quarterly"):
        return "Technology quarterly"
    return cleaned


def dehyphenate_lines(lines: Sequence[str]) -> str:
    """Join wrapped lines, rejoining broken hyphenated words while preserving compounds."""
    result = ""
    for raw in lines:
        line = re.sub(r"\s+", " ", clean_text(raw)).strip()
        if not line:
            continue
        if not result:
            result = line
            continue

        if (
            len(result) >= 2
            and result.endswith("-")
            and result[-2].isalpha()
            and not result.endswith("--")
        ):
            if line[0].islower():
                result = result[:-1] + line
            else:
                result = result + line
        else:
            result = f"{result} {line}"
    return result


def _extract_page_lines(page: pymupdf.Page) -> list[_LineInfo]:
    lines: list[_LineInfo] = []
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            spans: list[_SpanInfo] = []
            raw_parts: list[str] = []
            for span in line.get("spans", []):
                raw_text = span.get("text", "")
                raw_parts.append(raw_text)
                if raw_text.strip():
                    spans.append(
                        _SpanInfo(
                            text=clean_text(raw_text),
                            font=str(span.get("font", "")),
                            size=float(span.get("size", 0.0)),
                            color=int(span.get("color", 0)),
                        )
                    )
            if not spans:
                continue
            combined = clean_text("".join(raw_parts)).strip()
            if not combined:
                continue
            lx0, ly0, lx1, ly1 = line["bbox"]
            sizes = [s.size for s in spans]
            lines.append(
                _LineInfo(
                    x0=float(lx0),
                    y0=float(ly0),
                    x1=float(lx1),
                    y1=float(ly1),
                    text=combined,
                    max_size=max(sizes),
                    min_size=min(sizes),
                    spans=tuple(spans),
                )
            )
    return lines


def _extract_header_info(
    lines: Sequence[_LineInfo],
    *,
    page_width: float,
    page_height: float,
    pdf_page: int,
) -> PageClassification:
    header_y_limit = page_height * 0.055
    banner_y_limit = page_height * 0.095

    header_lines = sorted(
        (ln for ln in lines if ln.y0 < header_y_limit and 5.0 <= ln.max_size <= 11.5),
        key=lambda ln: (round(ln.y0, 1), ln.x0),
    )

    header_joined = " ".join(ln.text for ln in header_lines)
    has_editorial_header = bool(EDITORIAL_HEADER_DATE_RE.search(header_joined))

    # Fallback check up to 8% height in case a PDF places the running header slightly lower
    if not has_editorial_header:
        wider_header = sorted(
            (ln for ln in lines if ln.y0 < page_height * 0.08 and 5.0 <= ln.max_size <= 11.5),
            key=lambda ln: (round(ln.y0, 1), ln.x0),
        )
        wider_joined = " ".join(ln.text for ln in wider_header)
        if EDITORIAL_HEADER_DATE_RE.search(wider_joined):
            has_editorial_header = True
            header_lines = wider_header
            header_joined = wider_joined

    # Check explicit ad / advertorial banners (including PUA-encoded text)
    top_text_decoded = _decode_pua_ascii(
        " ".join(ln.text for ln in lines if ln.y0 < page_height * 0.14)
    ).upper()
    full_text_decoded = _decode_pua_ascii(" ".join(ln.text for ln in lines)).upper()

    explicit_ad_supp = "SPECIAL ADVERTISEMENT SUPPLEMENT" in top_text_decoded or (
        "SPECIAL ADVERTISEMENT SUPPLEMENT" in full_text_decoded[:1500]
    )
    explicit_non_editorial = explicit_ad_supp or any(
        kw in top_text_decoded for kw in _AD_KEYWORDS
    )
    if not explicit_non_editorial and not has_editorial_header:
        for ln in header_lines:
            decoded_hdr = _decode_pua_ascii(ln.text).strip().upper()
            if decoded_hdr in _STANDALONE_NON_EDITORIAL_HEADERS:
                explicit_non_editorial = True
                break

    printed_page: int | None = None
    section_header: str | None = None

    if has_editorial_header:
        for ln in header_lines:
            txt = ln.text.strip()
            if txt.isdigit() and 1 <= int(txt) <= 999:
                printed_page = int(txt)
                continue
            # Remove the "The Economist <Date>" portion from combined running header lines
            remainder = EDITORIAL_HEADER_DATE_RE.sub("", txt).strip()
            if not remainder:
                continue
            # Leading or trailing page number combined on one line (e.g. "10 Leaders" or "Asia 27")
            m_lead = re.match(r"^(\d{1,3})\s+(.+)$", remainder)
            m_trail = re.match(r"^(.+?)\s+(\d{1,3})$", remainder)
            m_glued_trail = re.match(r"^([A-Za-z &’'\-]+?)(\d{1,3})$", remainder)
            if m_lead and not remainder.startswith("1843"):
                if printed_page is None:
                    printed_page = int(m_lead.group(1))
                remainder = m_lead.group(2).strip()
            elif m_trail and not remainder.endswith("1843"):
                if printed_page is None:
                    printed_page = int(m_trail.group(2))
                remainder = m_trail.group(1).strip()
            elif m_glued_trail:
                if printed_page is None:
                    printed_page = int(m_glued_trail.group(2))
                remainder = m_glued_trail.group(1).strip()
            elif remainder.isdigit():
                if printed_page is None:
                    printed_page = int(remainder)
                remainder = ""
            if remainder and section_header is None:
                section_header = _canonicalize_banner_section(remainder)

    # Check if this is a Contents page (pages 1..12 with editorial header + standalone Contents heading)
    is_contents_page = False
    if has_editorial_header and pdf_page <= 12:
        for ln in lines:
            if (
                ln.y0 < page_height * 0.12
                and ln.max_size >= 13.0
                and ln.text.strip().lower() == "contents"
            ):
                is_contents_page = True
                break

    # On section opener pages, section banner sits just below running header (y ~ 46-55, size ~ 18)
    if has_editorial_header and not is_contents_page and section_header is None:
        banner_candidates = sorted(
            (
                ln
                for ln in lines
                if header_y_limit <= ln.y0 <= banner_y_limit and ln.max_size >= 15.0
            ),
            key=lambda ln: (round(ln.y0, 1), ln.x0),
        )
        for ln in banner_candidates:
            txt = ln.text.strip()
            if txt.lower() == "contents":
                continue
            # Section opener banners are either sans-serif (e.g. "United States", "Briefing ..."),
            # white text on colored bar, "1843", or "BY INVITATION" / "OBITUARY".
            if (
                ln.is_sans
                or ln.is_white
                or txt == "1843"
                or txt.upper() in {"BY INVITATION", "OBITUARY"}
            ):
                section_header = _canonicalize_banner_section(txt)
                break

    is_ad_or_advertorial = (not has_editorial_header) or explicit_ad_supp
    is_supplement = (
        has_editorial_header
        and not is_ad_or_advertorial
        and section_header is not None
        and _is_supplement_section(section_header)
    )

    has_continuation_in = False
    has_continuation_out = False
    has_end_marker = False
    if has_editorial_header and not is_ad_or_advertorial and not is_contents_page:
        for ln in lines:
            if ln.x0 < page_width * 0.18 and ("\u25b8" in ln.text or "\u25b6" in ln.text):
                has_continuation_in = True
            if "\u23e9" in ln.text:
                has_continuation_out = True
            if "\u25a0" in ln.text:
                has_end_marker = True

    return PageClassification(
        pdf_page=pdf_page,
        printed_page=printed_page,
        has_editorial_header=has_editorial_header,
        is_ad_or_advertorial=is_ad_or_advertorial,
        is_contents_page=is_contents_page,
        is_supplement=is_supplement,
        section_header=section_header,
        has_continuation_in=has_continuation_in,
        has_continuation_out=has_continuation_out,
        has_end_marker=has_end_marker,
    )


def classify_pages(doc: pymupdf.Document) -> list[PageClassification]:
    """Classify every page in a PDF document as editorial, Contents, supplement, or ad."""
    results: list[PageClassification] = []
    for idx in range(len(doc)):
        page = doc[idx]
        lines = _extract_page_lines(page)
        results.append(
            _extract_header_info(
                lines,
                page_width=float(page.rect.width),
                page_height=float(page.rect.height),
                pdf_page=idx + 1,
            )
        )
    return results


def _cluster_lines_into_columns(
    lines: Sequence[_LineInfo],
    *,
    page_width: float,
) -> list[list[_LineInfo]]:
    """Group TOC lines into left-to-right vertical columns based on x0 gaps."""
    if not lines:
        return []
    by_x = sorted(lines, key=lambda ln: ln.x0)
    gap_threshold = page_width * 0.14
    columns: list[list[_LineInfo]] = [[by_x[0]]]
    col_anchor_x = by_x[0].x0

    for ln in by_x[1:]:
        if ln.x0 - col_anchor_x > gap_threshold:
            columns.append([ln])
            col_anchor_x = ln.x0
        else:
            columns[-1].append(ln)

    for col in columns:
        col.sort(key=lambda ln: (round(ln.y0, 1), ln.x0))
    return columns


def _is_toc_section_heading(line: _LineInfo) -> bool:
    txt = line.text.strip()
    if not txt or len(txt) < 3:
        return False
    low = txt.lower()
    if low in {"contents", "on the cover", "contents continues overleaf", "subscription service"}:
        return False
    if low.startswith(("volume ", "→", "-> ", "\u23e9", "download ")):
        return False
    if txt[0].isdigit() and not txt.startswith("1843"):
        return False
    return line.has_red and 7.0 <= line.max_size <= 13.0


def parse_contents_pages(
    doc: pymupdf.Document,
    contents_pages: Sequence[int],
) -> list[TocEntry]:
    """Deterministically parse section-grouped TOC entries from Contents pages."""
    entries: list[TocEntry] = []

    for pno in contents_pages:
        if pno < 1 or pno > len(doc):
            continue
        page = doc[pno - 1]
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
        all_lines = _extract_page_lines(page)

        # Locate "On the cover" column boundary (left promo box on Contents page 1)
        cover_x_cutoff = -1.0
        for ln in all_lines:
            if ln.text.strip().lower() == "on the cover":
                cover_x_cutoff = max(cover_x_cutoff, ln.x0 + page_w * 0.23)

        # Locate masthead / copyright boundary (bottom boilerplate on Contents page 2)
        masthead_y_cutoff = page_h
        for ln in all_lines:
            low = ln.text.strip().lower()
            if ln.y0 > page_h * 0.65 and (
                low.startswith("volume ")
                or low.startswith("subscription service")
                or low.startswith("published since")
                or low.startswith("©")
            ):
                masthead_y_cutoff = min(masthead_y_cutoff, ln.y0 - 4.0)

        # Filter to TOC body lines
        candidate_lines: list[_LineInfo] = []
        for ln in all_lines:
            if ln.y0 < page_h * 0.08:
                continue
            if ln.y0 >= masthead_y_cutoff:
                continue
            if ln.max_size < 7.0:
                continue
            if cover_x_cutoff > 0 and ln.x0 < cover_x_cutoff:
                continue
            low = ln.text.strip().lower()
            if (
                "contents continues overleaf" in low
                or low.startswith(("→", "->", "\u23e9", "download "))
                or low == "c002"
            ):
                continue
            candidate_lines.append(ln)

        columns = _cluster_lines_into_columns(candidate_lines, page_width=page_w)

        for col in columns:
            current_section: str | None = None
            current_entry: TocEntry | None = None
            last_entry_y: float | None = None

            for ln in col:
                txt = re.sub(r"\s+", " ", ln.text).strip()
                if not txt:
                    continue

                if _is_toc_section_heading(ln):
                    current_section = txt
                    current_entry = None
                    last_entry_y = None
                    continue

                m_start = _TOC_ENTRY_START_RE.match(txt)
                if m_start and current_section is not None:
                    pnum = int(m_start.group(1))
                    label = m_start.group(2).strip()
                    if 1 <= pnum <= 999 and label:
                        entry = TocEntry(
                            section=current_section,
                            toc_label=label,
                            printed_start_page=pnum,
                            is_supplement=_is_supplement_section(current_section),
                        )
                        entries.append(entry)
                        current_entry = entry
                        last_entry_y = ln.y0
                    continue

                # Continuation line of previous TOC entry (within tight vertical line spacing).
                # Economist TOC wraps preserve compound hyphens (e.g. China-Japan, Personalised-pricing).
                if (
                    current_entry is not None
                    and last_entry_y is not None
                    and 0.0 < (ln.y0 - last_entry_y) <= 16.5
                    and not _TOC_PROMO_PAGE_REF_RE.search(txt)
                ):
                    if current_entry.toc_label.endswith("-"):
                        current_entry.toc_label = f"{current_entry.toc_label}{txt}"
                    else:
                        current_entry.toc_label = f"{current_entry.toc_label} {txt}"
                    last_entry_y = ln.y0
                else:
                    # Large vertical gap -> promo callout box; stop extending previous entry
                    current_entry = None
                    last_entry_y = None

    return entries


def _is_drop_cap(line: _LineInfo) -> bool:
    stripped = line.text.strip()
    return len(stripped) <= 2 and line.max_size >= 19.0


def _is_section_opener_banner(
    line: _LineInfo,
    *,
    section: str,
    page_height: float,
) -> bool:
    if line.y0 > page_height * 0.11:
        return False
    txt = line.text.strip()
    if txt.upper() in _KNOWN_COLUMN_KICKERS:
        return False
    if txt == "1843":
        return True
    if line.is_white and line.max_size >= 14.0:
        return True
    if line.is_sans and line.max_size >= 14.0:
        if _sections_compatible(section, txt):
            return True
    return False


def _x_overlaps_or_aligned(a: _LineInfo, b: _LineInfo, tol: float = 35.0) -> bool:
    if abs(a.x0 - b.x0) <= tol:
        return True
    # Centered multi-line headlines share similar horizontal midpoint
    mid_a = (a.x0 + a.x1) / 2.0
    mid_b = (b.x0 + b.x1) / 2.0
    if abs(mid_a - mid_b) <= tol:
        return True
    overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
    return overlap > 10.0


def _extract_page_anchors(
    page: pymupdf.Page,
    *,
    section: str,
) -> list[_ArticleAnchor]:
    """Extract display headline anchors (kicker, headline, standfirst) from a page."""
    lines = _extract_page_lines(page)
    page_h = float(page.rect.height)
    header_y_limit = page_h * 0.055

    # Exclude running header, tiny artifacts, and section opener banners
    body_lines = [
        ln
        for ln in lines
        if not (ln.y0 < header_y_limit and ln.max_size <= 11.5)
        and ln.max_size >= 4.0
        and not _is_section_opener_banner(ln, section=section, page_height=page_h)
    ]

    display_lines = sorted(
        (ln for ln in body_lines if ln.max_size >= 14.0 and not _is_drop_cap(ln)),
        key=lambda ln: (round(ln.y0, 1), ln.x0),
    )

    consumed: set[int] = set()
    anchors: list[_ArticleAnchor] = []

    # 1. Detect named-column / By Invitation / Obituary pairs (ALL-CAPS display kicker + display headline)
    for idx, ln in enumerate(display_lines):
        if idx in consumed:
            continue
        upper_txt = re.sub(r"\s+", " ", ln.text).strip().upper()
        if upper_txt in _KNOWN_COLUMN_KICKERS:
            # Find immediately following headline lines below this column banner
            headline_parts: list[_LineInfo] = []
            prev = ln
            for j in range(idx + 1, len(display_lines)):
                if j in consumed:
                    continue
                cand = display_lines[j]
                dy = cand.y0 - prev.y0
                if 8.0 <= dy <= 34.0 and _x_overlaps_or_aligned(prev, cand, tol=80.0):
                    if not headline_parts or abs(cand.max_size - headline_parts[0].max_size) <= 2.5:
                        headline_parts.append(cand)
                        consumed.add(j)
                        prev = cand
                elif dy > 45.0:
                    break
            if headline_parts:
                consumed.add(idx)
                headline_text = dehyphenate_lines([p.text for p in headline_parts])
                standfirst = _find_standfirst(body_lines, headline_parts[-1])
                anchors.append(
                    _ArticleAnchor(
                        kicker=upper_txt,
                        headline=headline_text,
                        standfirst=standfirst,
                        x0=min(ln.x0, headline_parts[0].x0),
                        y0=ln.y0,
                        start_y0=ln.y0,
                    )
                )

    # 2. Group remaining display lines into multi-line headlines
    for idx, ln in enumerate(display_lines):
        if idx in consumed:
            continue
        group = [ln]
        consumed.add(idx)
        prev = ln
        for j in range(idx + 1, len(display_lines)):
            if j in consumed:
                continue
            cand = display_lines[j]
            dy = cand.y0 - prev.y0
            if (
                0.0 < dy <= prev.max_size * 1.45
                and abs(cand.max_size - ln.max_size) <= 2.5
                and _x_overlaps_or_aligned(prev, cand, tol=50.0)
            ):
                group.append(cand)
                consumed.add(j)
                prev = cand

        headline_text = dehyphenate_lines([g.text for g in group])
        if not headline_text:
            continue

        kicker_line = _find_kicker_line(body_lines, group[0])
        kicker = kicker_line.text.strip() if kicker_line is not None else None
        start_y0 = kicker_line.y0 if kicker_line is not None else group[0].y0
        standfirst = _find_standfirst(body_lines, group[-1])
        anchors.append(
            _ArticleAnchor(
                kicker=kicker,
                headline=headline_text,
                standfirst=standfirst,
                x0=min(g.x0 for g in group),
                y0=group[0].y0,
                start_y0=start_y0,
            )
        )

    anchors.sort(key=lambda a: (round(a.x0 / 120.0), round(a.y0, 1)))
    return anchors


def _find_kicker_line(lines: Sequence[_LineInfo], headline_first: _LineInfo) -> _LineInfo | None:
    best: _LineInfo | None = None
    best_dist = 999.0
    for ln in lines:
        if ln.max_size > 11.5 or ln.max_size < 7.5:
            continue
        dy = headline_first.y0 - ln.y0
        if 4.0 <= dy <= 28.0 and _x_overlaps_or_aligned(ln, headline_first, tol=60.0):
            # Prefer red kickers or sans-serif kickers directly above the headline
            if ln.has_red or ln.is_sans:
                if dy < best_dist:
                    best = ln
                    best_dist = dy
    return best


def _find_kicker(lines: Sequence[_LineInfo], headline_first: _LineInfo) -> str | None:
    best = _find_kicker_line(lines, headline_first)
    return best.text.strip() if best is not None else None


def _find_standfirst(lines: Sequence[_LineInfo], headline_last: _LineInfo) -> str | None:
    standfirst_lines: list[_LineInfo] = []
    # Find lines just below the headline before normal body text / drop cap
    candidates = sorted(
        (
            ln
            for ln in lines
            if 10.0 <= (ln.y0 - headline_last.y0) <= 68.0
            and 8.0 <= ln.max_size <= 11.5
            and not ln.has_red
            and _x_overlaps_or_aligned(ln, headline_last, tol=70.0)
        ),
        key=lambda ln: (round(ln.y0, 1), ln.x0),
    )
    for ln in candidates:
        is_deck_font = any(
            ("semibold" in f.lower() or "bold" in f.lower() or "ital" in f.lower())
            for f in ln.font_names
        )
        if not is_deck_font:
            continue
        if not standfirst_lines:
            standfirst_lines.append(ln)
        elif 0.0 < (ln.y0 - standfirst_lines[-1].y0) <= 16.0:
            standfirst_lines.append(ln)
        else:
            break
    if not standfirst_lines:
        return None
    return dehyphenate_lines([ln.text for ln in standfirst_lines])


def _tokenize_for_matching(text: str) -> set[str]:
    normalized = clean_text(text).lower()
    return {tok for tok in _WORD_TOKEN_RE.findall(normalized) if tok not in _STOPWORDS}


def _match_entries_to_anchors(
    entries: Sequence[TocEntry],
    anchors: Sequence[_ArticleAnchor],
) -> list[_ArticleAnchor | None]:
    """Match TOC entries starting on the same page to detected headline anchors."""
    k = len(entries)
    m = len(anchors)
    if m == 0:
        return [None] * k
    if k == 1 and m == 1:
        return [anchors[0]]

    def pair_score(entry_idx: int, anchor_idx: int) -> float:
        entry = entries[entry_idx]
        anchor = anchors[anchor_idx]
        entry_tokens = _tokenize_for_matching(entry.toc_label)
        anchor_text = " ".join(
            part for part in (anchor.kicker, anchor.headline, anchor.standfirst) if part
        )
        anchor_tokens = _tokenize_for_matching(anchor_text)
        overlap = len(entry_tokens & anchor_tokens)
        score = float(overlap * 3)
        if entry_tokens and anchor_tokens:
            score += overlap / max(len(entry_tokens), 1)
        # Column-name exact prefix bonus (e.g. "Chaguan ...", "Well Informed ...")
        if anchor.kicker and entry.toc_label.lower().startswith(anchor.kicker.lower()):
            score += 5.0
        # Slight reading-order tiebreaker
        score -= abs(entry_idx - anchor_idx) * 0.05
        return score

    if k <= 6 and m <= 6:
        best_assignment: list[_ArticleAnchor | None] = [None] * k
        best_total = -1e9
        if m >= k:
            for perm in permutations(range(m), k):
                total = sum(pair_score(i, perm[i]) for i in range(k))
                if total > best_total:
                    best_total = total
                    best_assignment = [anchors[perm[i]] for i in range(k)]
        else:
            for perm in permutations(range(k), m):
                total = sum(pair_score(perm[j], j) for j in range(m))
                if total > best_total:
                    best_total = total
                    assignment: list[_ArticleAnchor | None] = [None] * k
                    for j in range(m):
                        assignment[perm[j]] = anchors[j]
                    best_assignment = assignment
        return best_assignment

    # Greedy fallback for unusually crowded pages
    used: set[int] = set()
    result: list[_ArticleAnchor | None] = [None] * k
    scored_pairs = sorted(
        ((pair_score(i, j), i, j) for i in range(k) for j in range(m)),
        reverse=True,
    )
    assigned_entries: set[int] = set()
    for _, i, j in scored_pairs:
        if i in assigned_entries or j in used:
            continue
        result[i] = anchors[j]
        assigned_entries.add(i)
        used.add(j)
    return result


def _deduplicate_small_graphic_lines(lines: Sequence[_LineInfo]) -> list[_LineInfo]:
    """Collapse overlapping small vector-map/chart halo text duplicates (<= 7.5pt)."""
    normal_lines: list[_LineInfo] = []
    small_lines: list[_LineInfo] = []
    for ln in lines:
        if ln.max_size <= 7.5:
            small_lines.append(ln)
        else:
            normal_lines.append(ln)

    if len(small_lines) <= 1:
        return list(lines)

    # Prefer non-white, longer labels over white stroke halos and partial-character fragments
    ordered_small = sorted(
        small_lines,
        key=lambda ln: (ln.is_white, -len(ln.text), round(ln.y0, 1), round(ln.x0, 1)),
    )
    buckets: dict[int, list[_LineInfo]] = {}
    kept_small: list[_LineInfo] = []

    for cand in ordered_small:
        y_key = int(cand.y0 // 4.0)
        overlaps = False
        for probe in (y_key - 1, y_key, y_key + 1):
            for existing in buckets.get(probe, ()):
                if (
                    abs(cand.y0 - existing.y0) <= 3.5
                    and cand.x0 <= existing.x1 + 2.0
                    and cand.x1 >= existing.x0 - 2.0
                ):
                    overlaps = True
                    break
            if overlaps:
                break
        if not overlaps:
            kept_small.append(cand)
            buckets.setdefault(y_key, []).append(cand)

    return normal_lines + kept_small


def _detect_column_starts(
    kept_lines: Sequence[_LineInfo],
    *,
    page_w: float,
) -> list[float]:
    """Detect editorial column x0 anchors robustly without chart-label pollution."""
    wide_body = [
        ln
        for ln in kept_lines
        if 7.5 <= ln.max_size <= 10.5
        and not ln.has_red
        and (ln.x1 - ln.x0) >= page_w * 0.12
    ]
    if len(wide_body) >= 6:
        clusters: list[list[float]] = []
        for x in sorted(ln.x0 for ln in wide_body):
            if not clusters or x - clusters[-1][0] > 12.0:
                clusters.append([x])
            else:
                clusters[-1].append(x)

        min_col_gap = page_w * 0.20
        ranked = sorted(clusters, key=lambda c: (-len(c), c[0]))
        accepted: list[float] = []
        for cluster in ranked:
            if accepted and len(cluster) < 2:
                continue
            rep_x = cluster[len(cluster) // 2]
            if all(abs(rep_x - existing) >= min_col_gap for existing in accepted):
                accepted.append(rep_x)
                if len(accepted) >= 3:
                    break
        if accepted:
            accepted.sort()
            return accepted

    body_x0s = [ln.x0 for ln in kept_lines if 7.5 <= ln.max_size <= 10.5]
    col_starts: list[float] = []
    for x in sorted(body_x0s):
        if not col_starts or x - col_starts[-1] > page_w * 0.22:
            col_starts.append(x)
    return col_starts or [0.0]


def _is_band_spanning_opener(
    ln: _LineInfo,
    *,
    col_starts: Sequence[float],
    page_w: float,
) -> bool:
    """Return True if a top-of-band line spans/centers across columns rather than sitting in one column."""
    if len(col_starts) <= 1:
        return True
    width_frac = (ln.x1 - ln.x0) / page_w if page_w > 0 else 0.0
    if width_frac > 0.50:
        return True
    # Straddles the boundary between column 0 and column 1
    if ln.x0 < col_starts[1] - 10.0 and ln.x1 > col_starts[1] + 10.0:
        return True
    # Horizontally centered over the page (e.g. SCHUMPETER / Leaders kicker & standfirst)
    mid_x = (ln.x0 + ln.x1) / 2.0
    if abs(mid_x - page_w / 2.0) <= 55.0:
        flush_left_in_col = any(abs(ln.x0 - cx) <= 12.0 for cx in col_starts)
        if not flush_left_in_col:
            return True
    return False


def _order_page_lines(page: pymupdf.Page) -> list[tuple[_LineInfo, str]]:
    """Extract and order editorial page lines in natural reading order without headline teleportation."""
    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    header_y_limit = page_h * 0.055
    all_lines = _deduplicate_small_graphic_lines(_extract_page_lines(page))

    # Detect "ALSO IN THIS SECTION" promo box bounding zone to exclude it from body text
    also_box: tuple[float, float, float] | None = None
    for ln in all_lines:
        if "also in this section" in ln.text.lower():
            also_box = (ln.x0 - 15.0, ln.x0 + 170.0, ln.y0 - 2.0)
            break

    kept_lines: list[_LineInfo] = []
    drop_caps: list[_LineInfo] = []
    for ln in all_lines:
        if ln.y0 < header_y_limit and ln.max_size <= 11.5:
            continue
        if ln.max_size <= 2.5 or ln.text.strip().lower() == "c002":
            continue
        if also_box is not None:
            ax0, ax1, ay0 = also_box
            if ax0 <= ln.x0 <= ax1 and ln.y0 >= ay0:
                continue
        if _is_drop_cap(ln):
            drop_caps.append(ln)
            continue
        cleaned_line = (
            ln.text.replace("\u25b8", "").replace("\u23e9", "").replace("\u25a0", "").strip()
        )
        if not cleaned_line:
            continue
        kept_lines.append(ln)

    if not kept_lines:
        return []

    col_starts = _detect_column_starts(kept_lines, page_w=page_w)

    # Reattach drop caps onto their adjacent body line text
    line_text_map: dict[int, str] = {}
    for idx, ln in enumerate(kept_lines):
        txt = (
            ln.text.replace("\u25b8", "").replace("\u23e9", "").replace("\u25a0", "").strip()
        )
        line_text_map[idx] = txt

    for dc in drop_caps:
        dc_txt = dc.text.strip()
        best_idx: int | None = None
        best_score = 999.0
        for idx, ln in enumerate(kept_lines):
            if ln.max_size > 12.0:
                continue
            gap_x = ln.x0 - dc.x1
            dy = abs(ln.y0 - dc.y0)
            if ln.x0 >= dc.x0 and -2.0 <= gap_x <= 14.0 and dy <= 16.0:
                score = abs(gap_x) + dy
                if score < best_score:
                    best_score = score
                    best_idx = idx
        if best_idx is not None:
            line_text_map[best_idx] = dc_txt + line_text_map[best_idx]

    # Detect mid-page horizontal split bands (e.g. stacked 2-column Leaders pages)
    body_ys = [
        ln.y0
        for ln in kept_lines
        if 7.5 <= ln.max_size <= 10.5 and not ln.has_red and (ln.x1 - ln.x0) >= page_w * 0.12
    ]
    split_ys: list[float] = []
    if len(col_starts) >= 2 and body_ys:
        divider_candidates = sorted(
            (
                ln
                for ln in kept_lines
                if ln.max_size >= 16.0
                and ln.y0 > page_h * 0.20
                and ln.x0 < col_starts[1] - 10.0
                and ln.x1 > col_starts[1] + 10.0
                and any(by < ln.y0 - 25.0 for by in body_ys)
            ),
            key=lambda ln: (round(ln.y0, 1), ln.x0),
        )
        for cand in divider_candidates:
            split_y = cand.y0 - 22.0
            if not split_ys or split_y - split_ys[-1] > 55.0:
                split_ys.append(split_y)

    band_bounds: list[tuple[float, float]] = []
    prev_y = -1.0
    for sy in split_ys:
        band_bounds.append((prev_y, sy))
        prev_y = sy
    band_bounds.append((prev_y, page_h + 100.0))

    ordered_pairs: list[tuple[_LineInfo, str]] = []
    for y_low, y_high in band_bounds:
        band_indices = [
            idx
            for idx, ln in enumerate(kept_lines)
            if y_low <= ln.y0 < y_high and line_text_map[idx]
        ]
        if not band_indices:
            continue

        band_body_ys = [
            kept_lines[idx].y0
            for idx in band_indices
            if 7.5 <= kept_lines[idx].max_size <= 10.5
            and not kept_lines[idx].has_red
            and (kept_lines[idx].x1 - kept_lines[idx].x0) >= page_w * 0.12
            and any(abs(kept_lines[idx].x0 - cx) <= 18.0 for cx in col_starts)
        ]
        if not band_body_ys:
            band_body_ys = [
                kept_lines[idx].y0
                for idx in band_indices
                if 7.5 <= kept_lines[idx].max_size <= 10.5
                and not kept_lines[idx].has_red
                and any(abs(kept_lines[idx].x0 - cx) <= 18.0 for cx in col_starts)
            ]
        min_body_y = min(band_body_ys) if band_body_ys else None

        band_top: list[tuple[float, float, _LineInfo, str]] = []
        column_buckets: list[list[tuple[float, float, _LineInfo, str]]] = [
            [] for _ in col_starts
        ]

        for idx in band_indices:
            ln = kept_lines[idx]
            txt = line_text_map[idx]
            is_strictly_above_body = min_body_y is not None and ln.y1 <= min_body_y + 2.0
            if is_strictly_above_body and _is_band_spanning_opener(
                ln,
                col_starts=col_starts,
                page_w=page_w,
            ):
                band_top.append((ln.y0, ln.x0, ln, txt))
            else:
                col_idx = min(
                    range(len(col_starts)),
                    key=lambda c: abs(ln.x0 - col_starts[c]),
                )
                column_buckets[col_idx].append((ln.y0, ln.x0, ln, txt))

        band_top.sort(key=lambda item: (round(item[0], 1), item[1]))
        ordered_pairs.extend((item[2], item[3]) for item in band_top)
        for bucket in column_buckets:
            bucket.sort(key=lambda item: (round(item[0], 1), item[1]))
            ordered_pairs.extend((item[2], item[3]) for item in bucket)

    return ordered_pairs


def _locate_anchor_line_index(
    ordered_lines: Sequence[tuple[_LineInfo, str]],
    anchor: _ArticleAnchor,
) -> int | None:
    """Locate the starting index of an article anchor (including its kicker) in ordered lines."""
    if not ordered_lines:
        return None

    hl_idx: int | None = None
    best_dist = 999.0
    for idx, (ln, _txt) in enumerate(ordered_lines):
        if ln.max_size < 13.5:
            continue
        dy = abs(ln.y0 - anchor.y0)
        dx = abs(ln.x0 - anchor.x0)
        if dy <= 5.0 and dx <= 30.0:
            dist = dy + dx * 0.25
            if dist < best_dist:
                best_dist = dist
                hl_idx = idx

    if hl_idx is None:
        hl_tokens = _tokenize_for_matching(anchor.headline)
        if hl_tokens:
            for idx, (ln, txt) in enumerate(ordered_lines):
                if ln.max_size < 13.5:
                    continue
                if hl_tokens & _tokenize_for_matching(txt):
                    hl_idx = idx
                    break

    if hl_idx is None:
        return None

    start_idx = hl_idx
    if anchor.kicker:
        kicker_norm = clean_text(anchor.kicker).strip().lower()
        for back in range(1, 3):
            probe = hl_idx - back
            if probe < 0:
                break
            pln, ptxt = ordered_lines[probe]
            if abs(pln.y0 - anchor.effective_start_y0) <= 5.0 or (
                kicker_norm and kicker_norm == clean_text(ptxt).strip().lower()
            ):
                start_idx = probe
                break
    return start_idx


def _extract_clean_pages_text(
    doc: pymupdf.Document,
    pdf_pages: Sequence[int],
) -> str:
    """Extract clean, column-ordered, de-hyphenated text across editorial PDF pages."""
    page_texts: list[str] = []
    for pno in pdf_pages:
        ordered = _order_page_lines(doc[pno - 1])
        page_text = dehyphenate_lines([txt for _, txt in ordered])
        if page_text:
            page_texts.append(page_text)
    return "\n\n".join(page_texts)


def _extract_article_body_text(
    doc: pymupdf.Document,
    pdf_pages: Sequence[int],
    *,
    target_anchor: _ArticleAnchor | None,
    page_matched_anchors: dict[int, list[_ArticleAnchor]],
    ordered_cache: dict[int, list[tuple[_LineInfo, str]]],
) -> str:
    """Extract target article body text bounded by matched anchors on shared pages.

    Falls back safely to full reading-order page text whenever anchor boundaries
    cannot be located reliably or would clip a real article down to suspiciously
    few words.
    """
    if not pdf_pages:
        return ""

    def _get_ordered(pno: int) -> list[tuple[_LineInfo, str]]:
        cached = ordered_cache.get(pno)
        if cached is None:
            cached = _order_page_lines(doc[pno - 1])
            ordered_cache[pno] = cached
        return cached

    def _full_text() -> str:
        parts = []
        for pno in pdf_pages:
            txt = dehyphenate_lines([t for _, t in _get_ordered(pno)])
            if txt:
                parts.append(txt)
        return "\n\n".join(parts)

    if target_anchor is None:
        return _full_text()

    pdf_start = pdf_pages[0]
    pdf_end = pdf_pages[-1]
    sliced_page_texts: list[str] = []

    for pno in pdf_pages:
        ordered = _get_ordered(pno)
        if not ordered:
            continue

        page_anchors = page_matched_anchors.get(pno, [])
        located: list[tuple[int, _ArticleAnchor]] = []
        for anc in page_anchors:
            pos = _locate_anchor_line_index(ordered, anc)
            if pos is not None:
                located.append((pos, anc))
        located.sort(key=lambda item: item[0])

        if pno == pdf_start:
            my_pos: int | None = None
            for pos, anc in located:
                if anc == target_anchor:
                    my_pos = pos
                    break
            if my_pos is None:
                my_pos = _locate_anchor_line_index(ordered, target_anchor)
            if my_pos is None:
                return _full_text()

            next_positions = [pos for pos, anc in located if pos > my_pos and anc != target_anchor]
            slice_end = min(next_positions) if next_positions else len(ordered)
            segment = ordered[my_pos:slice_end]
        elif pno == pdf_end:
            # Final continuation page: target article runs from start of page until first new article
            slice_end = located[0][0] if located else len(ordered)
            segment = ordered[:slice_end]
        else:
            segment = ordered

        seg_text = dehyphenate_lines([t for _, t in segment])
        if seg_text:
            sliced_page_texts.append(seg_text)

    sliced_text = "\n\n".join(sliced_page_texts)
    if not sliced_text.strip():
        return _full_text()

    full_text = _full_text()
    full_words = len(full_text.split())
    sliced_words = len(sliced_text.split())
    # Guard against clipping failure on dense real magazine pages while keeping short synthetic tests intact
    if full_words >= 120 and sliced_words < 40:
        return full_text
    return sliced_text


def _resolve_article_pdf_pages(
    *,
    entry: TocEntry,
    start_pdf: int,
    next_start_pdf: int | None,
    pages: Sequence[PageClassification],
) -> list[int]:
    """Walk forward from start_pdf to resolve ad-safe editorial PDF pages for one article."""
    if next_start_pdf is not None and next_start_pdf == start_pdf:
        return [start_pdf]

    total_pages = len(pages)
    upper_pdf = next_start_pdf if next_start_pdf is not None else total_pages
    selected_pages = [start_pdf]
    cur = start_pdf

    while cur < upper_pdf:
        nxt = cur + 1
        pc_cur = pages[cur - 1]
        pc_nxt = pages[nxt - 1]

        if pc_nxt.is_ad_or_advertorial or not pc_nxt.has_editorial_header:
            # Stop immediately unless current page explicitly continues (⏩) over ad insert
            # into a same-section editorial page starting with ▸.
            if not pc_cur.has_continuation_out:
                break
            jump = nxt
            while jump <= upper_pdf and (
                pages[jump - 1].is_ad_or_advertorial
                or not pages[jump - 1].has_editorial_header
            ):
                jump += 1
            if jump > upper_pdf:
                break
            pc_jump = pages[jump - 1]
            if (
                pc_jump.is_supplement == entry.is_supplement
                and pc_jump.has_continuation_in
                and _sections_compatible(entry.section, pc_jump.section_header)
            ):
                selected_pages.append(jump)
                cur = jump
                if next_start_pdf is not None and jump == next_start_pdf:
                    break
                continue
            break

        if pc_nxt.is_supplement != entry.is_supplement:
            break

        if not _sections_compatible(entry.section, pc_nxt.section_header):
            break

        if next_start_pdf is not None and nxt == next_start_pdf:
            if pc_nxt.has_continuation_in or (
                pc_cur.has_continuation_out and not pc_cur.has_end_marker
            ):
                selected_pages.append(nxt)
            break

        selected_pages.append(nxt)
        cur = nxt

    return selected_pages


def parse_issue(
    pdf_path: Path | str,
    *,
    sections_config: SectionsConfig | None = None,
    discovered: DiscoveredIssue | None = None,
    toc_override: Sequence[TocEntry] | None = None,
) -> ParsedIssue:
    """Parse one weekly Economist PDF into classified pages and sliced editorial articles."""
    sections = sections_config or SectionsConfig()
    issue_meta = discovered or discover_issue(pdf_path)

    doc = pymupdf.open(issue_meta.path)
    try:
        pages = classify_pages(doc)
        contents_pages = [pc.pdf_page for pc in pages if pc.is_contents_page]
        warnings: list[str] = []

        if toc_override is not None:
            raw_toc_entries = list(toc_override)
            needs_fallback = False
        else:
            raw_toc_entries = parse_contents_pages(doc, contents_pages)
            needs_fallback = (
                not contents_pages
                or len(raw_toc_entries) < _TOC_MIN_ENTRIES_FOR_HEURISTIC
            )
            if not contents_pages:
                warnings.append("No printed Contents pages detected within pages 1..12.")
            elif len(raw_toc_entries) < _TOC_MIN_ENTRIES_FOR_HEURISTIC:
                warnings.append(
                    f"Heuristic Contents parser yielded only {len(raw_toc_entries)} entries "
                    f"(threshold {_TOC_MIN_ENTRIES_FOR_HEURISTIC}); LLM TOC fallback recommended."
                )

        # Build printed_page -> pdf_page maps (separate streams for main vs supplement)
        main_printed_to_pdf: dict[int, int] = {}
        supp_printed_to_pdf: dict[int, int] = {}
        for pc in pages:
            if not pc.has_editorial_header or pc.is_ad_or_advertorial or pc.printed_page is None:
                continue
            target_map = supp_printed_to_pdf if pc.is_supplement else main_printed_to_pdf
            target_map.setdefault(pc.printed_page, pc.pdf_page)

        # Resolve start_pdf_page for EVERY raw TOC entry (including excluded sections so
        # excluded sections still act as accurate upper-bound stop barriers!).
        resolved_starts: list[tuple[TocEntry, int | None]] = []
        for entry in raw_toc_entries:
            lookup = supp_printed_to_pdf if entry.is_supplement else main_printed_to_pdf
            start_pdf = lookup.get(entry.printed_start_page)
            if start_pdf is None and entry.is_supplement:
                # Fallback if a supplement didn't carry a separate header tag
                start_pdf = main_printed_to_pdf.get(entry.printed_start_page)
            if start_pdf is None:
                warnings.append(
                    f"Could not map TOC entry ({entry.section} p.{entry.printed_start_page}: "
                    f"'{entry.toc_label}') to an editorial PDF page."
                )
            resolved_starts.append((entry, start_pdf))

        # Group included entries by start_pdf_page so shared pages get matched together
        included_indices: list[int] = []
        excluded_toc_entries: list[TocEntry] = []
        for idx, (entry, start_pdf) in enumerate(resolved_starts):
            if not sections.is_included(entry.section):
                excluded_toc_entries.append(entry)
                continue
            if start_pdf is None:
                continue
            included_indices.append(idx)

        page_to_included: dict[int, list[int]] = {}
        for idx in included_indices:
            start_pdf = resolved_starts[idx][1]
            assert start_pdf is not None
            page_to_included.setdefault(start_pdf, []).append(idx)

        # Match real headlines/kickers/standfirsts per start_pdf_page
        matched_anchors: dict[int, _ArticleAnchor | None] = {}
        page_display_headlines: dict[int, list[str]] = {}
        page_matched_anchors: dict[int, list[_ArticleAnchor]] = {}
        for start_pdf, idx_list in page_to_included.items():
            page_entries = [resolved_starts[i][0] for i in idx_list]
            anchors = _extract_page_anchors(doc[start_pdf - 1], section=page_entries[0].section)
            page_display_headlines[start_pdf] = [a.headline for a in anchors if a.headline]
            matches = _match_entries_to_anchors(page_entries, anchors)
            matched_on_page: list[_ArticleAnchor] = []
            for idx, anchor in zip(idx_list, matches, strict=True):
                matched_anchors[idx] = anchor
                if anchor is not None:
                    matched_on_page.append(anchor)
            page_matched_anchors[start_pdf] = matched_on_page

        # Slice boundaries and build ExtractedArticle records
        articles: list[ExtractedArticle] = []
        per_page_counter: dict[tuple[bool, int], int] = {}
        ordered_page_cache: dict[int, list[tuple[_LineInfo, str]]] = {}

        for idx in included_indices:
            entry, start_pdf = resolved_starts[idx]
            assert start_pdf is not None

            # Find next entry's start_pdf in the same stream (main vs supplement)
            next_start_pdf: int | None = None
            for nxt_idx in range(idx + 1, len(resolved_starts)):
                nxt_entry, nxt_pdf = resolved_starts[nxt_idx]
                if nxt_pdf is None:
                    continue
                if nxt_entry.is_supplement != entry.is_supplement:
                    continue
                if nxt_pdf >= start_pdf:
                    next_start_pdf = nxt_pdf
                    break

            article_pdf_pages = _resolve_article_pdf_pages(
                entry=entry,
                start_pdf=start_pdf,
                next_start_pdf=next_start_pdf,
                pages=pages,
            )

            pdf_start = article_pdf_pages[0]
            pdf_end = article_pdf_pages[-1]
            printed_start = entry.printed_start_page
            printed_end = pages[pdf_end - 1].printed_page or printed_start
            if printed_end < printed_start:
                printed_end = printed_start

            counter_key = (entry.is_supplement, printed_start)
            per_page_counter[counter_key] = per_page_counter.get(counter_key, 0) + 1
            index_on_page = per_page_counter[counter_key]
            supp_prefix = "s" if entry.is_supplement else "p"
            article_id = f"{issue_meta.issue_date}_{supp_prefix}{printed_start:03d}_{index_on_page:02d}"

            anchor = matched_anchors.get(idx)
            headline = anchor.headline if anchor is not None else entry.toc_label
            kicker = anchor.kicker if anchor is not None else None
            standfirst = anchor.standfirst if anchor is not None else None

            body_text = _extract_article_body_text(
                doc,
                article_pdf_pages,
                target_anchor=anchor,
                page_matched_anchors=page_matched_anchors,
                ordered_cache=ordered_page_cache,
            )
            word_count = len(body_text.split())

            is_contiguous = article_pdf_pages == list(range(pdf_start, pdf_end + 1))
            record = ArticleRecord(
                article_id=article_id,
                section=entry.section,
                toc_label=entry.toc_label,
                kicker=kicker,
                headline=headline,
                standfirst=standfirst,
                is_supplement=entry.is_supplement,
                printed_page_start=printed_start,
                printed_page_end=printed_end,
                pdf_page_start=pdf_start,
                pdf_page_end=pdf_end,
                pdf_pages=None if is_contiguous else article_pdf_pages,
                word_count=word_count,
            )
            articles.append(
                ExtractedArticle(
                    record=record,
                    body_text=body_text,
                    shared_start_page=len(page_to_included[start_pdf]) > 1,
                    page_display_headlines=list(page_display_headlines.get(start_pdf, ())),
                )
            )

        return ParsedIssue(
            issue_date=issue_meta.issue_date,
            source_filename=issue_meta.filename,
            source_sha256=issue_meta.source_sha256,
            page_count=issue_meta.page_count,
            contents_pages=contents_pages,
            pages=pages,
            raw_toc_entries=raw_toc_entries,
            excluded_toc_entries=excluded_toc_entries,
            articles=articles,
            warnings=warnings,
            needs_toc_llm_fallback=needs_fallback,
        )
    finally:
        doc.close()
