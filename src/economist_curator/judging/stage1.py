"""Stage 1 high-recall text screening and Flash-tier multimodal TOC fallback."""

from __future__ import annotations

from collections.abc import Sequence

from google.genai import types
from pydantic import BaseModel, Field, field_validator
import pymupdf

from economist_curator.config import AppConfig
from economist_curator.judging.client import LLMCallResult, LLMClient
from economist_curator.judging.prompts import load_stage1_prompt
from economist_curator.models import ArticleRecord, Stage1LLMOutput, Stage1Result
from economist_curator.pdf.parser import ParsedIssue, TocEntry, _is_supplement_section

_TOC_FALLBACK_SYSTEM_PROMPT = """You are a precise print-magazine Table of Contents extractor for The Economist.
Given images of The Economist's printed Contents pages, extract every listed editorial article entry in printed reading order.

Rules:
- Ignore the "On the cover" promotional box and any subscription/masthead/copyright boilerplate.
- Ignore cross-reference promo blurbs that do not list a section article with a starting page number.
- Preserve the exact printed section name (e.g., "Leaders", "Asia", "China", "United States", "Finance & economics", "Science & technology", "Culture", "Graphic detail", "Obituary", "Special report", "Technology quarterly", "The world this week", "Letters", "Economic & financial indicators").
- Set `is_supplement = true` for entries belonging to a "Special report" or "Technology quarterly" insert; otherwise `false`.
- Return strictly valid JSON matching the required schema.
"""


class TocFallbackEntry(BaseModel):
    """Structured TOC item returned by the Stage 1 Flash multimodal fallback."""

    section: str
    toc_label: str
    printed_start_page: int = Field(ge=1)
    is_supplement: bool = False

    @field_validator("section", "toc_label")
    @classmethod
    def _clean_required_text(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if not cleaned:
            raise ValueError("TOC entry field must be non-empty")
        return cleaned


class TocFallbackResult(BaseModel):
    """Container schema for multimodal Contents extraction."""

    entries: list[TocFallbackEntry] = Field(default_factory=list)


def build_stage1_payload(
    article: ArticleRecord,
    body_text: str,
    *,
    issue_date: str,
    shared_page: bool = False,
    neighbor_headlines: Sequence[str] = (),
) -> str:
    """Build the text-only Stage 1 screening prompt payload for a single article."""
    meta_lines = [
        f"Issue date: {issue_date}",
        f"Section: {article.section}",
        f"TOC label: {article.toc_label}",
        f"Extracted headline: {article.headline}",
    ]
    if article.kicker:
        meta_lines.append(f"Kicker: {article.kicker}")
    if article.standfirst:
        meta_lines.append(f"Standfirst (subtitle — NOT headline): {article.standfirst}")
    meta_lines.extend(
        [
            f"Printed pages: {article.printed_pages_display}",
            f"Word count: {article.word_count}",
            f"Supplement (增刊): {'yes' if article.is_supplement else 'no'}",
        ]
    )

    sections = ["## Target Article Metadata", "\n".join(meta_lines)]

    if shared_page or neighbor_headlines:
        notice = (
            "## Shared Page Notice\n"
            "This article shares at least one printed page with another article. "
            "Focus ONLY on the target article matching the section, TOC label, kicker, "
            "and headline above; ignore any neighboring article text completely."
        )
        cleaned_neighbors = [h.strip() for h in neighbor_headlines if h and h.strip()]
        if cleaned_neighbors:
            joined = "; ".join(f'"{title}"' for title in cleaned_neighbors)
            notice += f"\nOther article(s) on shared page(s) — DO NOT evaluate: {joined}."
        sections.append(notice)

    cleaned_body = body_text.strip() or "(No body text extracted)"
    sections.append(f"## Extracted Article Text\n{cleaned_body}")
    return "\n\n".join(sections)


def screen_article(
    client: LLMClient,
    article: ArticleRecord,
    body_text: str,
    *,
    issue_date: str,
    config: AppConfig,
    system_prompt: str | None = None,
    shared_page: bool = False,
    neighbor_headlines: Sequence[str] = (),
) -> LLMCallResult[Stage1Result]:
    """Run Stage 1 text-only high-recall screening with the Stage 1 model."""
    prompt = system_prompt if system_prompt is not None else load_stage1_prompt(config)
    payload = build_stage1_payload(
        article,
        body_text,
        issue_date=issue_date,
        shared_page=shared_page,
        neighbor_headlines=neighbor_headlines,
    )
    llm_res = client.generate_structured(
        model=config.models.stage1,
        contents=payload,
        response_schema=Stage1LLMOutput,
        system_instruction=prompt,
        temperature=config.judging.temperature,
    )
    return LLMCallResult(
        parsed=llm_res.parsed.to_stage1_result(),
        input_tokens=llm_res.input_tokens,
        output_tokens=llm_res.output_tokens,
        attempts=llm_res.attempts,
        repair_attempts=llm_res.repair_attempts,
    )


def select_toc_fallback_pages(
    doc: pymupdf.Document,
    parsed: ParsedIssue,
    *,
    max_pages: int = 4,
) -> list[int]:
    """Choose 1-based candidate Contents PDF pages for the multimodal TOC LLM fallback."""
    total_pages = len(doc)
    if total_pages == 0:
        return []

    if parsed.contents_pages:
        valid = sorted({p for p in parsed.contents_pages if 1 <= p <= total_pages})
        if valid:
            return valid[:max_pages]

    scan_limit = min(12, total_pages)
    toc_keyword_hits: list[int] = []
    editorial_front: list[int] = []

    page_map = {pc.pdf_page: pc for pc in parsed.pages}
    for pno in range(1, scan_limit + 1):
        pc = page_map.get(pno)
        text_low = doc[pno - 1].get_text("text").lower()
        if pc is not None and pc.has_editorial_header and not pc.is_ad_or_advertorial:
            editorial_front.append(pno)
        if "contents" in text_low or (
            "the world this week" in text_low and "leaders" in text_low
        ):
            toc_keyword_hits.append(pno)

    if toc_keyword_hits:
        candidates = set(toc_keyword_hits)
        # Economist Contents typically spans 2 consecutive pages
        first_hit = min(toc_keyword_hits)
        if first_hit + 1 <= scan_limit:
            candidates.add(first_hit + 1)
        return sorted(candidates)[:max_pages]

    if editorial_front:
        return editorial_front[:max_pages]

    if total_pages == 1:
        return [1]
    return list(range(2, min(total_pages, 1 + max_pages) + 1))


def extract_toc_with_llm(
    client: LLMClient,
    doc: pymupdf.Document,
    *,
    contents_pages: Sequence[int],
    config: AppConfig,
    dpi: int = 150,
) -> LLMCallResult[list[TocEntry]]:
    """Render Contents pages and extract structured TOC entries using Stage 1 model."""
    total_pages = len(doc)
    valid_pages = [p for p in contents_pages if 1 <= p <= total_pages]
    if not valid_pages:
        raise ValueError("No valid Contents PDF pages provided for LLM TOC fallback")

    parts: list[types.Part] = []
    for pno in valid_pages:
        pix = doc[pno - 1].get_pixmap(dpi=dpi)
        png_bytes = pix.tobytes("png")
        parts.append(types.Part.from_bytes(data=png_bytes, mime_type="image/png"))

    pages_str = ", ".join(str(p) for p in valid_pages)
    parts.append(
        types.Part.from_text(
            text=(
                f"Extract the full printed Table of Contents from these Economist page image(s) "
                f"(PDF page(s): {pages_str}). Return every section and article entry with its "
                f"printed starting page number."
            )
        )
    )

    raw_result = client.generate_structured(
        model=config.models.stage1,
        contents=parts,
        response_schema=TocFallbackResult,
        system_instruction=_TOC_FALLBACK_SYSTEM_PROMPT,
        temperature=0.0,
    )

    deduped: list[TocEntry] = []
    seen: set[tuple[str, str, int, bool]] = set()
    for item in raw_result.parsed.entries:
        is_supp = item.is_supplement or _is_supplement_section(item.section)
        key = (item.section.lower(), item.toc_label.lower(), item.printed_start_page, is_supp)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(
            TocEntry(
                section=item.section,
                toc_label=item.toc_label,
                printed_start_page=item.printed_start_page,
                is_supplement=is_supp,
            )
        )

    return LLMCallResult(
        parsed=deduped,
        input_tokens=raw_result.input_tokens,
        output_tokens=raw_result.output_tokens,
        attempts=raw_result.attempts,
        repair_attempts=raw_result.repair_attempts,
    )
