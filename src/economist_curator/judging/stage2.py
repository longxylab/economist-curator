"""Stage 2 strict multimodal rubric judge (original PDF pages + extracted text)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import threading

from google.genai import types
import pymupdf

from economist_curator.config import AppConfig
from economist_curator.judging.client import LLMCallResult, LLMClient
from economist_curator.judging.prompts import load_stage2_prompt
from economist_curator.models import ArticleRecord, Stage2LLMOutput, Stage2Result

# MuPDF C library calls are not thread-safe; serialize all PyMuPDF access cleanly.
_PYMUPDF_LOCK = threading.RLock()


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


def build_stage2_media_parts(
    src_doc: pymupdf.Document | Path | str,
    pdf_pages: Sequence[int],
    *,
    max_pdf_mb: float = 15.0,
    fallback_dpi: int = 158,
    jpeg_quality: int = 85,
    prefer_images: bool = False,
    pdf_lock: threading.Lock | threading.RLock | None = None,
) -> tuple[list[types.Part], str]:
    """Build Stage 2 visual media parts: 158-DPI JPEG images (AiHubMix/OpenRouter) or PDF slice with JPEG fallback (Google).

    Thread-safe: all PyMuPDF operations are serialized under ``pdf_lock`` (or the
    module-level lock) and detached into pure immutable byte buffers before returning.

    Returns ``(parts, mode)`` where ``mode`` is ``"pdf"`` or ``"images"``.
    """
    if not pdf_pages:
        raise ValueError("pdf_pages must be non-empty for Stage 2 multimodal judging")

    lock = pdf_lock if pdf_lock is not None else _PYMUPDF_LOCK
    with lock:
        opened_locally = False
        if isinstance(src_doc, pymupdf.Document):
            doc = src_doc
        else:
            doc = pymupdf.open(Path(src_doc).expanduser())
            opened_locally = True

        try:
            total_pages = len(doc)
            invalid = [p for p in pdf_pages if p < 1 or p > total_pages]
            if invalid:
                raise ValueError(
                    f"Stage 2 requested out-of-range PDF page(s) {invalid} "
                    f"for document with {total_pages} page(s)"
                )

            if not prefer_images:
                slice_doc = pymupdf.open()
                try:
                    for from_idx, to_idx in _contiguous_zero_based_runs(pdf_pages):
                        slice_doc.insert_pdf(doc, from_page=from_idx, to_page=to_idx)
                    slice_bytes = slice_doc.tobytes()
                finally:
                    slice_doc.close()

                max_bytes = int(max_pdf_mb * 1024 * 1024)
                if len(slice_bytes) <= max_bytes:
                    return (
                        [types.Part.from_bytes(data=slice_bytes, mime_type="application/pdf")],
                        "pdf",
                    )

            image_parts: list[types.Part] = []
            for pno in pdf_pages:
                pix = doc[pno - 1].get_pixmap(dpi=fallback_dpi)
                jpg_bytes = pix.tobytes("jpeg", jpg_quality=jpeg_quality)
                image_parts.append(types.Part.from_bytes(data=jpg_bytes, mime_type="image/jpeg"))
            return image_parts, "images"
        finally:
            if opened_locally:
                doc.close()


def build_stage2_text_prompt(
    article: ArticleRecord,
    body_text: str,
    *,
    issue_date: str,
    shared_page: bool = False,
    media_mode: str = "pdf",
    image_dpi: int = 158,
    neighbor_headlines: Sequence[str] = (),
) -> str:
    """Build target-disambiguation metadata + extracted reading-aid text for Stage 2."""
    media_label = (
        "attached original magazine PDF pages"
        if media_mode == "pdf"
        else f"attached {image_dpi}-DPI magazine page images"
    )
    meta_lines = [
        f"issue_date: {issue_date}",
        f"target_section: {article.section}",
        f"target_headline: {article.display_headline}",
        f"toc_label: {article.toc_label}",
    ]
    if article.headline != article.display_headline:
        meta_lines.append(f"extracted_headline: {article.headline}")
    if article.kicker:
        meta_lines.append(f"kicker: {article.kicker}")
    if article.standfirst:
        meta_lines.append(f"standfirst (subtitle — NOT headline): {article.standfirst}")
    meta_lines.extend(
        [
            f"printed_pages: {article.printed_pages_display}",
            f"word_count: {article.word_count}",
            f"is_supplement: {'true' if article.is_supplement else 'false'}",
        ]
    )

    disambiguation = (
        "If multiple articles appear on the first or last PDF page, evaluate ONLY "
        "the target article identified above and ignore neighboring articles."
    )
    if shared_page or neighbor_headlines:
        disambiguation = (
            "[SHARED PAGE WARNING] Multiple articles appear on at least one page of this slice. "
            + disambiguation
        )
        cleaned_neighbors = [h.strip() for h in neighbor_headlines if h and h.strip()]
        if cleaned_neighbors:
            joined = "; ".join(f'"{title}"' for title in cleaned_neighbors)
            disambiguation += f"\nOther article(s) on shared page(s) — DO NOT evaluate: {joined}."

    cleaned_body = body_text.strip() or "(No extracted text available; read directly from attached pages)"

    return (
        "## Target Article Identification\n"
        + "\n".join(meta_lines)
        + "\n\n## Evaluation & Disambiguation Instructions\n"
        + f"Evaluate the {media_label} (including all charts, maps, tables, and graphics) "
        + "alongside the extracted text below.\n"
        + disambiguation
        + "\n\n## Extracted Text (Reading Aid)\n"
        + cleaned_body
    )


def judge_article(
    client: LLMClient,
    src_doc: pymupdf.Document | Path | str,
    article: ArticleRecord,
    body_text: str,
    *,
    issue_date: str,
    config: AppConfig,
    system_prompt: str | None = None,
    shared_page: bool = False,
    neighbor_headlines: Sequence[str] = (),
    pdf_lock: threading.Lock | threading.RLock | None = None,
) -> LLMCallResult[Stage2Result]:
    """Run Stage 2 strict multimodal rubric evaluation and compute deterministic total_score."""
    prompt = system_prompt if system_prompt is not None else load_stage2_prompt(config)
    prefer_images = config.models.provider != "google"
    image_dpi = config.judging.stage2_image_dpi
    media_parts, media_mode = build_stage2_media_parts(
        src_doc,
        article.resolved_pdf_pages,
        max_pdf_mb=config.judging.max_pdf_mb,
        fallback_dpi=image_dpi,
        prefer_images=prefer_images,
        pdf_lock=pdf_lock,
    )
    text_prompt = build_stage2_text_prompt(
        article,
        body_text,
        issue_date=issue_date,
        shared_page=shared_page,
        media_mode=media_mode,
        image_dpi=image_dpi,
        neighbor_headlines=neighbor_headlines,
    )
    contents: list[types.Part] = [*media_parts, types.Part.from_text(text=text_prompt)]

    llm_res = client.generate_structured(
        model=config.models.stage2,
        contents=contents,
        response_schema=Stage2LLMOutput,
        system_instruction=prompt,
        temperature=config.judging.temperature,
        reasoning_effort=config.models.stage2_reasoning_effort,
    )
    stage2_result = llm_res.parsed.to_stage2_result()
    return LLMCallResult(
        parsed=stage2_result,
        input_tokens=llm_res.input_tokens,
        output_tokens=llm_res.output_tokens,
        attempts=llm_res.attempts,
        repair_attempts=llm_res.repair_attempts,
    )
