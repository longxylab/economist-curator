"""Command-line interface for Economist Curator."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import re
import sys

import pymupdf

from economist_curator.config import AppConfig, ConfigError, load_config
from economist_curator.judging.client import (
    AiHubMixClient,
    GeminiClient,
    LLMClient,
    LLMClientError,
    OpenRouterClient,
)
from economist_curator.judging.prompts import (
    PromptError,
    load_stage1_prompt,
    load_stage2_prompt,
)
from economist_curator.judging.stage1 import (
    extract_toc_with_llm,
    screen_article,
    select_toc_fallback_pages,
)
from economist_curator.judging.stage2 import judge_article
from economist_curator.models import ArticleRecord, ArticleStatus, IssueRecord, TokenUsage
from economist_curator.pdf.discovery import (
    DiscoveredIssue,
    PdfDiscoveryError,
    discover_inbox,
    discover_issue,
)
from economist_curator.pdf.exporter import (
    PdfExportError,
    build_exported_pdf_ownership,
    export_article_pdf,
    prune_unselected_pdfs,
)
from economist_curator.pdf.parser import ParsedIssue, parse_issue
from economist_curator.storage.html_render import write_index_html
from economist_curator.storage.store import (
    IssueStore,
    StoreError,
    articles_needing_stage1,
    articles_needing_stage2,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _package_version() -> str:
    from economist_curator import __version__

    return __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser with run, rebuild, inspect, and status commands."""
    parser = argparse.ArgumentParser(
        prog="economist-curator",
        description=(
            "Ingest weekly print-layout PDF issues of The Economist, judge articles "
            "using a two-stage hybrid funnel (AiHubMix & OpenRouter switchable via "
            "API_PROVIDER; Google Gemini optional), and build a must-read archive (>= 9.0/10)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_package_version()}",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to config.toml (overrides ./config.toml and user config).",
    )

    subparsers = parser.add_subparsers(
        title="commands",
        dest="command",
        required=True,
    )

    # run [TARGET]
    run_parser = subparsers.add_parser(
        "run",
        help="Scan inbox PDF(s), run Stage 1 & Stage 2 judging, export PDFs, and update catalog.",
    )
    run_parser.add_argument(
        "target",
        nargs="?",
        default=None,
        help="Single PDF file or inbox directory (defaults to paths.inbox_dir).",
    )
    run_parser.add_argument("--output", type=Path, default=None, help="Output directory.")
    run_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.toml.",
    )
    run_parser.add_argument(
        "--provider",
        choices=("aihubmix", "openrouter", "google"),
        default=None,
        help="Override LLM provider ('aihubmix' default, 'openrouter', or 'google').",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="Reprocess issues even if already completed with matching SHA-256.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse PDFs and slice articles without calling any LLM API or writing outputs.",
    )
    run_parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run PDF slicing and Stage 1 screening only (skip Stage 2 judging).",
    )
    run_parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Maximum concurrent LLM requests.",
    )
    run_parser.add_argument(
        "--stage1-model",
        type=str,
        default=None,
        help="Override Stage 1 screening model ID.",
    )
    run_parser.add_argument(
        "--stage2-model",
        type=str,
        default=None,
        help="Override Stage 2 multimodal judge model ID.",
    )

    # rebuild
    rebuild_parser = subparsers.add_parser(
        "rebuild",
        help="Re-evaluate saved judgments, re-export PDFs, and regenerate catalog.json & index.html.",
    )
    rebuild_parser.add_argument("--output", type=Path, default=None, help="Output directory.")
    rebuild_parser.add_argument("--inbox", type=Path, default=None, help="Inbox directory.")
    rebuild_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.toml.",
    )
    rebuild_parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Selection score threshold (default from config: 9.0).",
    )
    rebuild_parser.add_argument(
        "--prune-unselected",
        action="store_true",
        help="Remove previously exported PDFs for articles no longer selected.",
    )

    # inspect <TARGET>
    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect PDF slicing (for a PDF path) or saved scores (for YYYY-MM-DD).",
    )
    inspect_parser.add_argument(
        "target",
        help="Path to a PDF file or an issue date (YYYY-MM-DD).",
    )
    inspect_parser.add_argument("--output", type=Path, default=None, help="Output directory.")
    inspect_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.toml.",
    )
    inspect_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help="Only show judged articles scoring at or above this score.",
    )
    inspect_parser.add_argument(
        "--all",
        action="store_true",
        dest="show_all",
        help="Show all articles including screened-out items.",
    )

    # status
    status_parser = subparsers.add_parser(
        "status",
        help="Show inbox issues vs. processing state, selected counts, and token usage.",
    )
    status_parser.add_argument("--inbox", type=Path, default=None, help="Inbox directory.")
    status_parser.add_argument("--output", type=Path, default=None, help="Output directory.")
    status_parser.add_argument(
        "--config",
        type=Path,
        default=argparse.SUPPRESS,
        help="Path to config.toml.",
    )

    return parser


def resolve_runtime_config(args: argparse.Namespace) -> AppConfig:
    """Load config.toml / defaults and apply command-line overrides."""
    config = load_config(config_path=getattr(args, "config", None))
    return config.with_overrides(
        inbox_dir=getattr(args, "inbox", None),
        output_dir=getattr(args, "output", None),
        provider=getattr(args, "provider", None),
        stage1_model=getattr(args, "stage1_model", None),
        stage2_model=getattr(args, "stage2_model", None),
        concurrency=getattr(args, "concurrency", None),
        threshold=getattr(args, "threshold", None),
    )


def _format_page_ranges(pages: Sequence[int]) -> str:
    """Format sorted 1-based page numbers compactly (e.g. [1,2,3,7,9,10] -> '1-3, 7, 9-10')."""
    if not pages:
        return "none"
    sorted_pages = sorted(set(pages))
    ranges: list[str] = []
    start = prev = sorted_pages[0]
    for pno in sorted_pages[1:]:
        if pno == prev + 1:
            prev = pno
        else:
            ranges.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = pno
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def _format_article_pdf_pages(pdf_pages: Sequence[int]) -> str:
    if not pdf_pages:
        return ""
    if len(pdf_pages) == 1:
        return str(pdf_pages[0])
    if list(pdf_pages) == list(range(pdf_pages[0], pdf_pages[-1] + 1)):
        return f"{pdf_pages[0]}-{pdf_pages[-1]}"
    return ",".join(str(p) for p in pdf_pages)


def _print_parsed_issue_inspection(parsed: ParsedIssue, *, show_all: bool = False) -> None:
    editorial_pages = [
        p.pdf_page for p in parsed.pages if p.has_editorial_header and not p.is_ad_or_advertorial
    ]
    ad_pages = [
        p.pdf_page for p in parsed.pages if p.is_ad_or_advertorial or not p.has_editorial_header
    ]
    supplement_pages = [p.pdf_page for p in parsed.pages if p.is_supplement]

    print(
        f"Issue: {parsed.issue_date} | File: {parsed.source_filename} | "
        f"Pages: {parsed.page_count} | SHA-256: {parsed.source_sha256[:12]}"
    )
    print(
        f"Contents pages: {parsed.contents_pages or 'none'} | "
        f"Raw TOC: {len(parsed.raw_toc_entries)} | "
        f"Included: {len(parsed.articles)} | "
        f"Excluded: {len(parsed.excluded_toc_entries)}"
    )
    print(
        f"Editorial pages: {len(editorial_pages)} | "
        f"Non-editorial/ad pages ({len(ad_pages)}): {_format_page_ranges(ad_pages)}"
    )
    if supplement_pages:
        print(f"Supplement pages ({len(supplement_pages)}): {_format_page_ranges(supplement_pages)}")
    if parsed.needs_toc_llm_fallback:
        print("Warning: Heuristic TOC parsing below threshold; LLM fallback recommended.")
    for warning in parsed.warnings:
        print(f"Warning: {warning}")

    print()
    print(f"{'Article ID':<22} {'Section':<22} {'Print':<8} {'PDF':<9} {'Words':>6}  Headline")
    print("-" * 100)
    for item in parsed.articles:
        rec = item.record
        pdf_str = _format_article_pdf_pages(rec.resolved_pdf_pages)
        tags: list[str] = []
        if item.shared_start_page:
            tags.append("shared")
        if rec.is_supplement:
            tags.append("增刊")
        if rec.pdf_pages is not None:
            tags.append("ad-skip")
        tag_suffix = f" [{' '.join(tags)}]" if tags else ""
        kicker_prefix = f"[{rec.kicker}] " if rec.kicker else ""
        toc_note = (
            f" (TOC: {rec.toc_label})"
            if rec.toc_label.lower() != rec.headline.lower()
            else ""
        )
        print(
            f"{rec.article_id:<22} {rec.section[:22]:<22} "
            f"{rec.printed_pages_display:<8} {pdf_str:<9} {rec.word_count:>6}  "
            f"{kicker_prefix}{rec.headline}{tag_suffix}{toc_note}"
        )

    if show_all and parsed.excluded_toc_entries:
        print()
        print(f"Excluded TOC entries ({len(parsed.excluded_toc_entries)}):")
        for entry in parsed.excluded_toc_entries:
            print(f"  p.{entry.printed_start_page:<3} [{entry.section}] {entry.toc_label}")


def create_gemini_client(config: AppConfig) -> GeminiClient:
    """Instantiate a GeminiClient using the configured GEMINI_API_KEY."""
    api_key = config.require_api_key("google")
    return GeminiClient(api_key=api_key)


def create_llm_client(config: AppConfig) -> LLMClient:
    """Instantiate the active LLM backend client (AiHubMix, OpenRouter, or Google)."""
    if config.models.provider == "google":
        return create_gemini_client(config)
    if config.models.provider == "aihubmix":
        api_key = config.require_api_key("aihubmix")
        return AiHubMixClient(
            api_key=api_key,
            base_url=config.models.aihubmix_base_url,
        )
    api_key = config.require_api_key("openrouter")
    return OpenRouterClient(
        api_key=api_key,
        base_url=config.models.openrouter_base_url,
    )


def _run_dry_run(target: Path, config: AppConfig) -> int:
    """Parse PDFs and slice articles without calling Gemini or writing outputs."""
    try:
        discovery = discover_inbox(target)
    except PdfDiscoveryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not discovery.issues and not discovery.errors:
        print(f"No PDF files found in {target}.")
        return 0

    total = len(discovery.issues)
    total_articles = 0
    total_warnings = 0
    parse_errors = 0

    for idx, issue in enumerate(discovery.issues, start=1):
        try:
            parsed = parse_issue(
                issue.path,
                sections_config=config.sections,
                discovered=issue,
            )
        except Exception as exc:  # pragma: no cover - defensive guard for unexpected PDF faults
            parse_errors += 1
            print(f"Error parsing '{issue.filename}': {exc}", file=sys.stderr)
            continue

        total_articles += len(parsed.articles)
        total_warnings += len(parsed.warnings)
        ad_count = sum(
            1 for p in parsed.pages if p.is_ad_or_advertorial or not p.has_editorial_header
        )
        contents_str = _format_page_ranges(parsed.contents_pages)
        print(
            f"[{idx}/{total}] {parsed.issue_date} ({parsed.page_count} pp., "
            f"Contents pp. {contents_str}) -> {len(parsed.articles)} articles extracted "
            f"({ad_count} non-editorial pages skipped, "
            f"{len(parsed.excluded_toc_entries)} excluded TOC entries)"
        )
        for warning in parsed.warnings:
            print(f"  Warning: {warning}")

    for failure in discovery.errors:
        print(f"Error discovering '{failure.path.name}': {failure.error}", file=sys.stderr)

    error_count = len(discovery.errors) + parse_errors
    print(
        f"Dry run complete: {total - parse_errors}/{total} issue(s) parsed, "
        f"{total_articles} article(s) extracted, {total_warnings} warning(s), "
        f"{error_count} error(s)."
    )
    return 0 if error_count == 0 else 1


def _prune_previous_issue_exports(
    previous_exported_pdfs: Sequence[str],
    *,
    other_issues: Sequence[IssueRecord],
    output_dir: Path,
) -> list[str]:
    """Safely remove previously tracked exports for a force-reprocessed issue."""
    if not previous_exported_pdfs or not output_dir.exists():
        return []

    resolved_out = output_dir.resolve()
    protected = {
        article.exported_pdf.casefold()
        for other in other_issues
        for article in other.articles
        if article.selected and article.exported_pdf
    }
    removed: list[str] = []
    for filename in previous_exported_pdfs:
        if Path(filename).name != filename or filename in {".", ".."}:
            continue
        if filename.casefold() in protected:
            continue
        candidate = output_dir / filename
        try:
            if candidate.is_file() and candidate.resolve().parent == resolved_out:
                candidate.unlink()
                removed.append(filename)
        except OSError:
            continue
    return removed


def _compute_shared_pdf_pages(articles: Sequence[ArticleRecord]) -> set[int]:
    """Return 1-based PDF page numbers shared by more than one article."""
    counts: Counter[int] = Counter()
    for article in articles:
        for pno in article.resolved_pdf_pages:
            counts[pno] += 1
    return {pno for pno, count in counts.items() if count > 1}


def _parse_issue_with_toc_fallback(
    discovered: DiscoveredIssue,
    *,
    config: AppConfig,
    client: LLMClient,
) -> tuple[ParsedIssue, int, int]:
    """Parse an issue PDF, invoking Stage 1 multimodal TOC fallback if needed."""
    parsed = parse_issue(
        discovered.path,
        sections_config=config.sections,
        discovered=discovered,
    )
    if not parsed.needs_toc_llm_fallback:
        return parsed, 0, 0

    doc = pymupdf.open(discovered.path)
    try:
        fallback_pages = select_toc_fallback_pages(doc, parsed)
        if not fallback_pages:
            return parsed, 0, 0
        toc_res = extract_toc_with_llm(
            client,
            doc,
            contents_pages=fallback_pages,
            config=config,
        )
    finally:
        doc.close()

    if not toc_res.parsed:
        return parsed, toc_res.input_tokens, toc_res.output_tokens

    reparsed = parse_issue(
        discovered.path,
        sections_config=config.sections,
        discovered=discovered,
        toc_override=toc_res.parsed,
    )
    return reparsed, toc_res.input_tokens, toc_res.output_tokens


def cmd_run(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator run`."""
    target = Path(args.target).expanduser() if args.target else config.paths.inbox_dir
    if args.dry_run:
        return _run_dry_run(target, config)

    try:
        client = create_llm_client(config)
        stage1_prompt = load_stage1_prompt(config)
        stage2_prompt = None if args.stage1_only else load_stage2_prompt(config)
    except (ConfigError, PromptError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        discovery = discover_inbox(target)
    except PdfDiscoveryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not discovery.issues and not discovery.errors:
        print(f"No PDF files found in {target}.")
        return 0

    store = IssueStore(config.paths.output_dir)
    total = len(discovery.issues)
    issues_processed = 0
    issues_skipped = 0
    issues_failed = 0
    total_screened = 0
    total_judged = 0
    total_selected = 0
    total_article_failures = 0
    run_usage = TokenUsage()

    for idx, discovered in enumerate(discovery.issues, start=1):
        try:
            should_skip = store.should_skip_issue(
                discovered.issue_date,
                discovered.source_sha256,
                force=bool(args.force),
            )
        except StoreError as exc:
            issues_failed += 1
            print(f"Error reading state for '{discovered.filename}': {exc}", file=sys.stderr)
            continue

        if should_skip:
            issues_skipped += 1
            print(f"[{idx}/{total}] {discovered.issue_date} -> skipped (already completed)")
            continue

        try:
            parsed, toc_in, toc_out = _parse_issue_with_toc_fallback(
                discovered,
                config=config,
                client=client,
            )
        except LLMClientError as exc:
            run_usage.stage1_input_tokens += exc.input_tokens
            run_usage.stage1_output_tokens += exc.output_tokens
            issues_failed += 1
            print(
                f"Error extracting TOC via LLM fallback for '{discovered.filename}': {exc}",
                file=sys.stderr,
            )
            continue
        except (pymupdf.FileDataError, RuntimeError, OSError, ValueError) as exc:
            issues_failed += 1
            print(f"Error parsing '{discovered.filename}': {exc}", file=sys.stderr)
            continue

        run_usage.stage1_input_tokens += toc_in
        run_usage.stage1_output_tokens += toc_out

        if not parsed.articles:
            issues_failed += 1
            print(
                f"Error: Could not extract any editorial articles from '{discovered.filename}' "
                f"({discovered.issue_date}); skipping issue.",
                file=sys.stderr,
            )
            continue

        try:
            plan = store.prepare_issue_for_run(
                issue_date=parsed.issue_date,
                source_filename=parsed.source_filename,
                source_sha256=parsed.source_sha256,
                page_count=parsed.page_count,
                extracted_articles=[item.record for item in parsed.articles],
                config_snapshot=config.to_config_snapshot(),
                force=bool(args.force),
            )
        except StoreError as exc:
            issues_failed += 1
            print(f"Error preparing state for {parsed.issue_date}: {exc}", file=sys.stderr)
            continue

        issue = plan.issue
        issue.usage.stage1_input_tokens += toc_in
        issue.usage.stage1_output_tokens += toc_out

        extracted_by_id = {item.record.article_id: item for item in parsed.articles}
        shared_pdf_pages = _compute_shared_pdf_pages(issue.articles)
        articles_by_pdf_page: dict[int, list[ArticleRecord]] = {}
        for art in issue.articles:
            for pno in art.resolved_pdf_pages:
                articles_by_pdf_page.setdefault(pno, []).append(art)

        def _is_shared_article(art: ArticleRecord) -> bool:
            ext = extracted_by_id.get(art.article_id)
            if ext is not None and ext.shared_start_page:
                return True
            return any(pno in shared_pdf_pages for pno in art.resolved_pdf_pages)

        def _neighbor_headlines(art: ArticleRecord) -> list[str]:
            seen_ids: set[str] = {art.article_id}
            neighbors: list[str] = []
            for pno in art.resolved_pdf_pages:
                for other in articles_by_pdf_page.get(pno, ()):
                    if other.article_id in seen_ids:
                        continue
                    seen_ids.add(other.article_id)
                    neighbors.append(other.display_headline)
            return neighbors

        resume_note = " (resumed)" if plan.resumed else ""
        print(
            f"[{idx}/{total}] {issue.issue_date} ({issue.page_count} pp.) -> "
            f"{len(issue.articles)} articles extracted{resume_note}"
        )

        try:
            store.checkpoint_issue(issue)
        except StoreError as exc:
            issues_failed += 1
            print(f"Error checkpointing {issue.issue_date}: {exc}", file=sys.stderr)
            continue

        # Stage 1B: Sequential high-recall text screening
        pending_stage1 = articles_needing_stage1(
            issue,
            stage1_cutoff=config.judging.stage1_cutoff,
        )
        for article in pending_stage1:
            extracted = extracted_by_id.get(article.article_id)
            body_text = extracted.body_text if extracted is not None else ""
            try:
                s1_res = screen_article(
                    client,
                    article,
                    body_text,
                    issue_date=issue.issue_date,
                    config=config,
                    system_prompt=stage1_prompt,
                    shared_page=_is_shared_article(article),
                    neighbor_headlines=_neighbor_headlines(article),
                )
            except LLMClientError as exc:
                article.status = ArticleStatus.FAILED
                article.error = f"Stage 1 failed: {exc}"
                issue.usage.stage1_input_tokens += exc.input_tokens
                issue.usage.stage1_output_tokens += exc.output_tokens
                run_usage.stage1_input_tokens += exc.input_tokens
                run_usage.stage1_output_tokens += exc.output_tokens
                total_article_failures += 1
                print(
                    f"  Stage 1 error [{article.article_id} {article.headline}]: {exc}",
                    file=sys.stderr,
                )
            else:
                article.apply_stage1(s1_res.parsed, cutoff=config.judging.stage1_cutoff)
                issue.usage.stage1_input_tokens += s1_res.input_tokens
                issue.usage.stage1_output_tokens += s1_res.output_tokens
                run_usage.stage1_input_tokens += s1_res.input_tokens
                run_usage.stage1_output_tokens += s1_res.output_tokens
                total_screened += 1

            try:
                store.checkpoint_issue(issue)
            except StoreError as exc:
                print(
                    f"Warning: Failed to checkpoint {issue.issue_date} after Stage 1: {exc}",
                    file=sys.stderr,
                )

        s1_done = sum(1 for a in issue.articles if a.stage1 is not None)
        s1_candidates = sum(
            1
            for a in issue.articles
            if a.stage1 is not None
            and a.stage1.should_advance(cutoff=config.judging.stage1_cutoff)
        )
        s1_pct = round((s1_candidates / len(issue.articles)) * 100) if issue.articles else 0
        print(
            f"Stage 1 ({config.models.stage1}): {s1_done}/{len(issue.articles)} done -> "
            f"{s1_candidates} candidates ({s1_pct}%)"
        )

        if args.stage1_only:
            try:
                store.checkpoint_issue(issue)
                all_issues = store.load_all_issues()
                catalog = store.compile_and_save_catalog(all_issues)
                write_index_html(catalog, store.index_html_path)
            except (StoreError, OSError) as exc:
                issues_failed += 1
                print(f"Error saving catalog after Stage 1: {exc}", file=sys.stderr)
                continue
            issues_processed += 1
            continue

        # Stage 2: Sequential strict multimodal rubric judging
        pending_stage2 = articles_needing_stage2(
            issue,
            stage1_cutoff=config.judging.stage1_cutoff,
        )
        exported_now = 0
        try:
            src_doc = pymupdf.open(discovered.path)
        except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
            issues_failed += 1
            print(f"Error reopening '{discovered.filename}' for Stage 2: {exc}", file=sys.stderr)
            continue

        try:
            for article in pending_stage2:
                extracted = extracted_by_id.get(article.article_id)
                body_text = extracted.body_text if extracted is not None else ""
                try:
                    s2_res = judge_article(
                        client,
                        src_doc,
                        article,
                        body_text,
                        issue_date=issue.issue_date,
                        config=config,
                        system_prompt=stage2_prompt,
                        shared_page=_is_shared_article(article),
                        neighbor_headlines=_neighbor_headlines(article),
                    )
                except (LLMClientError, ValueError, pymupdf.FileDataError, RuntimeError) as exc:
                    article.status = ArticleStatus.FAILED
                    article.error = f"Stage 2 failed: {exc}"
                    if isinstance(exc, LLMClientError):
                        issue.usage.stage2_input_tokens += exc.input_tokens
                        issue.usage.stage2_output_tokens += exc.output_tokens
                        run_usage.stage2_input_tokens += exc.input_tokens
                        run_usage.stage2_output_tokens += exc.output_tokens
                    total_article_failures += 1
                    print(
                        f"  Stage 2 error [{article.article_id} {article.display_headline}]: {exc}",
                        file=sys.stderr,
                    )
                else:
                    article.apply_stage2(s2_res.parsed, threshold=config.judging.threshold)
                    issue.usage.stage2_input_tokens += s2_res.input_tokens
                    issue.usage.stage2_output_tokens += s2_res.output_tokens
                    run_usage.stage2_input_tokens += s2_res.input_tokens
                    run_usage.stage2_output_tokens += s2_res.output_tokens
                    total_judged += 1

                try:
                    store.checkpoint_issue(issue)
                except StoreError as exc:
                    print(
                        f"Warning: Failed to checkpoint {issue.issue_date} after Stage 2: {exc}",
                        file=sys.stderr,
                    )

            s2_total = sum(
                1
                for a in issue.articles
                if a.status in {ArticleStatus.SCREENED_IN, ArticleStatus.JUDGED}
                or (
                    a.status == ArticleStatus.FAILED
                    and a.stage1 is not None
                    and a.stage1.should_advance(cutoff=config.judging.stage1_cutoff)
                )
            )
            s2_done = sum(1 for a in issue.articles if a.status == ArticleStatus.JUDGED)
            issue_selected_count = len(issue.selected_articles)
            print(
                f"Stage 2 ({config.models.stage2}): {s2_done}/{s2_total} done -> "
                f"{issue_selected_count} selected (>= {config.judging.threshold:.1f})"
            )

            # Stage 3: Export selected standalone full-page PDFs
            existing_all = store.load_all_issues()
            other_issues = [item for item in existing_all if item.issue_date != issue.issue_date]
            if args.force and plan.previous_exported_pdfs:
                _prune_previous_issue_exports(
                    plan.previous_exported_pdfs,
                    other_issues=other_issues,
                    output_dir=store.output_dir,
                )

            ownership = build_exported_pdf_ownership([*other_issues, issue])
            for article in issue.articles:
                if not article.selected:
                    continue
                if (
                    not args.force
                    and article.exported_pdf
                    and (store.output_dir / article.exported_pdf).is_file()
                ):
                    continue
                try:
                    exported_name = export_article_pdf(
                        src_doc,
                        article,
                        issue_date=issue.issue_date,
                        output_dir=store.output_dir,
                        existing_owners=ownership,
                    )
                    article.exported_pdf = exported_name
                    exported_now += 1
                except PdfExportError as exc:
                    print(
                        f"Warning: Failed to export '{article.display_headline}' "
                        f"({article.article_id}): {exc}",
                        file=sys.stderr,
                    )
        finally:
            src_doc.close()

        try:
            store.checkpoint_issue(issue)
            all_issues = store.load_all_issues()
            catalog = store.compile_and_save_catalog(all_issues)
            write_index_html(catalog, store.index_html_path)
        except (StoreError, OSError) as exc:
            issues_failed += 1
            print(f"Error updating catalog for {issue.issue_date}: {exc}", file=sys.stderr)
            continue

        print(f"Exported {exported_now} PDF(s), updated index.html")
        issues_processed += 1
        total_selected += len(issue.selected_articles)

    for failure in discovery.errors:
        print(f"Error discovering '{failure.path.name}': {failure.error}", file=sys.stderr)

    print(
        f"Run complete: {issues_processed} processed, {issues_skipped} skipped, "
        f"{issues_failed + len(discovery.errors)} failed | "
        f"Articles: {total_screened} screened, {total_judged} judged, "
        f"{total_selected} selected, {total_article_failures} article failure(s)"
    )
    print(
        f"Tokens ({config.models.stage1}): "
        f"{run_usage.stage1_input_tokens:,} in / {run_usage.stage1_output_tokens:,} out | "
        f"({config.models.stage2}): "
        f"{run_usage.stage2_input_tokens:,} in / {run_usage.stage2_output_tokens:,} out"
    )
    has_errors = bool(discovery.errors or issues_failed or total_article_failures)
    return 1 if has_errors else 0


def _find_source_pdf_for_issue(
    issue: IssueRecord,
    inbox_dir: Path,
    inbox_cache: dict[str, list[DiscoveredIssue]] | None,
) -> tuple[Path | None, dict[str, list[DiscoveredIssue]] | None]:
    """Locate the original source PDF for an issue inside ``inbox_dir`` lazily."""
    direct = inbox_dir / issue.source_filename
    if direct.is_file():
        return direct, inbox_cache

    if not inbox_dir.is_dir():
        return None, inbox_cache

    if inbox_cache is None:
        try:
            discovered = discover_inbox(inbox_dir)
            inbox_cache = {"all": discovered.issues}
        except PdfDiscoveryError:
            inbox_cache = {"all": []}

    candidates = inbox_cache.get("all", [])
    for item in candidates:
        if item.source_sha256 == issue.source_sha256:
            return item.path, inbox_cache
    for item in candidates:
        if item.issue_date == issue.issue_date:
            return item.path, inbox_cache
    return None, inbox_cache


def cmd_rebuild(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator rebuild` (zero Gemini API calls)."""
    store = IssueStore(config.paths.output_dir)
    try:
        issues = store.load_all_issues()
    except StoreError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    threshold = config.judging.threshold
    for issue in issues:
        for article in issue.articles:
            article.reevaluate_selection(threshold=threshold)
        issue.config_snapshot.threshold = threshold

    pruned: list[str] = []
    if args.prune_unselected:
        pruned = prune_unselected_pdfs(issues, store.output_dir)

    ownership = build_exported_pdf_ownership(issues)
    exported_count = 0
    inbox_cache: dict[str, list[DiscoveredIssue]] | None = None

    for issue in issues:
        missing_exports = [
            article
            for article in issue.articles
            if article.selected
            and (
                not article.exported_pdf
                or not (store.output_dir / article.exported_pdf).is_file()
            )
        ]
        if not missing_exports:
            continue

        source_pdf, inbox_cache = _find_source_pdf_for_issue(
            issue,
            config.paths.inbox_dir,
            inbox_cache,
        )
        if source_pdf is None:
            print(
                f"Warning: Source PDF '{issue.source_filename}' for {issue.issue_date} "
                f"not found in {config.paths.inbox_dir}; skipping PDF export for "
                f"{len(missing_exports)} selected article(s).",
                file=sys.stderr,
            )
            continue

        try:
            src_doc = pymupdf.open(source_pdf)
        except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
            print(
                f"Warning: Failed to open '{source_pdf}' for {issue.issue_date}: {exc}",
                file=sys.stderr,
            )
            continue

        try:
            for article in missing_exports:
                try:
                    exported_name = export_article_pdf(
                        src_doc,
                        article,
                        issue_date=issue.issue_date,
                        output_dir=store.output_dir,
                        existing_owners=ownership,
                    )
                    article.exported_pdf = exported_name
                    exported_count += 1
                except PdfExportError as exc:
                    print(
                        f"Warning: Failed to export '{article.display_headline}' "
                        f"({article.article_id}): {exc}",
                        file=sys.stderr,
                    )
        finally:
            src_doc.close()

    try:
        for issue in issues:
            store.save_issue(issue)
        catalog = store.compile_and_save_catalog(issues)
        write_index_html(catalog, store.index_html_path)
    except (StoreError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Rebuilt catalog from {len(issues)} issue(s) (threshold >= {threshold:.1f}): "
        f"{len(catalog.selected_articles)} selected, {exported_count} exported, "
        f"{len(pruned)} pruned."
    )
    print(f"Updated {store.catalog_path} and {store.index_html_path}.")
    return 0


def _fmt_subscore_compact(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.1f}"


def _format_article_status_label(article: ArticleRecord, threshold: float) -> str:
    if article.selected:
        return "SELECTED"
    if article.status == ArticleStatus.JUDGED and article.stage2 is not None:
        score = article.stage2.total_score
        if score >= threshold:
            failed_gates: list[str] = []
            if not article.stage2.has_irreplaceable_strength:
                failed_gates.append("!strength")
            if not article.stage2.worth_full_read:
                failed_gates.append("!full_read")
            gate_str = ",".join(failed_gates) or "gate"
            return f"gate({gate_str})"
        if score >= max(0.0, threshold - 1.0):
            return "near-miss"
        return "judged"
    if article.status == ArticleStatus.FAILED:
        return "FAILED"
    return article.status.value


def _print_saved_issue_inspection(
    issue: IssueRecord,
    *,
    min_score: float | None = None,
    show_all: bool = False,
) -> None:
    judged_count = sum(1 for a in issue.articles if a.status == ArticleStatus.JUDGED)
    selected_count = sum(1 for a in issue.articles if a.selected)
    screened_out_count = sum(1 for a in issue.articles if a.status == ArticleStatus.SCREENED_OUT)
    failed_count = sum(1 for a in issue.articles if a.status == ArticleStatus.FAILED)
    threshold = issue.config_snapshot.threshold

    print(
        f"Issue: {issue.issue_date} | Status: {issue.status.value} | "
        f"File: {issue.source_filename} | Pages: {issue.page_count}"
    )
    print(
        f"Articles: {len(issue.articles)} total | {judged_count} judged | "
        f"{selected_count} selected (>= {threshold:.1f}) | "
        f"{screened_out_count} screened_out | {failed_count} failed"
    )
    print(
        f"Tokens: Stage 1 {issue.usage.stage1_input_tokens:,} in / "
        f"{issue.usage.stage1_output_tokens:,} out | "
        f"Stage 2 {issue.usage.stage2_input_tokens:,} in / "
        f"{issue.usage.stage2_output_tokens:,} out"
    )

    if min_score is not None:
        filtered = [
            a
            for a in issue.articles
            if a.stage2 is not None and a.stage2.total_score >= min_score
        ]
    elif show_all:
        filtered = list(issue.articles)
    else:
        filtered = [
            a
            for a in issue.articles
            if a.status in {ArticleStatus.JUDGED, ArticleStatus.FAILED, ArticleStatus.SCREENED_IN}
        ]

    status_rank = {
        ArticleStatus.JUDGED: 0,
        ArticleStatus.FAILED: 1,
        ArticleStatus.SCREENED_IN: 2,
        ArticleStatus.SCREENED_OUT: 3,
        ArticleStatus.EXTRACTED: 4,
    }
    filtered.sort(
        key=lambda a: (
            status_rank.get(a.status, 9),
            -(a.stage2.total_score if a.stage2 is not None else -1.0),
            a.printed_page_start,
            a.article_id,
        )
    )

    print()
    if not filtered:
        print("No articles match the current filter.")
        return

    print(
        f"{'Score':<6} {'State':<14} {'I/E/L/R':<13} {'Section':<20} {'Pages':<7} Headline"
    )
    print("-" * 100)
    for article in filtered:
        if article.stage2 is not None:
            score_str = f"{article.stage2.total_score:.1f}"
            s = article.stage2.scores
            sub_str = (
                f"{_fmt_subscore_compact(s.info_gain)}/"
                f"{_fmt_subscore_compact(s.evidence_argument)}/"
                f"{_fmt_subscore_compact(s.long_term_value)}/"
                f"{_fmt_subscore_compact(s.reading_roi)}"
            )
        elif article.stage1 is not None:
            score_str = f"s1:{article.stage1.preliminary_score:.1f}"
            sub_str = "-"
        else:
            score_str = "-"
            sub_str = "-"

        state_label = _format_article_status_label(article, threshold)
        supp_tag = " [增刊]" if article.is_supplement else ""
        print(
            f"{score_str:<6} {state_label:<14} {sub_str:<13} "
            f"{article.section[:20]:<20} {article.printed_pages_display:<7} "
            f"{article.display_headline}{supp_tag}"
        )
        if article.status == ArticleStatus.FAILED and article.error:
            print(f"       Error: {article.error}")
        elif article.stage2 is not None and (
            article.selected or article.stage2.total_score >= max(0.0, threshold - 1.0)
        ):
            print(f"       长处: {article.stage2.standout_strength}")
            print(f"       短板: {article.stage2.main_weakness}")


def cmd_inspect(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator inspect <TARGET>`."""
    target_str = str(args.target)
    if _ISO_DATE_RE.match(target_str) and not Path(target_str).expanduser().is_file():
        store = IssueStore(config.paths.output_dir)
        try:
            saved = store.load_issue(target_str)
        except StoreError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if saved is None:
            print(
                f"Error: No saved issue found for {target_str} in {store.issues_dir}",
                file=sys.stderr,
            )
            return 1
        _print_saved_issue_inspection(
            saved,
            min_score=args.min_score,
            show_all=bool(args.show_all),
        )
        return 0

    pdf_path = Path(target_str).expanduser()
    try:
        discovered = discover_issue(pdf_path)
        parsed = parse_issue(
            pdf_path,
            sections_config=config.sections,
            discovered=discovered,
        )
    except PdfDiscoveryError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    _print_parsed_issue_inspection(parsed, show_all=bool(args.show_all))
    return 0


def cmd_status(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator status`."""
    _ = args
    store = IssueStore(config.paths.output_dir)
    try:
        saved_issues = store.load_all_issues()
    except StoreError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    saved_by_date = {issue.issue_date: issue for issue in saved_issues}
    inbox_issues: list[DiscoveredIssue] = []
    discovery_errors = []

    inbox_dir = config.paths.inbox_dir
    if inbox_dir.exists():
        try:
            discovery = discover_inbox(inbox_dir)
            inbox_issues = discovery.issues
            discovery_errors = discovery.errors
        except PdfDiscoveryError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
    else:
        print(f"Note: Inbox directory does not exist: {inbox_dir}")

    rows: list[tuple[str, str, str, str, str, str, str, str]] = []
    state_counts: dict[str, int] = {
        "completed": 0,
        "in_progress": 0,
        "partial_error": 0,
        "unprocessed": 0,
        "stale": 0,
    }
    seen_saved_dates: set[str] = set()
    total_selected = 0

    for item in inbox_issues:
        saved = saved_by_date.get(item.issue_date)
        if saved is None:
            state = "unprocessed"
            state_counts["unprocessed"] += 1
            rows.append(
                (
                    item.issue_date,
                    state,
                    str(item.page_count),
                    "-",
                    "-",
                    "-",
                    "-",
                    item.filename,
                )
            )
            continue

        seen_saved_dates.add(item.issue_date)
        if saved.source_sha256 != item.source_sha256:
            state = "stale(sha)"
            state_counts["stale"] += 1
        else:
            state = saved.status.value
            state_counts[state] = state_counts.get(state, 0) + 1

        judged_n = sum(1 for a in saved.articles if a.status == ArticleStatus.JUDGED)
        selected_n = sum(1 for a in saved.articles if a.selected)
        failed_n = sum(1 for a in saved.articles if a.status == ArticleStatus.FAILED)
        total_selected += selected_n
        rows.append(
            (
                item.issue_date,
                state,
                str(item.page_count),
                str(len(saved.articles)),
                str(judged_n),
                str(selected_n),
                str(failed_n),
                item.filename,
            )
        )

    for saved in saved_issues:
        if saved.issue_date in seen_saved_dates:
            continue
        state = saved.status.value
        state_counts[state] = state_counts.get(state, 0) + 1
        judged_n = sum(1 for a in saved.articles if a.status == ArticleStatus.JUDGED)
        selected_n = sum(1 for a in saved.articles if a.selected)
        failed_n = sum(1 for a in saved.articles if a.status == ArticleStatus.FAILED)
        total_selected += selected_n
        rows.append(
            (
                saved.issue_date,
                f"{state}*",
                str(saved.page_count),
                str(len(saved.articles)),
                str(judged_n),
                str(selected_n),
                str(failed_n),
                f"{saved.source_filename} (not in inbox)",
            )
        )

    rows.sort(key=lambda r: (r[0], r[7]))

    total_usage = TokenUsage()
    for saved in saved_issues:
        total_usage = total_usage.add(saved.usage)

    if not rows and not discovery_errors:
        print("No issues found in inbox or output directory.")
        return 0

    print(
        f"{'Issue Date':<12} {'State':<15} {'Pages':>5} {'Arts':>5} "
        f"{'Judged':>6} {'Selected':>8} {'Failed':>6}  Source"
    )
    print("-" * 100)
    for row in rows:
        print(
            f"{row[0]:<12} {row[1]:<15} {row[2]:>5} {row[3]:>5} "
            f"{row[4]:>6} {row[5]:>8} {row[6]:>6}  {row[7]}"
        )

    if discovery_errors:
        print()
        print(f"Inbox errors ({len(discovery_errors)}):")
        for failure in discovery_errors:
            print(f"  {failure.path.name}: {failure.error}")

    print()
    print(
        f"Summary: {state_counts['completed']} completed, "
        f"{state_counts['in_progress']} in_progress, "
        f"{state_counts['partial_error']} partial_error, "
        f"{state_counts['unprocessed']} unprocessed"
        + (f", {state_counts['stale']} stale" if state_counts["stale"] else "")
        + f" | Total selected: {total_selected}"
    )
    total_in = total_usage.stage1_input_tokens + total_usage.stage2_input_tokens
    total_out = total_usage.stage1_output_tokens + total_usage.stage2_output_tokens
    print(
        f"Token usage: "
        f"Stage 1 {total_usage.stage1_input_tokens:,} in / {total_usage.stage1_output_tokens:,} out | "
        f"Stage 2 {total_usage.stage2_input_tokens:,} in / {total_usage.stage2_output_tokens:,} out | "
        f"Total {total_in:,} in / {total_out:,} out"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = resolve_runtime_config(args)
    except ConfigError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.command == "run":
        return cmd_run(args, config)
    if args.command == "rebuild":
        return cmd_rebuild(args, config)
    if args.command == "inspect":
        return cmd_inspect(args, config)
    if args.command == "status":
        return cmd_status(args, config)

    print(f"Unknown command: {args.command}", file=sys.stderr)
    return 2
