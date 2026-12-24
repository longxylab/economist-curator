"""Command-line interface for Economist Curator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import re
import sys

from economist_curator.config import AppConfig, ConfigError, load_config
from economist_curator.pdf.discovery import PdfDiscoveryError, discover_inbox, discover_issue
from economist_curator.pdf.parser import ParsedIssue, parse_issue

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
            "using a two-stage Gemini funnel, and build a must-read archive (>= 9.0/10)."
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
        "--force",
        action="store_true",
        help="Reprocess issues even if already completed with matching SHA-256.",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse PDFs and slice articles without calling Gemini or writing outputs.",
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
        help="Maximum concurrent Gemini requests.",
    )
    run_parser.add_argument(
        "--stage1-model",
        type=str,
        default=None,
        help="Override Stage 1 Flash-tier Gemini model ID.",
    )
    run_parser.add_argument(
        "--stage2-model",
        type=str,
        default=None,
        help="Override Stage 2 Pro-tier Gemini model ID.",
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


def cmd_run(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator run`."""
    if not args.dry_run:
        print("Command 'run' (live judging) is not yet implemented.", file=sys.stderr)
        return 1

    target = Path(args.target).expanduser() if args.target else config.paths.inbox_dir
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


def cmd_rebuild(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator rebuild` (implemented in later phases)."""
    _ = (args, config)
    print("Command 'rebuild' is not yet implemented.", file=sys.stderr)
    return 1


def cmd_inspect(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator inspect <TARGET>`."""
    target_str = str(args.target)
    if _ISO_DATE_RE.match(target_str) and not Path(target_str).expanduser().is_file():
        print("Command 'inspect' for saved issue dates is not yet implemented.", file=sys.stderr)
        return 1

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
    """Handler for `economist-curator status` (implemented in later phases)."""
    _ = (args, config)
    print("Command 'status' is not yet implemented.", file=sys.stderr)
    return 1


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
