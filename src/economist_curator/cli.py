"""Command-line interface for Economist Curator."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

from economist_curator.config import AppConfig, ConfigError, load_config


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


def cmd_run(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator run` (implemented in later phases)."""
    _ = (args, config)
    print("Command 'run' is not yet implemented.", file=sys.stderr)
    return 1


def cmd_rebuild(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator rebuild` (implemented in later phases)."""
    _ = (args, config)
    print("Command 'rebuild' is not yet implemented.", file=sys.stderr)
    return 1


def cmd_inspect(args: argparse.Namespace, config: AppConfig) -> int:
    """Handler for `economist-curator inspect` (implemented in later phases)."""
    _ = (args, config)
    print("Command 'inspect' is not yet implemented.", file=sys.stderr)
    return 1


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
