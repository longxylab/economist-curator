"""Bounded concurrent judging pipeline with atomic checkpointing, live progress, and crash recovery."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import concurrent.futures
from pathlib import Path
import sys
import threading
from typing import TextIO, TypeVar

import pymupdf

from economist_curator.config import AppConfig
from economist_curator.judging.client import LLMClient, LLMClientError
from economist_curator.judging.stage1 import (
    extract_toc_with_llm,
    screen_article,
    select_toc_fallback_pages,
)
from economist_curator.judging.stage2 import judge_article
from economist_curator.models import ArticleRecord, ArticleStatus, IssueRecord, TokenUsage
from economist_curator.pdf.discovery import DiscoveredIssue, PdfDiscoveryError, discover_inbox
from economist_curator.pdf.exporter import (
    PdfExportError,
    build_exported_pdf_ownership,
    export_article_pdf,
)
from economist_curator.pdf.parser import ParsedIssue, parse_issue
from economist_curator.storage.html_render import write_index_html
from economist_curator.storage.store import (
    IssueStore,
    StoreError,
    articles_needing_stage1,
    articles_needing_stage2,
)

R = TypeVar("R")

EXIT_INTERRUPTED = 130


class ProgressReporter:
    """Live terminal progress and token reporter supporting both TTY and non-TTY output."""

    def __init__(
        self,
        *,
        stream: TextIO | None = None,
        err_stream: TextIO | None = None,
        is_tty: bool | None = None,
    ) -> None:
        self._out = stream if stream is not None else sys.stdout
        self._err = err_stream if err_stream is not None else sys.stderr
        if is_tty is None:
            isatty_fn = getattr(self._out, "isatty", None)
            self._is_tty = bool(isatty_fn()) if callable(isatty_fn) else False
        else:
            self._is_tty = is_tty
        self._inline_active = False

    def _clear_inline(self) -> None:
        if self._inline_active:
            self._out.write("\r\x1b[K")
            self._out.flush()
            self._inline_active = False

    def info(self, message: str) -> None:
        self._clear_inline()
        self._out.write(f"{message}\n")
        self._out.flush()

    def error(self, message: str) -> None:
        self._clear_inline()
        self._err.write(f"{message}\n")
        self._err.flush()

    def _emit_live(self, line: str) -> None:
        if self._is_tty:
            self._out.write(f"\r\x1b[K{line}")
            self._out.flush()
            self._inline_active = True
        else:
            self._out.write(f"{line}\n")
            self._out.flush()

    def issue_skipped(self, idx: int, total: int, issue_date: str) -> None:
        self.info(f"[{idx}/{total}] {issue_date} -> skipped (already completed)")

    def issue_started(
        self,
        idx: int,
        total: int,
        issue: IssueRecord,
        *,
        resumed: bool = False,
    ) -> None:
        resume_note = " (resumed)" if resumed else ""
        self.info(
            f"[{idx}/{total}] {issue.issue_date} ({issue.page_count} pp.) -> "
            f"{len(issue.articles)} articles extracted{resume_note}"
        )

    def stage1_progress(
        self,
        *,
        done: int,
        total: int,
        candidates: int,
        failed: int,
        usage: TokenUsage,
        model: str,
    ) -> None:
        fail_part = f", {failed} failed" if failed else ""
        self._emit_live(
            f"  Stage 1 ({model}): {done}/{total} done "
            f"({candidates} candidates{fail_part}) | "
            f"tokens: {usage.stage1_input_tokens:,} in / {usage.stage1_output_tokens:,} out"
        )

    def stage1_summary(
        self,
        *,
        done: int,
        total: int,
        candidates: int,
        model: str,
        usage: TokenUsage,
        capped_out: int = 0,
        headlines_fixed: int = 0,
    ) -> None:
        pct = round((candidates / total) * 100) if total else 0
        notes: list[str] = []
        if capped_out > 0:
            notes.append(f"{capped_out} capped")
        if headlines_fixed > 0:
            notes.append(f"{headlines_fixed} headline(s) fixed")
        note_suffix = f" [{', '.join(notes)}]" if notes else ""
        self.info(
            f"Stage 1 ({model}): {done}/{total} done -> {candidates} candidates ({pct}%){note_suffix} | "
            f"tokens: {usage.stage1_input_tokens:,} in / {usage.stage1_output_tokens:,} out"
        )

    def stage2_progress(
        self,
        *,
        done: int,
        total: int,
        selected: int,
        failed: int,
        usage: TokenUsage,
        model: str,
        last_score: float | None = None,
    ) -> None:
        fail_part = f", {failed} failed" if failed else ""
        score_part = f" | last: {last_score:.1f}" if last_score is not None else ""
        self._emit_live(
            f"  Stage 2 ({model}): {done}/{total} done "
            f"({selected} selected{fail_part}) | "
            f"tokens: {usage.stage2_input_tokens:,} in / {usage.stage2_output_tokens:,} out"
            f"{score_part}"
        )

    def stage2_summary(
        self,
        *,
        done: int,
        total: int,
        selected: int,
        threshold: float,
        model: str,
        usage: TokenUsage,
    ) -> None:
        self.info(
            f"Stage 2 ({model}): {done}/{total} done -> "
            f"{selected} selected (>= {threshold:.1f}) | "
            f"tokens: {usage.stage2_input_tokens:,} in / {usage.stage2_output_tokens:,} out"
        )

    def issue_exported(self, exported_count: int) -> None:
        self.info(f"Exported {exported_count} PDF(s), updated index.html")

    def run_summary(
        self,
        *,
        issues_processed: int,
        issues_skipped: int,
        issues_failed: int,
        total_screened: int,
        total_judged: int,
        total_selected: int,
        total_article_failures: int,
        usage: TokenUsage,
        config: AppConfig,
    ) -> None:
        self.info(
            f"Run complete: {issues_processed} processed, {issues_skipped} skipped, "
            f"{issues_failed} failed | "
            f"Articles: {total_screened} screened, {total_judged} judged, "
            f"{total_selected} selected, {total_article_failures} article failure(s)"
        )
        self.info(
            f"Tokens ({config.models.stage1}): "
            f"{usage.stage1_input_tokens:,} in / {usage.stage1_output_tokens:,} out | "
            f"({config.models.stage2}): "
            f"{usage.stage2_input_tokens:,} in / {usage.stage2_output_tokens:,} out"
        )

    def interrupted(
        self,
        *,
        issue_date: str | None,
        issues_processed: int,
        issues_skipped: int,
        issues_failed: int,
        total_screened: int,
        total_judged: int,
        total_selected: int,
        total_article_failures: int,
        usage: TokenUsage,
        config: AppConfig,
    ) -> None:
        issue_part = f" for {issue_date}" if issue_date else ""
        self.error(
            f"Interrupted by user (Ctrl+C). Atomic checkpoint saved{issue_part}; "
            "re-run 'economist-curator run' to resume."
        )
        self.info(
            f"Run interrupted: {issues_processed} processed, {issues_skipped} skipped, "
            f"{issues_failed} failed | "
            f"Articles: {total_screened} screened, {total_judged} judged, "
            f"{total_selected} selected, {total_article_failures} article failure(s)"
        )
        self.info(
            f"Tokens ({config.models.stage1}): "
            f"{usage.stage1_input_tokens:,} in / {usage.stage1_output_tokens:,} out | "
            f"({config.models.stage2}): "
            f"{usage.stage2_input_tokens:,} in / {usage.stage2_output_tokens:,} out"
        )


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


def parse_issue_with_toc_fallback(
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


def _run_bounded_tasks(
    items: Sequence[ArticleRecord],
    *,
    worker_fn: Callable[[ArticleRecord, threading.Event], R],
    on_complete: Callable[[ArticleRecord, R | None, Exception | None], None],
    concurrency: int,
) -> None:
    """Execute per-article workers under a strict semaphore + bounded rolling pool.

    Workers perform only pure read/network work; all IssueRecord mutations,
    token updates, atomic checkpoints, and progress prints run sequentially
    on the main thread inside ``on_complete``.
    """
    if not items:
        return

    max_workers = max(1, int(concurrency))
    cancel_event = threading.Event()
    semaphore = threading.BoundedSemaphore(max_workers)
    executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="curator-worker",
    )

    def _wrapped(
        article: ArticleRecord,
    ) -> tuple[ArticleRecord, R | None, Exception | None, bool]:
        if cancel_event.is_set():
            return article, None, None, True
        with semaphore:
            if cancel_event.is_set():
                return article, None, None, True
            try:
                result = worker_fn(article, cancel_event)
                return article, result, None, False
            except KeyboardInterrupt:
                cancel_event.set()
                raise
            except Exception as exc:
                return article, None, exc, False

    pending_iter = iter(items)
    in_flight: dict[
        concurrent.futures.Future[tuple[ArticleRecord, R | None, Exception | None, bool]],
        ArticleRecord,
    ] = {}

    def _refill() -> None:
        while len(in_flight) < max_workers and not cancel_event.is_set():
            try:
                next_article = next(pending_iter)
            except StopIteration:
                break
            fut = executor.submit(_wrapped, next_article)
            in_flight[fut] = next_article

    interrupted = False
    try:
        _refill()
        while in_flight:
            done, _ = concurrent.futures.wait(
                in_flight.keys(),
                timeout=0.05,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                continue
            for fut in done:
                in_flight.pop(fut, None)
                article, res, err, was_cancelled = fut.result()
                if not was_cancelled:
                    on_complete(article, res, err)
            _refill()
    except KeyboardInterrupt:
        interrupted = True
        cancel_event.set()
        # Preserve any already-finished work before tearing down the pool
        for fut in list(in_flight.keys()):
            if not fut.done() or fut.cancelled():
                continue
            in_flight.pop(fut, None)
            try:
                article, res, err, was_cancelled = fut.result()
            except BaseException:
                continue
            if not was_cancelled:
                on_complete(article, res, err)
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not interrupted:
            executor.shutdown(wait=True)


def run_pipeline(
    target: Path,
    *,
    config: AppConfig,
    client: LLMClient,
    stage1_prompt: str,
    stage2_prompt: str | None,
    force: bool = False,
    stage1_only: bool = False,
    reporter: ProgressReporter | None = None,
) -> int:
    """Run the full concurrent Economist Curator pipeline with atomic resume and recovery."""
    rep = reporter if reporter is not None else ProgressReporter()

    try:
        discovery = discover_inbox(target)
    except PdfDiscoveryError as exc:
        rep.error(f"Error: {exc}")
        return 1

    if not discovery.issues and not discovery.errors:
        rep.info(f"No PDF files found in {target}.")
        return 0

    store = IssueStore(config.paths.output_dir)
    pdf_lock = threading.RLock()
    concurrency = max(1, config.judging.concurrency)

    total = len(discovery.issues)
    issues_processed = 0
    issues_skipped = 0
    issues_failed = 0
    total_screened = 0
    total_judged = 0
    total_selected = 0
    total_article_failures = 0
    run_usage = TokenUsage()
    current_issue: IssueRecord | None = None

    try:
        for idx, discovered in enumerate(discovery.issues, start=1):
            try:
                should_skip = store.should_skip_issue(
                    discovered.issue_date,
                    discovered.source_sha256,
                    force=force,
                )
            except StoreError as exc:
                issues_failed += 1
                rep.error(f"Error reading state for '{discovered.filename}': {exc}")
                continue

            if should_skip:
                issues_skipped += 1
                rep.issue_skipped(idx, total, discovered.issue_date)
                continue

            try:
                parsed, toc_in, toc_out = parse_issue_with_toc_fallback(
                    discovered,
                    config=config,
                    client=client,
                )
            except LLMClientError as exc:
                run_usage.stage1_input_tokens += exc.input_tokens
                run_usage.stage1_output_tokens += exc.output_tokens
                issues_failed += 1
                rep.error(
                    f"Error extracting TOC via LLM fallback for '{discovered.filename}': {exc}"
                )
                continue
            except (pymupdf.FileDataError, RuntimeError, OSError, ValueError) as exc:
                issues_failed += 1
                rep.error(f"Error parsing '{discovered.filename}': {exc}")
                continue

            run_usage.stage1_input_tokens += toc_in
            run_usage.stage1_output_tokens += toc_out

            if not parsed.articles:
                issues_failed += 1
                rep.error(
                    f"Error: Could not extract any editorial articles from '{discovered.filename}' "
                    f"({discovered.issue_date}); skipping issue."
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
                    force=force,
                )
            except StoreError as exc:
                issues_failed += 1
                rep.error(f"Error preparing state for {parsed.issue_date}: {exc}")
                continue

            issue = plan.issue
            current_issue = issue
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

            rep.issue_started(idx, total, issue, resumed=plan.resumed)

            try:
                store.checkpoint_issue(issue)
            except StoreError as exc:
                issues_failed += 1
                current_issue = None
                rep.error(f"Error checkpointing {issue.issue_date}: {exc}")
                continue

            # Stage 1B: Bounded concurrent text screening
            valid_headlines_by_article = {
                item.record.article_id: list(item.page_display_headlines)
                for item in parsed.articles
                if item.page_display_headlines
            }
            pending_stage1 = articles_needing_stage1(
                issue,
                stage1_cutoff=config.judging.stage1_cutoff,
            )
            stage1_inputs = {
                article.article_id: (
                    extracted_by_id[article.article_id].body_text
                    if article.article_id in extracted_by_id
                    else "",
                    _is_shared_article(article),
                    tuple(_neighbor_headlines(article)),
                )
                for article in pending_stage1
            }

            def _stage1_worker(article: ArticleRecord, _cancel: threading.Event):
                body_text, shared_flag, neighbors = stage1_inputs[article.article_id]
                return screen_article(
                    client,
                    article,
                    body_text,
                    issue_date=issue.issue_date,
                    config=config,
                    system_prompt=stage1_prompt,
                    shared_page=shared_flag,
                    neighbor_headlines=neighbors,
                )

            def _on_stage1_complete(
                article: ArticleRecord,
                s1_res: object | None,
                exc: Exception | None,
            ) -> None:
                nonlocal total_screened, total_article_failures
                if exc is not None:
                    article.status = ArticleStatus.FAILED
                    article.error = f"Stage 1 failed: {exc}"
                    if isinstance(exc, LLMClientError):
                        issue.usage.stage1_input_tokens += exc.input_tokens
                        issue.usage.stage1_output_tokens += exc.output_tokens
                        run_usage.stage1_input_tokens += exc.input_tokens
                        run_usage.stage1_output_tokens += exc.output_tokens
                    total_article_failures += 1
                    rep.error(
                        f"  Stage 1 error [{article.article_id} {article.headline}]: {exc}"
                    )
                elif s1_res is not None:
                    article.apply_stage1(
                        s1_res.parsed,  # type: ignore[attr-defined]
                        cutoff=config.judging.stage1_cutoff,
                        valid_page_headlines=valid_headlines_by_article.get(article.article_id),
                    )
                    issue.usage.stage1_input_tokens += s1_res.input_tokens  # type: ignore[attr-defined]
                    issue.usage.stage1_output_tokens += s1_res.output_tokens  # type: ignore[attr-defined]
                    run_usage.stage1_input_tokens += s1_res.input_tokens  # type: ignore[attr-defined]
                    run_usage.stage1_output_tokens += s1_res.output_tokens  # type: ignore[attr-defined]
                    total_screened += 1

                try:
                    store.checkpoint_issue(issue)
                except StoreError as ckpt_exc:
                    rep.error(
                        f"Warning: Failed to checkpoint {issue.issue_date} after Stage 1: {ckpt_exc}"
                    )

                s1_completed = sum(
                    1
                    for a in issue.articles
                    if a.stage1 is not None or a.status == ArticleStatus.FAILED
                )
                s1_cands = sum(
                    1
                    for a in issue.articles
                    if a.stage1 is not None
                    and a.stage1.should_advance(cutoff=config.judging.stage1_cutoff)
                )
                s1_fails = sum(
                    1
                    for a in issue.articles
                    if a.status == ArticleStatus.FAILED and a.stage1 is None
                )
                rep.stage1_progress(
                    done=s1_completed,
                    total=len(issue.articles),
                    candidates=s1_cands,
                    failed=s1_fails,
                    usage=issue.usage,
                    model=config.models.stage1,
                )

            _run_bounded_tasks(
                pending_stage1,
                worker_fn=_stage1_worker,
                on_complete=_on_stage1_complete,
                concurrency=concurrency,
            )

            # Enforce score cutoff, per-issue Stage 1 safety guardrail, and headline verification
            retriage_summary = issue.retriage_stage1(
                cutoff=config.judging.stage1_cutoff,
                max_pass_rate=config.judging.stage1_max_pass_rate,
                max_candidates=config.judging.stage1_max_candidates,
                valid_headlines_by_article=valid_headlines_by_article,
                fix_headlines=True,
            )
            try:
                store.checkpoint_issue(issue)
            except StoreError as ckpt_exc:
                rep.error(
                    f"Warning: Failed to checkpoint {issue.issue_date} after Stage 1 retriage: {ckpt_exc}"
                )

            s1_done = sum(1 for a in issue.articles if a.stage1 is not None)
            s1_candidates = retriage_summary.already_judged + retriage_summary.after_candidates
            rep.stage1_summary(
                done=s1_done,
                total=len(issue.articles),
                candidates=s1_candidates,
                model=config.models.stage1,
                usage=issue.usage,
                capped_out=retriage_summary.capped_out,
                headlines_fixed=retriage_summary.headlines_fixed,
            )

            if stage1_only:
                try:
                    store.checkpoint_issue(issue)
                    all_issues = store.load_all_issues()
                    catalog = store.compile_and_save_catalog(all_issues)
                    write_index_html(catalog, store.index_html_path)
                except (StoreError, OSError) as exc:
                    issues_failed += 1
                    current_issue = None
                    rep.error(f"Error saving catalog after Stage 1: {exc}")
                    continue
                current_issue = None
                issues_processed += 1
                continue

            # Stage 2: Bounded concurrent strict multimodal rubric judging
            pending_stage2 = articles_needing_stage2(
                issue,
                stage1_cutoff=config.judging.stage1_cutoff,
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
            stage2_inputs = {
                article.article_id: (
                    extracted_by_id[article.article_id].body_text
                    if article.article_id in extracted_by_id
                    else "",
                    _is_shared_article(article),
                    tuple(_neighbor_headlines(article)),
                )
                for article in pending_stage2
            }

            def _stage2_worker(article: ArticleRecord, _cancel: threading.Event):
                body_text, shared_flag, neighbors = stage2_inputs[article.article_id]
                return judge_article(
                    client,
                    discovered.path,
                    article,
                    body_text,
                    issue_date=issue.issue_date,
                    config=config,
                    system_prompt=stage2_prompt,
                    shared_page=shared_flag,
                    neighbor_headlines=neighbors,
                    pdf_lock=pdf_lock,
                )

            def _on_stage2_complete(
                article: ArticleRecord,
                s2_res: object | None,
                exc: Exception | None,
            ) -> None:
                nonlocal total_judged, total_article_failures
                last_score: float | None = None
                if exc is not None:
                    article.status = ArticleStatus.FAILED
                    article.error = f"Stage 2 failed: {exc}"
                    if isinstance(exc, LLMClientError):
                        issue.usage.stage2_input_tokens += exc.input_tokens
                        issue.usage.stage2_output_tokens += exc.output_tokens
                        run_usage.stage2_input_tokens += exc.input_tokens
                        run_usage.stage2_output_tokens += exc.output_tokens
                    total_article_failures += 1
                    rep.error(
                        f"  Stage 2 error [{article.article_id} {article.display_headline}]: {exc}"
                    )
                elif s2_res is not None:
                    article.apply_stage2(s2_res.parsed, threshold=config.judging.threshold)  # type: ignore[attr-defined]
                    issue.usage.stage2_input_tokens += s2_res.input_tokens  # type: ignore[attr-defined]
                    issue.usage.stage2_output_tokens += s2_res.output_tokens  # type: ignore[attr-defined]
                    run_usage.stage2_input_tokens += s2_res.input_tokens  # type: ignore[attr-defined]
                    run_usage.stage2_output_tokens += s2_res.output_tokens  # type: ignore[attr-defined]
                    total_judged += 1
                    last_score = s2_res.parsed.total_score  # type: ignore[attr-defined]

                try:
                    store.checkpoint_issue(issue)
                except StoreError as ckpt_exc:
                    rep.error(
                        f"Warning: Failed to checkpoint {issue.issue_date} after Stage 2: {ckpt_exc}"
                    )

                s2_completed = sum(
                    1
                    for a in issue.articles
                    if a.status == ArticleStatus.JUDGED
                    or (
                        a.status == ArticleStatus.FAILED
                        and a.stage1 is not None
                        and a.stage1.should_advance(cutoff=config.judging.stage1_cutoff)
                    )
                )
                s2_fails = sum(
                    1
                    for a in issue.articles
                    if a.status == ArticleStatus.FAILED
                    and a.stage1 is not None
                    and a.stage1.should_advance(cutoff=config.judging.stage1_cutoff)
                )
                rep.stage2_progress(
                    done=s2_completed,
                    total=s2_total,
                    selected=len(issue.selected_articles),
                    failed=s2_fails,
                    usage=issue.usage,
                    model=config.models.stage2,
                    last_score=last_score,
                )

            _run_bounded_tasks(
                pending_stage2,
                worker_fn=_stage2_worker,
                on_complete=_on_stage2_complete,
                concurrency=concurrency,
            )

            s2_done = sum(1 for a in issue.articles if a.status == ArticleStatus.JUDGED)
            issue_selected_count = len(issue.selected_articles)
            rep.stage2_summary(
                done=s2_done,
                total=s2_total,
                selected=issue_selected_count,
                threshold=config.judging.threshold,
                model=config.models.stage2,
                usage=issue.usage,
            )

            # Stage 3: Export selected standalone full-page PDFs (main thread, lossless)
            exported_now = 0
            existing_all = store.load_all_issues()
            other_issues = [item for item in existing_all if item.issue_date != issue.issue_date]
            if force and plan.previous_exported_pdfs:
                _prune_previous_issue_exports(
                    plan.previous_exported_pdfs,
                    other_issues=other_issues,
                    output_dir=store.output_dir,
                )

            ownership = build_exported_pdf_ownership([*other_issues, issue])
            articles_to_export = [
                article
                for article in issue.articles
                if article.selected
                and (
                    force
                    or not article.exported_pdf
                    or not (store.output_dir / article.exported_pdf).is_file()
                )
            ]
            if articles_to_export:
                try:
                    src_doc = pymupdf.open(discovered.path)
                except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
                    issues_failed += 1
                    rep.error(
                        f"Error reopening '{discovered.filename}' for PDF export: {exc}"
                    )
                else:
                    try:
                        for article in articles_to_export:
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
                                rep.error(
                                    f"Warning: Failed to export '{article.display_headline}' "
                                    f"({article.article_id}): {exc}"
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
                current_issue = None
                rep.error(f"Error updating catalog for {issue.issue_date}: {exc}")
                continue

            rep.issue_exported(exported_now)
            current_issue = None
            issues_processed += 1
            total_selected += len(issue.selected_articles)

    except KeyboardInterrupt:
        interrupted_date: str | None = None
        if current_issue is not None:
            interrupted_date = current_issue.issue_date
            try:
                store.checkpoint_issue(current_issue)
            except StoreError as ckpt_exc:
                rep.error(
                    f"Warning: Failed to save final interrupt checkpoint for "
                    f"{current_issue.issue_date}: {ckpt_exc}"
                )
        rep.interrupted(
            issue_date=interrupted_date,
            issues_processed=issues_processed,
            issues_skipped=issues_skipped,
            issues_failed=issues_failed + len(discovery.errors),
            total_screened=total_screened,
            total_judged=total_judged,
            total_selected=total_selected,
            total_article_failures=total_article_failures,
            usage=run_usage,
            config=config,
        )
        return EXIT_INTERRUPTED

    for failure in discovery.errors:
        rep.error(f"Error discovering '{failure.path.name}': {failure.error}")

    rep.run_summary(
        issues_processed=issues_processed,
        issues_skipped=issues_skipped,
        issues_failed=issues_failed + len(discovery.errors),
        total_screened=total_screened,
        total_judged=total_judged,
        total_selected=total_selected,
        total_article_failures=total_article_failures,
        usage=run_usage,
        config=config,
    )
    has_errors = bool(discovery.errors or issues_failed or total_article_failures)
    return 1 if has_errors else 0
