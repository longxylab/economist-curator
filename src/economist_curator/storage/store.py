"""Atomic JSON persistence, per-issue checkpointing, and resume state management."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
import os
from pathlib import Path
import re
import tempfile
import threading

from pydantic import ValidationError

from economist_curator.models import (
    ArticleRecord,
    ArticleStatus,
    Catalog,
    ConfigSnapshot,
    IssueRecord,
    IssueStatus,
    TokenUsage,
)

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class StoreError(Exception):
    """Raised when reading, validating, or writing persisted JSON state fails."""


@dataclass(frozen=True)
class IssueRunPlan:
    """Result of preparing an issue for execution against existing persisted state."""

    issue: IssueRecord
    skipped: bool = False
    resumed: bool = False
    previous_exported_pdfs: list[str] = field(default_factory=list)


def _validate_issue_date(issue_date: str) -> str:
    if not _ISO_DATE_RE.match(issue_date):
        raise StoreError(f"Invalid issue date '{issue_date}': expected YYYY-MM-DD")
    try:
        date.fromisoformat(issue_date)
    except ValueError as exc:
        raise StoreError(f"Invalid calendar date '{issue_date}': {exc}") from exc
    return issue_date


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Atomically write bytes to ``path`` using a same-directory temp file + os.replace."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
    return target


def atomic_write_text(path: Path | str, text: str, *, encoding: str = "utf-8") -> Path:
    """Atomically write UTF-8 text to ``path``."""
    return atomic_write_bytes(path, text.encode(encoding))


def articles_needing_stage1(
    issue: IssueRecord,
    *,
    stage1_cutoff: float | None = None,
) -> list[ArticleRecord]:
    """Return articles that still require Stage 1 screening (extracted or Stage 1 failed)."""
    cutoff = (
        stage1_cutoff
        if stage1_cutoff is not None
        else issue.config_snapshot.stage1_cutoff
    )
    pending: list[ArticleRecord] = []
    for article in issue.articles:
        if article.status == ArticleStatus.EXTRACTED:
            pending.append(article)
        elif article.status == ArticleStatus.FAILED:
            if article.stage1 is None or not article.stage1.should_advance(cutoff=cutoff):
                pending.append(article)
    return pending


def articles_needing_stage2(
    issue: IssueRecord,
    *,
    stage1_cutoff: float | None = None,
) -> list[ArticleRecord]:
    """Return articles that require Stage 2 judging (screened_in or Stage 2 failed)."""
    cutoff = (
        stage1_cutoff
        if stage1_cutoff is not None
        else issue.config_snapshot.stage1_cutoff
    )
    pending: list[ArticleRecord] = []
    for article in issue.articles:
        if article.status == ArticleStatus.SCREENED_IN:
            pending.append(article)
        elif (
            article.status == ArticleStatus.FAILED
            and article.stage1 is not None
            and article.stage1.should_advance(cutoff=cutoff)
        ):
            pending.append(article)
    return pending


class IssueStore:
    """Thread-safe filesystem repository for per-issue JSON state and compiled catalog JSON."""

    def __init__(self, output_dir: Path | str) -> None:
        self.output_dir = Path(output_dir).expanduser()
        self._lock = threading.RLock()

    @property
    def data_dir(self) -> Path:
        return self.output_dir / "data"

    @property
    def issues_dir(self) -> Path:
        return self.data_dir / "issues"

    @property
    def catalog_path(self) -> Path:
        return self.data_dir / "catalog.json"

    @property
    def index_html_path(self) -> Path:
        return self.output_dir / "index.html"

    def issue_path(self, issue_date: str) -> Path:
        validated = _validate_issue_date(issue_date)
        return self.issues_dir / f"{validated}.json"

    def load_issue(self, issue_date: str) -> IssueRecord | None:
        """Load one persisted IssueRecord by YYYY-MM-DD, or return None if absent."""
        with self._lock:
            path = self.issue_path(issue_date)
            if not path.is_file():
                return None
            try:
                raw = path.read_text(encoding="utf-8")
                return IssueRecord.model_validate_json(raw)
            except (OSError, ValidationError, ValueError) as exc:
                raise StoreError(f"Failed to load issue JSON '{path}': {exc}") from exc

    def save_issue(self, issue: IssueRecord) -> Path:
        """Persist an IssueRecord atomically to data/issues/YYYY-MM-DD.json."""
        with self._lock:
            path = self.issue_path(issue.issue_date)
            payload = issue.model_dump_json(indent=2) + "\n"
            try:
                return atomic_write_text(path, payload)
            except OSError as exc:
                raise StoreError(f"Failed to write issue JSON '{path}': {exc}") from exc

    def checkpoint_issue(
        self,
        issue: IssueRecord,
        *,
        now: datetime | None = None,
    ) -> Path:
        """Recompute issue status, refresh processed_at, and atomically checkpoint to disk."""
        with self._lock:
            issue.update_status()
            issue.processed_at = now or datetime.now().astimezone()
            return self.save_issue(issue)

    def list_issue_dates(self) -> list[str]:
        """Return chronologically sorted YYYY-MM-DD issue dates present on disk."""
        if not self.issues_dir.is_dir():
            return []
        dates: list[str] = []
        for entry in self.issues_dir.iterdir():
            if not entry.is_file() or entry.suffix != ".json":
                continue
            stem = entry.stem
            if not _ISO_DATE_RE.match(stem):
                continue
            try:
                date.fromisoformat(stem)
            except ValueError:
                continue
            dates.append(stem)
        dates.sort()
        return dates

    def load_all_issues(self) -> list[IssueRecord]:
        """Load all persisted IssueRecords in chronological order."""
        issues: list[IssueRecord] = []
        for issue_date in self.list_issue_dates():
            loaded = self.load_issue(issue_date)
            if loaded is not None:
                issues.append(loaded)
        return issues

    def save_catalog(self, catalog: Catalog) -> Path:
        """Persist a compiled Catalog atomically to data/catalog.json."""
        with self._lock:
            payload = catalog.model_dump_json(indent=2) + "\n"
            try:
                return atomic_write_text(self.catalog_path, payload)
            except OSError as exc:
                raise StoreError(f"Failed to write catalog JSON '{self.catalog_path}': {exc}") from exc

    def load_catalog(self) -> Catalog | None:
        """Load data/catalog.json if present, or return None."""
        with self._lock:
            if not self.catalog_path.is_file():
                return None
            try:
                raw = self.catalog_path.read_text(encoding="utf-8")
                return Catalog.model_validate_json(raw)
            except (OSError, ValidationError, ValueError) as exc:
                raise StoreError(f"Failed to load catalog JSON '{self.catalog_path}': {exc}") from exc

    def compile_and_save_catalog(
        self,
        issues: Sequence[IssueRecord] | None = None,
        *,
        generated_at: datetime | None = None,
    ) -> Catalog:
        """Compile Catalog from saved (or supplied) issues and write data/catalog.json atomically."""
        with self._lock:
            resolved_issues = list(issues) if issues is not None else self.load_all_issues()
            catalog = Catalog.from_issues(resolved_issues, generated_at=generated_at)
            self.save_catalog(catalog)
            return catalog

    def should_skip_issue(
        self,
        issue_date: str,
        source_sha256: str,
        *,
        force: bool = False,
    ) -> bool:
        """Return True if the issue is already completed for the exact source PDF hash."""
        if force:
            return False
        existing = self.load_issue(issue_date)
        return existing is not None and existing.is_complete_for_sha(source_sha256)

    def prepare_issue_for_run(
        self,
        *,
        issue_date: str,
        source_filename: str,
        source_sha256: str,
        page_count: int,
        extracted_articles: Sequence[ArticleRecord],
        config_snapshot: ConfigSnapshot,
        force: bool = False,
    ) -> IssueRunPlan:
        """Create or resume an IssueRecord according to persisted state, SHA-256, and --force."""
        existing = self.load_issue(issue_date)
        previous_exports = (
            [a.exported_pdf for a in existing.articles if a.exported_pdf]
            if existing is not None
            else []
        )

        if existing is not None and not force and existing.is_complete_for_sha(source_sha256):
            return IssueRunPlan(
                issue=existing,
                skipped=True,
                resumed=False,
                previous_exported_pdfs=previous_exports,
            )

        if existing is not None and not force and existing.source_sha256 == source_sha256:
            existing_by_id = {article.article_id: article for article in existing.articles}
            merged: list[ArticleRecord] = []
            for extracted in extracted_articles:
                prev = existing_by_id.get(extracted.article_id)
                if prev is not None:
                    merged.append(prev.model_copy(deep=True))
                else:
                    merged.append(extracted.model_copy(deep=True))

            resumed_issue = IssueRecord(
                schema_version=existing.schema_version,
                issue_date=issue_date,
                source_filename=source_filename,
                source_sha256=source_sha256,
                page_count=page_count,
                status=existing.status,
                processed_at=existing.processed_at,
                config_snapshot=config_snapshot,
                usage=existing.usage.model_copy(deep=True),
                articles=merged,
            )
            resumed_issue.update_status()
            return IssueRunPlan(
                issue=resumed_issue,
                skipped=False,
                resumed=True,
                previous_exported_pdfs=previous_exports,
            )

        fresh_issue = IssueRecord(
            issue_date=issue_date,
            source_filename=source_filename,
            source_sha256=source_sha256,
            page_count=page_count,
            status=IssueStatus.IN_PROGRESS,
            processed_at=None,
            config_snapshot=config_snapshot,
            usage=TokenUsage(),
            articles=[article.model_copy(deep=True) for article in extracted_articles],
        )
        return IssueRunPlan(
            issue=fresh_issue,
            skipped=False,
            resumed=False,
            previous_exported_pdfs=previous_exports,
        )
