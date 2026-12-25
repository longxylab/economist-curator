"""Pydantic domain models for rubric scoring, judging results, issue state, and catalog."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import StrEnum
import math
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_QUOTE_NORMALIZE_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
    }
)


def _normalize_title_for_compare(text: str) -> str:
    return " ".join(text.translate(_QUOTE_NORMALIZE_TABLE).strip().lower().split())


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean value is not a valid numeric score")
    return value


def _validate_half_step(value: float, max_value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Score must be a finite number")
    if value < 0.0 or value > max_value:
        raise ValueError(f"Score must be between 0.0 and {max_value}")
    if Decimal(str(value)) % Decimal("0.5") != 0:
        raise ValueError("Score must be a multiple of 0.5")
    normalized = round(float(value), 1)
    return 0.0 if normalized == 0.0 else normalized


def _validate_non_empty_text(value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Field must be a non-empty string")
    return cleaned


class ArticleStatus(StrEnum):
    """Per-article processing state machine for resumability."""

    EXTRACTED = "extracted"
    SCREENED_OUT = "screened_out"
    SCREENED_IN = "screened_in"
    JUDGED = "judged"
    FAILED = "failed"


class IssueStatus(StrEnum):
    """Per-issue processing state."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    PARTIAL_ERROR = "partial_error"


class RubricScores(BaseModel):
    """Four-dimension rubric sub-scores in 0.5-point increments (max 10.0)."""

    info_gain: float = Field(description="信息增量 (0.0 to 3.0 in 0.5 increments)")
    evidence_argument: float = Field(description="证据与论证 (0.0 to 3.0 in 0.5 increments)")
    long_term_value: float = Field(description="长期价值 (0.0 to 2.0 in 0.5 increments)")
    reading_roi: float = Field(description="阅读回报 (0.0 to 2.0 in 0.5 increments)")

    @field_validator(
        "info_gain",
        "evidence_argument",
        "long_term_value",
        "reading_roi",
        mode="before",
    )
    @classmethod
    def _no_bool_scores(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("info_gain", "evidence_argument")
    @classmethod
    def _validate_three_point_dimension(cls, value: float) -> float:
        return _validate_half_step(value, max_value=3.0)

    @field_validator("long_term_value", "reading_roi")
    @classmethod
    def _validate_two_point_dimension(cls, value: float) -> float:
        return _validate_half_step(value, max_value=2.0)

    @property
    def total(self) -> float:
        """Deterministically compute total score from the four sub-scores."""
        total = round(
            self.info_gain
            + self.evidence_argument
            + self.long_term_value
            + self.reading_roi,
            1,
        )
        return 0.0 if total == 0.0 else total


class Stage1LLMOutput(BaseModel):
    """Structured schema returned directly by Stage 1 screening model.

    Field order is deliberate: ``signals`` and ``key_gaps`` precede
    ``preliminary_score`` and ``pass_to_stage2`` so the model articulates both
    strengths and potential 9-point gaps before scoring, in strict 0.5 steps.
    """

    confirmed_headline: str
    article_type: str
    signals: list[str] = Field(default_factory=list)
    key_gaps: str
    preliminary_score: float
    pass_to_stage2: bool
    triage_reason: str

    @field_validator("preliminary_score", mode="before")
    @classmethod
    def _no_bool_preliminary(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("preliminary_score")
    @classmethod
    def _validate_half_step_preliminary(cls, value: float) -> float:
        return _validate_half_step(value, max_value=10.0)

    @field_validator("confirmed_headline", "article_type", "key_gaps", "triage_reason")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    def to_stage1_result(self) -> Stage1Result:
        """Convert LLM output to persisted Stage1Result."""
        return Stage1Result(
            confirmed_headline=self.confirmed_headline,
            article_type=self.article_type,
            preliminary_score=self.preliminary_score,
            pass_to_stage2=self.pass_to_stage2,
            signals=list(self.signals),
            key_gaps=self.key_gaps,
            triage_reason=self.triage_reason,
        )


class Stage1Result(BaseModel):
    """Persisted output of Stage 1 text screening (backward-compatible with legacy JSON)."""

    confirmed_headline: str
    article_type: str
    preliminary_score: float
    pass_to_stage2: bool
    signals: list[str] = Field(default_factory=list)
    key_gaps: str = ""
    triage_reason: str

    @field_validator("preliminary_score", mode="before")
    @classmethod
    def _no_bool_preliminary(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("preliminary_score")
    @classmethod
    def _validate_preliminary_score(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("preliminary_score must be finite")
        if value < 0.0 or value > 10.0:
            raise ValueError("preliminary_score must be between 0.0 and 10.0")
        normalized = round(float(value), 2)
        return 0.0 if normalized == 0.0 else normalized

    @field_validator("confirmed_headline", "article_type", "triage_reason")
    @classmethod
    def _validate_required_text(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @field_validator("key_gaps")
    @classmethod
    def _clean_optional_gaps(cls, value: str) -> str:
        return value.strip()

    def should_advance(self, cutoff: float = 8.0) -> bool:
        """Score-driven pass-through rule from Stage 1 to Stage 2."""
        return self.preliminary_score >= cutoff


class Stage2LLMOutput(BaseModel):
    """Structured schema returned directly by Stage 2 Gemini judge.

    Field order is deliberate: ``standout_strength`` and ``main_weakness``
    precede ``worth_full_read`` so the model articulates both before deciding.
    """

    confirmed_headline: str
    confirmed_printed_pages: str | None = None
    scores: RubricScores
    has_irreplaceable_strength: bool
    standout_strength: str
    main_weakness: str
    worth_full_read: bool
    recommendation_reason: str

    @field_validator(
        "confirmed_headline",
        "standout_strength",
        "main_weakness",
        "recommendation_reason",
    )
    @classmethod
    def _validate_required_copy(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    def to_stage2_result(self) -> Stage2Result:
        """Convert LLM output to persisted Stage2Result with deterministic total_score."""
        return Stage2Result(
            confirmed_headline=self.confirmed_headline,
            confirmed_printed_pages=self.confirmed_printed_pages,
            scores=self.scores,
            has_irreplaceable_strength=self.has_irreplaceable_strength,
            standout_strength=self.standout_strength,
            main_weakness=self.main_weakness,
            worth_full_read=self.worth_full_read,
            recommendation_reason=self.recommendation_reason,
        )


class Stage2Result(BaseModel):
    """Persisted Stage 2 rubric judgment with verified deterministic total_score."""

    confirmed_headline: str
    confirmed_printed_pages: str | None = None
    scores: RubricScores
    total_score: float = 0.0
    has_irreplaceable_strength: bool
    standout_strength: str
    main_weakness: str
    worth_full_read: bool
    recommendation_reason: str

    @field_validator("total_score", mode="before")
    @classmethod
    def _no_bool_total(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator(
        "confirmed_headline",
        "standout_strength",
        "main_weakness",
        "recommendation_reason",
    )
    @classmethod
    def _validate_required_copy(cls, value: str) -> str:
        return _validate_non_empty_text(value)

    @model_validator(mode="after")
    def _verify_or_compute_total_score(self) -> Stage2Result:
        computed = self.scores.total
        if "total_score" in self.model_fields_set:
            if not math.isfinite(self.total_score) or abs(self.total_score - computed) > 1e-9:
                raise ValueError(
                    f"total_score ({self.total_score}) does not match sum of rubric scores ({computed})"
                )
        self.total_score = computed
        return self

    def is_selected(self, threshold: float = 9.0) -> bool:
        """Evaluate all three hard selection gates for this judgment."""
        return evaluate_selection(self, threshold=threshold)


def evaluate_selection(stage2: Stage2Result | None, threshold: float = 9.0) -> bool:
    """Deterministically enforce all three hard selection gates (缺一不可)."""
    if stage2 is None:
        return False
    return (
        stage2.total_score >= threshold
        and stage2.has_irreplaceable_strength
        and stage2.worth_full_read
    )


class ArticleRecord(BaseModel):
    """Full lifecycle record for one extracted editorial article."""

    article_id: str
    section: str
    toc_label: str
    kicker: str | None = None
    headline: str
    standfirst: str | None = None
    is_supplement: bool = False
    printed_page_start: int = Field(ge=1)
    printed_page_end: int = Field(ge=1)
    pdf_page_start: int = Field(ge=1)
    pdf_page_end: int = Field(ge=1)
    pdf_pages: list[int] | None = None
    word_count: int = Field(default=0, ge=0)
    status: ArticleStatus = ArticleStatus.EXTRACTED
    error: str | None = None
    stage1: Stage1Result | None = None
    stage2: Stage2Result | None = None
    selected: bool = False
    exported_pdf: str | None = None

    @model_validator(mode="after")
    def _validate_invariants(self) -> ArticleRecord:
        if self.printed_page_end < self.printed_page_start:
            raise ValueError("printed_page_end must be >= printed_page_start")
        if self.pdf_page_end < self.pdf_page_start:
            raise ValueError("pdf_page_end must be >= pdf_page_start")
        if self.pdf_pages is not None:
            if not self.pdf_pages:
                raise ValueError("pdf_pages cannot be empty when specified")
            if any(p < 1 for p in self.pdf_pages):
                raise ValueError("pdf_pages entries must be >= 1")
            if self.pdf_pages != sorted(set(self.pdf_pages)):
                raise ValueError("pdf_pages must be strictly increasing without duplicates")
            if self.pdf_pages[0] != self.pdf_page_start or self.pdf_pages[-1] != self.pdf_page_end:
                raise ValueError(
                    "pdf_pages must start at pdf_page_start and end at pdf_page_end"
                )
        if self.selected:
            if self.stage2 is None:
                raise ValueError("Article cannot be selected without a Stage 2 judgment")
            if not (self.stage2.has_irreplaceable_strength and self.stage2.worth_full_read):
                raise ValueError(
                    "Article cannot be selected when hard selection gates are not satisfied"
                )
        return self

    @property
    def resolved_pdf_pages(self) -> list[int]:
        """1-based editorial PDF pages covered by this article (excluding inserted ad pages)."""
        if self.pdf_pages is not None:
            return list(self.pdf_pages)
        return list(range(self.pdf_page_start, self.pdf_page_end + 1))

    def _is_corrupted_stage1_headline(
        self,
        candidate: str,
        *,
        valid_page_headlines: Sequence[str] | None = None,
    ) -> bool:
        """Return True when a text-only Stage 1 headline likely grabbed a subtitle, kicker, dateline, or caption."""
        cand_norm = _normalize_title_for_compare(candidate)
        hl_norm = _normalize_title_for_compare(self.headline)
        if not hl_norm or cand_norm == hl_norm:
            return False

        if self.standfirst:
            sf_norm = _normalize_title_for_compare(self.standfirst)
            if sf_norm and cand_norm == sf_norm and hl_norm != sf_norm:
                return True

        if self.kicker:
            kicker_norm = _normalize_title_for_compare(self.kicker)
            if kicker_norm and cand_norm == kicker_norm and hl_norm != kicker_norm:
                return True

        if valid_page_headlines:
            valid_norms = {
                _normalize_title_for_compare(h)
                for h in valid_page_headlines
                if h and h.strip()
            }
            if hl_norm in valid_norms and cand_norm not in valid_norms:
                return True

        return False

    def sanitize_stage1_headline(
        self,
        *,
        valid_page_headlines: Sequence[str] | None = None,
    ) -> bool:
        """Deterministically revert corrupted Stage 1 confirmed_headline back to PDF display headline."""
        if self.stage1 is None:
            return False
        if self._is_corrupted_stage1_headline(
            self.stage1.confirmed_headline,
            valid_page_headlines=valid_page_headlines,
        ):
            self.stage1.confirmed_headline = self.headline
            return True
        return False

    @property
    def display_headline(self) -> str:
        """Best available headline across Stage 2, sanitized Stage 1, and initial extraction."""
        if self.stage2 is not None:
            return self.stage2.confirmed_headline
        if self.stage1 is not None and not self._is_corrupted_stage1_headline(
            self.stage1.confirmed_headline
        ):
            return self.stage1.confirmed_headline
        return self.headline

    @property
    def printed_pages_display(self) -> str:
        """Formatted printed page range (e.g. '71-73' or '12')."""
        if self.printed_page_start == self.printed_page_end:
            return str(self.printed_page_start)
        return f"{self.printed_page_start}-{self.printed_page_end}"

    def apply_stage1(
        self,
        result: Stage1Result,
        cutoff: float = 8.0,
        *,
        valid_page_headlines: Sequence[str] | None = None,
    ) -> None:
        """Record Stage 1 output, sanitize headline if corrupted, and advance state machine."""
        self.stage1 = result.model_copy(deep=True)
        self.sanitize_stage1_headline(valid_page_headlines=valid_page_headlines)
        self.error = None
        if self.stage1.should_advance(cutoff=cutoff):
            self.status = ArticleStatus.SCREENED_IN
        else:
            self.status = ArticleStatus.SCREENED_OUT

    def apply_stage2(self, result: Stage2Result, threshold: float = 9.0) -> None:
        """Record Stage 2 output, finalize status, and apply hard selection gates."""
        self.stage2 = result
        self.error = None
        self.status = ArticleStatus.JUDGED
        self.selected = evaluate_selection(result, threshold=threshold)

    def reevaluate_selection(self, threshold: float = 9.0) -> bool:
        """Re-evaluate selection deterministically without calling Gemini."""
        self.selected = evaluate_selection(self.stage2, threshold=threshold)
        return self.selected


class ConfigSnapshot(BaseModel):
    """Snapshot of judging settings recorded inside each per-issue JSON."""

    provider: str | None = None
    stage1_model: str
    stage2_model: str
    stage1_cutoff: float
    stage1_max_pass_rate: float | None = None
    threshold: float


@dataclass(frozen=True)
class RetriageSummary:
    """Summary of offline Stage 1 retriage & headline repair for one issue."""

    before_candidates: int
    after_candidates: int
    capped_out: int
    headlines_fixed: int
    already_judged: int


class TokenUsage(BaseModel):
    """Cumulative token accounting across Stage 1 and Stage 2."""

    stage1_input_tokens: int = Field(default=0, ge=0)
    stage1_output_tokens: int = Field(default=0, ge=0)
    stage2_input_tokens: int = Field(default=0, ge=0)
    stage2_output_tokens: int = Field(default=0, ge=0)

    def add(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            stage1_input_tokens=self.stage1_input_tokens + other.stage1_input_tokens,
            stage1_output_tokens=self.stage1_output_tokens + other.stage1_output_tokens,
            stage2_input_tokens=self.stage2_input_tokens + other.stage2_input_tokens,
            stage2_output_tokens=self.stage2_output_tokens + other.stage2_output_tokens,
        )


class IssueRecord(BaseModel):
    """Per-issue state file schema (`data/issues/YYYY-MM-DD.json`)."""

    schema_version: int = 1
    issue_date: str
    source_filename: str
    source_sha256: str
    page_count: int = Field(ge=1)
    status: IssueStatus = IssueStatus.IN_PROGRESS
    processed_at: datetime | None = None
    config_snapshot: ConfigSnapshot
    usage: TokenUsage = Field(default_factory=TokenUsage)
    articles: list[ArticleRecord] = Field(default_factory=list)

    @field_validator("issue_date")
    @classmethod
    def _validate_issue_date(cls, value: str) -> str:
        if not _ISO_DATE_RE.match(value):
            raise ValueError("issue_date must match YYYY-MM-DD")
        date.fromisoformat(value)
        return value

    @property
    def selected_articles(self) -> list[ArticleRecord]:
        return [article for article in self.articles if article.selected]

    def compute_status(self) -> IssueStatus:
        """Compute issue status from its article states per SPEC Section 6.3."""
        pending = {ArticleStatus.EXTRACTED, ArticleStatus.SCREENED_IN}
        if any(article.status in pending for article in self.articles):
            return IssueStatus.IN_PROGRESS
        if any(article.status == ArticleStatus.FAILED for article in self.articles):
            return IssueStatus.PARTIAL_ERROR
        return IssueStatus.COMPLETED

    def update_status(self) -> IssueStatus:
        """Recompute and assign issue status."""
        self.status = self.compute_status()
        return self.status

    def is_complete_for_sha(self, sha256: str) -> bool:
        """Return True if this issue is completed for the exact given source PDF hash."""
        return self.status == IssueStatus.COMPLETED and self.source_sha256 == sha256

    def retriage_stage1(
        self,
        *,
        cutoff: float = 8.0,
        max_pass_rate: float = 0.35,
        max_candidates: int | None = None,
        valid_headlines_by_article: Mapping[str, Sequence[str]] | None = None,
        fix_headlines: bool = True,
    ) -> RetriageSummary:
        """Deterministically re-evaluate Stage 1 advancement & repair corrupted headlines (0 API calls).

        Never modifies articles that have already completed Stage 2 (``stage2 is not None``)
        or articles that have not yet run Stage 1 (``stage1 is None``).
        """
        already_judged = sum(1 for a in self.articles if a.stage2 is not None)
        before_candidates = sum(
            1
            for a in self.articles
            if a.stage1 is not None
            and a.stage2 is None
            and (
                a.status == ArticleStatus.SCREENED_IN
                or (
                    a.status == ArticleStatus.FAILED
                    and a.stage1.should_advance(cutoff=self.config_snapshot.stage1_cutoff)
                )
            )
        )

        headlines_fixed = 0
        eligible: list[ArticleRecord] = []
        ineligible: list[ArticleRecord] = []

        for article in self.articles:
            if article.stage1 is None or article.stage2 is not None:
                continue
            if fix_headlines:
                valid_hls = (
                    valid_headlines_by_article.get(article.article_id)
                    if valid_headlines_by_article is not None
                    else None
                )
                if article.sanitize_stage1_headline(valid_page_headlines=valid_hls):
                    headlines_fixed += 1

            if article.stage1.should_advance(cutoff=cutoff):
                eligible.append(article)
            else:
                ineligible.append(article)

        # Compute optional issue-level Stage 1 safety cap
        cap_limits: list[int] = []
        total_articles = len(self.articles)
        if max_pass_rate > 0.0 and total_articles > 0:
            cap_limits.append(max(1, math.ceil(total_articles * max_pass_rate)))
        if max_candidates is not None and max_candidates > 0:
            cap_limits.append(max_candidates)

        capped_out = 0
        if cap_limits:
            effective_total_cap = min(cap_limits)
            remaining_slots = max(0, effective_total_cap - already_judged)
            if len(eligible) > remaining_slots:
                eligible.sort(
                    key=lambda a: (
                        -(a.stage1.preliminary_score if a.stage1 is not None else 0.0),
                        -a.word_count,
                        a.printed_page_start,
                        a.article_id,
                    )
                )
                demoted = eligible[remaining_slots:]
                eligible = eligible[:remaining_slots]
                ineligible.extend(demoted)
                capped_out = len(demoted)

        for article in eligible:
            if article.status != ArticleStatus.FAILED:
                article.status = ArticleStatus.SCREENED_IN
                article.error = None

        for article in ineligible:
            article.status = ArticleStatus.SCREENED_OUT
            article.error = None

        self.config_snapshot.stage1_cutoff = cutoff
        self.config_snapshot.stage1_max_pass_rate = max_pass_rate
        self.update_status()

        return RetriageSummary(
            before_candidates=before_candidates,
            after_candidates=len(eligible),
            capped_out=capped_out,
            headlines_fixed=headlines_fixed,
            already_judged=already_judged,
        )


class CatalogIssueSummary(BaseModel):
    """Per-issue summary entry stored inside `data/catalog.json`."""

    issue_date: str
    source_filename: str
    page_count: int
    status: IssueStatus
    article_count: int
    screened_in_count: int
    judged_count: int
    selected_count: int
    failed_count: int
    usage: TokenUsage = Field(default_factory=TokenUsage)


class CatalogEntry(BaseModel):
    """Selected article entry stored inside `data/catalog.json`."""

    article_id: str
    issue_date: str
    year: int
    section: str
    headline: str
    kicker: str | None = None
    is_supplement: bool = False
    printed_page_start: int
    printed_page_end: int
    total_score: float
    scores: RubricScores
    standout_strength: str
    main_weakness: str
    recommendation_reason: str
    exported_pdf: str | None = None


class Catalog(BaseModel):
    """Compiled cross-issue index (`data/catalog.json`)."""

    schema_version: int = 1
    generated_at: datetime
    issues: list[CatalogIssueSummary] = Field(default_factory=list)
    selected_articles: list[CatalogEntry] = Field(default_factory=list)

    @classmethod
    def from_issues(
        cls,
        issues: list[IssueRecord],
        *,
        generated_at: datetime | None = None,
    ) -> Catalog:
        """Derive a complete Catalog deterministically from IssueRecord objects."""
        timestamp = generated_at or datetime.now(timezone.utc)
        sorted_issues = sorted(issues, key=lambda issue: issue.issue_date)
        summaries: list[CatalogIssueSummary] = []
        selected_entries: list[CatalogEntry] = []

        for issue in sorted_issues:
            screened_in_count = sum(
                1
                for article in issue.articles
                if article.status in {ArticleStatus.SCREENED_IN, ArticleStatus.JUDGED}
                or (
                    article.status == ArticleStatus.FAILED
                    and article.stage1 is not None
                    and article.stage1.should_advance(
                        cutoff=issue.config_snapshot.stage1_cutoff
                    )
                )
            )
            judged_count = sum(
                1 for article in issue.articles if article.status == ArticleStatus.JUDGED
            )
            selected_count = sum(1 for article in issue.articles if article.selected)
            failed_count = sum(
                1 for article in issue.articles if article.status == ArticleStatus.FAILED
            )
            summaries.append(
                CatalogIssueSummary(
                    issue_date=issue.issue_date,
                    source_filename=issue.source_filename,
                    page_count=issue.page_count,
                    status=issue.status,
                    article_count=len(issue.articles),
                    screened_in_count=screened_in_count,
                    judged_count=judged_count,
                    selected_count=selected_count,
                    failed_count=failed_count,
                    usage=issue.usage,
                )
            )

            year = int(issue.issue_date[:4])
            for article in issue.selected_articles:
                if article.stage2 is None:
                    continue
                selected_entries.append(
                    CatalogEntry(
                        article_id=article.article_id,
                        issue_date=issue.issue_date,
                        year=year,
                        section=article.section,
                        headline=article.display_headline,
                        kicker=article.kicker,
                        is_supplement=article.is_supplement,
                        printed_page_start=article.printed_page_start,
                        printed_page_end=article.printed_page_end,
                        total_score=article.stage2.total_score,
                        scores=article.stage2.scores,
                        standout_strength=article.stage2.standout_strength,
                        main_weakness=article.stage2.main_weakness,
                        recommendation_reason=article.stage2.recommendation_reason,
                        exported_pdf=article.exported_pdf,
                    )
                )

        selected_entries.sort(
            key=lambda entry: (-entry.total_score, entry.issue_date, entry.printed_page_start)
        )
        return cls(
            generated_at=timestamp,
            issues=summaries,
            selected_articles=selected_entries,
        )
