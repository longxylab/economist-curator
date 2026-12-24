"""Unit tests for atomic JSON persistence, checkpointing, and resume state logic."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from economist_curator.models import (
    ArticleRecord,
    ArticleStatus,
    ConfigSnapshot,
    IssueRecord,
    IssueStatus,
    RubricScores,
    Stage1Result,
    Stage2Result,
    TokenUsage,
)
from economist_curator.storage.store import (
    IssueStore,
    StoreError,
    articles_needing_stage1,
    articles_needing_stage2,
    atomic_write_bytes,
    atomic_write_text,
)


def _make_snapshot() -> ConfigSnapshot:
    return ConfigSnapshot(
        stage1_model="gemini-2.5-flash",
        stage2_model="gemini-2.5-pro",
        stage1_cutoff=7.5,
        threshold=9.0,
    )


def _make_article(
    article_id: str,
    *,
    page: int = 10,
    headline: str = "Sample headline",
    section: str = "International",
    status: ArticleStatus = ArticleStatus.EXTRACTED,
    stage1: Stage1Result | None = None,
    stage2: Stage2Result | None = None,
    selected: bool = False,
    exported_pdf: str | None = None,
    error: str | None = None,
) -> ArticleRecord:
    return ArticleRecord(
        article_id=article_id,
        section=section,
        toc_label=headline,
        headline=headline,
        printed_page_start=page,
        printed_page_end=page + 1,
        pdf_page_start=page,
        pdf_page_end=page + 1,
        word_count=1200,
        status=status,
        stage1=stage1,
        stage2=stage2,
        selected=selected,
        exported_pdf=exported_pdf,
        error=error,
    )


def _make_stage1(*, score: float = 8.5, pass_to_stage2: bool = True, headline: str = "Confirmed") -> Stage1Result:
    return Stage1Result(
        confirmed_headline=headline,
        article_type="analysis",
        preliminary_score=score,
        pass_to_stage2=pass_to_stage2,
        signals=["original data"],
        triage_reason="数据扎实。",
    )


def _make_stage2(
    *,
    headline: str = "Confirmed",
    scores: tuple[float, float, float, float] = (3.0, 3.0, 2.0, 1.5),
    has_irreplaceable: bool = True,
    worth_full_read: bool = True,
) -> Stage2Result:
    return Stage2Result(
        confirmed_headline=headline,
        scores=RubricScores(
            info_gain=scores[0],
            evidence_argument=scores[1],
            long_term_value=scores[2],
            reading_roi=scores[3],
        ),
        has_irreplaceable_strength=has_irreplaceable,
        standout_strength="用一手实证数据拆解机制，信息密度极高。",
        main_weakness="对中小经济体案例的覆盖偏少。",
        worth_full_read=worth_full_read,
        recommendation_reason="拆解了关键结构变化与量化证据，值得通读。",
    )


def _make_issue(
    issue_date: str = "2026-11-14",
    *,
    sha: str = "abc123",
    articles: list[ArticleRecord] | None = None,
    status: IssueStatus = IssueStatus.IN_PROGRESS,
    usage: TokenUsage | None = None,
) -> IssueRecord:
    return IssueRecord(
        issue_date=issue_date,
        source_filename=f"The_Economist_{issue_date}.pdf",
        source_sha256=sha,
        page_count=96,
        status=status,
        processed_at=datetime(2026, 12, 24, 16, 30, tzinfo=timezone.utc),
        config_snapshot=_make_snapshot(),
        usage=usage or TokenUsage(),
        articles=articles or [],
    )


class TestAtomicWrite:
    def test_atomic_write_text_and_bytes_create_parents_and_leave_no_tmp(self, tmp_path: Path) -> None:
        text_target = tmp_path / "nested" / "dir" / "state.json"
        atomic_write_text(text_target, '{"ok": true}\n')
        assert text_target.read_text(encoding="utf-8") == '{"ok": true}\n'
        assert list(text_target.parent.glob("*.tmp")) == []

        # Overwrite existing file atomically
        atomic_write_text(text_target, '{"ok": 2}\n')
        assert text_target.read_text(encoding="utf-8") == '{"ok": 2}\n'
        assert list(text_target.parent.glob("*.tmp")) == []

        bin_target = tmp_path / "bin" / "sample.bin"
        atomic_write_bytes(bin_target, b"\x00\x01\x02pdf")
        assert bin_target.read_bytes() == b"\x00\x01\x02pdf"
        assert list(bin_target.parent.glob("*.tmp")) == []

    def test_atomic_write_failure_preserves_original_and_cleans_tmp(self, tmp_path: Path) -> None:
        target = tmp_path / "issue.json"
        target.write_text('{"version": 1}', encoding="utf-8")

        with patch("economist_curator.storage.store.os.replace", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                atomic_write_text(target, '{"version": 2}')

        assert target.read_text(encoding="utf-8") == '{"version": 1}'
        assert list(tmp_path.glob("*.tmp")) == []


class TestIssueStorePersistence:
    def test_save_load_list_and_catalog_compilation(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        assert store.list_issue_dates() == []
        assert store.load_all_issues() == []
        assert store.load_issue("2026-11-14") is None
        assert store.load_catalog() is None

        a1 = _make_article(
            "2026-11-14_p071_01",
            page=71,
            headline="Surveying the surveys",
            status=ArticleStatus.JUDGED,
            stage1=_make_stage1(headline="Surveying the surveys"),
            stage2=_make_stage2(headline="Surveying the surveys", scores=(3.0, 3.0, 2.0, 1.5)),
            selected=True,
            exported_pdf="Surveying the surveys.pdf",
        )
        issue_nov = _make_issue(
            "2026-11-14",
            sha="sha-nov",
            articles=[a1],
            status=IssueStatus.COMPLETED,
            usage=TokenUsage(stage1_input_tokens=100, stage2_input_tokens=500),
        )
        issue_sep = _make_issue(
            "2026-09-05",
            sha="sha-sep",
            articles=[
                _make_article(
                    "2026-09-05_p010_01",
                    page=10,
                    status=ArticleStatus.SCREENED_OUT,
                    stage1=_make_stage1(score=5.0, pass_to_stage2=False),
                )
            ],
            status=IssueStatus.COMPLETED,
        )

        # Save out of chronological order
        nov_path = store.save_issue(issue_nov)
        sep_path = store.save_issue(issue_sep)
        assert nov_path == tmp_path / "data" / "issues" / "2026-11-14.json"
        assert sep_path == tmp_path / "data" / "issues" / "2026-09-05.json"

        # Non-issue files in issues_dir are ignored by list_issue_dates
        (store.issues_dir / "notes.txt").write_text("ignore", encoding="utf-8")

        assert store.list_issue_dates() == ["2026-09-05", "2026-11-14"]
        loaded = store.load_all_issues()
        assert [i.issue_date for i in loaded] == ["2026-09-05", "2026-11-14"]
        assert store.load_issue("2026-11-14") == issue_nov

        catalog = store.compile_and_save_catalog()
        assert store.catalog_path.is_file()
        assert len(catalog.issues) == 2
        assert len(catalog.selected_articles) == 1
        assert catalog.selected_articles[0].article_id == "2026-11-14_p071_01"
        assert store.load_catalog() == catalog

    def test_checkpoint_issue_updates_status_and_timestamp(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        issue = _make_issue(
            "2026-11-14",
            articles=[
                _make_article("2026-11-14_p010_01", status=ArticleStatus.SCREENED_OUT),
                _make_article(
                    "2026-11-14_p020_01",
                    status=ArticleStatus.JUDGED,
                    stage2=_make_stage2(scores=(2.5, 2.0, 1.5, 1.5)),
                    selected=False,
                ),
            ],
            status=IssueStatus.IN_PROGRESS,
        )
        issue.processed_at = None

        saved_path = store.checkpoint_issue(issue)
        assert saved_path.is_file()
        assert issue.status == IssueStatus.COMPLETED
        assert issue.processed_at is not None

        reloaded = store.load_issue("2026-11-14")
        assert reloaded is not None
        assert reloaded.status == IssueStatus.COMPLETED
        assert reloaded.processed_at is not None

    def test_invalid_issue_date_and_corrupt_json_raise_store_error(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        with pytest.raises(StoreError):
            store.issue_path("../escape")

        bad_file = store.issues_dir / "2026-11-14.json"
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_text("{not valid json", encoding="utf-8")

        with pytest.raises(StoreError):
            store.load_issue("2026-11-14")


class TestSkipResumeAndForceLogic:
    def test_skip_completed_matching_sha_but_not_on_force_or_sha_change(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        done_issue = _make_issue(
            "2026-11-14",
            sha="sha-v1",
            articles=[_make_article("2026-11-14_p010_01", status=ArticleStatus.SCREENED_OUT)],
            status=IssueStatus.COMPLETED,
        )
        store.save_issue(done_issue)

        assert store.should_skip_issue("2026-11-14", "sha-v1", force=False) is True
        assert store.should_skip_issue("2026-11-14", "sha-v1", force=True) is False
        assert store.should_skip_issue("2026-11-14", "sha-v2", force=False) is False
        assert store.should_skip_issue("2026-10-01", "sha-v1", force=False) is False

    def test_resume_in_progress_preserves_done_and_retries_only_unfinished_or_failed(
        self,
        tmp_path: Path,
    ) -> None:
        store = IssueStore(tmp_path)
        a_judged = _make_article(
            "2026-11-14_p010_01",
            page=10,
            status=ArticleStatus.JUDGED,
            stage1=_make_stage1(),
            stage2=_make_stage2(scores=(3.0, 3.0, 2.0, 1.0)),
            selected=True,
            exported_pdf="Confirmed.pdf",
        )
        a_screened_out = _make_article(
            "2026-11-14_p020_01",
            page=20,
            status=ArticleStatus.SCREENED_OUT,
            stage1=_make_stage1(score=5.0, pass_to_stage2=False),
        )
        a_screened_in = _make_article(
            "2026-11-14_p030_01",
            page=30,
            status=ArticleStatus.SCREENED_IN,
            stage1=_make_stage1(score=8.0, pass_to_stage2=True),
        )
        a_failed_s1 = _make_article(
            "2026-11-14_p040_01",
            page=40,
            status=ArticleStatus.FAILED,
            error="Stage 1 rate limit",
        )
        a_failed_s2 = _make_article(
            "2026-11-14_p050_01",
            page=50,
            status=ArticleStatus.FAILED,
            stage1=_make_stage1(score=8.5, pass_to_stage2=True),
            error="Stage 2 timeout",
        )
        a_extracted = _make_article(
            "2026-11-14_p060_01",
            page=60,
            status=ArticleStatus.EXTRACTED,
        )

        saved = _make_issue(
            "2026-11-14",
            sha="sha-same",
            articles=[a_judged, a_screened_out, a_screened_in, a_failed_s1, a_failed_s2, a_extracted],
            status=IssueStatus.IN_PROGRESS,
            usage=TokenUsage(stage1_input_tokens=4000, stage2_input_tokens=2000),
        )
        store.save_issue(saved)

        fresh_extracted = [
            _make_article(f"2026-11-14_p0{p}_01", page=p)
            for p in (10, 20, 30, 40, 50, 60)
        ]

        plan = store.prepare_issue_for_run(
            issue_date="2026-11-14",
            source_filename="The_Economist_2026-11-14.pdf",
            source_sha256="sha-same",
            page_count=96,
            extracted_articles=fresh_extracted,
            config_snapshot=_make_snapshot(),
            force=False,
        )

        assert plan.skipped is False
        assert plan.resumed is True
        assert plan.issue.usage.stage1_input_tokens == 4000
        assert plan.issue.usage.stage2_input_tokens == 2000

        need_s1 = [a.article_id for a in articles_needing_stage1(plan.issue)]
        need_s2 = [a.article_id for a in articles_needing_stage2(plan.issue, stage1_cutoff=7.5)]

        # Judged and screened_out must NOT be re-run
        assert "2026-11-14_p010_01" not in need_s1 and "2026-11-14_p010_01" not in need_s2
        assert "2026-11-14_p020_01" not in need_s1 and "2026-11-14_p020_01" not in need_s2
        # Stage 1 retries: failed without stage1 + extracted
        assert need_s1 == ["2026-11-14_p040_01", "2026-11-14_p060_01"]
        # Stage 2 retries: screened_in + failed with passing stage1
        assert need_s2 == ["2026-11-14_p030_01", "2026-11-14_p050_01"]

    def test_force_resets_completed_issue_and_tracks_previous_exports(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        old_article = _make_article(
            "2026-11-14_p010_01",
            page=10,
            status=ArticleStatus.JUDGED,
            stage1=_make_stage1(),
            stage2=_make_stage2(scores=(3.0, 3.0, 2.0, 1.5)),
            selected=True,
            exported_pdf="Old Winner.pdf",
        )
        saved = _make_issue(
            "2026-11-14",
            sha="sha-same",
            articles=[old_article],
            status=IssueStatus.COMPLETED,
            usage=TokenUsage(stage1_input_tokens=999),
        )
        store.save_issue(saved)

        fresh = [_make_article("2026-11-14_p010_01", page=10)]
        skip_plan = store.prepare_issue_for_run(
            issue_date="2026-11-14",
            source_filename="The_Economist_2026-11-14.pdf",
            source_sha256="sha-same",
            page_count=96,
            extracted_articles=fresh,
            config_snapshot=_make_snapshot(),
            force=False,
        )
        assert skip_plan.skipped is True

        force_plan = store.prepare_issue_for_run(
            issue_date="2026-11-14",
            source_filename="The_Economist_2026-11-14.pdf",
            source_sha256="sha-same",
            page_count=96,
            extracted_articles=fresh,
            config_snapshot=_make_snapshot(),
            force=True,
        )
        assert force_plan.skipped is False
        assert force_plan.resumed is False
        assert force_plan.issue.status == IssueStatus.IN_PROGRESS
        assert force_plan.issue.usage == TokenUsage()
        assert force_plan.issue.articles[0].status == ArticleStatus.EXTRACTED
        assert force_plan.issue.articles[0].stage2 is None
        assert force_plan.previous_exported_pdfs == ["Old Winner.pdf"]

    def test_changed_sha_restarts_fresh_even_without_force(self, tmp_path: Path) -> None:
        store = IssueStore(tmp_path)
        saved = _make_issue(
            "2026-11-14",
            sha="sha-v1",
            articles=[
                _make_article(
                    "2026-11-14_p010_01",
                    page=10,
                    status=ArticleStatus.JUDGED,
                    stage2=_make_stage2(scores=(3.0, 3.0, 2.0, 1.5)),
                    selected=True,
                    exported_pdf="Confirmed.pdf",
                )
            ],
            status=IssueStatus.COMPLETED,
            usage=TokenUsage(stage1_input_tokens=500),
        )
        store.save_issue(saved)

        plan = store.prepare_issue_for_run(
            issue_date="2026-11-14",
            source_filename="The_Economist_2026-11-14.pdf",
            source_sha256="sha-v2",
            page_count=96,
            extracted_articles=[_make_article("2026-11-14_p010_01", page=10)],
            config_snapshot=_make_snapshot(),
            force=False,
        )
        assert plan.skipped is False
        assert plan.resumed is False
        assert plan.issue.source_sha256 == "sha-v2"
        assert plan.issue.usage == TokenUsage()
        assert plan.issue.articles[0].status == ArticleStatus.EXTRACTED
        assert plan.previous_exported_pdfs == ["Confirmed.pdf"]
