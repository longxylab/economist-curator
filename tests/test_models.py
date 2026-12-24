"""Unit tests for domain models, rubric scoring, and selection gates."""

from __future__ import annotations

from datetime import datetime, timezone
import json

import pytest
from pydantic import ValidationError

from economist_curator.models import (
    ArticleRecord,
    ArticleStatus,
    Catalog,
    ConfigSnapshot,
    IssueRecord,
    IssueStatus,
    RubricScores,
    Stage1Result,
    Stage2LLMOutput,
    Stage2Result,
    TokenUsage,
    evaluate_selection,
)


def _make_scores(
    info_gain: float = 3.0,
    evidence_argument: float = 3.0,
    long_term_value: float = 2.0,
    reading_roi: float = 1.5,
) -> RubricScores:
    return RubricScores(
        info_gain=info_gain,
        evidence_argument=evidence_argument,
        long_term_value=long_term_value,
        reading_roi=reading_roi,
    )


def _make_stage2(
    *,
    scores: RubricScores | None = None,
    has_irreplaceable_strength: bool = True,
    worth_full_read: bool = True,
    total_score: float | None = None,
    standout_strength: str = "基于49国469场选举的实证检验，清晰拆分了三类误差。",
    main_weakness: str = "对发展中国家样本偏差的结构性原因讨论较简略。",
    recommendation_reason: str = "用跨国选举数据把民调误差拆开讲清楚。",
) -> Stage2Result:
    kwargs: dict[str, object] = {
        "confirmed_headline": "Surveying the surveys",
        "confirmed_printed_pages": "71-73",
        "scores": scores or _make_scores(),
        "has_irreplaceable_strength": has_irreplaceable_strength,
        "standout_strength": standout_strength,
        "main_weakness": main_weakness,
        "worth_full_read": worth_full_read,
        "recommendation_reason": recommendation_reason,
    }
    if total_score is not None:
        kwargs["total_score"] = total_score
    return Stage2Result(**kwargs)


def _make_article(
    *,
    article_id: str = "2026-11-14_p071_01",
    status: ArticleStatus = ArticleStatus.EXTRACTED,
    stage1: Stage1Result | None = None,
    stage2: Stage2Result | None = None,
    selected: bool = False,
) -> ArticleRecord:
    return ArticleRecord(
        article_id=article_id,
        section="International",
        toc_label="The wisdom of pollsters",
        kicker="Election polls",
        headline="Surveying the surveys",
        printed_page_start=71,
        printed_page_end=73,
        pdf_page_start=71,
        pdf_page_end=73,
        word_count=2150,
        status=status,
        stage1=stage1,
        stage2=stage2,
        selected=selected,
    )


class TestRubricScores:
    def test_valid_boundary_scores_and_total(self) -> None:
        zero = _make_scores(0.0, 0.0, 0.0, 0.0)
        assert zero.total == 0.0

        perfect = _make_scores(3.0, 3.0, 2.0, 2.0)
        assert perfect.total == 10.0

        typical = _make_scores(2.5, 2.5, 1.5, 1.5)
        assert typical.total == 8.0

        high = _make_scores(3.0, 3.0, 2.0, 1.5)
        assert high.total == 9.5

    @pytest.mark.parametrize(
        "field,value",
        [
            ("info_gain", 3.5),
            ("info_gain", -0.5),
            ("evidence_argument", 3.5),
            ("evidence_argument", -0.5),
            ("long_term_value", 2.5),
            ("long_term_value", -0.5),
            ("reading_roi", 2.5),
            ("reading_roi", -0.5),
        ],
    )
    def test_rejects_out_of_range_scores(self, field: str, value: float) -> None:
        payload = {
            "info_gain": 2.0,
            "evidence_argument": 2.0,
            "long_term_value": 1.5,
            "reading_roi": 1.5,
            field: value,
        }
        with pytest.raises(ValidationError):
            RubricScores(**payload)

    @pytest.mark.parametrize(
        "field,value",
        [
            ("info_gain", 2.3),
            ("evidence_argument", 1.25),
            ("long_term_value", 1.1),
            ("reading_roi", 0.75),
            ("info_gain", 0.01),
        ],
    )
    def test_rejects_non_half_point_increments(self, field: str, value: float) -> None:
        payload = {
            "info_gain": 2.0,
            "evidence_argument": 2.0,
            "long_term_value": 1.5,
            "reading_roi": 1.5,
            field: value,
        }
        with pytest.raises(ValidationError):
            RubricScores(**payload)

    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf"), True, False])
    def test_rejects_non_finite_and_bool(self, bad_val: object) -> None:
        with pytest.raises(ValidationError):
            RubricScores(
                info_gain=bad_val,  # type: ignore[arg-type]
                evidence_argument=2.0,
                long_term_value=1.5,
                reading_roi=1.5,
            )


class TestStage1Result:
    def test_valid_stage1_and_pass_through_logic(self) -> None:
        s1_pass_by_flag = Stage1Result(
            confirmed_headline="Surveying the surveys",
            article_type="data_analysis",
            preliminary_score=6.5,
            pass_to_stage2=True,
            signals=["49-country dataset"],
            triage_reason="数据扎实。",
        )
        assert s1_pass_by_flag.should_advance(cutoff=7.5) is True

        s1_pass_by_score = Stage1Result(
            confirmed_headline="Surveying the surveys",
            article_type="data_analysis",
            preliminary_score=7.5,
            pass_to_stage2=False,
            signals=[],
            triage_reason="边界候选。",
        )
        assert s1_pass_by_score.should_advance(cutoff=7.5) is True

        s1_filtered = Stage1Result(
            confirmed_headline="Routine brief",
            article_type="news_roundup",
            preliminary_score=7.0,
            pass_to_stage2=False,
            signals=[],
            triage_reason="常规时事综述。",
        )
        assert s1_filtered.should_advance(cutoff=7.5) is False

    @pytest.mark.parametrize("bad_score", [-0.5, 10.5, float("nan"), float("inf"), True])
    def test_rejects_invalid_preliminary_score(self, bad_score: object) -> None:
        with pytest.raises(ValidationError):
            Stage1Result(
                confirmed_headline="Test",
                article_type="analysis",
                preliminary_score=bad_score,  # type: ignore[arg-type]
                pass_to_stage2=False,
                triage_reason="理由。",
            )

    def test_rejects_blank_text_fields(self) -> None:
        with pytest.raises(ValidationError):
            Stage1Result(
                confirmed_headline="   ",
                article_type="analysis",
                preliminary_score=8.0,
                pass_to_stage2=True,
                triage_reason="理由。",
            )


class TestStage2AndHardGates:
    def test_schema_orders_strength_and_weakness_before_worth_full_read(self) -> None:
        llm_fields = list(Stage2LLMOutput.model_fields.keys())
        assert llm_fields.index("standout_strength") < llm_fields.index("worth_full_read")
        assert llm_fields.index("main_weakness") < llm_fields.index("worth_full_read")

        result_fields = list(Stage2Result.model_fields.keys())
        assert result_fields.index("standout_strength") < result_fields.index("worth_full_read")
        assert result_fields.index("main_weakness") < result_fields.index("worth_full_read")

    def test_llm_output_converts_to_stage2_result_with_deterministic_total(self) -> None:
        llm_out = Stage2LLMOutput(
            confirmed_headline="Surveying the surveys",
            confirmed_printed_pages="71-73",
            scores=_make_scores(3.0, 3.0, 2.0, 1.5),
            has_irreplaceable_strength=True,
            standout_strength="实证数据扎实。",
            main_weakness="对发展中国家讨论略少。",
            worth_full_read=True,
            recommendation_reason="拆解了民调三类误差。",
        )
        result = llm_out.to_stage2_result()
        assert result.total_score == 9.5
        assert result.confirmed_printed_pages == "71-73"

    def test_total_score_computed_when_omitted(self) -> None:
        result = _make_stage2(scores=_make_scores(3.0, 2.5, 2.0, 1.5))
        assert result.total_score == 9.0

    def test_total_score_verified_and_catches_mismatch(self) -> None:
        matching = _make_stage2(scores=_make_scores(3.0, 3.0, 2.0, 1.5), total_score=9.5)
        assert matching.total_score == 9.5

        with pytest.raises(ValidationError, match="total_score"):
            _make_stage2(scores=_make_scores(3.0, 3.0, 2.0, 1.5), total_score=9.0)

        with pytest.raises(ValidationError, match="total_score"):
            _make_stage2(scores=_make_scores(3.0, 3.0, 2.0, 1.5), total_score=0.0)

        # Also catch mismatches when deserializing raw JSON
        bad_json = json.dumps(
            {
                "confirmed_headline": "Surveying the surveys",
                "scores": {
                    "info_gain": 2.5,
                    "evidence_argument": 2.5,
                    "long_term_value": 1.5,
                    "reading_roi": 1.5,
                },
                "total_score": 9.5,
                "has_irreplaceable_strength": True,
                "standout_strength": "长处。",
                "main_weakness": "短板。",
                "worth_full_read": True,
                "recommendation_reason": "推荐理由。",
            }
        )
        with pytest.raises(ValidationError, match="total_score"):
            Stage2Result.model_validate_json(bad_json)

    def test_requires_non_empty_editorial_copy(self) -> None:
        with pytest.raises(ValidationError):
            _make_stage2(standout_strength="  ")
        with pytest.raises(ValidationError):
            _make_stage2(main_weakness="")
        with pytest.raises(ValidationError):
            _make_stage2(recommendation_reason="\t\n")

    def test_hard_selection_gates(self) -> None:
        # 1. total == 9.0, both booleans True -> selected
        exact_pass = _make_stage2(
            scores=_make_scores(3.0, 2.5, 2.0, 1.5),
            has_irreplaceable_strength=True,
            worth_full_read=True,
        )
        assert exact_pass.total_score == 9.0
        assert evaluate_selection(exact_pass) is True
        assert exact_pass.is_selected() is True

        # 2. total == 9.5, worth_full_read == False -> NOT selected
        padded = _make_stage2(
            scores=_make_scores(3.0, 3.0, 2.0, 1.5),
            has_irreplaceable_strength=True,
            worth_full_read=False,
        )
        assert padded.total_score == 9.5
        assert evaluate_selection(padded) is False

        # 3. total == 9.0, has_irreplaceable_strength == False -> NOT selected
        no_standout = _make_stage2(
            scores=_make_scores(3.0, 2.5, 2.0, 1.5),
            has_irreplaceable_strength=False,
            worth_full_read=True,
        )
        assert no_standout.total_score == 9.0
        assert evaluate_selection(no_standout) is False

        # 4. total == 8.5, both booleans True -> NOT selected (at default 9.0)
        near_miss = _make_stage2(
            scores=_make_scores(2.5, 2.5, 2.0, 1.5),
            has_irreplaceable_strength=True,
            worth_full_read=True,
        )
        assert near_miss.total_score == 8.5
        assert evaluate_selection(near_miss) is False
        assert evaluate_selection(near_miss, threshold=8.5) is True

        # 5. None stage2 -> NOT selected
        assert evaluate_selection(None) is False


class TestArticleAndIssueState:
    def test_article_page_range_validation(self) -> None:
        with pytest.raises(ValidationError):
            ArticleRecord(
                article_id="2026-11-14_p071_01",
                section="International",
                toc_label="Label",
                headline="Headline",
                printed_page_start=73,
                printed_page_end=71,
                pdf_page_start=71,
                pdf_page_end=73,
            )

        with pytest.raises(ValidationError):
            ArticleRecord(
                article_id="2026-11-14_p071_01",
                section="International",
                toc_label="Label",
                headline="Headline",
                printed_page_start=71,
                printed_page_end=73,
                pdf_page_start=75,
                pdf_page_end=73,
            )

    def test_article_resolved_pdf_pages_supports_non_contiguous_ad_skip(self) -> None:
        contiguous = _make_article()
        assert contiguous.pdf_pages is None
        assert contiguous.resolved_pdf_pages == [71, 72, 73]

        non_contiguous = ArticleRecord(
            article_id="2026-11-14_p088_01",
            section="Finance & economics",
            toc_label="What next for Trumponomics",
            headline="What next for Trumponomics",
            printed_page_start=88,
            printed_page_end=90,
            pdf_page_start=88,
            pdf_page_end=90,
            pdf_pages=[88, 90],
        )
        assert non_contiguous.resolved_pdf_pages == [88, 90]

        # Rejects mismatched start/end or non-increasing pdf_pages
        with pytest.raises(ValidationError):
            ArticleRecord(
                article_id="2026-11-14_p088_01",
                section="Finance & economics",
                toc_label="Label",
                headline="Headline",
                printed_page_start=88,
                printed_page_end=90,
                pdf_page_start=88,
                pdf_page_end=90,
                pdf_pages=[88, 89],
            )
        with pytest.raises(ValidationError):
            ArticleRecord(
                article_id="2026-11-14_p088_01",
                section="Finance & economics",
                toc_label="Label",
                headline="Headline",
                printed_page_start=88,
                printed_page_end=90,
                pdf_page_start=88,
                pdf_page_end=90,
                pdf_pages=[90, 88],
            )

    def test_article_selected_requires_stage2_hard_gates(self) -> None:
        with pytest.raises(ValidationError):
            _make_article(selected=True, stage2=None)

        failed_gate = _make_stage2(worth_full_read=False)
        with pytest.raises(ValidationError):
            _make_article(status=ArticleStatus.JUDGED, stage2=failed_gate, selected=True)

    def test_article_stage_transitions(self) -> None:
        article = _make_article()
        s1 = Stage1Result(
            confirmed_headline="Surveying the surveys (confirmed)",
            article_type="data_analysis",
            preliminary_score=8.5,
            pass_to_stage2=True,
            signals=["dataset"],
            triage_reason="值得精评。",
        )
        article.apply_stage1(s1, cutoff=7.5)
        assert article.status == ArticleStatus.SCREENED_IN
        assert article.display_headline == "Surveying the surveys (confirmed)"

        s2 = _make_stage2(scores=_make_scores(2.5, 2.5, 2.0, 1.5))  # 8.5
        article.apply_stage2(s2, threshold=9.0)
        assert article.status == ArticleStatus.JUDGED
        assert article.selected is False
        assert article.display_headline == "Surveying the surveys"

        # Rebuild with lowered threshold updates selection deterministically
        assert article.reevaluate_selection(threshold=8.5) is True
        assert article.selected is True

    def test_issue_date_validation(self) -> None:
        snap = ConfigSnapshot(
            stage1_model="gemini-2.5-flash",
            stage2_model="gemini-2.5-pro",
            stage1_cutoff=7.5,
            threshold=9.0,
        )
        with pytest.raises(ValidationError):
            IssueRecord(
                issue_date="14-11-2026",
                source_filename="test.pdf",
                source_sha256="abc123",
                page_count=84,
                config_snapshot=snap,
            )
        with pytest.raises(ValidationError):
            IssueRecord(
                issue_date="2026-02-30",
                source_filename="test.pdf",
                source_sha256="abc123",
                page_count=84,
                config_snapshot=snap,
            )

    def test_issue_status_state_machine_and_zero_selected(self) -> None:
        snap = ConfigSnapshot(
            stage1_model="gemini-2.5-flash",
            stage2_model="gemini-2.5-pro",
            stage1_cutoff=7.5,
            threshold=9.0,
        )
        a1 = _make_article(article_id="2026-11-14_p010_01", status=ArticleStatus.SCREENED_OUT)
        a2 = _make_article(
            article_id="2026-11-14_p020_01",
            status=ArticleStatus.JUDGED,
            stage2=_make_stage2(scores=_make_scores(2.5, 2.0, 1.5, 1.5)),  # 7.5
            selected=False,
        )
        issue = IssueRecord(
            issue_date="2026-11-14",
            source_filename="The_Economist_Asia_Edition_-_14_November_2026.pdf",
            source_sha256="deadbeef",
            page_count=104,
            processed_at=datetime(2026, 12, 24, 16, 30, tzinfo=timezone.utc),
            config_snapshot=snap,
            articles=[a1, a2],
        )

        # 0 qualifying articles still completes cleanly
        assert issue.update_status() == IssueStatus.COMPLETED
        assert issue.status == IssueStatus.COMPLETED
        assert issue.selected_articles == []
        assert issue.is_complete_for_sha("deadbeef") is True
        assert issue.is_complete_for_sha("other") is False

        # Adding a failed article switches status to partial_error
        a3 = _make_article(article_id="2026-11-14_p030_01", status=ArticleStatus.FAILED)
        a3.error = "API timeout"
        issue.articles.append(a3)
        assert issue.update_status() == IssueStatus.PARTIAL_ERROR

        # Adding an extracted article means work is still in_progress
        a4 = _make_article(article_id="2026-11-14_p040_01", status=ArticleStatus.EXTRACTED)
        issue.articles.append(a4)
        assert issue.update_status() == IssueStatus.IN_PROGRESS

    def test_issue_json_roundtrip_and_catalog_compilation(self) -> None:
        snap = ConfigSnapshot(
            stage1_model="gemini-2.5-flash",
            stage2_model="gemini-2.5-pro",
            stage1_cutoff=7.5,
            threshold=9.0,
        )
        winner = _make_article(article_id="2026-11-14_p071_01")
        winner.apply_stage1(
            Stage1Result(
                confirmed_headline="Surveying the surveys",
                article_type="data_analysis",
                preliminary_score=8.5,
                pass_to_stage2=True,
                signals=["49-country dataset"],
                triage_reason="跨国选举数据集。",
            )
        )
        winner.apply_stage2(_make_stage2(scores=_make_scores(3.0, 3.0, 2.0, 1.5)))
        winner.exported_pdf = "Surveying the surveys.pdf"

        issue = IssueRecord(
            issue_date="2026-11-14",
            source_filename="The_Economist_Asia_Edition_-_14_November_2026.pdf",
            source_sha256="e3b0c44298fc1c149afbf4c8996fb924",
            page_count=104,
            processed_at=datetime(2026, 12, 24, 16, 30, tzinfo=timezone.utc),
            config_snapshot=snap,
            usage=TokenUsage(
                stage1_input_tokens=1000,
                stage1_output_tokens=200,
                stage2_input_tokens=3000,
                stage2_output_tokens=400,
            ),
            articles=[winner],
        )
        issue.update_status()

        raw = issue.model_dump_json()
        restored = IssueRecord.model_validate_json(raw)
        assert restored == issue
        assert restored.status == IssueStatus.COMPLETED
        assert restored.articles[0].stage2 is not None
        assert restored.articles[0].stage2.total_score == 9.5

        catalog = Catalog.from_issues([restored])
        assert len(catalog.issues) == 1
        assert catalog.issues[0].selected_count == 1
        assert len(catalog.selected_articles) == 1
        entry = catalog.selected_articles[0]
        assert entry.year == 2026
        assert entry.total_score == 9.5
        assert entry.exported_pdf == "Surveying the surveys.pdf"
