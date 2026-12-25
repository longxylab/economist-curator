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
    RetriageSummary,
    RubricScores,
    Stage1LLMOutput,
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
    def test_valid_stage1_and_score_driven_pass_through_logic(self) -> None:
        # Pure score-driven gate: pass_to_stage2=True cannot bypass cutoff!
        s1_inflated_flag = Stage1Result(
            confirmed_headline="Borderline piece",
            article_type="analysis",
            preliminary_score=7.8,
            pass_to_stage2=True,
            signals=["some data"],
            triage_reason="写得不错但未达 8.0 门槛。",
        )
        assert s1_inflated_flag.should_advance(cutoff=8.0) is False
        assert s1_inflated_flag.should_advance(cutoff=7.5) is True

        # Meets cutoff -> advances monotonically even if pass_to_stage2 was false
        s1_pass_by_score = Stage1Result(
            confirmed_headline="Surveying the surveys",
            article_type="data_analysis",
            preliminary_score=8.0,
            pass_to_stage2=False,
            signals=["49-country dataset"],
            triage_reason="数据扎实。",
        )
        assert s1_pass_by_score.should_advance(cutoff=8.0) is True
        assert s1_pass_by_score.should_advance() is True  # default cutoff is 8.0

        # Backward compatibility: legacy Stage1Result without key_gaps & non-0.5 floats (e.g. 8.1)
        legacy = Stage1Result.model_validate(
            {
                "confirmed_headline": "Not a done deal",
                "article_type": "on_the_ground_analysis",
                "preliminary_score": 8.1,
                "pass_to_stage2": True,
                "signals": ["fieldwork"],
                "triage_reason": "实地调查。",
            }
        )
        assert legacy.key_gaps == ""
        assert legacy.preliminary_score == 8.1
        assert legacy.should_advance(cutoff=8.0) is True

    def test_stage1_llm_output_orders_gaps_before_score_and_enforces_half_step(self) -> None:
        llm_fields = list(Stage1LLMOutput.model_fields.keys())
        assert llm_fields.index("signals") < llm_fields.index("preliminary_score")
        assert llm_fields.index("key_gaps") < llm_fields.index("preliminary_score")
        assert llm_fields.index("key_gaps") < llm_fields.index("pass_to_stage2")

        valid = Stage1LLMOutput(
            confirmed_headline="Surveying the surveys",
            article_type="data_analysis",
            signals=["49-country 469-election dataset"],
            key_gaps="对发展中国家民调失效机制讨论篇幅有限。",
            preliminary_score=8.5,
            pass_to_stage2=True,
            triage_reason="大规模跨国数据集拆解民调误差，具备冲上 9 分潜力。",
        )
        converted = valid.to_stage1_result()
        assert isinstance(converted, Stage1Result)
        assert converted.preliminary_score == 8.5
        assert converted.key_gaps == valid.key_gaps

        # Non-0.5 scores (like the 7.8 inflation cluster) are rejected on new LLM calls
        with pytest.raises(ValidationError, match="0.5"):
            Stage1LLMOutput(
                confirmed_headline="Borderline",
                article_type="analysis",
                signals=["general facts"],
                key_gaps="证据单薄。",
                preliminary_score=7.8,
                pass_to_stage2=True,
                triage_reason="边缘。",
            )

        # Blank key_gaps is rejected on new LLM calls
        with pytest.raises(ValidationError):
            Stage1LLMOutput(
                confirmed_headline="Borderline",
                article_type="analysis",
                signals=["general facts"],
                key_gaps="   ",
                preliminary_score=7.5,
                pass_to_stage2=False,
                triage_reason="边缘。",
            )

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

    def test_headline_sanity_guard_blocks_standfirst_kicker_dateline_and_caption(self) -> None:
        # Standfirst overwrite blocked even without page display list
        art_sf = ArticleRecord(
            article_id="2026-11-28_p022_01",
            section="Asia",
            toc_label="Laos: LDC graduate",
            kicker="Asian economies",
            headline="Degrees of development",
            standfirst="Laos is no longer a least-developed country",
            printed_page_start=22,
            printed_page_end=23,
            pdf_page_start=22,
            pdf_page_end=23,
            word_count=900,
        )
        art_sf.apply_stage1(
            Stage1Result(
                confirmed_headline="Laos is no longer a least-developed country",
                article_type="data_analysis",
                preliminary_score=7.7,
                pass_to_stage2=True,
                triage_reason="测试副标题拦截。",
            ),
            cutoff=8.0,
        )
        assert art_sf.stage1 is not None
        assert art_sf.stage1.confirmed_headline == "Degrees of development"
        assert art_sf.display_headline == "Degrees of development"

        # Dateline / photo-caption overwrite blocked when page display headlines are known
        art_dl = ArticleRecord(
            article_id="2026-11-28_p035_01",
            section="The Americas",
            toc_label="Colombia’s fragile peace",
            kicker="Colombia",
            headline="Not a done deal",
            standfirst="Ten years after an accord with the FARC, violence is rising again",
            printed_page_start=35,
            printed_page_end=36,
            pdf_page_start=35,
            pdf_page_end=36,
            word_count=1200,
        )
        art_dl.apply_stage1(
            Stage1Result(
                confirmed_headline="Agua Bonita",
                article_type="on_the_ground_analysis",
                preliminary_score=8.1,
                pass_to_stage2=True,
                triage_reason="测试地名拦截。",
            ),
            cutoff=8.0,
            valid_page_headlines=["Not a done deal"],
        )
        assert art_dl.stage1 is not None
        assert art_dl.stage1.confirmed_headline == "Not a done deal"
        assert art_dl.display_headline == "Not a done deal"

        # Legitimate correction to another real display anchor on a shared page IS allowed
        art_shared = ArticleRecord(
            article_id="2026-11-28_p070_02",
            section="Science & technology",
            toc_label="Doomsday predictions",
            headline="Baby bump",
            printed_page_start=70,
            printed_page_end=71,
            pdf_page_start=70,
            pdf_page_end=71,
            word_count=1000,
        )
        art_shared.apply_stage1(
            Stage1Result(
                confirmed_headline="Apocalypse sometime",
                article_type="science_explainer",
                preliminary_score=8.0,
                pass_to_stage2=True,
                triage_reason="同页真标题纠正。",
            ),
            cutoff=8.0,
            valid_page_headlines=["Baby bump", "Apocalypse sometime"],
        )
        assert art_shared.stage1 is not None
        assert art_shared.stage1.confirmed_headline == "Apocalypse sometime"

    def test_issue_retriage_stage1_applies_cutoff_cap_headline_repair_and_preserves_judged(
        self,
    ) -> None:
        snap = ConfigSnapshot(
            stage1_model="gpt-6-luna",
            stage2_model="claude-sonnet-5-6",
            stage1_cutoff=7.5,
            threshold=9.0,
        )
        articles = []
        judged_art = ArticleRecord(
            article_id="2026-11-28_p010_01",
            section="Briefing",
            toc_label="Already judged",
            headline="Already judged",
            printed_page_start=10,
            printed_page_end=12,
            pdf_page_start=10,
            pdf_page_end=12,
            word_count=2500,
            status=ArticleStatus.JUDGED,
            stage1=Stage1Result(
                confirmed_headline="Already judged",
                article_type="science_explainer",
                preliminary_score=8.5,
                pass_to_stage2=True,
                triage_reason="已终审。",
            ),
            stage2=_make_stage2(scores=_make_scores(3.0, 3.0, 2.0, 1.5)),
            selected=True,
        )
        articles.append(judged_art)

        specs = [
            ("2026-11-28_p020_01", "Top One", None, "Top One", 8.4, 2000),
            ("2026-11-28_p025_01", "Not a done deal", "FARC peace", "Agua Bonita", 8.2, 1800),
            ("2026-11-28_p030_01", "Strong Three", None, "Strong Three", 8.1, 1500),
            ("2026-11-28_p035_01", "Good Four", None, "Good Four", 8.0, 1400),
            ("2026-11-28_p040_01", "Good Five", "Sub five", "Sub five", 8.0, 900),
            ("2026-11-28_p045_01", "Cluster A", None, "Cluster A", 7.8, 1200),
            ("2026-11-28_p050_01", "Cluster B", None, "Cluster B", 7.8, 1100),
            ("2026-11-28_p055_01", "Cluster C", None, "Cluster C", 7.8, 1000),
            ("2026-11-28_p060_01", "Cluster D", None, "Cluster D", 7.7, 950),
        ]
        for idx, (aid, hl, sf, ch, score, wc) in enumerate(specs, start=20):
            articles.append(
                ArticleRecord(
                    article_id=aid,
                    section="International",
                    toc_label=hl,
                    headline=hl,
                    standfirst=sf,
                    printed_page_start=idx,
                    printed_page_end=idx,
                    pdf_page_start=idx,
                    pdf_page_end=idx,
                    word_count=wc,
                    status=ArticleStatus.SCREENED_IN,
                    stage1=Stage1Result(
                        confirmed_headline=ch,
                        article_type="analysis",
                        preliminary_score=score,
                        pass_to_stage2=True,
                        triage_reason="旧初筛结果。",
                    ),
                )
            )

        issue = IssueRecord(
            issue_date="2026-11-28",
            source_filename="The_Economist_Asia_Edition_-_28_November_2026.pdf",
            source_sha256="a" * 64,
            page_count=80,
            status=IssueStatus.IN_PROGRESS,
            config_snapshot=snap,
            articles=articles,
        )

        # 10 articles * 0.35 -> ceil(3.5) = 4 total Stage 2 slots (1 judged + 3 unjudged!)
        summary = issue.retriage_stage1(
            cutoff=8.0,
            max_pass_rate=0.35,
            valid_headlines_by_article={"2026-11-28_p025_01": ["Not a done deal"]},
            fix_headlines=True,
        )
        assert isinstance(summary, RetriageSummary)
        assert summary.before_candidates == 9
        assert summary.after_candidates == 3
        assert summary.capped_out == 2
        assert summary.headlines_fixed == 2

        by_id = {a.article_id: a for a in issue.articles}
        assert by_id["2026-11-28_p010_01"].status == ArticleStatus.JUDGED
        assert by_id["2026-11-28_p010_01"].selected is True
        assert by_id["2026-11-28_p020_01"].status == ArticleStatus.SCREENED_IN
        assert by_id["2026-11-28_p025_01"].status == ArticleStatus.SCREENED_IN
        assert by_id["2026-11-28_p025_01"].stage1.confirmed_headline == "Not a done deal"
        assert by_id["2026-11-28_p030_01"].status == ArticleStatus.SCREENED_IN
        assert by_id["2026-11-28_p035_01"].status == ArticleStatus.SCREENED_OUT
        assert by_id["2026-11-28_p040_01"].status == ArticleStatus.SCREENED_OUT
        assert by_id["2026-11-28_p040_01"].stage1.confirmed_headline == "Good Five"
        assert by_id["2026-11-28_p045_01"].status == ArticleStatus.SCREENED_OUT
        assert issue.config_snapshot.stage1_cutoff == 8.0
        assert issue.config_snapshot.stage1_max_pass_rate == 0.35

        summary_nocap = issue.retriage_stage1(cutoff=8.0, max_pass_rate=0.0, fix_headlines=False)
        assert summary_nocap.after_candidates == 5
        assert summary_nocap.capped_out == 0
