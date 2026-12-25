"""Unit tests for Stage 1 screening, TOC LLM fallback, and Stage 2 multimodal judge."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types
import pymupdf
import pytest

from economist_curator.config import AppConfig, JudgingConfig, ModelsConfig
from economist_curator.judging.client import AiHubMixClient, GeminiClient, OpenRouterClient
from economist_curator.judging.stage1 import (
    build_stage1_payload,
    extract_toc_with_llm,
    screen_article,
    select_toc_fallback_pages,
)
from economist_curator.judging.stage2 import (
    build_stage2_media_parts,
    build_stage2_text_prompt,
    judge_article,
)
from economist_curator.models import ArticleRecord, Stage1Result, Stage2Result
from economist_curator.pdf.parser import PageClassification, ParsedIssue


class _FakeUsage:
    def __init__(self, prompt: int = 100, output: int = 50) -> None:
        self.prompt_token_count = prompt
        self.candidates_token_count = output
        self.thoughts_token_count = 0


class _FakeResponse:
    def __init__(self, text: str, *, prompt: int = 100, output: int = 50) -> None:
        self.text = text
        self.usage_metadata = _FakeUsage(prompt=prompt, output=output)


class _RecordingSDKClient:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.models = self

    def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> _FakeResponse:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responses.pop(0)


def _make_sample_article(*, pdf_pages: list[int] | None = None) -> ArticleRecord:
    return ArticleRecord(
        article_id="2026-11-14_p071_01",
        section="International",
        toc_label="The wisdom of pollsters",
        kicker="Election polls",
        headline="Surveying the surveys",
        standfirst="How accurate are election polls across 49 countries?",
        printed_page_start=71,
        printed_page_end=73,
        pdf_page_start=pdf_pages[0] if pdf_pages else 2,
        pdf_page_end=pdf_pages[-1] if pdf_pages else 4,
        pdf_pages=pdf_pages,
        word_count=2150,
    )


def _create_multi_page_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page(width=595, height=842)
        page.insert_text((72, 100), text, fontsize=12)
    doc.save(path)
    doc.close()
    return path


class TestStage1Screening:
    def test_stage1_sends_text_only_payload_and_disambiguates_shared_page(self) -> None:
        article = _make_sample_article()
        payload = build_stage1_payload(
            article,
            "Full extracted article body about 49 countries and 469 elections.",
            issue_date="2026-11-14",
            shared_page=True,
        )
        assert "Surveying the surveys" in payload
        assert "The wisdom of pollsters" in payload
        assert "Election polls" in payload
        assert "International" in payload
        assert "2026-11-14" in payload
        assert "71-73" in payload
        assert "ONLY" in payload or "only" in payload.lower()

        sdk = _RecordingSDKClient(
            [
                _FakeResponse(
                    '{"confirmed_headline": "Surveying the surveys", '
                    '"article_type": "data_analysis", '
                    '"signals": ["49-country dataset"], '
                    '"key_gaps": "对发展中国家民调偏差机制着墨有限。", '
                    '"preliminary_score": 8.5, '
                    '"pass_to_stage2": true, '
                    '"triage_reason": "跨国选举数据集分析。"}',
                    prompt=600,
                    output=80,
                )
            ]
        )
        client = GeminiClient(sdk_client=sdk)
        cfg = AppConfig(
            models=ModelsConfig(
                provider="google",
                stage1="gemini-2.5-flash",
                stage2="gemini-2.5-pro",
            )
        )

        res = screen_article(
            client,
            article,
            "Body text here.",
            issue_date="2026-11-14",
            config=cfg,
            shared_page=True,
        )
        assert isinstance(res.parsed, Stage1Result)
        assert res.parsed.should_advance(cutoff=8.0) is True
        assert res.parsed.key_gaps == "对发展中国家民调偏差机制着墨有限。"
        assert res.input_tokens == 600
        assert res.output_tokens == 80

        assert len(sdk.calls) == 1
        call = sdk.calls[0]
        assert call["model"] == "gemini-2.5-flash"
        assert call["config"].response_schema.__name__ == "Stage1LLMOutput"
        # Stage 1 MUST be text-only (no inline PDF or image bytes)
        contents = call["contents"]
        if isinstance(contents, list):
            for item in contents:
                if isinstance(item, types.Part):
                    assert item.inline_data is None
        else:
            assert isinstance(contents, str)


class TestTocLlmFallback:
    def test_select_toc_fallback_pages_uses_detected_contents_or_scans_front_matter(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue.pdf",
            [
                "Cover page",
                "Ad page",
                "The Economist November 14th 2026\nContents\nLeaders 9",
                "The Economist November 14th 2026\nFinance 65",
                "The Economist November 14th 2026\nLeaders",
            ],
        )
        doc = pymupdf.open(pdf_path)
        try:
            parsed_with_contents = ParsedIssue(
                issue_date="2026-11-14",
                source_filename="issue.pdf",
                source_sha256="a" * 64,
                page_count=5,
                contents_pages=[3, 4],
                pages=[
                    PageClassification(pdf_page=i, has_editorial_header=(i >= 3))
                    for i in range(1, 6)
                ],
                needs_toc_llm_fallback=True,
            )
            assert select_toc_fallback_pages(doc, parsed_with_contents) == [3, 4]

            parsed_missing = parsed_with_contents.model_copy(update={"contents_pages": []})
            fallback_pages = select_toc_fallback_pages(doc, parsed_missing)
            assert 3 in fallback_pages
            assert len(fallback_pages) >= 1
        finally:
            doc.close()

    def test_extract_toc_with_llm_renders_png_pages_and_returns_toc_entries(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "toc.pdf",
            ["Cover", "Contents Page 1", "Contents Page 2"],
        )
        sdk = _RecordingSDKClient(
            [
                _FakeResponse(
                    '{"entries": ['
                    '{"section": "Leaders", "toc_label": "Big idea", "printed_start_page": 9, "is_supplement": false}, '
                    '{"section": "Special report", "toc_label": "Future of energy", "printed_start_page": 3, "is_supplement": false}'
                    "]}",
                    prompt=900,
                    output=120,
                )
            ]
        )
        client = GeminiClient(sdk_client=sdk)
        cfg = AppConfig()

        doc = pymupdf.open(pdf_path)
        try:
            res = extract_toc_with_llm(client, doc, contents_pages=[2, 3], config=cfg)
        finally:
            doc.close()

        assert len(res.parsed) == 2
        assert res.parsed[0].section == "Leaders"
        assert res.parsed[0].printed_start_page == 9
        # Special report must be flagged as supplement even if LLM left false
        assert res.parsed[1].is_supplement is True
        assert res.input_tokens == 900
        assert res.output_tokens == 120

        call = sdk.calls[0]
        assert call["model"] == cfg.models.stage1
        parts = call["contents"]
        png_parts = [
            p
            for p in parts
            if isinstance(p, types.Part)
            and p.inline_data is not None
            and p.inline_data.mime_type == "image/png"
        ]
        assert len(png_parts) == 2


class TestStage2MultimodalJudge:
    def test_stage2_attaches_pdf_slice_excluding_skipped_ad_pages(self, tmp_path: Path) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue.pdf",
            [
                "Page 1 Cover",
                "Page 2 Article Start",
                "Page 3 FULL PAGE ADVERTISEMENT",
                "Page 4 Article Continuation",
            ],
        )
        article = _make_sample_article(pdf_pages=[2, 4])

        doc = pymupdf.open(pdf_path)
        try:
            parts, mode = build_stage2_media_parts(doc, article.resolved_pdf_pages, max_pdf_mb=15.0)
        finally:
            doc.close()

        assert mode == "pdf"
        assert len(parts) == 1
        assert parts[0].inline_data is not None
        assert parts[0].inline_data.mime_type == "application/pdf"

        # Inspect sliced PDF bytes: must contain only pages 2 & 4 (no ad page 3)
        sliced = pymupdf.open(stream=parts[0].inline_data.data, filetype="pdf")
        try:
            assert len(sliced) == 2
            extracted = "\n".join(sliced[i].get_text() for i in range(len(sliced)))
            assert "Article Start" in extracted
            assert "Article Continuation" in extracted
            assert "ADVERTISEMENT" not in extracted
        finally:
            sliced.close()

    def test_stage2_falls_back_to_150_dpi_jpeg_images_when_slice_exceeds_max_pdf_mb(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "big_issue.pdf",
            ["Cover", "Article page 1 with chart", "Article page 2 with map"],
        )
        doc = pymupdf.open(pdf_path)
        try:
            # Tiny max_pdf_mb forces the >15MB fallback path cleanly in unit tests
            parts, mode = build_stage2_media_parts(
                doc,
                [2, 3],
                max_pdf_mb=0.00001,
                fallback_dpi=150,
            )
        finally:
            doc.close()

        assert mode == "images"
        assert len(parts) == 2
        for part in parts:
            assert part.inline_data is not None
            assert part.inline_data.mime_type == "image/jpeg"
            assert part.inline_data.data is not None
            assert part.inline_data.data.startswith(b"\xff\xd8\xff")

    def test_stage2_judge_article_uses_pro_model_disambiguation_and_deterministic_total(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue.pdf",
            ["Cover", "Surveying the surveys page 1", "Surveying the surveys page 2"],
        )
        article = _make_sample_article(pdf_pages=[2, 3])
        article.stage1 = Stage1Result(
            confirmed_headline="Surveying the surveys (confirmed)",
            article_type="data_analysis",
            preliminary_score=8.5,
            pass_to_stage2=True,
            triage_reason="数据扎实。",
        )

        sdk = _RecordingSDKClient(
            [
                _FakeResponse(
                    '{"confirmed_headline": "Surveying the surveys", '
                    '"confirmed_printed_pages": "71-73", '
                    '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
                    '"long_term_value": 2.0, "reading_roi": 1.5}, '
                    '"has_irreplaceable_strength": true, '
                    '"standout_strength": "基于49国469场选举的实证检验，清晰拆分误差来源。", '
                    '"main_weakness": "对发展中国家民调失效机制讨论较简略。", '
                    '"worth_full_read": true, '
                    '"recommendation_reason": "用 49 个国家的 469 场选举检验民调，把三类误差拆开讲清楚。"}',
                    prompt=4000,
                    output=280,
                )
            ]
        )
        client = GeminiClient(sdk_client=sdk)
        cfg = AppConfig(
            models=ModelsConfig(
                provider="google",
                stage1="gemini-2.5-flash",
                stage2="gemini-2.5-pro",
            ),
            judging=JudgingConfig(threshold=9.0, max_pdf_mb=15.0),
        )

        doc = pymupdf.open(pdf_path)
        try:
            res = judge_article(
                client,
                doc,
                article,
                "Extracted text reading aid.",
                issue_date="2026-11-14",
                config=cfg,
                shared_page=True,
            )
        finally:
            doc.close()

        assert isinstance(res.parsed, Stage2Result)
        assert res.parsed.total_score == 9.5
        assert res.parsed.is_selected(threshold=9.0) is True
        assert res.input_tokens == 4000
        assert res.output_tokens == 280

        call = sdk.calls[0]
        assert call["model"] == "gemini-2.5-pro"
        parts = call["contents"]
        assert isinstance(parts, list)
        pdf_parts = [
            p
            for p in parts
            if isinstance(p, types.Part)
            and p.inline_data is not None
            and p.inline_data.mime_type == "application/pdf"
        ]
        text_parts = [p.text for p in parts if isinstance(p, types.Part) and p.text]
        assert len(pdf_parts) == 1
        assert len(text_parts) == 1
        combined_text = "\n".join(text_parts)
        assert "Surveying the surveys (confirmed)" in combined_text
        assert "The wisdom of pollsters" in combined_text
        assert "ONLY the target article" in combined_text
        assert "Extracted text reading aid." in combined_text

    def test_stage2_text_prompt_includes_disambiguation_even_on_non_shared_page(self) -> None:
        article = _make_sample_article()
        text = build_stage2_text_prompt(
            article,
            "Body text",
            issue_date="2026-11-14",
            shared_page=False,
        )
        assert "ONLY the target article" in text
        assert "71-73" in text

    def test_shared_page_neighbor_headlines_explicitly_excluded_in_stage1_and_stage2(
        self,
    ) -> None:
        article = _make_sample_article()
        s1_payload = build_stage1_payload(
            article,
            "Shared page text",
            issue_date="2026-11-14",
            shared_page=True,
            neighbor_headlines=["Meet the hachikin", "National insecurity"],
        )
        assert "Meet the hachikin" in s1_payload
        assert "National insecurity" in s1_payload
        assert "DO NOT" in s1_payload or "ignore" in s1_payload.lower()

        s2_payload = build_stage2_text_prompt(
            article,
            "Shared page text",
            issue_date="2026-11-14",
            shared_page=True,
            neighbor_headlines=["Meet the hachikin"],
        )
        assert "Meet the hachikin" in s2_payload
        assert "SHARED PAGE WARNING" in s2_payload


class _RecordingOpenAISDK:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = self._responses.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
            usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=160),
        )


class TestOpenRouterStage1AndStage2:
    def test_openrouter_stage1_sends_text_only_with_gpt6_luna(self) -> None:
        article = _make_sample_article()
        sdk = _RecordingOpenAISDK(
            [
                '{"confirmed_headline": "Surveying the surveys", '
                '"article_type": "data_analysis", '
                '"signals": ["49-country dataset"], '
                '"key_gaps": "对发展中国家覆盖略少。", '
                '"preliminary_score": 8.5, '
                '"pass_to_stage2": true, '
                '"triage_reason": "跨国选举数据集分析。"}'
            ]
        )
        client = OpenRouterClient(sdk_client=sdk)
        cfg = AppConfig(models=ModelsConfig(provider="openrouter"))

        res = screen_article(
            client,
            article,
            "Body text here.",
            issue_date="2026-11-14",
            config=cfg,
        )
        assert isinstance(res.parsed, Stage1Result)
        assert res.parsed.should_advance(cutoff=8.0) is True
        assert sdk.calls[0]["response_format"]["json_schema"]["name"] == "Stage1LLMOutput"

        call = sdk.calls[0]
        assert call["model"] == "openai/gpt-6-luna"
        assert call["temperature"] == 0.2
        user_msg = call["messages"][-1]
        assert user_msg["role"] == "user"
        assert isinstance(user_msg["content"], str)
        assert "Body text here." in user_msg["content"]

    def test_openrouter_toc_fallback_sends_png_data_urls(self, tmp_path: Path) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "toc_or.pdf",
            ["Cover", "Contents Page 1", "Contents Page 2"],
        )
        sdk = _RecordingOpenAISDK(
            [
                '{"entries": ['
                '{"section": "Leaders", "toc_label": "Big idea", "printed_start_page": 9, "is_supplement": false}'
                "]}"
            ]
        )
        client = OpenRouterClient(sdk_client=sdk)
        cfg = AppConfig(models=ModelsConfig(provider="openrouter"))

        doc = pymupdf.open(pdf_path)
        try:
            res = extract_toc_with_llm(client, doc, contents_pages=[2, 3], config=cfg)
        finally:
            doc.close()

        assert len(res.parsed) == 1
        call = sdk.calls[0]
        assert call["model"] == "openai/gpt-6-luna"
        user_content = call["messages"][-1]["content"]
        img_blocks = [
            b
            for b in user_content
            if b["type"] == "image_url"
            and b["image_url"]["url"].startswith("data:image/png;base64,")
        ]
        assert len(img_blocks) == 2

    def test_openrouter_stage2_sends_158_dpi_jpeg_images_and_low_reasoning_effort(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue_or.pdf",
            [
                "Page 1 Cover",
                "Page 2 Surveying the surveys part 1",
                "Page 3 FULL PAGE ADVERTISEMENT",
                "Page 4 Surveying the surveys part 2",
            ],
        )
        article = _make_sample_article(pdf_pages=[2, 4])
        sdk = _RecordingOpenAISDK(
            [
                '{"confirmed_headline": "Surveying the surveys", '
                '"confirmed_printed_pages": "71-73", '
                '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
                '"long_term_value": 2.0, "reading_roi": 1.5}, '
                '"has_irreplaceable_strength": true, '
                '"standout_strength": "基于49国469场选举的实证检验，清晰拆分误差来源。", '
                '"main_weakness": "对发展中国家民调失效机制讨论较简略。", '
                '"worth_full_read": true, '
                '"recommendation_reason": "用 49 个国家的 469 场选举检验民调，把三类误差拆开讲清楚。"}'
            ]
        )
        client = OpenRouterClient(sdk_client=sdk)
        cfg = AppConfig(models=ModelsConfig(provider="openrouter"))  # OpenRouter: anthropic/claude-sonnet-5.6, dpi=158

        doc = pymupdf.open(pdf_path)
        try:
            res = judge_article(
                client,
                doc,
                article,
                "Extracted text reading aid.",
                issue_date="2026-11-14",
                config=cfg,
                shared_page=True,
            )
        finally:
            doc.close()

        assert isinstance(res.parsed, Stage2Result)
        assert res.parsed.total_score == 9.5
        assert res.parsed.is_selected(threshold=9.0) is True

        call = sdk.calls[0]
        assert call["model"] == "anthropic/claude-sonnet-5.6"
        assert "temperature" not in call
        assert call["extra_body"] == {"reasoning": {"effort": "low"}}
        assert "thinking" not in call["extra_body"]

        user_content = call["messages"][-1]["content"]
        jpeg_blocks = [
            b
            for b in user_content
            if b["type"] == "image_url"
            and b["image_url"]["url"].startswith("data:image/jpeg;base64,")
        ]
        # Must render pages 2 and 4 only (skipping ad page 3) as 158-DPI JPEG
        assert len(jpeg_blocks) == 2
        for block in jpeg_blocks:
            b64_payload = block["image_url"]["url"].split(",", 1)[1]
            raw_jpg = base64.b64decode(b64_payload)
            assert raw_jpg.startswith(b"\xff\xd8\xff")
            pix = pymupdf.Pixmap(raw_jpg)
            # 595x842 pt at 158 DPI -> ~1306x1848 px with 158 DPI metadata
            assert pix.xres == 158
            assert pix.yres == 158
            assert abs(pix.width - (595 * 158 / 72)) <= 2.0
            assert abs(pix.height - (842 * 158 / 72)) <= 2.0

        text_blocks = [b["text"] for b in user_content if b["type"] == "text"]
        assert len(text_blocks) == 1
        assert "158-DPI" in text_blocks[0]
        assert "ONLY the target article" in text_blocks[0]


class TestAiHubMixStage1AndStage2:
    def test_aihubmix_stage1_sends_text_only_with_unprefixed_gpt6_luna(self) -> None:
        article = _make_sample_article()
        sdk = _RecordingOpenAISDK(
            [
                '{"confirmed_headline": "Surveying the surveys", '
                '"article_type": "data_analysis", '
                '"signals": ["49-country dataset"], '
                '"key_gaps": "发展中国家覆盖略少。", '
                '"preliminary_score": 8.5, '
                '"pass_to_stage2": true, '
                '"triage_reason": "跨国选举数据集分析。"}'
            ]
        )
        client = AiHubMixClient(sdk_client=sdk)
        cfg = AppConfig()  # default provider is aihubmix

        res = screen_article(
            client,
            article,
            "Body text here.",
            issue_date="2026-11-14",
            config=cfg,
        )
        assert isinstance(res.parsed, Stage1Result)
        assert res.parsed.should_advance(cutoff=8.0) is True
        assert sdk.calls[0]["response_format"]["json_schema"]["name"] == "Stage1LLMOutput"

        call = sdk.calls[0]
        assert call["model"] == "gpt-6-luna"
        assert call["temperature"] == 0.2
        assert isinstance(call["messages"][-1]["content"], str)

    def test_aihubmix_stage2_sends_158_dpi_jpeg_and_top_level_reasoning_effort_low(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue_ahm.pdf",
            [
                "Page 1 Cover",
                "Page 2 Surveying the surveys part 1",
                "Page 3 FULL PAGE ADVERTISEMENT",
                "Page 4 Surveying the surveys part 2",
            ],
        )
        article = _make_sample_article(pdf_pages=[2, 4])
        sdk = _RecordingOpenAISDK(
            [
                '{"confirmed_headline": "Surveying the surveys", '
                '"confirmed_printed_pages": "71-73", '
                '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
                '"long_term_value": 2.0, "reading_roi": 1.5}, '
                '"has_irreplaceable_strength": true, '
                '"standout_strength": "基于49国469场选举的实证检验，清晰拆分误差来源。", '
                '"main_weakness": "对发展中国家民调失效机制讨论较简略。", '
                '"worth_full_read": true, '
                '"recommendation_reason": "用 49 个国家的 469 场选举检验民调，把三类误差拆开讲清楚。"}'
            ]
        )
        client = AiHubMixClient(sdk_client=sdk)
        cfg = AppConfig()  # default: aihubmix, stage2=claude-sonnet-5-6, dpi=158

        doc = pymupdf.open(pdf_path)
        try:
            res = judge_article(
                client,
                doc,
                article,
                "Extracted text reading aid.",
                issue_date="2026-11-14",
                config=cfg,
                shared_page=True,
            )
        finally:
            doc.close()

        assert isinstance(res.parsed, Stage2Result)
        assert res.parsed.total_score == 9.5
        assert res.parsed.is_selected(threshold=9.0) is True

        call = sdk.calls[0]
        assert call["model"] == "claude-sonnet-5-6"
        assert call["reasoning_effort"] == "low"
        assert "extra_body" not in call
        assert "temperature" not in call
        assert "max_tokens" not in call or call["max_tokens"] >= 1024

        user_content = call["messages"][-1]["content"]
        jpeg_blocks = [
            b
            for b in user_content
            if b["type"] == "image_url"
            and b["image_url"]["url"].startswith("data:image/jpeg;base64,")
        ]
        assert len(jpeg_blocks) == 2
        for block in jpeg_blocks:
            b64_payload = block["image_url"]["url"].split(",", 1)[1]
            raw_jpg = base64.b64decode(b64_payload)
            assert raw_jpg.startswith(b"\xff\xd8\xff")
            pix = pymupdf.Pixmap(raw_jpg)
            assert pix.xres == 158
            assert pix.yres == 158

    def test_aihubmix_stage2_repairs_unescaped_quotes_in_chinese_commentary_without_retry(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _create_multi_page_pdf(
            tmp_path / "issue_mendacious.pdf",
            ["Cover", "Mendacious page 1", "Mendacious page 2"],
        )
        article = ArticleRecord(
            article_id="2026-11-28_p055_01",
            section="Asia",
            toc_label="Online scams",
            headline="Mendacious",
            printed_page_start=55,
            printed_page_end=56,
            pdf_page_start=2,
            pdf_page_end=3,
            word_count=1600,
        )
        sdk = _RecordingOpenAISDK(
            [
                '{"confirmed_headline":"Mendacious",'
                '"confirmed_printed_pages":"55-56",'
                '"scores":{"info_gain":2.5,"evidence_argument":2.5,'
                '"long_term_value":1.5,"reading_roi":1.5},'
                '"has_irreplaceable_strength":false,'
                '"standout_strength":"把"人圈"的变现链条拆得很实：通过"空壳男性账号"批量引流。",'
                '"main_weakness":"对监管打击后的地下转移机制讨论有限。",'
                '"worth_full_read":true,'
                '"recommendation_reason":"拆解"人圈"与"空壳男性账号"的变现链条。"}'
            ]
        )
        client = AiHubMixClient(sdk_client=sdk)
        cfg = AppConfig()

        doc = pymupdf.open(pdf_path)
        try:
            res = judge_article(
                client,
                doc,
                article,
                "Article about online scams.",
                issue_date="2026-11-28",
                config=cfg,
            )
        finally:
            doc.close()

        assert isinstance(res.parsed, Stage2Result)
        assert res.parsed.confirmed_headline == "Mendacious"
        assert res.parsed.total_score == 8.0
        assert res.parsed.is_selected(threshold=9.0) is False
        assert '"人圈"' in res.parsed.standout_strength
        assert '"空壳男性账号"' in res.parsed.standout_strength
        assert res.attempts == 1
        assert res.repair_attempts == 0
        assert len(sdk.calls) == 1
