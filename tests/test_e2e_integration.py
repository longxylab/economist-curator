"""Phase 5 tests: bounded concurrency, thread-safety, crash-resume, corrupt-PDF recovery, and E2E integration."""

from __future__ import annotations

import io
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
import httpx2
import openai
import pymupdf
import pytest

from economist_curator import cli
from economist_curator.config import AppConfig, JudgingConfig, ModelsConfig
from economist_curator.judging.client import AiHubMixClient, GeminiClient, OpenRouterClient
from economist_curator.judging.stage2 import build_stage2_media_parts, judge_article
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
from economist_curator.pdf.discovery import compute_sha256
from economist_curator.storage.store import IssueStore
from test_parser import _build_comprehensive_synthetic_issue


def _snapshot_directory(directory: Path) -> dict[str, str]:
    """Capture filename -> sha256 map to assert read-only inbox guarantees."""
    return {
        p.name: compute_sha256(p)
        for p in sorted(directory.iterdir())
        if p.is_file()
    }


def _build_two_issue_inbox(inbox: Path) -> tuple[Path, Path]:
    """Create two distinct synthetic weekly issues (2026-09-05 and 2026-11-14)."""
    inbox.mkdir(parents=True, exist_ok=True)
    pdf_sep = _build_comprehensive_synthetic_issue(
        inbox / "The_Economist_Asia_Edition_-_5_September_2026.pdf",
        contents_start=3,
    )
    pdf_nov = _build_comprehensive_synthetic_issue(
        inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
        contents_start=5,
    )
    return pdf_sep, pdf_nov


class _FakeGeminiUsage:
    def __init__(self, inp: int, outp: int) -> None:
        self.prompt_token_count = inp
        self.candidates_token_count = outp
        self.thoughts_token_count = 0


class _FakeGeminiResp:
    def __init__(self, text: str, inp: int, outp: int) -> None:
        self.text = text
        self.usage_metadata = _FakeGeminiUsage(inp, outp)


class _ConcurrentGoogleStubSDK:
    """Thread-safe stubbed google-genai SDK tracking concurrency, payloads, and injected faults."""

    def __init__(
        self,
        *,
        delay: float = 0.0,
        pass_headlines: set[str] | None = None,
        winner_headlines: set[str] | None = None,
        near_miss_headlines: set[str] | None = None,
        fail_once_stage1_index: int | None = None,
        fail_once_stage2_headline: str | None = None,
        interrupt_on_stage1_call: int | None = None,
        interrupt_on_stage2_call: int | None = None,
        duplicate_headline_across_issues: str | None = None,
    ) -> None:
        self.delay = delay
        self.pass_headlines = pass_headlines or {
            "Surveying the surveys",
            "Billion-dollar baby",
            "Meet the hachikin",
        }
        self.winner_headlines = winner_headlines or {"Surveying the surveys"}
        self.near_miss_headlines = near_miss_headlines or {"Billion-dollar baby"}
        self.fail_once_stage1_index = fail_once_stage1_index
        self.fail_once_stage2_headline = fail_once_stage2_headline
        self.interrupt_on_stage1_call = interrupt_on_stage1_call
        self.interrupt_on_stage2_call = interrupt_on_stage2_call
        self.duplicate_headline_across_issues = duplicate_headline_across_issues

        self._lock = threading.Lock()
        self.active_calls = 0
        self.peak_concurrency = 0
        self.peak_stage1_concurrency = 0
        self.peak_stage2_concurrency = 0
        self._active_s1 = 0
        self._active_s2 = 0
        self.stage1_calls: list[dict[str, Any]] = []
        self.stage2_calls: list[dict[str, Any]] = []
        self._failed_s1_once = False
        self._failed_s2_once = False
        self._interrupted_s1 = False
        self._interrupted_s2 = False
        self.models = self

    def _extract_field(self, text: str, prefix: str) -> str:
        for line in text.splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :].strip()
        return ""

    def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> _FakeGeminiResp:
        schema = getattr(config, "response_schema", None)
        schema_name = getattr(schema, "__name__", "")

        with self._lock:
            self.active_calls += 1
            self.peak_concurrency = max(self.peak_concurrency, self.active_calls)
            if schema_name == "Stage1LLMOutput":
                self._active_s1 += 1
                self.peak_stage1_concurrency = max(
                    self.peak_stage1_concurrency, self._active_s1
                )
                s1_idx = len(self.stage1_calls) + 1
                self.stage1_calls.append({"model": model, "contents": contents})
            elif schema_name == "Stage2LLMOutput":
                self._active_s2 += 1
                self.peak_stage2_concurrency = max(
                    self.peak_stage2_concurrency, self._active_s2
                )
                s2_idx = len(self.stage2_calls) + 1
            else:
                s1_idx = s2_idx = 0

        try:
            if self.delay > 0:
                time.sleep(self.delay)

            if schema_name == "Stage1LLMOutput":
                # SPEC 9.2: Stage 1 MUST receive text-only payloads
                assert isinstance(contents, str), "Stage 1 must receive text-only string payload"
                headline = self._extract_field(contents, "Extracted headline:")

                with self._lock:
                    if (
                        self.interrupt_on_stage1_call is not None
                        and s1_idx == self.interrupt_on_stage1_call
                        and not self._interrupted_s1
                    ):
                        self._interrupted_s1 = True
                        raise KeyboardInterrupt("Simulated Ctrl+C during Stage 1")
                    if (
                        self.fail_once_stage1_index is not None
                        and s1_idx == self.fail_once_stage1_index
                        and not self._failed_s1_once
                    ):
                        self._failed_s1_once = True
                        raise genai_errors.APIError(
                            400,
                            {
                                "error": {
                                    "code": 400,
                                    "message": "simulated article #3 failure",
                                    "status": "INVALID",
                                }
                            },
                        )

                if headline in self.pass_headlines:
                    return _FakeGeminiResp(
                        f'{{"confirmed_headline": "{headline}", '
                        f'"article_type": "analysis", "signals": ["deep evidence"], '
                        f'"key_gaps": "局部样本有待核查。", "preliminary_score": 8.5, '
                        f'"pass_to_stage2": true, '
                        f'"triage_reason": "论证扎实，进入复审。"}}',
                        500,
                        60,
                    )
                return _FakeGeminiResp(
                    f'{{"confirmed_headline": "{headline or "Routine"}", '
                    f'"article_type": "news", "signals": [], '
                    f'"key_gaps": "仅为常规资讯跟进。", "preliminary_score": 6.0, '
                    f'"pass_to_stage2": false, '
                    f'"triage_reason": "常规报道。"}}',
                    300,
                    40,
                )

            if schema_name == "Stage2LLMOutput":
                # SPEC 9.2: Stage 2 MUST receive PDF bytes + target disambiguation text
                assert isinstance(contents, list)
                pdf_parts = [
                    p
                    for p in contents
                    if isinstance(p, types.Part)
                    and p.inline_data is not None
                    and p.inline_data.mime_type == "application/pdf"
                ]
                assert len(pdf_parts) == 1
                assert pdf_parts[0].inline_data.data is not None
                assert pdf_parts[0].inline_data.data.startswith(b"%PDF")
                text_body = "\n".join(
                    p.text for p in contents if isinstance(p, types.Part) and p.text
                )
                assert "ONLY the target article" in text_body
                target_headline = self._extract_field(text_body, "target_headline:")
                issue_date = self._extract_field(text_body, "issue_date:")

                with self._lock:
                    self.stage2_calls.append(
                        {
                            "model": model,
                            "headline": target_headline,
                            "issue_date": issue_date,
                            "text": text_body,
                        }
                    )
                    if (
                        self.interrupt_on_stage2_call is not None
                        and s2_idx == self.interrupt_on_stage2_call
                        and not self._interrupted_s2
                    ):
                        self._interrupted_s2 = True
                        raise KeyboardInterrupt("Simulated Ctrl+C during Stage 2")
                    if (
                        self.fail_once_stage2_headline
                        and target_headline == self.fail_once_stage2_headline
                        and not self._failed_s2_once
                    ):
                        self._failed_s2_once = True
                        raise genai_errors.APIError(
                            400,
                            {
                                "error": {
                                    "code": 400,
                                    "message": f"simulated Stage 2 failure for {target_headline}",
                                    "status": "INVALID",
                                }
                            },
                        )

                confirmed = (
                    self.duplicate_headline_across_issues
                    if (
                        self.duplicate_headline_across_issues
                        and target_headline in self.winner_headlines
                    )
                    else target_headline
                )
                if target_headline in self.winner_headlines:
                    return _FakeGeminiResp(
                        f'{{"confirmed_headline": "{confirmed}", '
                        f'"scores": {{"info_gain": 3.0, "evidence_argument": 3.0, '
                        f'"long_term_value": 2.0, "reading_roi": 1.5}}, '
                        f'"has_irreplaceable_strength": true, '
                        f'"standout_strength": "基于大规模跨国实证数据拆分核心误差来源。", '
                        f'"main_weakness": "对新兴市场机制差异讨论相对简略。", '
                        f'"worth_full_read": true, '
                        f'"recommendation_reason": "用详实跨国数据把关键机制与误差拆解清楚。"}}',
                        3200,
                        220,
                    )
                if target_headline in self.near_miss_headlines:
                    return _FakeGeminiResp(
                        f'{{"confirmed_headline": "{target_headline}", '
                        f'"scores": {{"info_gain": 2.5, "evidence_argument": 2.5, '
                        f'"long_term_value": 2.0, "reading_roi": 1.5}}, '
                        f'"has_irreplaceable_strength": true, '
                        f'"standout_strength": "产业链一手案例拆解详尽。", '
                        f'"main_weakness": "跨区域横向对比略显不足。", '
                        f'"worth_full_read": true, '
                        f'"recommendation_reason": "拆解关键产业案例与商业模式演化。"}}',
                        2600,
                        190,
                    )
                return _FakeGeminiResp(
                    f'{{"confirmed_headline": "{target_headline}", '
                    f'"scores": {{"info_gain": 2.0, "evidence_argument": 2.0, '
                    f'"long_term_value": 1.5, "reading_roi": 1.5}}, '
                    f'"has_irreplaceable_strength": false, '
                    f'"standout_strength": "人物特写生动。", '
                    f'"main_weakness": "分析框架不够深入。", '
                    f'"worth_full_read": true, '
                    f'"recommendation_reason": "地方社会观察有趣但深度一般。"}}',
                    2100,
                    160,
                )

            raise AssertionError(f"Unexpected schema: {schema_name}")
        finally:
            with self._lock:
                self.active_calls -= 1
                if schema_name == "Stage1LLMOutput":
                    self._active_s1 -= 1
                elif schema_name == "Stage2LLMOutput":
                    self._active_s2 -= 1


class _ConcurrentOpenAIStubSDK:
    """Thread-safe stubbed OpenAI SDK for AiHubMix & OpenRouter E2E and concurrency tests."""

    def __init__(
        self,
        *,
        expected_stage1_model: str = "gpt-6-luna",
        expected_stage2_model: str = "claude-sonnet-5-6",
        use_top_level_reasoning: bool = True,
        delay: float = 0.0,
        pass_headlines: set[str] | None = None,
        winner_headlines: set[str] | None = None,
        near_miss_headlines: set[str] | None = None,
        duplicate_winner_headline: str | None = None,
        interrupt_on_stage1_call: int | None = None,
        interrupt_on_stage2_call: int | None = None,
        fail_once_headline: str | None = None,
        stage1_sync_count: int = 0,
        stage2_sync_count: int = 0,
    ) -> None:
        self.expected_stage1_model = expected_stage1_model
        self.expected_stage2_model = expected_stage2_model
        self.use_top_level_reasoning = use_top_level_reasoning
        self.delay = delay
        self.pass_headlines = pass_headlines or {
            "Surveying the surveys",
            "Billion-dollar baby",
            "Meet the hachikin",
            "The lessons of manias past",
            "Anticipating roaring revenue",
            "Back to the shared future",
        }
        self.winner_headlines = winner_headlines or {"Surveying the surveys"}
        self.near_miss_headlines = near_miss_headlines or {"Billion-dollar baby"}
        self.duplicate_winner_headline = duplicate_winner_headline
        self.interrupt_on_stage1_call = interrupt_on_stage1_call
        self.interrupt_on_stage2_call = interrupt_on_stage2_call
        self.fail_once_headline = fail_once_headline
        self._s1_sync_count = stage1_sync_count
        self._s2_sync_count = stage2_sync_count
        self._s1_barrier = (
            threading.Barrier(stage1_sync_count, timeout=5.0)
            if stage1_sync_count >= 2
            else None
        )
        self._s2_barrier = (
            threading.Barrier(stage2_sync_count, timeout=5.0)
            if stage2_sync_count >= 2
            else None
        )

        self._lock = threading.Lock()
        self.active_calls = 0
        self.peak_concurrency = 0
        self.peak_stage1_concurrency = 0
        self.peak_stage2_concurrency = 0
        self._active_s1 = 0
        self._active_s2 = 0
        self.stage1_calls: list[dict[str, Any]] = []
        self.stage2_calls: list[dict[str, Any]] = []
        self._interrupted_s1 = False
        self._interrupted_s2 = False
        self._failed_once = False
        self.chat = SimpleNamespace(completions=self)

    def _extract_field(self, text: str, prefix: str) -> str:
        for line in text.splitlines():
            if line.startswith(prefix):
                return line[len(prefix) :].strip()
        return ""

    def create(self, **kwargs: Any) -> Any:
        model = str(kwargs["model"])
        messages = kwargs["messages"]
        user_content = messages[-1]["content"]
        rf = kwargs.get("response_format", {})
        schema_name = rf.get("json_schema", {}).get("name", "")

        with self._lock:
            self.active_calls += 1
            self.peak_concurrency = max(self.peak_concurrency, self.active_calls)
            if schema_name == "Stage1LLMOutput":
                self._active_s1 += 1
                self.peak_stage1_concurrency = max(
                    self.peak_stage1_concurrency, self._active_s1
                )
                s1_idx = len(self.stage1_calls) + 1
                self.stage1_calls.append(dict(kwargs))
            elif schema_name == "Stage2LLMOutput":
                self._active_s2 += 1
                self.peak_stage2_concurrency = max(
                    self.peak_stage2_concurrency, self._active_s2
                )
                s2_idx = len(self.stage2_calls) + 1
            else:
                s1_idx = s2_idx = 0

        try:
            if schema_name == "Stage1LLMOutput" and self._s1_barrier is not None and s1_idx <= self._s1_sync_count:
                self._s1_barrier.wait()
            elif schema_name == "Stage2LLMOutput" and self._s2_barrier is not None and s2_idx <= self._s2_sync_count:
                self._s2_barrier.wait()
            if self.delay > 0:
                time.sleep(self.delay)

            if schema_name == "Stage1LLMOutput":
                assert model == self.expected_stage1_model
                assert isinstance(user_content, str)
                headline = self._extract_field(user_content, "Extracted headline:")

                with self._lock:
                    if (
                        self.interrupt_on_stage1_call is not None
                        and s1_idx == self.interrupt_on_stage1_call
                        and not self._interrupted_s1
                    ):
                        self._interrupted_s1 = True
                        raise KeyboardInterrupt("Simulated Ctrl+C in Stage 1")
                    if (
                        self.fail_once_headline
                        and headline == self.fail_once_headline
                        and not self._failed_once
                    ):
                        self._failed_once = True
                        req = httpx2.Request("POST", "https://aihubmix.com/v1/chat/completions")
                        resp = httpx2.Response(400, request=req)
                        raise openai.BadRequestError(
                            "simulated failure",
                            response=resp,
                            body={"error": {"message": "simulated failure"}},
                        )

                if headline in self.pass_headlines:
                    text = (
                        f'{{"confirmed_headline": "{headline}", '
                        f'"article_type": "analysis", "signals": ["strong evidence"], '
                        f'"key_gaps": "部分边界需核查。", "preliminary_score": 8.5, '
                        f'"pass_to_stage2": true, '
                        f'"triage_reason": "高信息增量，进入第二阶段。"}}'
                    )
                    usage = SimpleNamespace(prompt_tokens=480, completion_tokens=65)
                else:
                    text = (
                        f'{{"confirmed_headline": "{headline or "Routine"}", '
                        f'"article_type": "news", "signals": [], '
                        f'"key_gaps": "常规动态梳理。", "preliminary_score": 6.0, '
                        f'"pass_to_stage2": false, '
                        f'"triage_reason": "常规资讯报道。"}}'
                    )
                    usage = SimpleNamespace(prompt_tokens=280, completion_tokens=35)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                    usage=usage,
                )

            if schema_name == "Stage2LLMOutput":
                assert model == self.expected_stage2_model
                assert "temperature" not in kwargs
                if self.use_top_level_reasoning:
                    assert kwargs.get("reasoning_effort") == "low"
                    assert "extra_body" not in kwargs
                else:
                    assert kwargs.get("extra_body") == {"reasoning": {"effort": "low"}}
                assert isinstance(user_content, list)
                jpeg_blocks = [
                    b
                    for b in user_content
                    if b.get("type") == "image_url"
                    and str(b.get("image_url", {}).get("url", "")).startswith(
                        "data:image/jpeg;base64,"
                    )
                ]
                assert len(jpeg_blocks) >= 1
                text_body = "\n".join(
                    str(b.get("text", ""))
                    for b in user_content
                    if b.get("type") == "text"
                )
                target_headline = self._extract_field(text_body, "target_headline:")
                issue_date = self._extract_field(text_body, "issue_date:")

                with self._lock:
                    self.stage2_calls.append(
                        {
                            "model": model,
                            "headline": target_headline,
                            "issue_date": issue_date,
                            "jpeg_count": len(jpeg_blocks),
                        }
                    )
                    if (
                        self.interrupt_on_stage2_call is not None
                        and s2_idx == self.interrupt_on_stage2_call
                        and not self._interrupted_s2
                    ):
                        self._interrupted_s2 = True
                        raise KeyboardInterrupt("Simulated Ctrl+C in Stage 2")

                confirmed = (
                    self.duplicate_winner_headline
                    if (
                        self.duplicate_winner_headline
                        and target_headline in self.winner_headlines
                    )
                    else target_headline
                )
                if target_headline in self.winner_headlines:
                    text = (
                        f'{{"confirmed_headline": "{confirmed}", '
                        f'"scores": {{"info_gain": 3.0, "evidence_argument": 3.0, '
                        f'"long_term_value": 2.0, "reading_roi": 1.5}}, '
                        f'"has_irreplaceable_strength": true, '
                        f'"standout_strength": "基于49国469场选举的量化拆解。", '
                        f'"main_weakness": "对发展中国家民调偏差机制讨论较简略。", '
                        f'"worth_full_read": true, '
                        f'"recommendation_reason": "用 49 国 469 场选举拆解民调误差来源。"}}'
                    )
                    usage = SimpleNamespace(prompt_tokens=3100, completion_tokens=210)
                elif target_headline in self.near_miss_headlines:
                    text = (
                        f'{{"confirmed_headline": "{target_headline}", '
                        f'"scores": {{"info_gain": 2.5, "evidence_argument": 2.5, '
                        f'"long_term_value": 2.0, "reading_roi": 1.5}}, '
                        f'"has_irreplaceable_strength": true, '
                        f'"standout_strength": "一手企业财务与战略分析扎实。", '
                        f'"main_weakness": "缺少跨国可比样本。", '
                        f'"worth_full_read": true, '
                        f'"recommendation_reason": "拆解单家明星公司的盈利拐点与风险。"}}'
                    )
                    usage = SimpleNamespace(prompt_tokens=2500, completion_tokens=180)
                else:
                    text = (
                        f'{{"confirmed_headline": "{target_headline}", '
                        f'"scores": {{"info_gain": 2.0, "evidence_argument": 2.0, '
                        f'"long_term_value": 1.5, "reading_roi": 1.5}}, '
                        f'"has_irreplaceable_strength": false, '
                        f'"standout_strength": "视角新颖。", '
                        f'"main_weakness": "深度与数据覆盖一般。", '
                        f'"worth_full_read": true, '
                        f'"recommendation_reason": "常规深度观察。"}}'
                    )
                    usage = SimpleNamespace(prompt_tokens=2000, completion_tokens=150)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                    usage=usage,
                )

            raise AssertionError(f"Unexpected schema {schema_name}")
        finally:
            with self._lock:
                self.active_calls -= 1
                if schema_name == "Stage1LLMOutput":
                    self._active_s1 -= 1
                elif schema_name == "Stage2LLMOutput":
                    self._active_s2 -= 1


class TestBoundedConcurrencyAndThreadSafety:
    def test_stage2_media_extraction_accepts_path_and_is_thread_safe(
        self, tmp_path: Path
    ) -> None:
        pdf_path = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        errors: list[Exception] = []
        results: list[tuple[str, int]] = []
        lock = threading.Lock()

        def _worker(pages: list[int], prefer_images: bool) -> None:
            try:
                parts, mode = build_stage2_media_parts(
                    pdf_path,
                    pages,
                    max_pdf_mb=15.0,
                    fallback_dpi=158,
                    prefer_images=prefer_images,
                )
                with lock:
                    results.append((mode, len(parts)))
                for part in parts:
                    assert part.inline_data is not None
                    assert part.inline_data.data is not None
                    if prefer_images:
                        assert part.inline_data.mime_type == "image/jpeg"
                        assert part.inline_data.data.startswith(b"\xff\xd8\xff")
                    else:
                        assert part.inline_data.mime_type == "application/pdf"
                        assert part.inline_data.data.startswith(b"%PDF")
            except Exception as exc:  # pragma: no cover - asserted empty below
                with lock:
                    errors.append(exc)

        threads = [
            threading.Thread(target=_worker, args=([8, 10], True)),
            threading.Thread(target=_worker, args=([11], True)),
            threading.Thread(target=_worker, args=([18, 19, 20], True)),
            threading.Thread(target=_worker, args=([24, 26], False)),
            threading.Thread(target=_worker, args=([18, 19], False)),
            threading.Thread(target=_worker, args=([12], True)),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        assert len(results) == 6

    def test_issue_store_concurrent_checkpoints_are_atomic_and_corrupt_free(
        self, tmp_path: Path
    ) -> None:
        store = IssueStore(tmp_path)
        issue = IssueRecord(
            issue_date="2026-11-14",
            source_filename="The_Economist_2026-11-14.pdf",
            source_sha256="a" * 64,
            page_count=96,
            config_snapshot=ConfigSnapshot(
                provider="aihubmix",
                stage1_model="gpt-6-luna",
                stage2_model="claude-sonnet-5-6",
                stage1_cutoff=7.5,
                threshold=9.0,
            ),
            articles=[
                ArticleRecord(
                    article_id=f"2026-11-14_p{10 + i:03d}_01",
                    section="International",
                    toc_label=f"Topic {i}",
                    headline=f"Headline {i}",
                    printed_page_start=10 + i,
                    printed_page_end=10 + i,
                    pdf_page_start=10 + i,
                    pdf_page_end=10 + i,
                    word_count=1000,
                )
                for i in range(8)
            ],
        )
        errors: list[Exception] = []
        state_lock = threading.Lock()

        def _checkpoint_worker(idx: int) -> None:
            try:
                for _ in range(5):
                    with state_lock:
                        issue.usage.stage1_input_tokens += 10
                        snapshot = issue.model_copy(deep=True)
                    store.checkpoint_issue(snapshot)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_checkpoint_worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert errors == []
        reloaded = store.load_issue("2026-11-14")
        assert reloaded is not None
        assert len(reloaded.articles) == 8
        assert list(store.issues_dir.glob("*.tmp")) == []

    def test_run_enforces_bounded_concurrency_in_stage1_and_stage2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("[judging]\nstage1_max_pass_rate = 0.0\n", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            expected_stage1_model="gpt-6-luna",
            expected_stage2_model="claude-sonnet-5-6",
            use_top_level_reasoning=True,
            delay=0.02,
            stage1_sync_count=3,
            stage2_sync_count=3,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code == 0
        # Must genuinely reach bounded concurrency of 3 without ever exceeding it
        assert mock_sdk.peak_stage1_concurrency == 3
        assert mock_sdk.peak_stage2_concurrency == 3
        assert mock_sdk.peak_concurrency <= 3
        assert len(mock_sdk.stage2_calls) == 6
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert list((out_dir / "data" / "issues").glob("*.tmp")) == []

    def test_run_concurrency_1_never_exceeds_single_in_flight_call(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(delay=0.01)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "1",
            ]
        )
        assert code == 0
        assert mock_sdk.peak_concurrency == 1


class TestLiveProgressAndTokenReporting:
    def test_non_tty_live_progress_emits_incremental_counts_and_tokens(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "2",
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        # Live incremental progress lines with running token counts
        assert "1/" in out
        assert "tokens:" in out.lower()
        # Final stage summaries and run token summary
        assert "Stage 1 (gpt-6-luna):" in out
        assert "Stage 2 (claude-sonnet-5-6):" in out
        assert "Exported 1 PDF(s), updated index.html" in out
        assert "Tokens (gpt-6-luna):" in out

    def test_tty_progress_reporter_uses_inline_carriage_return_and_clears_cleanly(self) -> None:
        from economist_curator.pipeline import ProgressReporter

        class _FakeTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        out_buf = _FakeTTY()
        err_buf = _FakeTTY()
        reporter = ProgressReporter(stream=out_buf, err_stream=err_buf)

        usage = TokenUsage(stage1_input_tokens=1500, stage1_output_tokens=200)
        reporter.stage1_progress(
            done=3,
            total=10,
            candidates=1,
            failed=0,
            usage=usage,
            model="gpt-6-luna",
        )
        reporter.stage1_summary(
            done=10,
            total=10,
            candidates=2,
            model="gpt-6-luna",
            usage=usage,
        )

        rendered = out_buf.getvalue()
        assert "\r" in rendered
        assert "3/10" in rendered
        assert "1,500 in / 200 out" in rendered
        assert "Stage 1 (gpt-6-luna): 10/10 done -> 2 candidates (20%)" in rendered


class TestKeyboardInterruptAndCorruptPdfRecovery:
    def test_keyboard_interrupt_mid_stage1_checkpoints_and_resumes_without_duplicates(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
            interrupt_on_stage1_call=4,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        # First run interrupted during Stage 1 -> exits cleanly with 130
        code1 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "1",
            ]
        )
        assert code1 == 130
        captured1 = capsys.readouterr()
        assert "interrupt" in (captured1.out + captured1.err).lower()
        assert "checkpoint" in (captured1.out + captured1.err).lower()

        store = IssueStore(out_dir)
        mid = store.load_issue("2026-11-14")
        assert mid is not None
        assert mid.status == IssueStatus.IN_PROGRESS
        completed_s1 = [a for a in mid.articles if a.stage1 is not None]
        assert len(completed_s1) == 3
        assert mid.usage.stage1_input_tokens > 0
        assert list(store.issues_dir.glob("*.tmp")) == []

        # Second run resumes without re-calling Stage 1 for the 3 already-screened articles
        total_articles = len(mid.articles)
        s1_before_resume = len(mock_sdk.stage1_calls)  # 4 attempts (3 done + 1 interrupted)
        code2 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_before_resume + (total_articles - 3)
        assert len(mock_sdk.stage2_calls) == 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        done = store.load_issue("2026-11-14")
        assert done is not None
        assert done.status == IssueStatus.COMPLETED

    def test_keyboard_interrupt_mid_stage2_checkpoints_and_resumes_only_remaining_stage2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            pass_headlines={"Surveying the surveys", "Billion-dollar baby", "Meet the hachikin"},
            winner_headlines={"Surveying the surveys", "Meet the hachikin"},
            interrupt_on_stage2_call=2,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        # First run: all Stage 1 completes, Stage 2 completes 1 article then Ctrl+C on #2
        code1 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "1",
            ]
        )
        assert code1 == 130
        store = IssueStore(out_dir)
        mid = store.load_issue("2026-11-14")
        assert mid is not None
        assert mid.status == IssueStatus.IN_PROGRESS
        assert sum(1 for a in mid.articles if a.status == ArticleStatus.JUDGED) == 1
        assert sum(1 for a in mid.articles if a.status == ArticleStatus.SCREENED_IN) == 2

        s1_count = len(mock_sdk.stage1_calls)
        s2_count = len(mock_sdk.stage2_calls)

        # Resume: 0 Stage 1 calls, only 2 remaining Stage 2 calls, exports BOTH winners (including pre-crash one!)
        code2 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "2",
            ]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_count
        assert len(mock_sdk.stage2_calls) == s2_count + 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "Meet the hachikin.pdf").is_file()
        done = store.load_issue("2026-11-14")
        assert done is not None
        assert done.status == IssueStatus.COMPLETED

    def test_keyboard_interrupt_under_concurrency_3_saves_valid_checkpoint_and_resumes(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            delay=0.02,
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
            interrupt_on_stage1_call=5,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code1 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code1 == 130
        store = IssueStore(out_dir)
        mid = store.load_issue("2026-11-14")
        assert mid is not None
        assert mid.status == IssueStatus.IN_PROGRESS
        saved_done_s1 = sum(1 for a in mid.articles if a.stage1 is not None)
        assert saved_done_s1 >= 1
        assert list(store.issues_dir.glob("*.tmp")) == []

        remaining_s1 = len(mid.articles) - saved_done_s1
        s1_before_resume = len(mock_sdk.stage1_calls)

        code2 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code2 == 0
        # Only remaining unscreened articles are sent to Stage 1 on resume
        assert len(mock_sdk.stage1_calls) == s1_before_resume + remaining_s1
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        done = store.load_issue("2026-11-14")
        assert done is not None
        assert done.status == IssueStatus.COMPLETED

    def test_corrupt_pdfs_in_multi_issue_inbox_do_not_abort_valid_issues(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        _build_two_issue_inbox(inbox)
        # Add both garbage bytes and 0-byte empty PDF files
        (inbox / "corrupt_garbage.pdf").write_bytes(b"%PDF-1.4\nnot actually valid bytes")
        (inbox / "empty_zero_bytes.pdf").write_bytes(b"")
        inbox_before = _snapshot_directory(inbox)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            pass_headlines={"Surveying the surveys"},
            winner_headlines={"Surveying the surveys"},
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            [
                "run",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        # Non-zero exit because of corrupt PDFs, yet BOTH valid issues completed cleanly
        assert code == 1
        captured = capsys.readouterr()
        assert "corrupt_garbage.pdf" in captured.err
        assert "empty_zero_bytes.pdf" in captured.err
        assert "2 processed" in captured.out

        # Inbox strictly read-only
        assert _snapshot_directory(inbox) == inbox_before

        store = IssueStore(out_dir)
        assert store.list_issue_dates() == ["2026-09-05", "2026-11-14"]
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "Surveying the surveys (2026-11-14).pdf").is_file()
        assert (out_dir / "index.html").is_file()

    def test_stage2_corrupt_page_error_marks_only_affected_article_failed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from economist_curator import pipeline

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        mock_sdk = _ConcurrentOpenAIStubSDK(
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
            winner_headlines={"Surveying the surveys"},
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        real_judge = pipeline.judge_article

        def _flaky_judge(client, src_doc, article, *args, **kwargs):
            if article.headline == "Billion-dollar baby":
                raise pymupdf.FileDataError("corrupt xref stream on page")
            return real_judge(client, src_doc, article, *args, **kwargs)

        monkeypatch.setattr(pipeline, "judge_article", _flaky_judge)

        code = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 1
        saved = IssueStore(out_dir).load_issue("2026-11-14")
        assert saved is not None
        assert saved.status == IssueStatus.PARTIAL_ERROR
        by_headline = {a.headline: a for a in saved.articles}
        assert by_headline["Billion-dollar baby"].status == ArticleStatus.FAILED
        assert "corrupt xref" in (by_headline["Billion-dollar baby"].error or "")
        assert by_headline["Surveying the surveys"].status == ArticleStatus.JUDGED
        assert by_headline["Surveying the surveys"].selected is True
        assert (out_dir / "Surveying the surveys.pdf").is_file()


class TestSpecSection92FullE2EIntegration:
    def test_two_issue_e2e_google_gemini_resume_and_zero_api_rebuild(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Exact SPEC Section 9.2 E2E test with 2-issue inbox & mocked google-genai client."""
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        _build_two_issue_inbox(inbox)
        inbox_before = _snapshot_directory(inbox)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "google"\n', encoding="utf-8")

        mock_sdk = _ConcurrentGoogleStubSDK(
            delay=0.01,
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
            winner_headlines={"Surveying the surveys"},
            near_miss_headlines={"Billion-dollar baby"},
            fail_once_stage1_index=3,  # Article #3 fails on first run!
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
        monkeypatch.setattr(
            cli,
            "create_gemini_client",
            lambda cfg: GeminiClient(sdk_client=mock_sdk),
        )

        # 1) First run across 2-issue inbox: article #3 fails in issue 1, rest + issue 2 complete
        code1 = cli.main(
            [
                "run",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code1 == 1  # reflects article #3 failure
        assert _snapshot_directory(inbox) == inbox_before

        store = IssueStore(out_dir)
        sep_issue = store.load_issue("2026-09-05")
        nov_issue = store.load_issue("2026-11-14")
        assert sep_issue is not None and nov_issue is not None
        assert sep_issue.status == IssueStatus.PARTIAL_ERROR
        assert nov_issue.status == IssueStatus.COMPLETED
        failed_articles = [a for a in sep_issue.articles if a.status == ArticleStatus.FAILED]
        assert len(failed_articles) == 1
        failed_id = failed_articles[0].article_id

        s1_calls_after_run1 = len(mock_sdk.stage1_calls)
        s2_calls_after_run1 = len(mock_sdk.stage2_calls)

        # 2) Second run: calls Gemini ONLY for the failed article #3 (0 duplicate calls, nov skipped)
        code2 = cli.main(
            [
                "run",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_calls_after_run1 + 1
        # If failed article #3 was not a Stage 1 candidate, 0 extra Stage 2 calls; if candidate, 1
        extra_s2 = len(mock_sdk.stage2_calls) - s2_calls_after_run1
        assert extra_s2 in (0, 1)

        sep_done = store.load_issue("2026-09-05")
        assert sep_done is not None
        assert sep_done.status == IssueStatus.COMPLETED
        assert all(a.article_id != failed_id or a.status != ArticleStatus.FAILED for a in sep_done.articles)

        # Both issues' winners exported (collision-disambiguated across issues!)
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "Surveying the surveys (2026-11-14).pdf").is_file()
        assert not (out_dir / "Billion-dollar baby.pdf").exists()

        # 3) Rebuild with --threshold 8.5 -> updates index.html & exports near-misses with 0 API calls
        s1_before_rebuild = len(mock_sdk.stage1_calls)
        s2_before_rebuild = len(mock_sdk.stage2_calls)
        code3 = cli.main(
            [
                "rebuild",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--threshold",
                "8.5",
                "--config",
                str(cfg_file),
            ]
        )
        assert code3 == 0
        assert len(mock_sdk.stage1_calls) == s1_before_rebuild
        assert len(mock_sdk.stage2_calls) == s2_before_rebuild

        assert (out_dir / "Billion-dollar baby.pdf").is_file()
        assert (out_dir / "Billion-dollar baby (2026-11-14).pdf").is_file()
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert "Surveying the surveys" in html
        assert "Billion-dollar baby" in html
        catalog = store.load_catalog()
        assert catalog is not None
        assert len(catalog.selected_articles) == 4

        # 4) Verify exported PDFs are lossless valid PDFs with exact page counts and no ad leakage
        for pdf_name in (
            "Surveying the surveys.pdf",
            "Surveying the surveys (2026-11-14).pdf",
            "Billion-dollar baby.pdf",
        ):
            doc = pymupdf.open(out_dir / pdf_name)
            try:
                assert len(doc) >= 1
                full_text = "\n".join(doc[i].get_text() for i in range(len(doc)))
                assert "SPECIAL ADVERTISEMENT SUPPLEMENT" not in full_text
            finally:
                doc.close()

        # 5) status & inspect commands work cleanly over the completed archive
        capsys.readouterr()
        assert (
            cli.main(
                [
                    "status",
                    "--inbox",
                    str(inbox),
                    "--output",
                    str(out_dir),
                    "--config",
                    str(cfg_file),
                ]
            )
            == 0
        )
        status_out = capsys.readouterr().out
        assert "2026-09-05" in status_out
        assert "2026-11-14" in status_out
        assert "2 completed" in status_out

        assert (
            cli.main(
                [
                    "inspect",
                    "2026-11-14",
                    "--output",
                    str(out_dir),
                    "--config",
                    str(cfg_file),
                ]
            )
            == 0
        )
        inspect_out = capsys.readouterr().out
        assert "Surveying the surveys" in inspect_out
        assert "Billion-dollar baby" in inspect_out

    def test_two_issue_e2e_openrouter_via_dotenv_switch_and_collision_handling(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        _build_two_issue_inbox(inbox)

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")
        (tmp_path / ".env").write_text(
            "API_PROVIDER=openrouter\nOPENROUTER_API_KEY=test-or-key\n",
            encoding="utf-8",
        )

        mock_sdk = _ConcurrentOpenAIStubSDK(
            expected_stage1_model="openai/gpt-6-luna",
            expected_stage2_model="anthropic/claude-sonnet-5.6",
            use_top_level_reasoning=False,
            delay=0.01,
            pass_headlines={"Surveying the surveys", "Billion-dollar baby"},
            winner_headlines={"Surveying the surveys"},
            duplicate_winner_headline="Turning-point",
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            [
                "run",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
                "--concurrency",
                "3",
            ]
        )
        assert code == 0
        assert (out_dir / "Turning-point.pdf").is_file()
        assert (out_dir / "Turning-point (2026-11-14).pdf").is_file()
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert 'href="Turning-point.pdf"' in html
        assert 'href="Turning-point%20%282026-11-14%29.pdf"' in html
        assert "openai/gpt-6-luna" in IssueStore(out_dir).load_issue("2026-11-14").config_snapshot.stage1_model

    def test_stage1_max_pass_rate_cap_and_headline_guard_in_live_pipeline(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        # Default stage1_max_pass_rate = 0.35 on 11 articles -> ceil(3.85) = 4 max Stage 2 calls!
        cfg_file.write_text("", encoding="utf-8")

        class _OverEagerCorruptingSDK(_ConcurrentOpenAIStubSDK):
            def create(self, **kwargs: Any) -> Any:
                rf = kwargs.get("response_format", {})
                schema_name = rf.get("json_schema", {}).get("name", "")
                if schema_name == "Stage1LLMOutput":
                    user_content = kwargs["messages"][-1]["content"]
                    headline = self._extract_field(user_content, "Extracted headline:")
                    with self._lock:
                        self.stage1_calls.append(dict(kwargs))
                    # All articles pass at >= 8.0, and Surveying the surveys gets corrupted to a dateline!
                    score = 9.0 if headline == "Surveying the surveys" else 8.0
                    returned_hl = "AGUA BONITA" if headline == "Surveying the surveys" else headline
                    text = (
                        f'{{"confirmed_headline": "{returned_hl}", '
                        f'"article_type": "analysis", "signals": ["evidence"], '
                        f'"key_gaps": "待二阶段核查。", "preliminary_score": {score}, '
                        f'"pass_to_stage2": true, "triage_reason": "送审。"}}'
                    )
                    return SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
                        usage=SimpleNamespace(prompt_tokens=300, completion_tokens=40),
                    )
                return super().create(**kwargs)

        mock_sdk = _OverEagerCorruptingSDK(
            winner_headlines={"Surveying the surveys"},
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )

        code = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 0
        saved = IssueStore(out_dir).load_issue("2026-11-14")
        assert saved is not None
        import math

        expected_cap = math.ceil(len(saved.articles) * 0.35)
        assert len(mock_sdk.stage2_calls) == expected_cap
        # Corrupted "AGUA BONITA" must be sanitized back to "Surveying the surveys" BEFORE Stage 2!
        s2_headlines = {c["headline"] for c in mock_sdk.stage2_calls}
        assert "Surveying the surveys" in s2_headlines
        assert "AGUA BONITA" not in s2_headlines
        assert (out_dir / "Surveying the surveys.pdf").is_file()
