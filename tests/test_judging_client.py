"""Unit tests for the google-genai client wrapper, retries, schema repair, and token accounting."""

from __future__ import annotations

from datetime import datetime, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel
import pytest

from economist_curator.judging.client import (
    GeminiAPIError,
    GeminiClient,
    SchemaValidationError,
    extract_usage_tokens,
    parse_retry_after,
    strip_json_fences,
)
from economist_curator.models import Stage1Result, Stage2LLMOutput


class _FakeUsage:
    def __init__(
        self,
        prompt_token_count: int | None = 0,
        candidates_token_count: int | None = 0,
        thoughts_token_count: int | None = None,
    ) -> None:
        self.prompt_token_count = prompt_token_count
        self.candidates_token_count = candidates_token_count
        self.thoughts_token_count = thoughts_token_count


class _FakeResponse:
    def __init__(
        self,
        text: str | None,
        *,
        prompt_tokens: int = 100,
        candidates_tokens: int = 40,
        thoughts_tokens: int | None = None,
    ) -> None:
        self.text = text
        self.usage_metadata = _FakeUsage(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidates_tokens,
            thoughts_token_count=thoughts_tokens,
        )


class _FakeModelsAPI:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeSDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.models = _FakeModelsAPI(outcomes)


def _make_api_error(
    code: int,
    message: str = "error",
    headers: dict[str, str] | None = None,
) -> genai_errors.APIError:
    resp = SimpleNamespace(headers=headers or {})
    return genai_errors.APIError(
        code,
        {"error": {"code": code, "message": message, "status": f"HTTP_{code}"}},
        response=resp,
    )


class TestClientHelpers:
    def test_strip_json_fences(self) -> None:
        assert strip_json_fences('{"a": 1}') == '{"a": 1}'
        assert strip_json_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
        assert strip_json_fences('```\n{"a": 1}\n```') == '{"a": 1}'

    def test_extract_usage_tokens_handles_none_and_thoughts(self) -> None:
        resp = _FakeResponse("{}", prompt_tokens=120, candidates_tokens=50, thoughts_tokens=30)
        assert extract_usage_tokens(resp) == (120, 80)

        resp_no_thoughts = _FakeResponse("{}", prompt_tokens=120, candidates_tokens=50)
        assert extract_usage_tokens(resp_no_thoughts) == (120, 50)

        resp_missing = SimpleNamespace(usage_metadata=None)
        assert extract_usage_tokens(resp_missing) == (0, 0)

    def test_parse_retry_after_seconds_and_http_date(self) -> None:
        assert parse_retry_after(None) is None
        assert parse_retry_after({}) is None
        assert parse_retry_after({"Retry-After": "12"}) == 12.0
        assert parse_retry_after({"retry-after": "3.5"}) == 3.5
        assert parse_retry_after({"Retry-After": "not-a-number"}) is None

        now = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
        future = datetime(2026, 12, 24, 12, 0, 15, tzinfo=timezone.utc)
        assert parse_retry_after(
            {"Retry-After": format_datetime(future, usegmt=True)},
            now=now,
        ) == pytest.approx(15.0, abs=0.1)


class TestGeminiClientStructuredCalls:
    def test_requires_api_key_when_no_sdk_client(self) -> None:
        with pytest.raises(ValueError, match="api_key"):
            GeminiClient(api_key="")

    def test_successful_structured_call_and_config_forwarding(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"article_type": "data_analysis", '
            '"preliminary_score": 8.5, '
            '"pass_to_stage2": true, '
            '"signals": ["49-country dataset"], '
            '"triage_reason": "跨国选举民调误差拆解。"}'
        )
        sdk = _FakeSDKClient([_FakeResponse(valid_json, prompt_tokens=500, candidates_tokens=90)])
        client = GeminiClient(sdk_client=sdk)

        result = client.generate_structured(
            model="gemini-2.5-flash",
            contents="Article body text",
            response_schema=Stage1Result,
            system_instruction="You are a screener.",
            temperature=0.2,
        )

        assert isinstance(result.parsed, Stage1Result)
        assert result.parsed.confirmed_headline == "Surveying the surveys"
        assert result.input_tokens == 500
        assert result.output_tokens == 90
        assert result.attempts == 1
        assert result.repair_attempts == 0

        call = sdk.models.calls[0]
        assert call["model"] == "gemini-2.5-flash"
        assert isinstance(call["config"], types.GenerateContentConfig)
        assert call["config"].response_mime_type == "application/json"
        assert call["config"].response_schema is Stage1Result
        assert call["config"].system_instruction == "You are a screener."
        assert call["config"].temperature == 0.2

    def test_retries_transient_429_and_503_with_exponential_backoff_and_retry_after(self) -> None:
        sleeps: list[float] = []
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeSDKClient(
            [
                _make_api_error(429, "Rate limited", headers={"Retry-After": "7"}),
                _make_api_error(503, "Service unavailable"),
                TimeoutError("read timed out"),
                _FakeResponse(valid_json, prompt_tokens=200, candidates_tokens=30),
            ]
        )
        client = GeminiClient(
            sdk_client=sdk,
            max_attempts=5,
            base_backoff=2.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: hi,  # deterministic upper bound
        )

        result = client.generate_structured(
            model="gemini-2.5-flash",
            contents="hello",
            response_schema=Stage1Result,
        )
        assert result.parsed.confirmed_headline == "Test"
        assert result.attempts == 4
        assert len(sleeps) == 3
        # Attempt 1 respected Retry-After: 7s
        assert sleeps[0] >= 7.0
        # Attempt 2 used exponential backoff: base * 2^(2-1) = 4s (+ jitter)
        assert sleeps[1] >= 4.0
        # Attempt 3 used exponential backoff: base * 2^(3-1) = 8s (+ jitter)
        assert sleeps[2] >= 8.0

    def test_non_retryable_4xx_fails_immediately_without_sleeping(self) -> None:
        sleeps: list[float] = []
        sdk = _FakeSDKClient([_make_api_error(403, "Permission denied")])
        client = GeminiClient(sdk_client=sdk, max_attempts=5, sleep_fn=sleeps.append)

        with pytest.raises(GeminiAPIError) as exc_info:
            client.generate_structured(
                model="gemini-2.5-flash",
                contents="hello",
                response_schema=Stage1Result,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.retryable is False
        assert len(sdk.models.calls) == 1
        assert sleeps == []

    def test_exhausting_retryable_errors_raises_gemini_api_error(self) -> None:
        sleeps: list[float] = []
        sdk = _FakeSDKClient([_make_api_error(503, "overloaded") for _ in range(5)])
        client = GeminiClient(
            sdk_client=sdk,
            max_attempts=5,
            base_backoff=2.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: lo,
        )

        with pytest.raises(GeminiAPIError) as exc_info:
            client.generate_structured(
                model="gemini-2.5-pro",
                contents="hello",
                response_schema=Stage1Result,
            )
        assert exc_info.value.status_code == 503
        assert exc_info.value.retryable is True
        assert len(sdk.models.calls) == 5
        assert len(sleeps) == 4

    def test_schema_validation_repair_succeeds_and_accumulates_tokens(self) -> None:
        # Invalid 0.3 increment on info_gain -> triggers Pydantic validation error & repair prompt
        bad_stage2_json = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"scores": {"info_gain": 2.3, "evidence_argument": 3.0, '
            '"long_term_value": 2.0, "reading_roi": 1.5}, '
            '"has_irreplaceable_strength": true, '
            '"standout_strength": "数据详实。", '
            '"main_weakness": "发展中国家较少。", '
            '"worth_full_read": true, '
            '"recommendation_reason": "拆解民调误差来源。"}'
        )
        good_stage2_json = bad_stage2_json.replace('"info_gain": 2.3', '"info_gain": 3.0')

        sdk = _FakeSDKClient(
            [
                _FakeResponse(bad_stage2_json, prompt_tokens=1000, candidates_tokens=150),
                _FakeResponse(good_stage2_json, prompt_tokens=1100, candidates_tokens=160),
            ]
        )
        client = GeminiClient(sdk_client=sdk, max_schema_repairs=2)

        result = client.generate_structured(
            model="gemini-2.5-pro",
            contents=[types.Part.from_text(text="Evaluate article")],
            response_schema=Stage2LLMOutput,
        )

        assert result.parsed.scores.info_gain == 3.0
        assert result.repair_attempts == 1
        assert result.attempts == 2
        assert result.input_tokens == 2100
        assert result.output_tokens == 310

        # Repair call must append concise validation error message to contents
        repair_contents = sdk.models.calls[1]["contents"]
        assert isinstance(repair_contents, list)
        assert len(repair_contents) == 2
        repair_text = getattr(repair_contents[-1], "text", str(repair_contents[-1]))
        assert "0.5" in repair_text or "info_gain" in repair_text

    def test_schema_validation_exhausted_after_two_repairs_raises_with_tokens(self) -> None:
        sdk = _FakeSDKClient(
            [
                _FakeResponse("not json at all", prompt_tokens=100, candidates_tokens=10),
                _FakeResponse('{"bad": true}', prompt_tokens=120, candidates_tokens=12),
                _FakeResponse("", prompt_tokens=130, candidates_tokens=0),
            ]
        )
        client = GeminiClient(sdk_client=sdk, max_schema_repairs=2)

        with pytest.raises(SchemaValidationError) as exc_info:
            client.generate_structured(
                model="gemini-2.5-pro",
                contents="Evaluate",
                response_schema=Stage2LLMOutput,
            )

        assert len(sdk.models.calls) == 3  # 1 initial + 2 repair retries
        assert exc_info.value.input_tokens == 350
        assert exc_info.value.output_tokens == 22

    def test_repr_never_leaks_api_key(self) -> None:
        sdk = _FakeSDKClient([])
        client = GeminiClient(api_key="super-secret-gemini-key-12345", sdk_client=sdk)
        assert "super-secret-gemini-key-12345" not in repr(client)
        assert "super-secret-gemini-key-12345" not in str(client)
