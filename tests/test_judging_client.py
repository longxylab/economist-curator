"""Unit tests for LLM client wrappers (OpenRouter & Google Gemini), retries, schema repair, and token accounting."""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any

from google.genai import errors as genai_errors
from google.genai import types
import httpx2
import openai
from pydantic import BaseModel
import pytest

from economist_curator.config import AppConfig, ModelsConfig
from economist_curator.judging.client import (
    AiHubMixClient,
    GeminiAPIError,
    GeminiClient,
    LLMAPIError,
    OpenRouterClient,
    SchemaValidationError,
    create_llm_client,
    extract_openai_usage_tokens,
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


class _FakeOpenAIResponse:
    def __init__(
        self,
        content: str | list[dict[str, Any]] | None,
        *,
        prompt_tokens: int = 100,
        completion_tokens: int = 40,
        reasoning_tokens: int = 0,
    ) -> None:
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]
        self.usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
        )


class _FakeOpenAICompletionsAPI:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeOpenAISDKClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self.completions = _FakeOpenAICompletionsAPI(outcomes)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_openai_status_error(
    status_code: int,
    message: str = "error",
    headers: dict[str, str] | None = None,
) -> openai.APIStatusError:
    req = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    resp = httpx2.Response(status_code, headers=headers or {}, request=req)
    body = {"error": {"message": message, "code": status_code}}
    if status_code == 400:
        return openai.BadRequestError(message, response=resp, body=body)
    if status_code == 403:
        return openai.PermissionDeniedError(message, response=resp, body=body)
    if status_code == 429:
        return openai.RateLimitError(message, response=resp, body=body)
    if status_code >= 500:
        return openai.InternalServerError(message, response=resp, body=body)
    return openai.APIStatusError(message, response=resp, body=body)


class TestOpenRouterClientStructuredCalls:
    def test_requires_api_key_and_repr_never_leaks_secret(self) -> None:
        with pytest.raises(ValueError, match="api_key"):
            OpenRouterClient(api_key="")

        sdk = _FakeOpenAISDKClient([])
        client = OpenRouterClient(api_key="sk-or-v1-super-secret-999", sdk_client=sdk)
        assert "sk-or-v1-super-secret-999" not in repr(client)
        assert "sk-or-v1-super-secret-999" not in str(client)

    def test_extract_openai_usage_tokens_does_not_double_count_reasoning(self) -> None:
        resp = _FakeOpenAIResponse(
            "{}",
            prompt_tokens=300,
            completion_tokens=150,
            reasoning_tokens=90,
        )
        assert extract_openai_usage_tokens(resp) == (300, 150)
        assert extract_openai_usage_tokens(SimpleNamespace(usage=None)) == (0, 0)

    def test_realtime_stage1_gpt6_luna_with_strict_json_schema_and_temperature(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"article_type": "data_analysis", '
            '"preliminary_score": 8.5, '
            '"pass_to_stage2": true, '
            '"signals": ["49-country dataset"], '
            '"triage_reason": "跨国选举民调误差拆解。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [_FakeOpenAIResponse(valid_json, prompt_tokens=500, completion_tokens=90)]
        )
        client = OpenRouterClient(sdk_client=sdk)

        result = client.generate_structured(
            model="openai/gpt-6-luna",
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

        call = sdk.completions.calls[0]
        assert call["model"] == "openai/gpt-6-luna"
        assert call["temperature"] == 0.2
        assert call["messages"] == [
            {"role": "system", "content": "You are a screener."},
            {"role": "user", "content": "Article body text"},
        ]
        assert "extra_body" not in call
        rf = call["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "Stage1Result"
        assert rf["json_schema"]["strict"] is True
        schema = rf["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"].keys())

    def test_claude_sonnet_56_sends_jpeg_images_low_effort_no_temperature_and_never_disables_thinking(
        self,
    ) -> None:
        valid_stage2 = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"confirmed_printed_pages": "71-73", '
            '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
            '"long_term_value": 2.0, "reading_roi": 1.5}, '
            '"has_irreplaceable_strength": true, '
            '"standout_strength": "49国469场选举量化拆解三类民调误差。", '
            '"main_weakness": "对发展中国家民调失效机制讨论简略。", '
            '"worth_full_read": true, '
            '"recommendation_reason": "拆解选举民调的三类误差来源。"}'
        )
        fake_jpeg = b"\xff\xd8\xff\xe0FAKEJPEGDATA"
        sdk = _FakeOpenAISDKClient(
            [_FakeOpenAIResponse(valid_stage2, prompt_tokens=3200, completion_tokens=240)]
        )
        client = OpenRouterClient(sdk_client=sdk)

        result = client.generate_structured(
            model="anthropic/claude-sonnet-5.6",
            contents=[
                types.Part.from_bytes(data=fake_jpeg, mime_type="image/jpeg"),
                types.Part.from_text(text="Evaluate ONLY Surveying the surveys."),
            ],
            response_schema=Stage2LLMOutput,
            system_instruction="Strict rubric judge.",
            temperature=0.2,
            reasoning_effort="low",
        )

        assert isinstance(result.parsed, Stage2LLMOutput)
        assert result.input_tokens == 3200
        assert result.output_tokens == 240

        call = sdk.completions.calls[0]
        assert call["model"] == "anthropic/claude-sonnet-5.6"
        # Temperature must be omitted for always-on thinking Claude 5.6
        assert "temperature" not in call
        # Low reasoning effort set, and NO thinking-disabling params anywhere
        assert call["extra_body"] == {"reasoning": {"effort": "low"}}
        assert "thinking" not in call
        assert "thinking" not in call["extra_body"]
        assert call["extra_body"]["reasoning"].get("enabled") is not False

        # Nested RubricScores schema must also enforce strict additionalProperties=False
        schema = call["response_format"]["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        rubric_def = schema["$defs"]["RubricScores"]
        assert rubric_def["additionalProperties"] is False
        assert set(rubric_def["required"]) == {
            "info_gain",
            "evidence_argument",
            "long_term_value",
            "reading_roi",
        }

        # User content must carry JPEG data URL + text block
        user_msg = call["messages"][-1]
        assert user_msg["role"] == "user"
        assert isinstance(user_msg["content"], list)
        img_block = user_msg["content"][0]
        assert img_block["type"] == "image_url"
        expected_b64 = base64.b64encode(fake_jpeg).decode("ascii")
        assert img_block["image_url"]["url"] == f"data:image/jpeg;base64,{expected_b64}"
        assert user_msg["content"][1] == {
            "type": "text",
            "text": "Evaluate ONLY Surveying the surveys.",
        }

    def test_claude_sonnet_56_ignores_disabling_reasoning_effort(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeOpenAISDKClient([_FakeOpenAIResponse(valid_json)])
        client = OpenRouterClient(sdk_client=sdk)

        client.generate_structured(
            model="anthropic/claude-sonnet-5.6",
            contents="hello",
            response_schema=Stage1Result,
            reasoning_effort="none",
        )
        call = sdk.completions.calls[0]
        extra = call.get("extra_body") or {}
        assert "thinking" not in extra
        assert "reasoning" not in extra

    def test_claude_sonnet_56_falls_back_if_reasoning_effort_rejected_by_route(self) -> None:
        sleeps: list[float] = []
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [
                _make_openai_status_error(
                    400, "Unsupported parameter: reasoning.effort is not supported"
                ),
                _FakeOpenAIResponse(valid_json, prompt_tokens=150, completion_tokens=30),
            ]
        )
        client = OpenRouterClient(sdk_client=sdk, sleep_fn=sleeps.append)

        res = client.generate_structured(
            model="anthropic/claude-sonnet-5.6",
            contents="hello",
            response_schema=Stage1Result,
            reasoning_effort="low",
        )
        assert res.parsed.confirmed_headline == "Test"
        assert len(sdk.completions.calls) == 2
        assert sdk.completions.calls[0]["extra_body"] == {"reasoning": {"effort": "low"}}
        assert "extra_body" not in sdk.completions.calls[1]
        assert sleeps == []

    def test_falls_back_to_json_object_if_json_schema_rejected(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [
                _make_openai_status_error(
                    400, "Provider does not support response_format json_schema"
                ),
                _FakeOpenAIResponse(valid_json),
            ]
        )
        client = OpenRouterClient(sdk_client=sdk)

        res = client.generate_structured(
            model="openai/gpt-6-luna",
            contents="hello",
            response_schema=Stage1Result,
        )
        assert res.parsed.confirmed_headline == "Test"
        assert sdk.completions.calls[0]["response_format"]["type"] == "json_schema"
        assert sdk.completions.calls[1]["response_format"] == {"type": "json_object"}

    def test_retries_429_5xx_and_network_errors_with_backoff_and_retry_after(self) -> None:
        sleeps: list[float] = []
        req = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [
                _make_openai_status_error(429, "Rate limited", headers={"Retry-After": "7"}),
                _make_openai_status_error(503, "Service unavailable"),
                openai.APITimeoutError(request=req),
                openai.APIConnectionError(request=req),
                _FakeOpenAIResponse(valid_json, prompt_tokens=200, completion_tokens=30),
            ]
        )
        client = OpenRouterClient(
            sdk_client=sdk,
            max_attempts=5,
            base_backoff=2.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: hi,
        )

        res = client.generate_structured(
            model="openai/gpt-6-luna",
            contents="hello",
            response_schema=Stage1Result,
        )
        assert res.parsed.confirmed_headline == "Test"
        assert res.attempts == 5
        assert len(sleeps) == 4
        assert sleeps[0] >= 7.0
        assert sleeps[1] >= 4.0
        assert sleeps[2] >= 8.0
        assert sleeps[3] >= 16.0

    def test_non_retryable_4xx_fails_immediately_without_sleeping(self) -> None:
        sleeps: list[float] = []
        sdk = _FakeOpenAISDKClient([_make_openai_status_error(403, "Forbidden")])
        client = OpenRouterClient(sdk_client=sdk, max_attempts=5, sleep_fn=sleeps.append)

        with pytest.raises(LLMAPIError) as exc_info:
            client.generate_structured(
                model="openai/gpt-6-luna",
                contents="hello",
                response_schema=Stage1Result,
            )
        assert exc_info.value.status_code == 403
        assert exc_info.value.retryable is False
        assert len(sdk.completions.calls) == 1
        assert sleeps == []

    def test_schema_validation_repair_and_exhaustion(self) -> None:
        bad_stage2 = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"scores": {"info_gain": 2.3, "evidence_argument": 3.0, '
            '"long_term_value": 2.0, "reading_roi": 1.5}, '
            '"has_irreplaceable_strength": true, '
            '"standout_strength": "数据详实。", '
            '"main_weakness": "发展中国家较少。", '
            '"worth_full_read": true, '
            '"recommendation_reason": "拆解民调误差来源。"}'
        )
        good_stage2 = bad_stage2.replace('"info_gain": 2.3', '"info_gain": 3.0')

        sdk = _FakeOpenAISDKClient(
            [
                _FakeOpenAIResponse(bad_stage2, prompt_tokens=1000, completion_tokens=150),
                _FakeOpenAIResponse(good_stage2, prompt_tokens=1100, completion_tokens=160),
            ]
        )
        client = OpenRouterClient(sdk_client=sdk, max_schema_repairs=2)

        res = client.generate_structured(
            model="anthropic/claude-sonnet-5.6",
            contents=[types.Part.from_text(text="Evaluate article")],
            response_schema=Stage2LLMOutput,
            reasoning_effort="low",
        )
        assert res.parsed.scores.info_gain == 3.0
        assert res.repair_attempts == 1
        assert res.input_tokens == 2100
        assert res.output_tokens == 310
        repair_msg = sdk.completions.calls[1]["messages"][-1]["content"]
        assert "0.5" in str(repair_msg) or "info_gain" in str(repair_msg)

        sdk_fail = _FakeOpenAISDKClient(
            [
                _FakeOpenAIResponse("not json", prompt_tokens=100, completion_tokens=10),
                _FakeOpenAIResponse("{}", prompt_tokens=120, completion_tokens=12),
                _FakeOpenAIResponse("", prompt_tokens=130, completion_tokens=0),
            ]
        )
        client_fail = OpenRouterClient(sdk_client=sdk_fail, max_schema_repairs=2)
        with pytest.raises(SchemaValidationError) as exc_info:
            client_fail.generate_structured(
                model="anthropic/claude-sonnet-5.6",
                contents="Evaluate",
                response_schema=Stage2LLMOutput,
            )
        assert exc_info.value.input_tokens == 350
        assert exc_info.value.output_tokens == 22

    def test_create_llm_client_factory_dispatches_aihubmix_openrouter_and_google(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from pydantic import SecretStr

        captured_openai_kwargs: list[dict[str, Any]] = []

        class _StubOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                captured_openai_kwargs.append(kwargs)

        monkeypatch.setattr(openai, "OpenAI", _StubOpenAI)

        ahm_cfg = AppConfig(models=ModelsConfig(provider="aihubmix"))
        ahm_cfg.aihubmix_api_key = SecretStr("sk-ahm-test-key")
        ahm_client = create_llm_client(ahm_cfg)
        assert isinstance(ahm_client, AiHubMixClient)
        assert captured_openai_kwargs[0]["base_url"] == "https://aihubmix.com/v1"
        assert captured_openai_kwargs[0]["api_key"] == "sk-ahm-test-key"
        assert captured_openai_kwargs[0].get("default_headers") is None

        or_cfg = AppConfig(models=ModelsConfig(provider="openrouter"))
        or_cfg.openrouter_api_key = SecretStr("sk-or-test-key")
        or_client = create_llm_client(or_cfg)
        assert isinstance(or_client, OpenRouterClient)
        assert captured_openai_kwargs[1]["base_url"] == "https://openrouter.ai/api/v1"
        assert captured_openai_kwargs[1]["api_key"] == "sk-or-test-key"
        assert captured_openai_kwargs[1]["default_headers"] == {"X-Title": "Economist Curator"}

        google_cfg = AppConfig(models=ModelsConfig(provider="google"))
        google_cfg.gemini_api_key = SecretStr("gem-test-key")
        google_client = create_llm_client(google_cfg)
        assert isinstance(google_client, GeminiClient)


class TestAiHubMixClientStructuredCalls:
    def test_requires_api_key_and_repr_never_leaks_secret(self) -> None:
        with pytest.raises(ValueError, match="api_key"):
            AiHubMixClient(api_key="")

        sdk = _FakeOpenAISDKClient([])
        client = AiHubMixClient(api_key="sk-ahm-super-secret-888", sdk_client=sdk)
        assert "sk-ahm-super-secret-888" not in repr(client)
        assert "sk-ahm-super-secret-888" not in str(client)
        assert "https://aihubmix.com/v1" in repr(client)

    def test_stage1_gpt6_luna_unprefixed_model_and_no_max_tokens_under_1024(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"article_type": "data_analysis", '
            '"preliminary_score": 8.5, '
            '"pass_to_stage2": true, '
            '"signals": ["49-country dataset"], '
            '"triage_reason": "跨国选举民调误差拆解。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [_FakeOpenAIResponse(valid_json, prompt_tokens=420, completion_tokens=75)]
        )
        client = AiHubMixClient(sdk_client=sdk)

        res = client.generate_structured(
            model="gpt-6-luna",
            contents="Article body text",
            response_schema=Stage1Result,
            system_instruction="You are a screener.",
            temperature=0.2,
        )

        assert res.parsed.confirmed_headline == "Surveying the surveys"
        assert res.input_tokens == 420
        assert res.output_tokens == 75

        call = sdk.completions.calls[0]
        assert call["model"] == "gpt-6-luna"
        assert call["temperature"] == 0.2
        assert "reasoning_effort" not in call
        assert "extra_body" not in call
        assert "max_tokens" not in call or call["max_tokens"] >= 1024

    def test_claude_sonnet_56_unprefixed_passes_top_level_reasoning_effort_low_and_never_disables_thinking(
        self,
    ) -> None:
        valid_stage2 = (
            '{"confirmed_headline": "Surveying the surveys", '
            '"confirmed_printed_pages": "71-73", '
            '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
            '"long_term_value": 2.0, "reading_roi": 1.5}, '
            '"has_irreplaceable_strength": true, '
            '"standout_strength": "49国469场选举量化拆解三类民调误差。", '
            '"main_weakness": "对发展中国家民调失效机制讨论简略。", '
            '"worth_full_read": true, '
            '"recommendation_reason": "拆解选举民调的三类误差来源。"}'
        )
        fake_jpeg = b"\xff\xd8\xff\xe0FAKEJPEGDATA"
        sdk = _FakeOpenAISDKClient(
            [_FakeOpenAIResponse(valid_stage2, prompt_tokens=3000, completion_tokens=210)]
        )
        client = AiHubMixClient(sdk_client=sdk)

        res = client.generate_structured(
            model="claude-sonnet-5-6",
            contents=[
                types.Part.from_bytes(data=fake_jpeg, mime_type="image/jpeg"),
                types.Part.from_text(text="Evaluate ONLY Surveying the surveys."),
            ],
            response_schema=Stage2LLMOutput,
            system_instruction="Strict rubric judge.",
            temperature=0.2,
            reasoning_effort="low",
        )

        assert isinstance(res.parsed, Stage2LLMOutput)
        call = sdk.completions.calls[0]
        assert call["model"] == "claude-sonnet-5-6"
        assert call["reasoning_effort"] == "low"
        assert "extra_body" not in call
        assert "temperature" not in call
        assert "max_tokens" not in call or call["max_tokens"] >= 1024

        # JPEG data URL sent properly
        user_msg = call["messages"][-1]
        assert user_msg["content"][0]["type"] == "image_url"
        expected_b64 = base64.b64encode(fake_jpeg).decode("ascii")
        assert (
            user_msg["content"][0]["image_url"]["url"]
            == f"data:image/jpeg;base64,{expected_b64}"
        )

    def test_claude_sonnet_56_ignores_disabling_effort_and_falls_back_on_http_400(self) -> None:
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        # Disabling effort ("none") is ignored
        sdk_none = _FakeOpenAISDKClient([_FakeOpenAIResponse(valid_json)])
        AiHubMixClient(sdk_client=sdk_none).generate_structured(
            model="claude-sonnet-5-6",
            contents="hello",
            response_schema=Stage1Result,
            reasoning_effort="none",
        )
        assert "reasoning_effort" not in sdk_none.completions.calls[0]
        assert "extra_body" not in sdk_none.completions.calls[0]

        # HTTP 400 rejecting reasoning_effort retries once cleanly without it
        sleeps: list[float] = []
        sdk_fallback = _FakeOpenAISDKClient(
            [
                _make_openai_status_error(
                    400, "Unsupported parameter: reasoning_effort"
                ),
                _FakeOpenAIResponse(valid_json),
            ]
        )
        res = AiHubMixClient(sdk_client=sdk_fallback, sleep_fn=sleeps.append).generate_structured(
            model="claude-sonnet-5-6",
            contents="hello",
            response_schema=Stage1Result,
            reasoning_effort="low",
        )
        assert res.parsed.confirmed_headline == "Test"
        assert sdk_fallback.completions.calls[0]["reasoning_effort"] == "low"
        assert "reasoning_effort" not in sdk_fallback.completions.calls[1]
        assert sleeps == []

    def test_retries_429_and_5xx_with_backoff_and_retry_after(self) -> None:
        sleeps: list[float] = []
        valid_json = (
            '{"confirmed_headline": "Test", "article_type": "news", '
            '"preliminary_score": 6.0, "pass_to_stage2": false, '
            '"signals": [], "triage_reason": "常规报道。"}'
        )
        sdk = _FakeOpenAISDKClient(
            [
                _make_openai_status_error(429, "Rate limited", headers={"Retry-After": "5"}),
                _make_openai_status_error(502, "Bad gateway"),
                _FakeOpenAIResponse(valid_json, prompt_tokens=100, completion_tokens=20),
            ]
        )
        client = AiHubMixClient(
            sdk_client=sdk,
            max_attempts=5,
            base_backoff=2.0,
            sleep_fn=sleeps.append,
            jitter_fn=lambda lo, hi: hi,
        )
        res = client.generate_structured(
            model="gpt-6-luna",
            contents="hello",
            response_schema=Stage1Result,
        )
        assert res.parsed.confirmed_headline == "Test"
        assert res.attempts == 3
        assert len(sleeps) == 2
        assert sleeps[0] >= 5.0
        assert sleeps[1] >= 4.0
