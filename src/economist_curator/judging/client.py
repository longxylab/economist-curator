"""google-genai client wrapper with retry/backoff, Pydantic schema repair, and token accounting."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import random
import re
import time
from typing import Any, Generic, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

try:  # pragma: no cover - optional direct import of httpx transport errors
    import httpx

    _TRANSIENT_NETWORK_ERRORS: tuple[type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
        httpx.TimeoutException,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
    )
except ImportError:  # pragma: no cover
    _TRANSIENT_NETWORK_ERRORS = (TimeoutError, ConnectionError)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_GRPC_STATUSES = frozenset(
    {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL"}
)
_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)


class GeminiClientError(Exception):
    """Base error raised by GeminiClient, retaining any tokens already spent."""

    def __init__(
        self,
        message: str,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class GeminiAPIError(GeminiClientError):
    """Raised when a Gemini API or transport call fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        super().__init__(
            message,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.status_code = status_code
        self.retryable = retryable


class SchemaValidationError(GeminiClientError):
    """Raised when Gemini output fails Pydantic validation even after repair retries."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: str | None = None,
        validation_errors: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        super().__init__(
            message,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        self.raw_response = raw_response
        self.validation_errors = validation_errors


@dataclass(frozen=True)
class LLMCallResult(Generic[T]):
    """Validated structured output plus cumulative token and retry accounting."""

    parsed: T
    input_tokens: int
    output_tokens: int
    attempts: int
    repair_attempts: int


def strip_json_fences(raw_text: str) -> str:
    """Remove optional surrounding ```json ... ``` markdown fences."""
    cleaned = raw_text.strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def extract_usage_tokens(response: Any) -> tuple[int, int]:
    """Safely extract ``(input_tokens, output_tokens)`` from a Gemini response."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    candidates_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return max(0, prompt_tokens), max(0, candidates_tokens + thoughts_tokens)


def parse_retry_after(
    headers: Mapping[str, str] | None,
    *,
    now: datetime | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header into non-negative seconds, or None."""
    if not headers:
        return None
    raw_value: str | None = None
    for key, val in headers.items():
        if key.lower() == "retry-after":
            raw_value = str(val).strip()
            break
    if not raw_value:
        return None

    try:
        seconds = float(raw_value)
    except ValueError:
        try:
            retry_dt = parsedate_to_datetime(raw_value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_dt.tzinfo is None:
            retry_dt = retry_dt.replace(tzinfo=timezone.utc)
        reference = now or datetime.now(timezone.utc)
        if reference.tzinfo is None:
            reference = reference.replace(tzinfo=timezone.utc)
        return max(0.0, (retry_dt - reference).total_seconds())
    else:
        return max(0.0, seconds) if seconds >= 0.0 else None


def _is_retryable_api_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code in _RETRYABLE_STATUS_CODES:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    return status in _RETRYABLE_GRPC_STATUSES


def _extract_error_retry_after(exc: genai_errors.APIError) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if headers is None:
        return None
    try:
        return parse_retry_after(headers)
    except Exception:
        return None


def _format_validation_error_summary(exc: ValidationError) -> str:
    lines: list[str] = []
    for err in exc.errors()[:10]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "invalid value")
        lines.append(f"- {loc}: {msg}")
    return "\n".join(lines) or str(exc)


def _append_repair_instruction(
    base_contents: str | Sequence[types.Part | str],
    repair_message: str,
) -> list[types.Part | str]:
    if isinstance(base_contents, str):
        return [base_contents, repair_message]
    items: list[types.Part | str] = list(base_contents)
    if any(isinstance(item, types.Part) for item in items):
        items.append(types.Part.from_text(text=repair_message))
    else:
        items.append(repair_message)
    return items


class GeminiClient:
    """Resilient structured-output wrapper over the official ``google-genai`` SDK."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        sdk_client: Any | None = None,
        max_attempts: int = 5,
        base_backoff: float = 2.0,
        max_backoff: float = 60.0,
        max_schema_repairs: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if max_schema_repairs < 0:
            raise ValueError("max_schema_repairs must be >= 0")

        if sdk_client is not None:
            self._sdk_client = sdk_client
        else:
            cleaned_key = (api_key or "").strip()
            if not cleaned_key:
                raise ValueError("api_key is required when sdk_client is not provided")
            self._sdk_client = genai.Client(api_key=cleaned_key)

        self._max_attempts = max_attempts
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._max_schema_repairs = max_schema_repairs
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn

    def __repr__(self) -> str:
        return (
            f"GeminiClient(max_attempts={self._max_attempts}, "
            f"max_schema_repairs={self._max_schema_repairs})"
        )

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        base = min(self._max_backoff, self._base_backoff * (2 ** (attempt - 1)))
        jittered = max(0.0, self._jitter_fn(base * 0.75, base * 1.25))
        if retry_after is not None:
            return max(retry_after, jittered)
        return jittered

    def _call_with_retries(
        self,
        *,
        model: str,
        contents: Any,
        config: types.GenerateContentConfig,
        spent_input_tokens: int,
        spent_output_tokens: int,
    ) -> tuple[Any, int]:
        attempts = 0
        for attempt in range(1, self._max_attempts + 1):
            attempts = attempt
            try:
                response = self._sdk_client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                return response, attempts
            except genai_errors.APIError as exc:
                code = getattr(exc, "code", None)
                status = getattr(exc, "status", None)
                message = getattr(exc, "message", None) or str(exc)
                retryable = _is_retryable_api_error(exc)
                if not retryable or attempt >= self._max_attempts:
                    raise GeminiAPIError(
                        f"Gemini API error (HTTP {code} {status}): {message}",
                        status_code=code if isinstance(code, int) else None,
                        retryable=retryable,
                        input_tokens=spent_input_tokens,
                        output_tokens=spent_output_tokens,
                    ) from exc
                retry_after = _extract_error_retry_after(exc)
                delay = self._compute_backoff(attempt, retry_after=retry_after)
                self._sleep_fn(delay)
            except _TRANSIENT_NETWORK_ERRORS as exc:
                if attempt >= self._max_attempts:
                    raise GeminiAPIError(
                        f"Transient network/timeout error after {attempt} attempt(s): {exc}",
                        status_code=None,
                        retryable=True,
                        input_tokens=spent_input_tokens,
                        output_tokens=spent_output_tokens,
                    ) from exc
                delay = self._compute_backoff(attempt)
                self._sleep_fn(delay)

        raise GeminiAPIError(  # pragma: no cover - defensive
            f"Exhausted {attempts} attempt(s) without response",
            retryable=True,
            input_tokens=spent_input_tokens,
            output_tokens=spent_output_tokens,
        )

    def generate_structured(
        self,
        *,
        model: str,
        contents: str | Sequence[types.Part | str],
        response_schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
    ) -> LLMCallResult[T]:
        """Execute a structured JSON Gemini call with retries and Pydantic schema repair."""
        gen_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=system_instruction,
            temperature=temperature,
        )

        total_input_tokens = 0
        total_output_tokens = 0
        total_attempts = 0
        request_contents: Any = contents if isinstance(contents, str) else list(contents)

        last_raw_text: str | None = None
        last_error_summary = ""

        for repair_idx in range(self._max_schema_repairs + 1):
            response, attempts = self._call_with_retries(
                model=model,
                contents=request_contents,
                config=gen_config,
                spent_input_tokens=total_input_tokens,
                spent_output_tokens=total_output_tokens,
            )
            total_attempts += attempts
            in_tok, out_tok = extract_usage_tokens(response)
            total_input_tokens += in_tok
            total_output_tokens += out_tok

            raw_text = getattr(response, "text", None)
            last_raw_text = raw_text
            cleaned_text = strip_json_fences(raw_text) if isinstance(raw_text, str) else ""

            if not cleaned_text:
                last_error_summary = "Response text was empty; expected a valid JSON object."
            else:
                try:
                    parsed = response_schema.model_validate_json(cleaned_text)
                    return LLMCallResult(
                        parsed=parsed,
                        input_tokens=total_input_tokens,
                        output_tokens=total_output_tokens,
                        attempts=total_attempts,
                        repair_attempts=repair_idx,
                    )
                except ValidationError as exc:
                    last_error_summary = _format_validation_error_summary(exc)

            if repair_idx < self._max_schema_repairs:
                repair_prompt = (
                    "Your previous JSON response failed strict schema validation:\n"
                    f"{last_error_summary}\n\n"
                    "Fix ALL validation errors above and return ONLY a single valid JSON object "
                    "matching the required schema (ensure numeric scores obey their exact bounds "
                    "and 0.5-point increments where required, and all required text fields are non-empty)."
                )
                request_contents = _append_repair_instruction(contents, repair_prompt)

        excerpt = (last_raw_text or "")[:400]
        raise SchemaValidationError(
            f"Schema validation failed after {self._max_schema_repairs} repair attempt(s): "
            f"{last_error_summary} | raw={excerpt!r}",
            raw_response=last_raw_text,
            validation_errors=last_error_summary,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )
