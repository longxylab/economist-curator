"""Real-time LLM client wrappers for AiHubMix, OpenRouter (openai SDK), and Google Gemini."""

from __future__ import annotations

import base64
from collections.abc import Callable, Mapping, Sequence, Set as AbstractSet
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import random
import re
import time
from typing import TYPE_CHECKING, Any, Generic, Protocol, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
import openai
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from economist_curator.config import AppConfig

_network_errors: list[type[BaseException]] = [TimeoutError, ConnectionError]
for _http_mod_name in ("httpx2", "httpx"):  # pragma: no cover - transport libs vary by env
    try:
        _http_mod = __import__(_http_mod_name)
    except ImportError:
        continue
    for _err_name in ("TimeoutException", "NetworkError", "RemoteProtocolError"):
        _err_cls = getattr(_http_mod, _err_name, None)
        if isinstance(_err_cls, type) and issubclass(_err_cls, BaseException):
            _network_errors.append(_err_cls)

_TRANSIENT_NETWORK_ERRORS: tuple[type[BaseException], ...] = tuple(dict.fromkeys(_network_errors))
_OPENAI_TRANSIENT_ERRORS: tuple[type[BaseException], ...] = (
    openai.APITimeoutError,
    openai.APIConnectionError,
    *_TRANSIENT_NETWORK_ERRORS,
)

T = TypeVar("T", bound=BaseModel)

DEFAULT_AIHUBMIX_BASE_URL = "https://aihubmix.com/v1"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_RETRYABLE_GRPC_STATUSES = frozenset(
    {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL"}
)
_DISABLING_REASONING_VALUES = frozenset({"none", "off", "false", "disabled", "disable", "0"})
_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$",
    re.IGNORECASE | re.DOTALL,
)
_EMBEDDED_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)\n?\s*```",
    re.IGNORECASE | re.DOTALL,
)
_JSON_OBJECT_START_RE = re.compile(r'\{\s*"')
_JSON_NUMBER_RE = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?")
_HEX4_RE = re.compile(r"[0-9a-fA-F]{4}")
_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class LLMClientError(Exception):
    """Base error raised by LLM clients, retaining any tokens already spent."""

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


GeminiClientError = LLMClientError


class LLMAPIError(LLMClientError):
    """Raised when an upstream LLM API or transport call fails."""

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


GeminiAPIError = LLMAPIError


class SchemaValidationError(LLMClientError):
    """Raised when LLM output fails Pydantic validation even after repair retries."""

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
class MediaPart:
    """Provider-neutral binary attachment (e.g. JPEG/PNG image or PDF bytes)."""

    data: bytes
    mime_type: str


@dataclass(frozen=True)
class LLMCallResult(Generic[T]):
    """Validated structured output plus cumulative token and retry accounting."""

    parsed: T
    input_tokens: int
    output_tokens: int
    attempts: int
    repair_attempts: int


class LLMClient(Protocol):
    """Common structured-output interface implemented by OpenRouterClient and GeminiClient."""

    def generate_structured(
        self,
        *,
        model: str,
        contents: str | Sequence[types.Part | MediaPart | str],
        response_schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMCallResult[T]: ...


def strip_json_fences(raw_text: str) -> str:
    """Remove optional surrounding ```json ... ``` markdown fences."""
    cleaned = raw_text.lstrip("\ufeff").strip()
    match = _JSON_FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


class _RepairParseError(ValueError):
    """Internal error raised when malformed JSON cannot be deterministically repaired."""


def _extract_json_candidates(raw_text: str) -> list[str]:
    """Return ordered plausible JSON payload candidates extracted from raw LLM text."""
    cleaned = strip_json_fences(raw_text)
    if not cleaned:
        return []

    candidates: list[str] = []

    def _add(text: str) -> None:
        stripped = text.strip()
        if stripped and stripped not in candidates:
            candidates.append(stripped)

    primary = _extract_json_candidate(cleaned)
    _add(primary)

    # Fallback when leading prose itself contains `{...}` before the real JSON object
    obj_match = _JSON_OBJECT_START_RE.search(cleaned)
    if obj_match:
        start = obj_match.start()
        end_idx = cleaned.rfind("}")
        if end_idx > start:
            _add(cleaned[start : end_idx + 1])

    return candidates


def _extract_json_candidate(raw_text: str) -> str:
    """Extract the most plausible JSON payload from raw LLM text (handling prose & fences)."""
    cleaned = strip_json_fences(raw_text)
    if not cleaned:
        return ""
    if cleaned[0] in "{[":
        closing = "}" if cleaned[0] == "{" else "]"
        if cleaned[-1] != closing:
            end_idx = cleaned.rfind(closing)
            if end_idx != -1:
                return cleaned[: end_idx + 1]
        return cleaned

    fence_match = _EMBEDDED_JSON_FENCE_RE.search(cleaned)
    if fence_match:
        inner = fence_match.group(1).strip()
        if inner:
            return _extract_json_candidate(inner)

    obj_start = cleaned.find("{")
    arr_start = cleaned.find("[")
    starts = [idx for idx in (obj_start, arr_start) if idx != -1]
    if not starts:
        return cleaned
    start = min(starts)
    closing = "}" if cleaned[start] == "{" else "]"
    end_idx = cleaned.rfind(closing)
    if end_idx > start:
        return cleaned[start : end_idx + 1]
    return cleaned[start:]


class _JSONRepairParser:
    """Context-aware recursive-descent JSON repair parser.

    Safely repairs common LLM JSON formatting mistakes—especially unescaped ASCII
    double quotes inside Chinese/English string values, raw newlines/tabs in strings,
    invalid backslash escapes, and trailing commas—without altering valid JSON values.
    """

    def __init__(
        self,
        text: str,
        *,
        expected_keys: AbstractSet[str] | None = None,
    ) -> None:
        self._text = text
        self._n = len(text)
        self._pos = 0
        self._expected_keys = expected_keys
        self._stack: list[str] = []

    def parse(self) -> Any:
        self._skip_ws()
        if self._pos >= self._n:
            raise _RepairParseError("Empty JSON input")
        value = self._parse_value(string_mode="root")
        self._skip_ws()
        if self._pos != self._n:
            raise _RepairParseError(f"Unexpected trailing data at position {self._pos}")
        return value

    def _skip_ws_from(self, idx: int) -> int:
        text = self._text
        n = self._n
        while idx < n and text[idx] in " \t\r\n":
            idx += 1
        return idx

    def _skip_ws(self) -> None:
        self._pos = self._skip_ws_from(self._pos)

    def _is_word_boundary(self, idx: int) -> bool:
        return idx >= self._n or self._text[idx] in " \t\r\n,}]"

    def _starts_json_value(self, idx: int) -> bool:
        if idx >= self._n:
            return False
        ch = self._text[idx]
        if ch in '{"[-0123456789':
            return True
        if self._text.startswith("true", idx) and self._is_word_boundary(idx + 4):
            return True
        if self._text.startswith("false", idx) and self._is_word_boundary(idx + 5):
            return True
        if self._text.startswith("null", idx) and self._is_word_boundary(idx + 4):
            return True
        return False

    def _valid_after_container_close(self, close_idx: int) -> bool:
        after = self._skip_ws_from(close_idx + 1)
        if len(self._stack) <= 1:
            return after >= self._n
        if after >= self._n:
            return False
        parent = self._stack[-2]
        nxt = self._text[after]
        if parent == "object":
            if nxt == "}":
                return True
            if nxt == ",":
                after_comma = self._skip_ws_from(after + 1)
                if after_comma < self._n and self._text[after_comma] == "}":
                    return True
                return self._looks_like_object_key_entry(after_comma)
            return False
        if nxt == "]":
            return True
        if nxt == ",":
            after_comma = self._skip_ws_from(after + 1)
            if after_comma < self._n and self._text[after_comma] == "]":
                return True
            return self._starts_json_value(after_comma)
        return False

    def _looks_like_object_key_entry(self, idx: int) -> bool:
        if idx >= self._n or self._text[idx] != '"':
            return False
        pos = idx + 1
        key_chars: list[str] = []
        while pos < self._n:
            ch = self._text[pos]
            if ch in "\r\n":
                return False
            if ch == "\\":
                if pos + 1 >= self._n:
                    return False
                nxt = self._text[pos + 1]
                key_chars.append(_SIMPLE_ESCAPES.get(nxt, nxt))
                pos += 2
                continue
            if ch == '"':
                break
            key_chars.append(ch)
            pos += 1
        else:
            return False

        key = "".join(key_chars)
        if not key:
            return False
        if self._expected_keys is not None and key not in self._expected_keys:
            return False

        after_key = self._skip_ws_from(pos + 1)
        if after_key >= self._n or self._text[after_key] != ":":
            return False
        after_colon = self._skip_ws_from(after_key + 1)
        return self._starts_json_value(after_colon)

    def _looks_like_inline_quoted_continuation(self, start_quote_idx: int) -> bool:
        """Detect patterns like `["所谓"人圈", "代聊"模式", ...]` where `, "代聊"` continues the element."""
        if start_quote_idx + 1 >= self._n or self._text[start_quote_idx + 1] == '"':
            return False
        pos = start_quote_idx + 1
        while pos < self._n:
            ch = self._text[pos]
            if ch == "\\":
                pos += 2
                continue
            if ch == '"':
                after_q2 = self._skip_ws_from(pos + 1)
                if after_q2 >= self._n or self._text[after_q2] in ",]":
                    return False
                # Scan for the next unescaped quote; if it ends at `,` or `]`, segment had 3 quotes
                pos += 1
                while pos < self._n:
                    ch2 = self._text[pos]
                    if ch2 == "\\":
                        pos += 2
                        continue
                    if ch2 == '"':
                        after_q3 = self._skip_ws_from(pos + 1)
                        return after_q3 < self._n and self._text[after_q3] in ",]"
                    pos += 1
                return False
            pos += 1
        return False

    def _is_closing_quote(self, quote_pos: int, mode: str, inner_quotes: int) -> bool:
        next_pos = self._skip_ws_from(quote_pos + 1)
        if mode == "root":
            return next_pos >= self._n
        if next_pos >= self._n:
            return False
        next_ch = self._text[next_pos]

        if mode == "key":
            return next_ch == ":"

        if mode == "object_value":
            if next_ch == "}":
                return self._valid_after_container_close(next_pos)
            if next_ch == ",":
                after_comma = self._skip_ws_from(next_pos + 1)
                if after_comma < self._n and self._text[after_comma] == "}":
                    return self._valid_after_container_close(after_comma)
                return self._looks_like_object_key_entry(after_comma)
            return False

        if mode == "array_value":
            if next_ch == "]":
                return self._valid_after_container_close(next_pos)
            if next_ch == ",":
                after_comma = self._skip_ws_from(next_pos + 1)
                if after_comma < self._n and self._text[after_comma] == "]":
                    return self._valid_after_container_close(after_comma)
                if not self._starts_json_value(after_comma):
                    return False
                if inner_quotes % 2 == 1 and self._text[after_comma] == '"':
                    if self._looks_like_inline_quoted_continuation(after_comma):
                        return False
                return True
            return False

        return False

    def _decode_unicode_escape(self, pos: int) -> tuple[str, int]:
        hex_part = self._text[pos + 2 : pos + 6]
        if len(hex_part) == 4 and _HEX4_RE.fullmatch(hex_part):
            code = int(hex_part, 16)
            if 0xD800 <= code <= 0xDBFF and self._text[pos + 6 : pos + 8] == "\\u":
                low_hex = self._text[pos + 8 : pos + 12]
                if len(low_hex) == 4 and _HEX4_RE.fullmatch(low_hex):
                    low = int(low_hex, 16)
                    if 0xDC00 <= low <= 0xDFFF:
                        return json.loads(f'"{self._text[pos : pos + 12]}"'), 12
            return chr(code), 6
        return "\\u", 2

    def _parse_string(self, mode: str) -> str:
        if self._pos >= self._n or self._text[self._pos] != '"':
            raise _RepairParseError(f"Expected '\"' at position {self._pos}")
        self._pos += 1
        chars: list[str] = []
        inner_quotes = 0

        while self._pos < self._n:
            ch = self._text[self._pos]
            if ch == "\\":
                if self._pos + 1 >= self._n:
                    raise _RepairParseError("Unterminated escape sequence at end of string")
                nxt = self._text[self._pos + 1]
                if nxt in _SIMPLE_ESCAPES:
                    chars.append(_SIMPLE_ESCAPES[nxt])
                    self._pos += 2
                elif nxt == "u":
                    decoded, consumed = self._decode_unicode_escape(self._pos)
                    chars.append(decoded)
                    self._pos += consumed
                elif nxt == "'":
                    chars.append("'")
                    self._pos += 2
                else:
                    chars.append("\\")
                    chars.append(nxt)
                    self._pos += 2
                continue

            if ch == '"':
                if self._is_closing_quote(self._pos, mode, inner_quotes):
                    self._pos += 1
                    return "".join(chars)
                chars.append('"')
                inner_quotes += 1
                self._pos += 1
                continue

            chars.append(ch)
            self._pos += 1

        raise _RepairParseError("Unterminated string literal")

    def _parse_number(self) -> int | float:
        match = _JSON_NUMBER_RE.match(self._text, self._pos)
        if not match:
            raise _RepairParseError(f"Invalid number at position {self._pos}")
        raw_num = match.group(0)
        end_pos = match.end()
        if not self._is_word_boundary(end_pos):
            raise _RepairParseError(f"Unexpected character after number at position {end_pos}")
        self._pos = end_pos
        return json.loads(raw_num)

    def _parse_value(self, *, string_mode: str) -> Any:
        self._skip_ws()
        if self._pos >= self._n:
            raise _RepairParseError("Unexpected end of JSON input")
        ch = self._text[self._pos]
        if ch == "{":
            return self._parse_object()
        if ch == "[":
            return self._parse_array()
        if ch == '"':
            return self._parse_string(string_mode)
        if ch == "t" and self._text.startswith("true", self._pos) and self._is_word_boundary(self._pos + 4):
            self._pos += 4
            return True
        if ch == "f" and self._text.startswith("false", self._pos) and self._is_word_boundary(self._pos + 5):
            self._pos += 5
            return False
        if ch == "n" and self._text.startswith("null", self._pos) and self._is_word_boundary(self._pos + 4):
            self._pos += 4
            return None
        if ch == "-" or ch.isdigit():
            return self._parse_number()
        raise _RepairParseError(f"Unexpected character {ch!r} at position {self._pos}")

    def _parse_object(self) -> dict[str, Any]:
        self._pos += 1  # consume '{'
        self._stack.append("object")
        obj: dict[str, Any] = {}
        try:
            self._skip_ws()
            if self._pos < self._n and self._text[self._pos] == "}":
                self._pos += 1
                return obj
            while self._pos < self._n:
                self._skip_ws()
                if self._pos < self._n and self._text[self._pos] == "}":
                    self._pos += 1
                    return obj
                key = self._parse_string("key")
                self._skip_ws()
                if self._pos >= self._n or self._text[self._pos] != ":":
                    raise _RepairParseError(
                        f"Expected ':' after key {key!r} at position {self._pos}"
                    )
                self._pos += 1
                val = self._parse_value(string_mode="object_value")
                obj[key] = val
                self._skip_ws()
                if self._pos < self._n and self._text[self._pos] == ",":
                    self._pos += 1
                    continue
                if self._pos < self._n and self._text[self._pos] == "}":
                    self._pos += 1
                    return obj
                raise _RepairParseError(f"Expected ',' or '}}' at position {self._pos}")
            raise _RepairParseError("Unterminated JSON object")
        finally:
            self._stack.pop()

    def _parse_array(self) -> list[Any]:
        self._pos += 1  # consume '['
        self._stack.append("array")
        arr: list[Any] = []
        try:
            self._skip_ws()
            if self._pos < self._n and self._text[self._pos] == "]":
                self._pos += 1
                return arr
            while self._pos < self._n:
                self._skip_ws()
                if self._pos < self._n and self._text[self._pos] == "]":
                    self._pos += 1
                    return arr
                val = self._parse_value(string_mode="array_value")
                arr.append(val)
                self._skip_ws()
                if self._pos < self._n and self._text[self._pos] == ",":
                    self._pos += 1
                    continue
                if self._pos < self._n and self._text[self._pos] == "]":
                    self._pos += 1
                    return arr
                raise _RepairParseError(f"Expected ',' or ']' at position {self._pos}")
            raise _RepairParseError("Unterminated JSON array")
        finally:
            self._stack.pop()


def repair_json_text(
    raw_text: str,
    *,
    expected_keys: AbstractSet[str] | None = None,
) -> str:
    """Repair common LLM JSON glitches locally and return a valid RFC 8259 JSON string.

    Handles unescaped ASCII double quotes inside string values, raw newlines/tabs,
    invalid backslash escapes, trailing commas, and surrounding prose/code fences.
    Raises ``ValueError`` if the input cannot be repaired into valid JSON.
    """
    candidates = _extract_json_candidates(raw_text)
    if not candidates:
        raise ValueError("Cannot repair empty JSON text")

    for candidate in candidates:
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    key_passes: list[AbstractSet[str] | None] = (
        [expected_keys, None] if expected_keys else [None]
    )
    last_err: Exception | None = None
    for candidate in candidates:
        for keys in key_passes:
            try:
                parsed = _JSONRepairParser(candidate, expected_keys=keys).parse()
                return json.dumps(parsed, ensure_ascii=False)
            except _RepairParseError as exc:
                last_err = exc

    raise ValueError(f"Failed to repair malformed JSON: {last_err}") from last_err


def _extract_schema_keys(response_schema: type[BaseModel]) -> frozenset[str] | None:
    """Collect expected object property names from a Pydantic model schema, or None if open-ended."""
    schema = response_schema.model_json_schema()
    keys: set[str] = set()
    has_open_object = False

    def _walk(node: Any) -> None:
        nonlocal has_open_object
        if isinstance(node, list):
            for item in node:
                _walk(item)
            return
        if not isinstance(node, dict):
            return
        addl = node.get("additionalProperties")
        if addl is True or isinstance(addl, dict):
            has_open_object = True
        props = node.get("properties")
        if isinstance(props, dict):
            keys.update(props.keys())
            for prop_schema in props.values():
                _walk(prop_schema)
        for sub_key in ("$defs", "definitions"):
            defs = node.get(sub_key)
            if isinstance(defs, dict):
                for def_schema in defs.values():
                    _walk(def_schema)
        for sub_key in ("items", "anyOf", "oneOf", "allOf"):
            if sub_key in node:
                _walk(node[sub_key])

    _walk(schema)
    if has_open_object or not keys:
        return None
    return frozenset(keys)


def _is_json_syntax_validation_error(exc: ValidationError) -> bool:
    return any(err.get("type") == "json_invalid" for err in exc.errors())


def _validate_structured_json(
    raw_text: str | None,
    response_schema: type[T],
) -> tuple[T | None, str]:
    """Validate raw LLM text against ``response_schema`` with local JSON syntax repair."""
    cleaned_text = strip_json_fences(raw_text) if isinstance(raw_text, str) else ""
    if not cleaned_text:
        return None, "Response text was empty; expected a valid JSON object."

    try:
        return response_schema.model_validate_json(cleaned_text), ""
    except ValidationError as exc:
        if _is_json_syntax_validation_error(exc):
            expected_keys = _extract_schema_keys(response_schema)
            try:
                repaired = repair_json_text(cleaned_text, expected_keys=expected_keys)
            except ValueError:
                repaired = None
            if repaired is not None:
                try:
                    return response_schema.model_validate_json(repaired), ""
                except ValidationError as repaired_exc:
                    return None, _format_validation_error_summary(repaired_exc)
        return None, _format_validation_error_summary(exc)


def extract_usage_tokens(response: Any) -> tuple[int, int]:
    """Safely extract ``(input_tokens, output_tokens)`` from a Gemini response."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0
    prompt_tokens = int(getattr(meta, "prompt_token_count", 0) or 0)
    candidates_tokens = int(getattr(meta, "candidates_token_count", 0) or 0)
    thoughts_tokens = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return max(0, prompt_tokens), max(0, candidates_tokens + thoughts_tokens)


def extract_openai_usage_tokens(response: Any) -> tuple[int, int]:
    """Safely extract ``(input_tokens, output_tokens)`` from an OpenAI/OpenRouter response.

    Note: ``completion_tokens`` already includes any reasoning tokens reported in
    ``completion_tokens_details.reasoning_tokens``.
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    return max(0, prompt_tokens), max(0, completion_tokens)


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


def _is_retryable_status_code(status_code: int | None) -> bool:
    if not isinstance(status_code, int):
        return False
    return status_code in _RETRYABLE_STATUS_CODES or status_code >= 500


def _extract_error_retry_after(exc: Any) -> float | None:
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


def _build_repair_prompt(error_summary: str) -> str:
    return (
        "Your previous JSON response failed strict schema validation:\n"
        f"{error_summary}\n\n"
        "Fix ALL validation errors above and return ONLY a single valid JSON object "
        "matching the required schema (ensure numeric scores obey their exact bounds "
        "and 0.5-point increments where required, all required text fields are non-empty, "
        'and any quotation marks inside Chinese text use “” or 「」 rather than unescaped ASCII ").'
    )


def _append_repair_instruction(
    base_contents: str | Sequence[types.Part | MediaPart | str],
    repair_message: str,
) -> list[types.Part | MediaPart | str]:
    if isinstance(base_contents, str):
        return [base_contents, repair_message]
    items: list[types.Part | MediaPart | str] = list(base_contents)
    if any(isinstance(item, types.Part) for item in items):
        items.append(types.Part.from_text(text=repair_message))
    else:
        items.append(repair_message)
    return items


def _to_gemini_contents(
    contents: str | Sequence[types.Part | MediaPart | str],
) -> str | list[types.Part | str]:
    if isinstance(contents, str):
        return contents
    converted: list[types.Part | str] = []
    for item in contents:
        if isinstance(item, MediaPart):
            converted.append(types.Part.from_bytes(data=item.data, mime_type=item.mime_type))
        else:
            converted.append(item)
    return converted


def _is_always_on_thinking_model(model: str) -> bool:
    """Return True for models whose thinking is always-on and must never be disabled."""
    normalized = model.strip().lower().split(":", 1)[0]
    return normalized in {
        "anthropic/claude-sonnet-5.6",
        "claude-sonnet-5-6",
        "claude-sonnet-5.6",
    }


def _sanitize_reasoning_effort(model: str, reasoning_effort: str | None) -> str | None:
    """Normalize reasoning effort while preventing thinking disablement on always-on models."""
    if reasoning_effort is None:
        return None
    cleaned = reasoning_effort.strip().lower()
    if not cleaned:
        return None
    if _is_always_on_thinking_model(model) and cleaned in _DISABLING_REASONING_VALUES:
        return None
    return cleaned


def _normalize_strict_json_schema(node: Any) -> Any:
    """Convert a Pydantic JSON schema into OpenAI/OpenRouter strict-mode compliant schema."""
    if isinstance(node, list):
        return [_normalize_strict_json_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        return {"$ref": node["$ref"]}

    out: dict[str, Any] = {}
    for key, val in node.items():
        if key == "default":
            continue
        if key == "$defs" and isinstance(val, dict):
            out["$defs"] = {
                def_name: _normalize_strict_json_schema(def_schema)
                for def_name, def_schema in val.items()
            }
        elif key == "properties" and isinstance(val, dict):
            out["properties"] = {
                prop_name: _normalize_strict_json_schema(prop_schema)
                for prop_name, prop_schema in val.items()
            }
        elif key in {"items", "additionalProperties"} and isinstance(val, dict):
            out[key] = _normalize_strict_json_schema(val)
        elif key in {"anyOf", "oneOf", "allOf"} and isinstance(val, list):
            out[key] = [_normalize_strict_json_schema(sub) for sub in val]
        else:
            out[key] = val

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())
        out["additionalProperties"] = False

    return out


def _build_openai_response_format(response_schema: type[BaseModel]) -> dict[str, Any]:
    strict_schema = _normalize_strict_json_schema(response_schema.model_json_schema())
    return {
        "type": "json_schema",
        "json_schema": {
            "name": response_schema.__name__,
            "strict": True,
            "schema": strict_schema,
        },
    }


def _build_openai_messages(
    contents: str | Sequence[types.Part | MediaPart | str],
    *,
    system_instruction: str | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_instruction:
        messages.append({"role": "system", "content": system_instruction})

    if isinstance(contents, str):
        messages.append({"role": "user", "content": contents})
        return messages

    blocks: list[dict[str, Any]] = []
    has_media = False
    for item in contents:
        if isinstance(item, str):
            blocks.append({"type": "text", "text": item})
        elif isinstance(item, MediaPart):
            has_media = True
            blocks.append(_media_bytes_to_openai_block(item.data, item.mime_type))
        elif isinstance(item, types.Part):
            inline = getattr(item, "inline_data", None)
            text = getattr(item, "text", None)
            if inline is not None and inline.data is not None:
                has_media = True
                mime = str(inline.mime_type or "application/octet-stream")
                blocks.append(_media_bytes_to_openai_block(bytes(inline.data), mime))
            elif text is not None:
                blocks.append({"type": "text", "text": str(text)})
        else:
            blocks.append({"type": "text", "text": str(item)})

    if not has_media:
        combined = "\n\n".join(b["text"] for b in blocks if b.get("type") == "text")
        messages.append({"role": "user", "content": combined})
    else:
        messages.append({"role": "user", "content": blocks})
    return messages


def _media_bytes_to_openai_block(data: bytes, mime_type: str) -> dict[str, Any]:
    b64 = base64.b64encode(data).decode("ascii")
    if mime_type.startswith("image/"):
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
        }
    if mime_type == "application/pdf":
        return {
            "type": "file",
            "file": {
                "filename": "article.pdf",
                "file_data": f"data:application/pdf;base64,{b64}",
            },
        }
    raise ValueError(f"Unsupported multimodal attachment mime_type for OpenRouter: {mime_type!r}")


def _extract_openai_text(response: Any) -> str | None:
    choices = getattr(response, "choices", None) or []
    if not choices:
        return None
    message = getattr(choices[0], "message", None)
    if message is None:
        return None
    content = getattr(message, "content", None)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                if item.get("type") in {None, "text"} and item.get("text"):
                    parts.append(str(item["text"]))
            else:
                text_val = getattr(item, "text", None)
                if text_val:
                    parts.append(str(text_val))
        return "\n".join(parts)
    return None


def _error_text_lower(exc: openai.APIStatusError) -> str:
    body = getattr(exc, "body", None)
    return f"{exc} {body}".lower()


class _BackoffMixin:
    """Shared exponential backoff + jitter helper."""

    _max_attempts: int
    _base_backoff: float
    _max_backoff: float
    _max_schema_repairs: int
    _sleep_fn: Callable[[float], None]
    _jitter_fn: Callable[[float, float], float]

    def _init_retry_params(
        self,
        *,
        max_attempts: int,
        base_backoff: float,
        max_backoff: float,
        max_schema_repairs: int,
        sleep_fn: Callable[[float], None],
        jitter_fn: Callable[[float, float], float],
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        if max_schema_repairs < 0:
            raise ValueError("max_schema_repairs must be >= 0")
        self._max_attempts = max_attempts
        self._base_backoff = base_backoff
        self._max_backoff = max_backoff
        self._max_schema_repairs = max_schema_repairs
        self._sleep_fn = sleep_fn
        self._jitter_fn = jitter_fn

    def _compute_backoff(self, attempt: int, retry_after: float | None = None) -> float:
        base = min(self._max_backoff, self._base_backoff * (2 ** (attempt - 1)))
        jittered = max(0.0, self._jitter_fn(base * 0.75, base * 1.25))
        if retry_after is not None:
            return max(retry_after, jittered)
        return jittered


class GeminiClient(_BackoffMixin):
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
        self._init_retry_params(
            max_attempts=max_attempts,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            max_schema_repairs=max_schema_repairs,
            sleep_fn=sleep_fn,
            jitter_fn=jitter_fn,
        )

        if sdk_client is not None:
            self._sdk_client = sdk_client
        else:
            cleaned_key = (api_key or "").strip()
            if not cleaned_key:
                raise ValueError("api_key is required when sdk_client is not provided")
            self._sdk_client = genai.Client(api_key=cleaned_key)

    def __repr__(self) -> str:
        return (
            f"GeminiClient(max_attempts={self._max_attempts}, "
            f"max_schema_repairs={self._max_schema_repairs})"
        )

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
        contents: str | Sequence[types.Part | MediaPart | str],
        response_schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMCallResult[T]:
        """Execute a structured JSON Gemini call with retries and Pydantic schema repair."""
        _ = reasoning_effort  # OpenRouter-only tuning parameter; ignored by Gemini path
        gen_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=system_instruction,
            temperature=temperature,
        )

        total_input_tokens = 0
        total_output_tokens = 0
        total_attempts = 0
        request_contents: Any = _to_gemini_contents(contents)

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
            parsed, last_error_summary = _validate_structured_json(raw_text, response_schema)
            if parsed is not None:
                return LLMCallResult(
                    parsed=parsed,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    attempts=total_attempts,
                    repair_attempts=repair_idx,
                )

            if repair_idx < self._max_schema_repairs:
                repair_prompt = _build_repair_prompt(last_error_summary)
                request_contents = _to_gemini_contents(
                    _append_repair_instruction(contents, repair_prompt)
                )

        excerpt = (last_raw_text or "")[:400]
        raise SchemaValidationError(
            f"Schema validation failed after {self._max_schema_repairs} repair attempt(s): "
            f"{last_error_summary} | raw={excerpt!r}",
            raw_response=last_raw_text,
            validation_errors=last_error_summary,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )


class _OpenAICompatibleClient(_BackoffMixin):
    """Shared real-time OpenAI-compatible Chat Completions structured client."""

    _provider_label: str = "OpenAI-compatible"
    _use_top_level_reasoning_effort: bool = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str,
        sdk_client: Any | None = None,
        max_attempts: int = 5,
        base_backoff: float = 2.0,
        max_backoff: float = 60.0,
        max_schema_repairs: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        self._init_retry_params(
            max_attempts=max_attempts,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            max_schema_repairs=max_schema_repairs,
            sleep_fn=sleep_fn,
            jitter_fn=jitter_fn,
        )
        self._base_url = base_url.strip().rstrip("/")

        if sdk_client is not None:
            self._sdk_client = sdk_client
        else:
            cleaned_key = (api_key or "").strip()
            if not cleaned_key:
                raise ValueError("api_key is required when sdk_client is not provided")
            sdk_kwargs: dict[str, Any] = {
                "api_key": cleaned_key,
                "base_url": self._base_url,
                # Disable SDK internal retries so our 429/5xx backoff & Retry-After loop is authoritative.
                "max_retries": 0,
            }
            if default_headers:
                sdk_kwargs["default_headers"] = dict(default_headers)
            self._sdk_client = openai.OpenAI(**sdk_kwargs)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(base_url={self._base_url!r}, "
            f"max_attempts={self._max_attempts}, "
            f"max_schema_repairs={self._max_schema_repairs})"
        )

    def _call_with_retries(
        self,
        *,
        request_kwargs: dict[str, Any],
        spent_input_tokens: int,
        spent_output_tokens: int,
    ) -> tuple[Any, int]:
        kwargs = dict(request_kwargs)
        if "extra_body" in kwargs and isinstance(kwargs["extra_body"], dict):
            kwargs["extra_body"] = dict(kwargs["extra_body"])

        dropped_reasoning = False
        downgraded_json_schema = False
        total_calls = 0
        retry_attempt = 0

        while True:
            total_calls += 1
            try:
                response = self._sdk_client.chat.completions.create(**kwargs)
                return response, total_calls
            except openai.APIStatusError as exc:
                code = getattr(exc, "status_code", None)
                err_lower = _error_text_lower(exc)

                # Graceful parameter fallbacks on HTTP 400 without disabling thinking
                if code == 400:
                    has_top_reasoning = "reasoning_effort" in kwargs
                    extra = kwargs.get("extra_body")
                    has_extra_reasoning = isinstance(extra, dict) and "reasoning" in extra
                    if (
                        not dropped_reasoning
                        and (has_top_reasoning or has_extra_reasoning)
                        and ("reasoning" in err_lower or "effort" in err_lower)
                    ):
                        dropped_reasoning = True
                        kwargs.pop("reasoning_effort", None)
                        if has_extra_reasoning and isinstance(extra, dict):
                            updated_extra = {k: v for k, v in extra.items() if k != "reasoning"}
                            if updated_extra:
                                kwargs["extra_body"] = updated_extra
                            else:
                                kwargs.pop("extra_body", None)
                        continue

                    rf = kwargs.get("response_format")
                    if (
                        not downgraded_json_schema
                        and isinstance(rf, dict)
                        and rf.get("type") == "json_schema"
                        and (
                            "json_schema" in err_lower
                            or "response_format" in err_lower
                            or "structured" in err_lower
                        )
                    ):
                        downgraded_json_schema = True
                        kwargs["response_format"] = {"type": "json_object"}
                        continue

                retryable = _is_retryable_status_code(code)
                retry_attempt += 1
                if not retryable or retry_attempt >= self._max_attempts:
                    raise LLMAPIError(
                        f"{self._provider_label} API error (HTTP {code}): {exc}",
                        status_code=code if isinstance(code, int) else None,
                        retryable=retryable,
                        input_tokens=spent_input_tokens,
                        output_tokens=spent_output_tokens,
                    ) from exc
                retry_after = _extract_error_retry_after(exc)
                delay = self._compute_backoff(retry_attempt, retry_after=retry_after)
                self._sleep_fn(delay)
            except _OPENAI_TRANSIENT_ERRORS as exc:
                retry_attempt += 1
                if retry_attempt >= self._max_attempts:
                    raise LLMAPIError(
                        f"Transient {self._provider_label} network/timeout error after "
                        f"{retry_attempt} attempt(s): {exc}",
                        status_code=None,
                        retryable=True,
                        input_tokens=spent_input_tokens,
                        output_tokens=spent_output_tokens,
                    ) from exc
                delay = self._compute_backoff(retry_attempt)
                self._sleep_fn(delay)

    def generate_structured(
        self,
        *,
        model: str,
        contents: str | Sequence[types.Part | MediaPart | str],
        response_schema: type[T],
        system_instruction: str | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
    ) -> LLMCallResult[T]:
        """Execute a real-time structured JSON call with retries and schema repair."""
        response_format = _build_openai_response_format(response_schema)
        always_on_thinking = _is_always_on_thinking_model(model)
        safe_effort = _sanitize_reasoning_effort(model, reasoning_effort)

        base_kwargs: dict[str, Any] = {
            "model": model,
            "response_format": response_format,
        }
        # Anthropic 5.x always-on adaptive thinking deprecates/rejects temperature
        if temperature is not None and not always_on_thinking:
            base_kwargs["temperature"] = temperature
        if safe_effort is not None:
            if self._use_top_level_reasoning_effort:
                base_kwargs["reasoning_effort"] = safe_effort
            else:
                base_kwargs["extra_body"] = {"reasoning": {"effort": safe_effort}}

        total_input_tokens = 0
        total_output_tokens = 0
        total_attempts = 0
        current_contents: str | Sequence[types.Part | MediaPart | str] = contents

        last_raw_text: str | None = None
        last_error_summary = ""

        for repair_idx in range(self._max_schema_repairs + 1):
            request_kwargs = dict(base_kwargs)
            request_kwargs["messages"] = _build_openai_messages(
                current_contents,
                system_instruction=system_instruction,
            )
            response, attempts = self._call_with_retries(
                request_kwargs=request_kwargs,
                spent_input_tokens=total_input_tokens,
                spent_output_tokens=total_output_tokens,
            )
            total_attempts += attempts
            in_tok, out_tok = extract_openai_usage_tokens(response)
            total_input_tokens += in_tok
            total_output_tokens += out_tok

            raw_text = _extract_openai_text(response)
            last_raw_text = raw_text
            parsed, last_error_summary = _validate_structured_json(raw_text, response_schema)
            if parsed is not None:
                return LLMCallResult(
                    parsed=parsed,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    attempts=total_attempts,
                    repair_attempts=repair_idx,
                )

            if repair_idx < self._max_schema_repairs:
                repair_prompt = _build_repair_prompt(last_error_summary)
                current_contents = _append_repair_instruction(contents, repair_prompt)

        excerpt = (last_raw_text or "")[:400]
        raise SchemaValidationError(
            f"Schema validation failed after {self._max_schema_repairs} repair attempt(s): "
            f"{last_error_summary} | raw={excerpt!r}",
            raw_response=last_raw_text,
            validation_errors=last_error_summary,
            input_tokens=total_input_tokens,
            output_tokens=total_output_tokens,
        )


class OpenRouterClient(_OpenAICompatibleClient):
    """Real-time structured-output OpenRouter client via the official ``openai`` SDK.

    Uses real-time ``chat.completions.create`` calls only (no Batch API).
    """

    _provider_label = "OpenRouter"
    _use_top_level_reasoning_effort = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_OPENROUTER_BASE_URL,
        sdk_client: Any | None = None,
        max_attempts: int = 5,
        base_backoff: float = 2.0,
        max_backoff: float = 60.0,
        max_schema_repairs: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        headers = {"X-Title": "Economist Curator"}
        if default_headers:
            headers.update(default_headers)
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            sdk_client=sdk_client,
            max_attempts=max_attempts,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            max_schema_repairs=max_schema_repairs,
            sleep_fn=sleep_fn,
            jitter_fn=jitter_fn,
            default_headers=headers,
        )


class AiHubMixClient(_OpenAICompatibleClient):
    """Real-time structured-output AiHubMix client via the official ``openai`` SDK.

    Uses ``https://aihubmix.com/v1``, unprefixed model IDs (e.g. ``gpt-6-luna``,
    ``claude-sonnet-5-6``), and top-level ``reasoning_effort`` for Claude Sonnet 5.6.
    """

    _provider_label = "AiHubMix"
    _use_top_level_reasoning_effort = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = DEFAULT_AIHUBMIX_BASE_URL,
        sdk_client: Any | None = None,
        max_attempts: int = 5,
        base_backoff: float = 2.0,
        max_backoff: float = 60.0,
        max_schema_repairs: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
        jitter_fn: Callable[[float, float], float] = random.uniform,
        default_headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url,
            sdk_client=sdk_client,
            max_attempts=max_attempts,
            base_backoff=base_backoff,
            max_backoff=max_backoff,
            max_schema_repairs=max_schema_repairs,
            sleep_fn=sleep_fn,
            jitter_fn=jitter_fn,
            default_headers=default_headers,
        )


def create_llm_client(config: AppConfig) -> LLMClient:
    """Instantiate the configured LLM backend client (AiHubMix, OpenRouter, or Google)."""
    provider = config.models.provider
    if provider == "aihubmix":
        api_key = config.require_api_key("aihubmix")
        return AiHubMixClient(
            api_key=api_key,
            base_url=config.models.aihubmix_base_url,
        )
    if provider == "openrouter":
        api_key = config.require_api_key("openrouter")
        return OpenRouterClient(
            api_key=api_key,
            base_url=config.models.openrouter_base_url,
        )
    if provider == "google":
        api_key = config.require_api_key("google")
        return GeminiClient(api_key=api_key)
    raise ValueError(f"Unsupported LLM provider: {provider!r}")
