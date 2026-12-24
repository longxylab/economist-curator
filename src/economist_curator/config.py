"""Configuration loading from config.toml, .env files, environment variables, and defaults."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
import os
from pathlib import Path
import tomllib
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from economist_curator.models import ConfigSnapshot

ProviderName = Literal["openrouter", "google"]
ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_STAGE1_MODELS: dict[str, str] = {
    "openrouter": "openai/gpt-6-luna",
    "google": "gemini-2.5-flash",
}
DEFAULT_STAGE2_MODELS: dict[str, str] = {
    "openrouter": "anthropic/claude-sonnet-5.6",
    "google": "gemini-2.5-pro",
}

DEFAULT_EXCLUDED_SECTIONS: tuple[str, ...] = (
    "The world this week",
    "Letters",
    "Economic & financial indicators",
    "Crossword",
)

_FORBIDDEN_TOML_TOP_LEVEL_KEYS = frozenset(
    {"config_source", "gemini_api_key", "openrouter_api_key"}
)


class ConfigError(Exception):
    """Raised when configuration loading, parsing, or validation fails."""


def _normalize_section(name: str) -> str:
    return " ".join(name.strip().lower().split())


def _reject_bool(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    return value


class PathsConfig(BaseModel):
    """Filesystem path settings for inbox PDFs and curator outputs."""

    model_config = ConfigDict(extra="forbid")

    inbox_dir: Path = Field(
        default_factory=lambda: Path("~/Desktop/Economists_inbox").expanduser()
    )
    output_dir: Path = Field(
        default_factory=lambda: Path("~/Desktop/The-Economist").expanduser()
    )

    @field_validator("inbox_dir", "output_dir", mode="after")
    @classmethod
    def _expand_user_path(cls, value: Path) -> Path:
        return value.expanduser()


class ModelsConfig(BaseModel):
    """Active LLM provider and model IDs for Stage 1 screening and Stage 2 judging."""

    model_config = ConfigDict(extra="forbid")

    provider: ProviderName = "openrouter"
    stage1: str = DEFAULT_STAGE1_MODELS["openrouter"]
    stage2: str = DEFAULT_STAGE2_MODELS["openrouter"]
    openrouter_base_url: str = DEFAULT_OPENROUTER_BASE_URL
    stage2_reasoning_effort: ReasoningEffort | None = "low"

    @field_validator("stage1", "stage2")
    @classmethod
    def _validate_model_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model ID must be a non-empty string")
        return cleaned

    @field_validator("openrouter_base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned or not (cleaned.startswith("https://") or cleaned.startswith("http://")):
            raise ValueError("openrouter_base_url must be a valid http(s) URL")
        return cleaned

    @model_validator(mode="after")
    def _apply_provider_model_defaults(self) -> ModelsConfig:
        if "stage1" not in self.model_fields_set:
            self.stage1 = DEFAULT_STAGE1_MODELS[self.provider]
        if "stage2" not in self.model_fields_set:
            self.stage2 = DEFAULT_STAGE2_MODELS[self.provider]
        return self


class JudgingConfig(BaseModel):
    """Thresholds, concurrency, sampling, and prompt settings for judging."""

    model_config = ConfigDict(extra="forbid")

    stage1_cutoff: float = Field(default=7.5, ge=0.0, le=10.0)
    threshold: float = Field(default=9.0, ge=0.0, le=10.0)
    concurrency: int = Field(default=3, ge=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_pdf_mb: float = Field(default=15.0, gt=0.0)
    stage2_image_dpi: int = Field(default=158, ge=72, le=300)
    stage1_prompt_file: str = ""
    stage2_prompt_file: str = ""

    @field_validator(
        "stage1_cutoff",
        "threshold",
        "concurrency",
        "temperature",
        "max_pdf_mb",
        "stage2_image_dpi",
        mode="before",
    )
    @classmethod
    def _no_bool_numbers(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("stage1_cutoff", "threshold", "temperature", "max_pdf_mb")
    @classmethod
    def _must_be_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Numeric config value must be finite")
        return value


class SectionsConfig(BaseModel):
    """Configurable editorial section allow/deny lists."""

    model_config = ConfigDict(extra="forbid")

    include: list[str] = Field(default_factory=list)
    exclude: list[str] = Field(default_factory=lambda: list(DEFAULT_EXCLUDED_SECTIONS))

    def is_included(self, section: str) -> bool:
        """Return True if an editorial section should be judged as candidate articles.

        Unknown editorial sections default to included unless an explicit
        ``include`` allowlist is configured.
        """
        normalized = _normalize_section(section)
        excluded = {_normalize_section(item) for item in self.exclude}
        if normalized in excluded:
            return False
        if self.include:
            included = {_normalize_section(item) for item in self.include}
            return normalized in included
        return True


class AppConfig(BaseModel):
    """Top-level Economist Curator configuration."""

    model_config = ConfigDict(extra="forbid")

    paths: PathsConfig = Field(default_factory=PathsConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    judging: JudgingConfig = Field(default_factory=JudgingConfig)
    sections: SectionsConfig = Field(default_factory=SectionsConfig)

    config_source: Path | None = Field(default=None, exclude=True)
    openrouter_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)
    gemini_api_key: SecretStr | None = Field(default=None, repr=False, exclude=True)

    def require_api_key(self, provider: ProviderName | None = None) -> str:
        """Return the configured API key for the active (or specified) provider."""
        target = provider or self.models.provider
        if target == "openrouter":
            secret = self.openrouter_api_key
            env_name = "OPENROUTER_API_KEY"
        elif target == "google":
            secret = self.gemini_api_key
            env_name = "GEMINI_API_KEY"
        else:  # pragma: no cover - guarded by Literal validation
            raise ConfigError(f"Unsupported LLM provider: {target!r}")

        if secret is None:
            raise ConfigError(
                f"{env_name} is not configured. Set the {env_name} environment "
                f"variable or add {env_name}=... to a local .env file."
            )
        value = secret.get_secret_value().strip()
        if not value:
            raise ConfigError(
                f"{env_name} is empty. Set a valid key in the environment or .env file."
            )
        return value

    def to_config_snapshot(self) -> ConfigSnapshot:
        """Build a ConfigSnapshot suitable for persisting in per-issue JSON."""
        return ConfigSnapshot(
            provider=self.models.provider,
            stage1_model=self.models.stage1,
            stage2_model=self.models.stage2,
            stage1_cutoff=self.judging.stage1_cutoff,
            threshold=self.judging.threshold,
        )

    def with_overrides(
        self,
        *,
        inbox_dir: Path | str | None = None,
        output_dir: Path | str | None = None,
        provider: str | None = None,
        stage1_model: str | None = None,
        stage2_model: str | None = None,
        concurrency: int | None = None,
        threshold: float | None = None,
        stage1_cutoff: float | None = None,
    ) -> AppConfig:
        """Return a new validated AppConfig with CLI flag overrides applied."""
        data = self.model_dump()
        if inbox_dir is not None:
            data["paths"]["inbox_dir"] = Path(inbox_dir)
        if output_dir is not None:
            data["paths"]["output_dir"] = Path(output_dir)
        if provider is not None:
            old_provider = self.models.provider
            data["models"]["provider"] = provider
            if provider != old_provider:
                if (
                    stage1_model is None
                    and self.models.stage1 == DEFAULT_STAGE1_MODELS.get(old_provider)
                ):
                    data["models"].pop("stage1", None)
                if (
                    stage2_model is None
                    and self.models.stage2 == DEFAULT_STAGE2_MODELS.get(old_provider)
                ):
                    data["models"].pop("stage2", None)
        if stage1_model is not None:
            data["models"]["stage1"] = stage1_model
        if stage2_model is not None:
            data["models"]["stage2"] = stage2_model
        if concurrency is not None:
            data["judging"]["concurrency"] = concurrency
        if threshold is not None:
            data["judging"]["threshold"] = threshold
        if stage1_cutoff is not None:
            data["judging"]["stage1_cutoff"] = stage1_cutoff

        try:
            updated = AppConfig.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(f"Invalid configuration override: {exc}") from exc

        updated.config_source = self.config_source
        updated.openrouter_api_key = self.openrouter_api_key
        updated.gemini_api_key = self.gemini_api_key
        return updated


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple .env file into a key-value dict without mutating os.environ."""
    result: dict[str, str] = {}
    if not path.is_file():
        return result

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") and len(line) > 7:
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue

        value = raw_value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        else:
            # Strip trailing inline comments for unquoted values (preceded by whitespace)
            comment_idx = value.find(" #")
            if comment_idx == -1:
                comment_idx = value.find("\t#")
            if comment_idx != -1:
                value = value[:comment_idx].rstrip()
        result[key] = value

    return result


def _resolve_env_key(
    env_var: str,
    *,
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolve an API key from environment variables first, then .env files."""
    env = os.environ if environ is None else environ
    env_key = env.get(env_var, "").strip()
    if env_key:
        return env_key

    for dotenv_file in dotenv_paths or ():
        parsed = parse_dotenv(dotenv_file)
        file_key = parsed.get(env_var, "").strip()
        if file_key:
            return file_key
    return None


def resolve_openrouter_api_key(
    *,
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolve OPENROUTER_API_KEY from environment variables first, then .env files."""
    return _resolve_env_key(
        "OPENROUTER_API_KEY",
        environ=environ,
        dotenv_paths=dotenv_paths,
    )


def resolve_gemini_api_key(
    *,
    environ: Mapping[str, str] | None = None,
    dotenv_paths: Sequence[Path] | None = None,
) -> str | None:
    """Resolve GEMINI_API_KEY from environment variables first, then .env files."""
    return _resolve_env_key(
        "GEMINI_API_KEY",
        environ=environ,
        dotenv_paths=dotenv_paths,
    )


def _default_user_config_path() -> Path:
    return Path.home() / ".config" / "economist-curator" / "config.toml"


def load_config(
    *,
    config_path: Path | str | None = None,
    cwd: Path | None = None,
    user_config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    dotenv_path: Path | str | None = None,
) -> AppConfig:
    """Load configuration following SPEC Section 7.1 search order.

    Search order:
        1. Explicit ``config_path`` (--config)
        2. ``./config.toml``
        3. ``~/.config/economist-curator/config.toml``
        4. Built-in defaults
    """
    resolved_cwd = (cwd or Path.cwd()).expanduser()
    resolved_user_cfg = (
        user_config_path.expanduser()
        if user_config_path is not None
        else _default_user_config_path()
    )

    selected_source: Path | None = None
    if config_path is not None:
        explicit_path = Path(config_path).expanduser()
        if not explicit_path.is_file():
            raise ConfigError(f"Config file not found: {explicit_path}")
        selected_source = explicit_path
    else:
        cwd_cfg = resolved_cwd / "config.toml"
        if cwd_cfg.is_file():
            selected_source = cwd_cfg
        elif resolved_user_cfg.is_file():
            selected_source = resolved_user_cfg

    raw_data: dict[str, Any] = {}
    if selected_source is not None:
        try:
            raw_text = selected_source.read_text(encoding="utf-8")
            raw_data = tomllib.loads(raw_text)
        except OSError as exc:
            raise ConfigError(f"Failed to read config file {selected_source}: {exc}") from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Invalid TOML in {selected_source}: {exc}") from exc

        forbidden = _FORBIDDEN_TOML_TOP_LEVEL_KEYS.intersection(raw_data.keys())
        if forbidden:
            joined = ", ".join(sorted(forbidden))
            raise ConfigError(
                f"Disallowed top-level key(s) in {selected_source}: {joined}. "
                "Store OPENROUTER_API_KEY and GEMINI_API_KEY in the environment or .env instead."
            )

    try:
        config = AppConfig.model_validate(raw_data)
    except ValidationError as exc:
        source_label = str(selected_source) if selected_source else "default config"
        raise ConfigError(f"Invalid configuration in {source_label}: {exc}") from exc

    dotenv_candidates: list[Path] = []
    if dotenv_path is not None:
        dotenv_candidates.append(Path(dotenv_path).expanduser())
    else:
        dotenv_candidates.append(resolved_cwd / ".env")
        if selected_source is not None and selected_source.parent != resolved_cwd:
            dotenv_candidates.append(selected_source.parent / ".env")

    openrouter_key = resolve_openrouter_api_key(
        environ=environ, dotenv_paths=dotenv_candidates
    )
    gemini_key = resolve_gemini_api_key(environ=environ, dotenv_paths=dotenv_candidates)
    config.config_source = selected_source
    config.openrouter_api_key = SecretStr(openrouter_key) if openrouter_key else None
    config.gemini_api_key = SecretStr(gemini_key) if gemini_key else None
    return config
