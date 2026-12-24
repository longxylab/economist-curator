"""Externalizable prompt template loading for Stage 1 and Stage 2 judging."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from economist_curator.config import AppConfig


class PromptError(Exception):
    """Raised when a bundled or user-configured prompt template cannot be loaded."""


def _resolve_override_path(override_path: str | Path, *, base_dir: Path | None) -> Path:
    candidate = Path(override_path).expanduser()
    if not candidate.is_absolute() and base_dir is not None:
        relative_to_cfg = base_dir / candidate
        if relative_to_cfg.is_file():
            return relative_to_cfg
    return candidate


def load_prompt(
    default_name: str,
    override_path: str | Path | None = None,
    *,
    base_dir: Path | None = None,
) -> str:
    """Load a prompt template from ``override_path`` if configured, else bundled assets."""
    override_str = str(override_path).strip() if override_path is not None else ""
    if override_str:
        resolved = _resolve_override_path(override_str, base_dir=base_dir)
        if not resolved.is_file():
            raise PromptError(f"Custom prompt file not found: {resolved}")
        try:
            text = resolved.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise PromptError(f"Failed to read custom prompt file '{resolved}': {exc}") from exc
        if not text:
            raise PromptError(f"Custom prompt file is empty: {resolved}")
        return text

    try:
        asset = resources.files("economist_curator.assets.prompts").joinpath(default_name)
        text = asset.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, ModuleNotFoundError, OSError) as exc:
        raise PromptError(f"Failed to load bundled prompt '{default_name}': {exc}") from exc

    if not text:
        raise PromptError(f"Bundled prompt '{default_name}' is empty")
    return text


def load_stage1_prompt(config: AppConfig | None = None) -> str:
    """Load the Stage 1 high-recall screening system prompt."""
    override = config.judging.stage1_prompt_file if config is not None else ""
    base_dir = (
        config.config_source.parent
        if config is not None and config.config_source is not None
        else None
    )
    return load_prompt("stage1.md", override_path=override, base_dir=base_dir)


def load_stage2_prompt(config: AppConfig | None = None) -> str:
    """Load the Stage 2 strict multimodal rubric judging system prompt."""
    override = config.judging.stage2_prompt_file if config is not None else ""
    base_dir = (
        config.config_source.parent
        if config is not None and config.config_source is not None
        else None
    )
    return load_prompt("stage2.md", override_path=override, base_dir=base_dir)
