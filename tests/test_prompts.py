"""Unit tests for prompt loading, bundled defaults, and user file overrides."""

from __future__ import annotations

from pathlib import Path

import pytest

from economist_curator.config import AppConfig, JudgingConfig
from economist_curator.judging.prompts import (
    PromptError,
    load_stage1_prompt,
    load_stage2_prompt,
)


class TestPromptLoader:
    def test_loads_bundled_stage1_prompt_with_high_recall_guidance(self) -> None:
        prompt = load_stage1_prompt()
        assert len(prompt) > 200
        # Must cover the four dimensions / categories
        assert "信息增量" in prompt
        assert "证据与论证" in prompt
        assert "长期价值" in prompt
        assert "阅读回报" in prompt
        assert "Culture" in prompt or "Obituary" in prompt
        assert "Science & technology" in prompt or "Finance & economics" in prompt
        # Must include anti-inflation calibration, 0.5-step guidance, key_gaps, and headline rules
        assert "0.5" in prompt
        assert "8.0" in prompt
        assert "key_gaps" in prompt
        assert "Standfirst" in prompt or "副标题" in prompt
        assert "地名" in prompt or "电头" in prompt

    def test_loads_bundled_stage2_prompt_with_rubric_gates_and_calibration(self) -> None:
        prompt = load_stage2_prompt()
        assert len(prompt) > 400
        # Exact Chinese rubric dimensions and max scores
        assert "信息增量" in prompt
        assert "证据与论证" in prompt
        assert "长期价值" in prompt
        assert "阅读回报" in prompt
        assert "0.5" in prompt
        assert "9.0" in prompt
        # Hard gates & mandatory weakness
        assert "standout_strength" in prompt or "最突出的长处" in prompt
        assert "main_weakness" in prompt or "最明显的短板" in prompt
        assert "worth_full_read" in prompt or "完整通读" in prompt
        # Anti-inflation calibration anchors
        assert "7.0" in prompt and "8.0" in prompt
        assert "8.5" in prompt
        assert "9.5" in prompt
        # Shared page disambiguation
        assert "multiple articles" in prompt.lower() or "多篇文章" in prompt

    def test_stage2_prompt_enforces_chinese_quotes_and_forbids_unescaped_ascii_quotes(
        self,
    ) -> None:
        prompt = load_stage2_prompt()
        assert "“”" in prompt
        assert "「」" in prompt
        assert "半角双引号" in prompt or '英文双引号' in prompt
        assert "未转义" in prompt
        assert "严禁" in prompt

    def test_loads_custom_override_prompt_files(self, tmp_path: Path) -> None:
        s1_file = tmp_path / "custom_s1.md"
        s2_file = tmp_path / "custom_s2.md"
        s1_file.write_text("Custom Stage 1 instructions", encoding="utf-8")
        s2_file.write_text("Custom Stage 2 instructions", encoding="utf-8")

        cfg = AppConfig(
            judging=JudgingConfig(
                stage1_prompt_file=str(s1_file),
                stage2_prompt_file=str(s2_file),
            )
        )
        assert load_stage1_prompt(cfg) == "Custom Stage 1 instructions"
        assert load_stage2_prompt(cfg) == "Custom Stage 2 instructions"

    def test_resolves_relative_prompt_path_against_config_source(self, tmp_path: Path) -> None:
        prompts_dir = tmp_path / "prompts"
        prompts_dir.mkdir()
        (prompts_dir / "my_s2.md").write_text("Relative custom prompt", encoding="utf-8")

        cfg = AppConfig(judging=JudgingConfig(stage2_prompt_file="prompts/my_s2.md"))
        cfg.config_source = tmp_path / "config.toml"

        assert load_stage2_prompt(cfg) == "Relative custom prompt"

    def test_missing_or_empty_override_prompt_raises_prompt_error(self, tmp_path: Path) -> None:
        cfg_missing = AppConfig(
            judging=JudgingConfig(stage1_prompt_file=str(tmp_path / "missing.md"))
        )
        with pytest.raises(PromptError, match="not found"):
            load_stage1_prompt(cfg_missing)

        empty_file = tmp_path / "empty.md"
        empty_file.write_text("   \n  ", encoding="utf-8")
        cfg_empty = AppConfig(judging=JudgingConfig(stage2_prompt_file=str(empty_file)))
        with pytest.raises(PromptError, match="empty"):
            load_stage2_prompt(cfg_empty)
