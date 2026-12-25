"""Unit tests for config.toml, .env, provider defaults, and API key loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from economist_curator.config import (
    AppConfig,
    ConfigError,
    load_config,
    parse_dotenv,
)


class TestConfigSearchOrderAndDefaults:
    def test_builtin_defaults_when_no_config_file_exists(self, tmp_path: Path) -> None:
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "missing_user_config.toml",
            environ={},
        )

        assert cfg.config_source is None
        assert cfg.paths.inbox_dir == Path("~/Desktop/Economists_inbox").expanduser()
        assert cfg.paths.output_dir == Path("~/Desktop/The-Economist").expanduser()
        assert cfg.models.provider == "aihubmix"
        assert cfg.models.stage1 == "gpt-6-luna"
        assert cfg.models.stage2 == "claude-sonnet-5-6"
        assert cfg.models.aihubmix_base_url == "https://aihubmix.com/v1"
        assert cfg.models.openrouter_base_url == "https://openrouter.ai/api/v1"
        assert cfg.models.aihubmix.base_url == "https://aihubmix.com/v1"
        assert cfg.models.aihubmix.stage1 == "gpt-6-luna"
        assert cfg.models.aihubmix.stage2 == "claude-sonnet-5-6"
        assert cfg.models.openrouter.base_url == "https://openrouter.ai/api/v1"
        assert cfg.models.openrouter.stage1 == "openai/gpt-6-luna"
        assert cfg.models.openrouter.stage2 == "anthropic/claude-sonnet-5.6"
        assert cfg.models.stage2_reasoning_effort == "low"
        assert cfg.judging.stage1_cutoff == 8.0
        assert cfg.judging.stage1_max_pass_rate == 0.35
        assert cfg.judging.stage1_max_candidates is None
        assert cfg.judging.threshold == 9.0
        assert cfg.judging.concurrency == 3
        assert cfg.judging.temperature == 0.2
        assert cfg.judging.max_pdf_mb == 15.0
        assert cfg.judging.stage2_image_dpi == 158
        assert cfg.judging.stage1_prompt_file == ""
        assert cfg.judging.stage2_prompt_file == ""
        assert cfg.sections.exclude == [
            "The world this week",
            "Letters",
            "Economic & financial indicators",
            "Crossword",
        ]
        assert cfg.aihubmix_api_key is None
        assert cfg.openrouter_api_key is None
        assert cfg.gemini_api_key is None

    def test_repo_root_config_example_toml_supports_both_aihubmix_and_openrouter(
        self, tmp_path: Path
    ) -> None:
        repo_cfg = Path(__file__).resolve().parent.parent / "config.example.toml"
        assert repo_cfg.is_file()

        # Default (API_PROVIDER unset or aihubmix): uses AiHubMix unprefixed models
        cfg_default = load_config(
            config_path=repo_cfg,
            cwd=tmp_path,
            dotenv_path=tmp_path / ".env",
            environ={},
        )
        assert cfg_default.models.provider == "aihubmix"
        assert cfg_default.models.stage1 == "gpt-6-luna"
        assert cfg_default.models.stage2 == "claude-sonnet-5-6"
        assert cfg_default.models.aihubmix_base_url == "https://aihubmix.com/v1"
        assert cfg_default.models.openrouter_base_url == "https://openrouter.ai/api/v1"
        assert cfg_default.models.stage2_reasoning_effort == "low"
        assert cfg_default.judging.stage1_cutoff == 8.0
        assert cfg_default.judging.stage1_max_pass_rate == 0.35
        assert cfg_default.judging.stage2_image_dpi == 158

        # Switching API_PROVIDER=openrouter keeps existing OpenRouter URL & prefixed models
        cfg_or = load_config(
            config_path=repo_cfg,
            cwd=tmp_path,
            dotenv_path=tmp_path / ".env",
            environ={"API_PROVIDER": "openrouter"},
        )
        assert cfg_or.models.provider == "openrouter"
        assert cfg_or.models.stage1 == "openai/gpt-6-luna"
        assert cfg_or.models.stage2 == "anthropic/claude-sonnet-5.6"
        assert cfg_or.models.openrouter_base_url == "https://openrouter.ai/api/v1"

    def test_api_provider_switch_in_dotenv_and_env_precedence(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[models]\nprovider = "openrouter"\n'
            'stage1 = "openai/gpt-6-luna"\n'
            'stage2 = "anthropic/claude-sonnet-5.6"\n',
            encoding="utf-8",
        )
        env_file = tmp_path / ".env"
        env_file.write_text(
            "API_PROVIDER=aihubmix\n"
            "AIHUBMIX_API_KEY=ahm-dotenv-key\n"
            "OPENROUTER_API_KEY=or-dotenv-key\n",
            encoding="utf-8",
        )

        # .env API_PROVIDER=aihubmix switches provider AND replaces OpenRouter default models
        cfg_ahm = load_config(config_path=cfg_file, cwd=tmp_path, environ={})
        assert cfg_ahm.models.provider == "aihubmix"
        assert cfg_ahm.models.stage1 == "gpt-6-luna"
        assert cfg_ahm.models.stage2 == "claude-sonnet-5-6"
        assert cfg_ahm.require_api_key() == "ahm-dotenv-key"
        assert cfg_ahm.require_api_key("openrouter") == "or-dotenv-key"

        # Process env API_PROVIDER=openrouter overrides .env API_PROVIDER=aihubmix
        cfg_or = load_config(
            config_path=cfg_file,
            cwd=tmp_path,
            environ={"API_PROVIDER": "openrouter"},
        )
        assert cfg_or.models.provider == "openrouter"
        assert cfg_or.models.stage1 == "openai/gpt-6-luna"
        assert cfg_or.models.stage2 == "anthropic/claude-sonnet-5.6"
        assert cfg_or.require_api_key() == "or-dotenv-key"

        # Invalid API_PROVIDER raises ConfigError
        with pytest.raises(ConfigError, match="API_PROVIDER"):
            load_config(
                config_path=cfg_file,
                cwd=tmp_path,
                environ={"API_PROVIDER": "invalid-provider"},
            )

    def test_google_provider_defaults_models_when_unspecified(self, tmp_path: Path) -> None:
        google_toml = tmp_path / "google.toml"
        google_toml.write_text('[models]\nprovider = "google"\n', encoding="utf-8")
        cfg = load_config(config_path=google_toml, cwd=tmp_path, environ={})
        assert cfg.models.provider == "google"
        assert cfg.models.stage1 == "gemini-2.5-flash"
        assert cfg.models.stage2 == "gemini-2.5-pro"

        custom_google = tmp_path / "google_custom.toml"
        custom_google.write_text(
            '[models]\nprovider = "google"\nstage1 = "gemini-2.5-flash-lite"\n',
            encoding="utf-8",
        )
        cfg_custom = load_config(config_path=custom_google, cwd=tmp_path, environ={})
        assert cfg_custom.models.provider == "google"
        assert cfg_custom.models.stage1 == "gemini-2.5-flash-lite"
        assert cfg_custom.models.stage2 == "gemini-2.5-pro"

    def test_invalid_provider_raises_config_error(self, tmp_path: Path) -> None:
        bad_provider = tmp_path / "bad_provider.toml"
        bad_provider.write_text('[models]\nprovider = "unknown"\n', encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(config_path=bad_provider, cwd=tmp_path, environ={})

    def test_search_order_explicit_beats_cwd_beats_user_config(self, tmp_path: Path) -> None:
        user_cfg = tmp_path / "user.toml"
        user_cfg.write_text('[models]\nstage1 = "user-flash"\n', encoding="utf-8")

        cwd_dir = tmp_path / "project"
        cwd_dir.mkdir()
        cwd_cfg = cwd_dir / "config.toml"
        cwd_cfg.write_text('[models]\nstage1 = "cwd-flash"\n', encoding="utf-8")

        explicit_cfg = tmp_path / "explicit.toml"
        explicit_cfg.write_text('[models]\nstage1 = "explicit-flash"\n', encoding="utf-8")

        # 1. User config used when cwd has no config.toml
        empty_cwd = tmp_path / "empty"
        empty_cwd.mkdir()
        c_user = load_config(cwd=empty_cwd, user_config_path=user_cfg, environ={})
        assert c_user.config_source == user_cfg
        assert c_user.models.stage1 == "user-flash"
        assert c_user.models.stage2 == "claude-sonnet-5-6"  # partial override preserves defaults

        # 2. ./config.toml beats ~/.config/economist-curator/config.toml
        c_cwd = load_config(cwd=cwd_dir, user_config_path=user_cfg, environ={})
        assert c_cwd.config_source == cwd_cfg
        assert c_cwd.models.stage1 == "cwd-flash"

        # 3. --config beats ./config.toml
        c_explicit = load_config(
            config_path=explicit_cfg,
            cwd=cwd_dir,
            user_config_path=user_cfg,
            environ={},
        )
        assert c_explicit.config_source == explicit_cfg
        assert c_explicit.models.stage1 == "explicit-flash"

    def test_explicit_missing_config_raises_config_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_config(
                config_path=tmp_path / "does-not-exist.toml",
                cwd=tmp_path,
                user_config_path=tmp_path / "nope.toml",
                environ={},
            )

    def test_invalid_toml_syntax_raises_config_error(self, tmp_path: Path) -> None:
        bad_toml = tmp_path / "bad.toml"
        bad_toml.write_text("[models\nstage1 = 'unclosed", encoding="utf-8")

        with pytest.raises(ConfigError, match="Invalid TOML"):
            load_config(config_path=bad_toml, cwd=tmp_path, environ={})

    def test_unknown_config_key_raises_config_error(self, tmp_path: Path) -> None:
        typo_toml = tmp_path / "typo.toml"
        typo_toml.write_text("[judging]\nthreshhold = 9.0\n", encoding="utf-8")

        with pytest.raises(ConfigError):
            load_config(config_path=typo_toml, cwd=tmp_path, environ={})

    def test_api_key_in_config_toml_is_rejected(self, tmp_path: Path) -> None:
        leaked_gemini = tmp_path / "leaked_gemini.toml"
        leaked_gemini.write_text('gemini_api_key = "do-not-put-here"\n', encoding="utf-8")

        with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
            load_config(config_path=leaked_gemini, cwd=tmp_path, environ={})

        leaked_openrouter = tmp_path / "leaked_openrouter.toml"
        leaked_openrouter.write_text('openrouter_api_key = "sk-or-secret"\n', encoding="utf-8")

        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            load_config(config_path=leaked_openrouter, cwd=tmp_path, environ={})

        leaked_aihubmix = tmp_path / "leaked_aihubmix.toml"
        leaked_aihubmix.write_text('aihubmix_api_key = "sk-ahm-secret"\n', encoding="utf-8")

        with pytest.raises(ConfigError, match="AIHUBMIX_API_KEY"):
            load_config(config_path=leaked_aihubmix, cwd=tmp_path, environ={})

    def test_invalid_config_values_raise_config_error(self, tmp_path: Path) -> None:
        bad_vals = tmp_path / "bad_vals.toml"
        bad_vals.write_text("[judging]\nconcurrency = 0\n", encoding="utf-8")

        with pytest.raises(ConfigError):
            load_config(config_path=bad_vals, cwd=tmp_path, environ={})

    def test_tilde_paths_are_expanded(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[paths]\ninbox_dir = "~/custom_inbox"\noutput_dir = "~/custom_out"\n',
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file, cwd=tmp_path, environ={})
        assert cfg.paths.inbox_dir == Path("~/custom_inbox").expanduser()
        assert cfg.paths.output_dir == Path("~/custom_out").expanduser()
        assert "~" not in str(cfg.paths.inbox_dir)
        assert "~" not in str(cfg.paths.output_dir)


class TestSectionsFilter:
    def test_default_excludes_and_unknown_sections_included(self) -> None:
        cfg = AppConfig()
        assert cfg.sections.is_included("Leaders") is True
        assert cfg.sections.is_included("Finance & economics") is True
        assert cfg.sections.is_included("New Seasonal Section") is True
        assert cfg.sections.is_included("Letters") is False
        assert cfg.sections.is_included("letters") is False
        assert cfg.sections.is_included("The world this week") is False
        assert cfg.sections.is_included("Economic & financial indicators") is False
        assert cfg.sections.is_included("Crossword") is False

    def test_explicit_include_allowlist(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[sections]\ninclude = ["Leaders", "Briefing"]\nexclude = ["Letters"]\n',
            encoding="utf-8",
        )
        cfg = load_config(config_path=cfg_file, cwd=tmp_path, environ={})
        assert cfg.sections.is_included("Leaders") is True
        assert cfg.sections.is_included("Briefing") is True
        assert cfg.sections.is_included("Culture") is False
        assert cfg.sections.is_included("Letters") is False


class TestDotenvAndApiKey:
    def test_parse_dotenv_handles_comments_quotes_and_export(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            """
            # Leading comment
            GEMINI_API_KEY="secret-from-dotenv"
            export OTHER_VAR='single quoted # not a comment'
            PLAIN_VAR=abc123 # inline comment
            EMPTY_VAR=
            """,
            encoding="utf-8",
        )
        parsed = parse_dotenv(env_file)
        assert parsed["GEMINI_API_KEY"] == "secret-from-dotenv"
        assert parsed["OTHER_VAR"] == "single quoted # not a comment"
        assert parsed["PLAIN_VAR"] == "abc123"
        assert parsed["EMPTY_VAR"] == ""

    def test_env_var_takes_precedence_over_dotenv(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "AIHUBMIX_API_KEY=ahm-from-dotenv\n"
            "OPENROUTER_API_KEY=or-from-dotenv\n"
            "GEMINI_API_KEY=gem-from-dotenv\n",
            encoding="utf-8",
        )

        cfg_from_dotenv = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "none.toml",
            environ={},
        )
        assert cfg_from_dotenv.require_api_key() == "ahm-from-dotenv"
        assert cfg_from_dotenv.require_api_key("openrouter") == "or-from-dotenv"
        assert cfg_from_dotenv.require_api_key("google") == "gem-from-dotenv"

        cfg_from_env = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "none.toml",
            environ={
                "AIHUBMIX_API_KEY": "ahm-from-process-env",
                "OPENROUTER_API_KEY": "or-from-process-env",
                "GEMINI_API_KEY": "gem-from-process-env",
            },
        )
        assert cfg_from_env.require_api_key() == "ahm-from-process-env"
        assert cfg_from_env.require_api_key("openrouter") == "or-from-process-env"
        assert cfg_from_env.require_api_key("google") == "gem-from-process-env"

    def test_api_key_is_never_leaked_in_repr_str_or_dump(self, tmp_path: Path) -> None:
        gem_secret = "AIzaSySuperSecretKeyValue12345"
        or_secret = "sk-or-v1-SuperSecretOpenRouterKey98765"
        ahm_secret = "sk-ahm-SuperSecretAiHubMixKey54321"
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "none.toml",
            environ={
                "GEMINI_API_KEY": gem_secret,
                "OPENROUTER_API_KEY": or_secret,
                "AIHUBMIX_API_KEY": ahm_secret,
            },
        )
        for secret in (gem_secret, or_secret, ahm_secret):
            assert secret not in repr(cfg)
            assert secret not in str(cfg)
            assert secret not in cfg.model_dump_json()
        assert "gemini_api_key" not in cfg.model_dump()
        assert "openrouter_api_key" not in cfg.model_dump()
        assert "aihubmix_api_key" not in cfg.model_dump()

    def test_require_api_key_raises_when_missing(self, tmp_path: Path) -> None:
        cfg = load_config(
            cwd=tmp_path,
            user_config_path=tmp_path / "none.toml",
            environ={},
        )
        with pytest.raises(ConfigError, match="AIHUBMIX_API_KEY"):
            cfg.require_api_key()

        openrouter_cfg = cfg.with_overrides(provider="openrouter")
        with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
            openrouter_cfg.require_api_key()

        google_cfg = cfg.with_overrides(provider="google")
        with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
            google_cfg.require_api_key()


class TestOverridesAndSnapshot:
    def test_with_overrides_applies_and_validates(self, tmp_path: Path) -> None:
        cfg = AppConfig()
        updated = cfg.with_overrides(
            inbox_dir=tmp_path / "in",
            output_dir=tmp_path / "out",
            stage1_model="custom-flash",
            stage2_model="custom-pro",
            concurrency=5,
            threshold=8.5,
        )
        assert updated.paths.inbox_dir == tmp_path / "in"
        assert updated.paths.output_dir == tmp_path / "out"
        assert updated.models.stage1 == "custom-flash"
        assert updated.models.stage2 == "custom-pro"
        assert updated.judging.concurrency == 5
        assert updated.judging.threshold == 8.5

        snap = updated.to_config_snapshot()
        assert snap.provider == "aihubmix"
        assert snap.stage1_model == "custom-flash"
        assert snap.stage2_model == "custom-pro"
        assert snap.threshold == 8.5
        assert snap.stage1_cutoff == 8.0
        assert snap.stage1_max_pass_rate == 0.35

        custom_funnel = cfg.with_overrides(stage1_cutoff=8.5, stage1_max_pass_rate=0.0)
        assert custom_funnel.judging.stage1_cutoff == 8.5
        assert custom_funnel.judging.stage1_max_pass_rate == 0.0
        with pytest.raises(ConfigError):
            cfg.with_overrides(stage1_max_pass_rate=1.5)

        or_switched = cfg.with_overrides(provider="openrouter")
        assert or_switched.models.provider == "openrouter"
        assert or_switched.models.stage1 == "openai/gpt-6-luna"
        assert or_switched.models.stage2 == "anthropic/claude-sonnet-5.6"
        assert or_switched.to_config_snapshot().provider == "openrouter"

        google_switched = cfg.with_overrides(provider="google")
        assert google_switched.models.provider == "google"
        assert google_switched.models.stage1 == "gemini-2.5-flash"
        assert google_switched.models.stage2 == "gemini-2.5-pro"
        assert google_switched.to_config_snapshot().provider == "google"

        with pytest.raises(ConfigError):
            cfg.with_overrides(concurrency=0)

        with pytest.raises(ConfigError):
            cfg.with_overrides(threshold=10.5)
