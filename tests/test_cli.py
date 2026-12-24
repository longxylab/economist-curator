"""Unit tests for the economist-curator CLI parser, overrides, and dispatch."""

from __future__ import annotations

from pathlib import Path

import pytest

import economist_curator
from economist_curator import cli
from economist_curator.config import AppConfig


class TestCliParser:
    def test_run_command_parses_all_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "run",
                "/tmp/issue.pdf",
                "--output",
                "/tmp/out",
                "--config",
                "/tmp/custom.toml",
                "--force",
                "--dry-run",
                "--stage1-only",
                "--concurrency",
                "4",
                "--stage1-model",
                "gemini-2.5-flash",
                "--stage2-model",
                "gemini-2.5-pro",
            ]
        )
        assert args.command == "run"
        assert args.target == "/tmp/issue.pdf"
        assert args.output == Path("/tmp/out")
        assert args.config == Path("/tmp/custom.toml")
        assert args.force is True
        assert args.dry_run is True
        assert args.stage1_only is True
        assert args.concurrency == 4
        assert args.stage1_model == "gemini-2.5-flash"
        assert args.stage2_model == "gemini-2.5-pro"

    def test_run_command_defaults(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["run"])
        assert args.command == "run"
        assert args.target is None
        assert args.output is None
        assert args.config is None
        assert args.force is False
        assert args.dry_run is False
        assert args.stage1_only is False
        assert args.concurrency is None
        assert args.stage1_model is None
        assert args.stage2_model is None

    def test_global_config_flag_before_and_after_subcommand(self) -> None:
        parser = cli.build_parser()
        before = parser.parse_args(["--config", "/tmp/a.toml", "status"])
        after = parser.parse_args(["status", "--config", "/tmp/b.toml"])
        assert before.config == Path("/tmp/a.toml")
        assert after.config == Path("/tmp/b.toml")

    def test_rebuild_command_parses_all_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "rebuild",
                "--output",
                "/tmp/out",
                "--inbox",
                "/tmp/inbox",
                "--config",
                "/tmp/cfg.toml",
                "--threshold",
                "8.5",
                "--prune-unselected",
            ]
        )
        assert args.command == "rebuild"
        assert args.output == Path("/tmp/out")
        assert args.inbox == Path("/tmp/inbox")
        assert args.config == Path("/tmp/cfg.toml")
        assert args.threshold == 8.5
        assert args.prune_unselected is True

    def test_inspect_command_requires_target_and_parses_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "inspect",
                "2026-11-14",
                "--output",
                "/tmp/out",
                "--min-score",
                "8.0",
                "--all",
            ]
        )
        assert args.command == "inspect"
        assert args.target == "2026-11-14"
        assert args.output == Path("/tmp/out")
        assert args.min_score == 8.0
        assert args.show_all is True

        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args(["inspect"])
        assert exc_info.value.code == 2

    def test_status_command_parses_flags(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            ["status", "--inbox", "/tmp/in", "--output", "/tmp/out"]
        )
        assert args.command == "status"
        assert args.inbox == Path("/tmp/in")
        assert args.output == Path("/tmp/out")

    def test_missing_subcommand_exits_with_usage_error(self) -> None:
        parser = cli.build_parser()
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([])
        assert exc_info.value.code == 2

    def test_version_and_help_exit_zero(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exc_ver:
            cli.main(["--version"])
        assert exc_ver.value.code == 0
        assert economist_curator.__version__ in capsys.readouterr().out

        with pytest.raises(SystemExit) as exc_help:
            cli.main(["--help"])
        assert exc_help.value.code == 0
        help_out = capsys.readouterr().out
        for subcmd in ("run", "rebuild", "inspect", "status"):
            assert subcmd in help_out


class TestCliRuntimeConfigAndDispatch:
    def test_dispatch_passes_resolved_config_with_cli_overrides(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text(
            '[models]\nstage1 = "toml-flash"\nstage2 = "toml-pro"\n',
            encoding="utf-8",
        )
        captured: dict[str, object] = {}

        def fake_run(args: object, config: AppConfig) -> int:
            captured["args"] = args
            captured["config"] = config
            return 0

        monkeypatch.setattr(cli, "cmd_run", fake_run)
        exit_code = cli.main(
            [
                "run",
                "--config",
                str(cfg_file),
                "--output",
                str(tmp_path / "out"),
                "--concurrency",
                "6",
                "--stage2-model",
                "cli-pro",
            ]
        )
        assert exit_code == 0
        resolved = captured["config"]
        assert isinstance(resolved, AppConfig)
        assert resolved.paths.output_dir == tmp_path / "out"
        assert resolved.models.stage1 == "toml-flash"
        assert resolved.models.stage2 == "cli-pro"
        assert resolved.judging.concurrency == 6

    def test_missing_explicit_config_returns_error_exit_code(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        code = cli.main(["status", "--config", str(tmp_path / "missing.toml")])
        assert code == 1
        err = capsys.readouterr().err
        assert "not found" in err.lower()

    def test_invalid_cli_override_returns_error_exit_code(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code_conc = cli.main(
            ["run", "--config", str(cfg_file), "--concurrency", "0"]
        )
        assert code_conc == 1
        assert "concurrency" in capsys.readouterr().err.lower()

        code_thresh = cli.main(
            ["rebuild", "--config", str(cfg_file), "--threshold", "12.0"]
        )
        assert code_thresh == 1
        assert "threshold" in capsys.readouterr().err.lower()

    @pytest.mark.parametrize(
        "argv",
        [
            ["run"],
            ["rebuild"],
            ["inspect", "2026-11-14"],
            ["status"],
        ],
    )
    def test_stub_handlers_report_unimplemented_cleanly(
        self,
        tmp_path: Path,
        argv: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")
        code = cli.main([*argv, "--config", str(cfg_file)])
        assert code == 1
        err = capsys.readouterr().err
        assert "not yet implemented" in err.lower()

    def test_package_exposes_main_entrypoint(self) -> None:
        assert economist_curator.main is cli.main


class TestPhase2InspectAndDryRunCli:
    def test_inspect_pdf_prints_contents_page_map_and_articles(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from test_parser import _build_comprehensive_synthetic_issue

        pdf = _build_comprehensive_synthetic_issue(
            tmp_path / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(["inspect", str(pdf), "--config", str(cfg_file)])
        assert code == 0
        out = capsys.readouterr().out
        assert "2026-11-14" in out
        assert "Contents" in out
        assert "Surveying the surveys" in out
        assert "Billion-dollar baby" in out
        assert "Meet the hachikin" in out
        assert "24,26" in out or "[24, 26]" in out

        # With --all, excluded sections are listed too
        code_all = cli.main(["inspect", str(pdf), "--all", "--config", str(cfg_file)])
        assert code_all == 0
        out_all = capsys.readouterr().out
        assert "Letters" in out_all
        assert "Crossword" in out_all

    def test_inspect_corrupt_or_missing_pdf_returns_error(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        corrupt = tmp_path / "corrupt.pdf"
        corrupt.write_bytes(b"not a pdf")
        assert cli.main(["inspect", str(corrupt), "--config", str(cfg_file)]) == 1
        assert "error" in capsys.readouterr().err.lower()

        assert cli.main(["inspect", str(tmp_path / "nope.pdf"), "--config", str(cfg_file)]) == 1
        assert "not found" in capsys.readouterr().err.lower()

    def test_run_dry_run_on_inbox_directory_is_readonly_and_handles_corrupt_pdf(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from test_parser import _build_comprehensive_synthetic_issue

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output_should_not_be_created"
        _build_comprehensive_synthetic_issue(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            contents_start=5,
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(
            [
                "run",
                str(inbox),
                "--dry-run",
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        assert not out_dir.exists()
        out = capsys.readouterr().out
        assert "2026-11-14" in out
        assert "articles extracted" in out

        # Add a corrupt PDF: valid issue still processed, error reported cleanly
        (inbox / "broken.pdf").write_bytes(b"bad pdf data")
        code_err = cli.main(
            [
                "run",
                str(inbox),
                "--dry-run",
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code_err == 1
        captured = capsys.readouterr()
        assert "2026-11-14" in captured.out
        assert "broken.pdf" in captured.err

