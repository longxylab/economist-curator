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
                "--provider",
                "google",
                "--force",
                "--dry-run",
                "--stage1-only",
                "--concurrency",
                "4",
                "--stage1-model",
                "gemini-2.5-flash",
                "--stage2-model",
                "gemini-2.5-pro",
                "--stage1-cutoff",
                "8.0",
                "--stage1-max-pass-rate",
                "0.3",
            ]
        )
        assert args.command == "run"
        assert args.target == "/tmp/issue.pdf"
        assert args.output == Path("/tmp/out")
        assert args.config == Path("/tmp/custom.toml")
        assert args.provider == "google"

        args_ahm = parser.parse_args(["run", "--provider", "aihubmix"])
        assert args_ahm.provider == "aihubmix"
        args_or = parser.parse_args(["run", "--provider", "openrouter"])
        assert args_or.provider == "openrouter"
        assert args.force is True
        assert args.dry_run is True
        assert args.stage1_only is True
        assert args.concurrency == 4
        assert args.stage1_model == "gemini-2.5-flash"
        assert args.stage2_model == "gemini-2.5-pro"
        assert args.stage1_cutoff == 8.0
        assert args.stage1_max_pass_rate == 0.3

    def test_run_command_defaults(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["run"])
        assert args.command == "run"
        assert args.target is None
        assert args.output is None
        assert args.config is None
        assert args.provider is None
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
        defaults = parser.parse_args(["rebuild"])
        assert defaults.public_out is None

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
                "--retriage",
                "--stage1-cutoff",
                "8.0",
                "--stage1-max-pass-rate",
                "0.35",
                "--public-out",
                "/tmp/public",
            ]
        )
        assert args.command == "rebuild"
        assert args.output == Path("/tmp/out")
        assert args.inbox == Path("/tmp/inbox")
        assert args.config == Path("/tmp/cfg.toml")
        assert args.threshold == 8.5
        assert args.prune_unselected is True
        assert args.retriage is True
        assert args.stage1_cutoff == 8.0
        assert args.stage1_max_pass_rate == 0.35
        assert args.public_out == Path("/tmp/public")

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

    def test_run_without_api_key_reports_config_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.delenv("AIHUBMIX_API_KEY", raising=False)
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        monkeypatch.chdir(tmp_path)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        # Default provider is AiHubMix -> requires AIHUBMIX_API_KEY
        code_ahm = cli.main(["run", "--config", str(cfg_file)])
        assert code_ahm == 1
        err_ahm = capsys.readouterr().err
        assert "aihubmix_api_key" in err_ahm.lower()

        # OpenRouter provider requires OPENROUTER_API_KEY
        code_or = cli.main(["run", "--provider", "openrouter", "--config", str(cfg_file)])
        assert code_or == 1
        err_or = capsys.readouterr().err
        assert "openrouter_api_key" in err_or.lower()

        # Google provider still requires GEMINI_API_KEY
        code_g = cli.main(["run", "--provider", "google", "--config", str(cfg_file)])
        assert code_g == 1
        err_g = capsys.readouterr().err
        assert "gemini_api_key" in err_g.lower()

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


class TestPhase3RebuildInspectStatusCli:
    def _write_pdf(self, path: Path, pages: list[str]) -> Path:
        import pymupdf

        doc = pymupdf.open()
        for text in pages:
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 100), text, fontsize=12)
        doc.save(path)
        doc.close()
        return path

    def _seed_saved_issues(self, inbox: Path, out_dir: Path) -> None:
        from datetime import datetime, timezone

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

        inbox.mkdir(parents=True, exist_ok=True)
        pdf_nov = self._write_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf",
            [
                "The Economist November 14th 2026 Cover",
                "The Economist November 14th 2026 Surveying the surveys page 1",
                "The Economist November 14th 2026 Surveying the surveys page 2",
                "The Economist November 14th 2026 Near miss deep dive",
                "The Economist November 14th 2026 Routine piece",
            ],
        )
        pdf_sep = self._write_pdf(
            inbox / "The_Economist_Asia_Edition_-_5_September_2026.pdf",
            [
                "The Economist September 5th 2026 Cover",
                "The Economist September 5th 2026 Billion-dollar baby",
            ],
        )
        # Unprocessed October issue in inbox
        self._write_pdf(
            inbox / "The_Economist_Asia_Edition_-_10_October_2026.pdf",
            ["The Economist October 10th 2026 Cover"],
        )

        snap = ConfigSnapshot(
            stage1_model="gemini-2.5-flash",
            stage2_model="gemini-2.5-pro",
            stage1_cutoff=7.5,
            threshold=9.0,
        )

        winner = ArticleRecord(
            article_id="2026-11-14_p071_01",
            section="International",
            toc_label="The wisdom of pollsters",
            headline="Surveying the surveys",
            printed_page_start=71,
            printed_page_end=72,
            pdf_page_start=2,
            pdf_page_end=3,
            word_count=2000,
            status=ArticleStatus.JUDGED,
            stage1=Stage1Result(
                confirmed_headline="Surveying the surveys",
                article_type="data_analysis",
                preliminary_score=8.5,
                pass_to_stage2=True,
                triage_reason="跨国选举民调数据。",
            ),
            stage2=Stage2Result(
                confirmed_headline="Surveying the surveys",
                scores=RubricScores(
                    info_gain=3.0,
                    evidence_argument=3.0,
                    long_term_value=2.0,
                    reading_roi=1.5,
                ),
                has_irreplaceable_strength=True,
                standout_strength="49国469场选举的量化拆解。",
                main_weakness="对发展中国家样本偏差着墨不多。",
                worth_full_read=True,
                recommendation_reason="用49国469场选举拆解民调误差来源。",
            ),
            selected=True,
        )
        near_miss = ArticleRecord(
            article_id="2026-11-14_p080_01",
            section="Finance & economics",
            toc_label="Near miss",
            headline="Near miss deep dive",
            printed_page_start=80,
            printed_page_end=80,
            pdf_page_start=4,
            pdf_page_end=4,
            word_count=1500,
            status=ArticleStatus.JUDGED,
            stage1=Stage1Result(
                confirmed_headline="Near miss deep dive",
                article_type="analysis",
                preliminary_score=8.0,
                pass_to_stage2=True,
                triage_reason="金融结构分析。",
            ),
            stage2=Stage2Result(
                confirmed_headline="Near miss deep dive",
                scores=RubricScores(
                    info_gain=2.5,
                    evidence_argument=2.5,
                    long_term_value=2.0,
                    reading_roi=1.5,
                ),
                has_irreplaceable_strength=True,
                standout_strength="拆解了非银机构的杠杆传导路径。",
                main_weakness="缺乏历史危机周期的横向对比。",
                worth_full_read=True,
                recommendation_reason="梳理私募信贷杠杆链条的关键脆弱点。",
            ),
            selected=False,
        )
        screened_out = ArticleRecord(
            article_id="2026-11-14_p090_01",
            section="Asia",
            toc_label="Routine piece",
            headline="Routine piece",
            printed_page_start=90,
            printed_page_end=90,
            pdf_page_start=5,
            pdf_page_end=5,
            word_count=600,
            status=ArticleStatus.SCREENED_OUT,
            stage1=Stage1Result(
                confirmed_headline="Routine piece",
                article_type="news",
                preliminary_score=5.5,
                pass_to_stage2=False,
                triage_reason="常规时政简讯。",
            ),
            selected=False,
        )
        failed = ArticleRecord(
            article_id="2026-11-14_p092_01",
            section="Culture",
            toc_label="Failed essay",
            headline="Failed essay",
            printed_page_start=92,
            printed_page_end=92,
            pdf_page_start=5,
            pdf_page_end=5,
            word_count=1100,
            status=ArticleStatus.FAILED,
            error="HTTP 503 after 5 retries",
            selected=False,
        )

        store = IssueStore(out_dir)
        store.save_issue(
            IssueRecord(
                issue_date="2026-11-14",
                source_filename=pdf_nov.name,
                source_sha256=compute_sha256(pdf_nov),
                page_count=5,
                status=IssueStatus.PARTIAL_ERROR,
                processed_at=datetime(2026, 12, 24, 16, 30, tzinfo=timezone.utc),
                config_snapshot=snap,
                usage=TokenUsage(
                    stage1_input_tokens=10000,
                    stage1_output_tokens=1200,
                    stage2_input_tokens=20000,
                    stage2_output_tokens=2400,
                ),
                articles=[winner, near_miss, screened_out, failed],
            )
        )
        store.save_issue(
            IssueRecord(
                issue_date="2026-09-05",
                source_filename=pdf_sep.name,
                source_sha256=compute_sha256(pdf_sep),
                page_count=2,
                status=IssueStatus.COMPLETED,
                processed_at=datetime(2026, 12, 24, 16, 0, tzinfo=timezone.utc),
                config_snapshot=snap,
                usage=TokenUsage(
                    stage1_input_tokens=5000,
                    stage1_output_tokens=600,
                    stage2_input_tokens=8000,
                    stage2_output_tokens=900,
                ),
                articles=[
                    ArticleRecord(
                        article_id="2026-09-05_p076_01",
                        section="Business",
                        toc_label="Billion-dollar baby",
                        headline="Billion-dollar baby",
                        printed_page_start=76,
                        printed_page_end=76,
                        pdf_page_start=2,
                        pdf_page_end=2,
                        word_count=1700,
                        status=ArticleStatus.JUDGED,
                        stage2=Stage2Result(
                            confirmed_headline="Billion-dollar baby",
                            scores=RubricScores(
                                info_gain=3.0,
                                evidence_argument=3.0,
                                long_term_value=1.5,
                                reading_roi=1.5,
                            ),
                            has_irreplaceable_strength=True,
                            standout_strength="一手财务拆解与产业案例。",
                            main_weakness="对监管变动假设较乐观。",
                            worth_full_read=True,
                            recommendation_reason="深度拆解独角兽资本结构与商业模式。",
                        ),
                        selected=True,
                    )
                ],
            )
        )

    def test_rebuild_exports_pdfs_updates_threshold_prunes_stale_and_renders_html(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        # Unrelated user file in output dir must never be deleted
        (out_dir / "My Reading Notes.pdf").write_bytes(b"keep me")
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        # 1) Rebuild at default threshold 9.0 -> exports 2 winners
        code = cli.main(
            [
                "rebuild",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "2 selected" in out
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "Billion-dollar baby.pdf").is_file()
        assert not (out_dir / "Near miss deep dive.pdf").exists()
        assert (out_dir / "data" / "catalog.json").is_file()
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert "Surveying the surveys" in html
        assert "Near miss deep dive" not in html

        # 2) Rebuild with --threshold 8.5 -> additionally exports near_miss
        code2 = cli.main(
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
        assert code2 == 0
        assert (out_dir / "Near miss deep dive.pdf").is_file()
        html2 = (out_dir / "index.html").read_text(encoding="utf-8")
        assert "Near miss deep dive" in html2

        # 3) Rebuild back at --threshold 9.0 --prune-unselected -> prunes near_miss only
        code3 = cli.main(
            [
                "rebuild",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--threshold",
                "9.0",
                "--prune-unselected",
                "--config",
                str(cfg_file),
            ]
        )
        assert code3 == 0
        assert not (out_dir / "Near miss deep dive.pdf").exists()
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "My Reading Notes.pdf").is_file()

    def test_inspect_saved_issue_date_shows_scores_near_misses_failures_and_filters(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        # Default view: judged (including near-miss 8.5) + failed, excludes screened_out
        code = cli.main(
            ["inspect", "2026-11-14", "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "Surveying the surveys" in out
        assert "9.5" in out
        assert "Near miss deep dive" in out
        assert "8.5" in out
        assert "Failed essay" in out
        assert "HTTP 503" in out
        assert "Routine piece" not in out

        # --min-score 9.0 hides 8.5 near-miss and failed items
        code_min = cli.main(
            [
                "inspect",
                "2026-11-14",
                "--output",
                str(out_dir),
                "--min-score",
                "9.0",
                "--config",
                str(cfg_file),
            ]
        )
        assert code_min == 0
        out_min = capsys.readouterr().out
        assert "Surveying the surveys" in out_min
        assert "Near miss deep dive" not in out_min
        assert "Failed essay" not in out_min

        # --all includes screened_out too
        code_all = cli.main(
            [
                "inspect",
                "2026-11-14",
                "--output",
                str(out_dir),
                "--all",
                "--config",
                str(cfg_file),
            ]
        )
        assert code_all == 0
        out_all = capsys.readouterr().out
        assert "Routine piece" in out_all

        # Missing issue date returns exit code 1 cleanly
        code_missing = cli.main(
            ["inspect", "2026-01-01", "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code_missing == 1
        err_missing = capsys.readouterr().err.lower()
        assert "not found" in err_missing or "no saved issue" in err_missing

    def test_status_displays_inbox_states_selected_counts_and_token_usage(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(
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
        assert code == 0
        out = capsys.readouterr().out
        assert "2026-09-05" in out
        assert "completed" in out
        assert "2026-10-10" in out
        assert "unprocessed" in out
        assert "2026-11-14" in out
        assert "partial_error" in out
        # Cumulative token totals: Stage 1 = 15,000 in / 1,800 out; Stage 2 = 28,000 in / 3,300 out
        assert "15,000" in out
        assert "28,000" in out

    def test_rebuild_handles_cross_issue_title_collision_and_missing_inbox(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        # Give both issues the same confirmed headline "Turning-point"
        store = IssueStore(out_dir)
        for date_str in ("2026-09-05", "2026-11-14"):
            issue = store.load_issue(date_str)
            assert issue is not None
            issue.articles[0].headline = "Turning-point"
            assert issue.articles[0].stage2 is not None
            issue.articles[0].stage2.confirmed_headline = "Turning-point"
            store.save_issue(issue)

        code = cli.main(
            ["rebuild", "--inbox", str(inbox), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 0
        assert (out_dir / "Turning-point.pdf").is_file()
        assert (out_dir / "Turning-point (2026-11-14).pdf").is_file()
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert 'href="Turning-point.pdf"' in html
        assert 'href="Turning-point%20%282026-11-14%29.pdf"' in html

        # Rebuild against an empty/missing inbox when PDFs need export warns cleanly and exits 0
        (out_dir / "Turning-point.pdf").unlink()
        code_warn = cli.main(
            [
                "rebuild",
                "--inbox",
                str(tmp_path / "missing_inbox"),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code_warn == 0
        assert "warning" in capsys.readouterr().err.lower()

    def test_rebuild_public_out_generates_plain_html_without_copying_pdfs(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        public_dir = tmp_path / "public-picks"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(
            [
                "rebuild",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--threshold",
                "9.0",
                "--public-out",
                str(public_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        stdout = capsys.readouterr().out
        assert str(public_dir / "index.html") in stdout

        # Local output directory retains full local export behavior (PDFs, data/, linked index.html)
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert (out_dir / "Billion-dollar baby.pdf").is_file()
        assert (out_dir / "data" / "catalog.json").is_file()
        local_html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert 'href="Surveying%20the%20surveys.pdf"' in local_html
        assert 'href="Billion-dollar%20baby.pdf"' in local_html

        # Public output directory contains ONLY index.html (zero PDFs, zero data/)
        assert public_dir.is_dir()
        assert sorted(p.name for p in public_dir.iterdir()) == ["index.html"]
        public_html = (public_dir / "index.html").read_text(encoding="utf-8")

        assert '<span class="article-title-plain">Surveying the surveys</span>' in public_html
        assert '<span class="article-title-plain">Billion-dollar baby</span>' in public_html
        assert 'class="article-link"' not in public_html
        public_body = public_html.split("<body>", 1)[1]
        assert ".pdf" not in public_body.lower()
        assert "PDF 未导出" not in public_body
        assert "https://github.com/longxylab/economist-curator" in public_body
        assert "https://github.com/longxylab/economist-curator" not in local_html
        assert "<strong>9.5</strong>" in public_html
        assert "用49国469场选举拆解民调误差来源。" in public_html
        assert '<details class="rubric-details">' in public_html
        assert 'id="search-input"' in public_html

    def test_rebuild_public_out_rejects_same_directory_as_output(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(
            [
                "rebuild",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--public-out",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 1
        err = capsys.readouterr().err.lower()
        assert "--public-out" in err and "--output" in err

    def test_status_reports_stale_sha_archived_saved_issue_and_corrupt_pdf(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        inbox = tmp_path / "inbox"
        out_dir = tmp_path / "output"
        self._seed_saved_issues(inbox, out_dir)
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        # Modify Sep PDF (SHA mismatch), delete Nov PDF (saved-only), add corrupt PDF
        self._write_pdf(
            inbox / "The_Economist_Asia_Edition_-_5_September_2026.pdf",
            ["The Economist September 5th 2026 Modified Cover"],
        )
        (inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf").unlink()
        (inbox / "corrupt.pdf").write_bytes(b"not a valid pdf")

        code = cli.main(
            ["status", "--inbox", str(inbox), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "stale(sha)" in out
        assert "(not in inbox)" in out
        assert "corrupt.pdf" in out


class TestPhase4SequentialRunCli:
    def _build_synthetic_inbox_pdf(self, path: Path) -> Path:
        from test_parser import _build_comprehensive_synthetic_issue

        return _build_comprehensive_synthetic_issue(path, contents_start=5)

    def _make_mock_sdk(self, *, fail_headline: str | None = None, select_none: bool = False):
        from google.genai import errors as genai_errors
        from google.genai import types

        class _Usage:
            def __init__(self, inp: int, outp: int) -> None:
                self.prompt_token_count = inp
                self.candidates_token_count = outp
                self.thoughts_token_count = 0

        class _Resp:
            def __init__(self, text: str, inp: int, outp: int) -> None:
                self.text = text
                self.usage_metadata = _Usage(inp, outp)

        class _MockSDK:
            def __init__(self) -> None:
                self.stage1_calls: list[dict[str, object]] = []
                self.stage2_calls: list[dict[str, object]] = []
                self.toc_calls: list[dict[str, object]] = []
                self.failed_once = False
                self.models = self

            def generate_content(self, *, model: str, contents: object, config: object = None):
                schema = getattr(config, "response_schema", None)
                schema_name = getattr(schema, "__name__", "")

                if schema_name == "TocFallbackResult":
                    self.toc_calls.append({"model": model, "contents": contents})
                    return _Resp(
                        '{"entries": ['
                        '{"section": "Leaders", "toc_label": "Big idea", "printed_start_page": 9, "is_supplement": false}'
                        "]}",
                        300,
                        40,
                    )

                if schema_name == "Stage1LLMOutput":
                    assert isinstance(contents, str)
                    self.stage1_calls.append({"model": model, "contents": contents})
                    if (
                        fail_headline
                        and f"Extracted headline: {fail_headline}" in contents
                        and not self.failed_once
                    ):
                        self.failed_once = True
                        raise genai_errors.APIError(
                            400,
                            {"error": {"code": 400, "message": "simulated failure", "status": "INVALID"}},
                        )
                    if "Extracted headline: Surveying the surveys" in contents:
                        return _Resp(
                            '{"confirmed_headline": "Surveying the surveys", '
                            '"article_type": "data_analysis", "signals": ["dataset"], '
                            '"key_gaps": "发展中国家覆盖较少。", "preliminary_score": 8.5, '
                            '"pass_to_stage2": true, '
                            '"triage_reason": "跨国选举数据集。"}',
                            500,
                            60,
                        )
                    if "Extracted headline: Billion-dollar baby" in contents:
                        return _Resp(
                            '{"confirmed_headline": "Billion-dollar baby", '
                            '"article_type": "investigation", "signals": ["case study"], '
                            '"key_gaps": "跨国对比略少。", "preliminary_score": 8.0, '
                            '"pass_to_stage2": true, '
                            '"triage_reason": "深度商业拆解。"}',
                            450,
                            55,
                        )
                    return _Resp(
                        '{"confirmed_headline": "Routine article", '
                        '"article_type": "news", "signals": [], '
                        '"key_gaps": "仅为常规资讯跟进。", "preliminary_score": 6.0, '
                        '"pass_to_stage2": false, '
                        '"triage_reason": "常规报道。"}',
                        300,
                        40,
                    )

                if schema_name == "Stage2LLMOutput":
                    assert isinstance(contents, list)
                    pdf_parts = [
                        p
                        for p in contents
                        if isinstance(p, types.Part)
                        and p.inline_data is not None
                        and p.inline_data.mime_type == "application/pdf"
                    ]
                    assert len(pdf_parts) == 1
                    text_body = "\n".join(
                        p.text for p in contents if isinstance(p, types.Part) and p.text
                    )
                    self.stage2_calls.append({"model": model, "contents": contents, "text": text_body})
                    if select_none:
                        return _Resp(
                            '{"confirmed_headline": "Good but not 9+", '
                            '"scores": {"info_gain": 2.5, "evidence_argument": 2.5, '
                            '"long_term_value": 1.5, "reading_roi": 1.5}, '
                            '"has_irreplaceable_strength": false, '
                            '"standout_strength": "叙事清晰。", '
                            '"main_weakness": "缺少一手实证数据。", '
                            '"worth_full_read": true, '
                            '"recommendation_reason": "背景梳理清楚但不够稀缺。"}',
                            2000,
                            180,
                        )
                    if "target_headline: Surveying the surveys" in text_body:
                        return _Resp(
                            '{"confirmed_headline": "Surveying the surveys", '
                            '"confirmed_printed_pages": "71-73", '
                            '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
                            '"long_term_value": 2.0, "reading_roi": 1.5}, '
                            '"has_irreplaceable_strength": true, '
                            '"standout_strength": "49国469场选举量化拆解三类民调误差。", '
                            '"main_weakness": "对发展中国家民调失效机制讨论简略。", '
                            '"worth_full_read": true, '
                            '"recommendation_reason": "用49国469场选举拆解民调误差、投票率估计和胜负预测误差。"}',
                            3200,
                            220,
                        )
                    # Billion-dollar baby scores 8.5 -> near miss, NOT selected
                    return _Resp(
                        '{"confirmed_headline": "Billion-dollar baby", '
                        '"scores": {"info_gain": 2.5, "evidence_argument": 2.5, '
                        '"long_term_value": 2.0, "reading_roi": 1.5}, '
                        '"has_irreplaceable_strength": true, '
                        '"standout_strength": "产业案例细致。", '
                        '"main_weakness": "跨市场验证不足。", '
                        '"worth_full_read": true, '
                        '"recommendation_reason": "梳理单家公司商业扩张路径。"}',
                        2800,
                        190,
                    )

                raise AssertionError(f"Unexpected schema {schema_name}")

        return _MockSDK()

    def _make_mock_openrouter_sdk(
        self,
        *,
        fail_headline: str | None = None,
        select_none: bool = False,
        expected_stage1_model: str = "openai/gpt-6-luna",
        expected_stage2_model: str = "anthropic/claude-sonnet-5.6",
        use_top_level_reasoning: bool = False,
    ):
        from types import SimpleNamespace
        import httpx2
        import openai

        class _Resp:
            def __init__(self, text: str, inp: int, outp: int) -> None:
                self.choices = [SimpleNamespace(message=SimpleNamespace(content=text))]
                self.usage = SimpleNamespace(prompt_tokens=inp, completion_tokens=outp)

        class _MockOpenRouterSDK:
            def __init__(self) -> None:
                self.stage1_calls: list[dict[str, object]] = []
                self.stage2_calls: list[dict[str, object]] = []
                self.toc_calls: list[dict[str, object]] = []
                self.failed_once = False
                self.chat = SimpleNamespace(completions=self)

            def create(self, **kwargs: object):
                model = str(kwargs["model"])
                messages = kwargs["messages"]
                assert isinstance(messages, list)
                user_content = messages[-1]["content"]
                rf = kwargs.get("response_format", {})
                assert isinstance(rf, dict)
                schema_name = rf.get("json_schema", {}).get("name", "")

                if schema_name == "TocFallbackResult":
                    assert isinstance(user_content, list)
                    self.toc_calls.append(dict(kwargs))
                    return _Resp(
                        '{"entries": ['
                        '{"section": "Leaders", "toc_label": "Big idea", "printed_start_page": 9, "is_supplement": false}'
                        "]}",
                        300,
                        40,
                    )

                if schema_name == "Stage1LLMOutput":
                    assert model == expected_stage1_model
                    assert isinstance(user_content, str)
                    self.stage1_calls.append(dict(kwargs))
                    if (
                        fail_headline
                        and f"Extracted headline: {fail_headline}" in user_content
                        and not self.failed_once
                    ):
                        self.failed_once = True
                        req = httpx2.Request(
                            "POST", "https://openrouter.ai/api/v1/chat/completions"
                        )
                        resp = httpx2.Response(400, request=req)
                        raise openai.BadRequestError(
                            "simulated failure",
                            response=resp,
                            body={"error": {"message": "simulated failure"}},
                        )
                    if "Extracted headline: Surveying the surveys" in user_content:
                        return _Resp(
                            '{"confirmed_headline": "Surveying the surveys", '
                            '"article_type": "data_analysis", "signals": ["dataset"], '
                            '"key_gaps": "发展中国家覆盖略少。", "preliminary_score": 8.5, '
                            '"pass_to_stage2": true, '
                            '"triage_reason": "跨国选举数据集。"}',
                            500,
                            60,
                        )
                    if "Extracted headline: Billion-dollar baby" in user_content:
                        return _Resp(
                            '{"confirmed_headline": "Billion-dollar baby", '
                            '"article_type": "investigation", "signals": ["case study"], '
                            '"key_gaps": "跨国对比略少。", "preliminary_score": 8.0, '
                            '"pass_to_stage2": true, '
                            '"triage_reason": "深度商业拆解。"}',
                            450,
                            55,
                        )
                    return _Resp(
                        '{"confirmed_headline": "Routine article", '
                        '"article_type": "news", "signals": [], '
                        '"key_gaps": "仅为常规资讯跟进。", "preliminary_score": 6.0, '
                        '"pass_to_stage2": false, '
                        '"triage_reason": "常规报道。"}',
                        300,
                        40,
                    )

                if schema_name == "Stage2LLMOutput":
                    assert model == expected_stage2_model
                    assert "temperature" not in kwargs
                    if use_top_level_reasoning:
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
                    assert "158-DPI" in text_body
                    self.stage2_calls.append({"kwargs": dict(kwargs), "text": text_body})
                    if select_none:
                        return _Resp(
                            '{"confirmed_headline": "Good but not 9+", '
                            '"scores": {"info_gain": 2.5, "evidence_argument": 2.5, '
                            '"long_term_value": 1.5, "reading_roi": 1.5}, '
                            '"has_irreplaceable_strength": false, '
                            '"standout_strength": "叙事清晰。", '
                            '"main_weakness": "缺少一手实证数据。", '
                            '"worth_full_read": true, '
                            '"recommendation_reason": "背景梳理清楚但不够稀缺。"}',
                            2000,
                            180,
                        )
                    if "target_headline: Surveying the surveys" in text_body:
                        return _Resp(
                            '{"confirmed_headline": "Surveying the surveys", '
                            '"confirmed_printed_pages": "71-73", '
                            '"scores": {"info_gain": 3.0, "evidence_argument": 3.0, '
                            '"long_term_value": 2.0, "reading_roi": 1.5}, '
                            '"has_irreplaceable_strength": true, '
                            '"standout_strength": "49国469场选举量化拆解三类民调误差。", '
                            '"main_weakness": "对发展中国家民调失效机制讨论简略。", '
                            '"worth_full_read": true, '
                            '"recommendation_reason": "用49国469场选举拆解民调误差、投票率估计和胜负预测误差。"}',
                            3200,
                            220,
                        )
                    return _Resp(
                        '{"confirmed_headline": "Billion-dollar baby", '
                        '"scores": {"info_gain": 2.5, "evidence_argument": 2.5, '
                        '"long_term_value": 2.0, "reading_roi": 1.5}, '
                        '"has_irreplaceable_strength": true, '
                        '"standout_strength": "产业案例细致。", '
                        '"main_weakness": "跨市场验证不足。", '
                        '"worth_full_read": true, '
                        '"recommendation_reason": "梳理单家公司商业扩张路径。"}',
                        2800,
                        190,
                    )

                raise AssertionError(f"Unexpected schema {schema_name}")

        return _MockOpenRouterSDK()

    def test_sequential_run_screens_judges_exports_and_skips_completed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from economist_curator.judging.client import OpenRouterClient
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "openrouter"\n', encoding="utf-8")

        mock_sdk = self._make_mock_openrouter_sdk()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=mock_sdk),
        )

        # First run: full sequential pipeline via OpenRouter
        code = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "2026-11-14" in out
        assert "openai/gpt-6-luna" in out
        assert "anthropic/claude-sonnet-5.6" in out
        assert "1 selected" in out

        # Stage 1 called for all included articles; Stage 2 ONLY for the 2 candidates
        assert len(mock_sdk.stage1_calls) >= 10
        assert len(mock_sdk.stage2_calls) == 2

        # Selected PDF exported, near-miss NOT exported, index.html + catalog.json created
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        assert not (out_dir / "Billion-dollar baby.pdf").exists()
        assert (out_dir / "data" / "catalog.json").is_file()
        assert (out_dir / "index.html").is_file()
        html = (out_dir / "index.html").read_text(encoding="utf-8")
        assert "Surveying the surveys" in html
        assert "Billion-dollar baby" not in html

        store = IssueStore(out_dir)
        saved = store.load_issue("2026-11-14")
        assert saved is not None
        assert saved.status.value == "completed"
        assert saved.config_snapshot.provider == "openrouter"
        assert saved.config_snapshot.stage1_model == "openai/gpt-6-luna"
        assert saved.config_snapshot.stage2_model == "anthropic/claude-sonnet-5.6"
        assert saved.usage.stage1_input_tokens > 0
        assert saved.usage.stage2_input_tokens == 6000

        # Second run without --force skips completed issue with 0 API calls
        s1_before = len(mock_sdk.stage1_calls)
        s2_before = len(mock_sdk.stage2_calls)
        code2 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_before
        assert len(mock_sdk.stage2_calls) == s2_before
        assert "skip" in capsys.readouterr().out.lower()

    def test_stage1_only_then_resume_runs_only_stage2(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from economist_curator.judging.client import OpenRouterClient
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "openrouter"\n', encoding="utf-8")

        mock_sdk = self._make_mock_openrouter_sdk()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=mock_sdk),
        )

        # Stage 1 only
        code1 = cli.main(
            [
                "run",
                str(pdf),
                "--stage1-only",
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code1 == 0
        assert len(mock_sdk.stage1_calls) >= 10
        assert len(mock_sdk.stage2_calls) == 0

        store = IssueStore(out_dir)
        saved = store.load_issue("2026-11-14")
        assert saved is not None
        assert saved.status.value == "in_progress"

        # Resume full run: 0 duplicate Stage 1 calls, 2 Stage 2 calls
        s1_after_first = len(mock_sdk.stage1_calls)
        code2 = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_after_first
        assert len(mock_sdk.stage2_calls) == 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()

    def test_failed_article_checkpoints_and_retries_only_failed_on_resume(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from economist_curator.judging.client import OpenRouterClient
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "openrouter"\n', encoding="utf-8")

        mock_sdk = self._make_mock_openrouter_sdk(fail_headline="Surveying the surveys")
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=mock_sdk),
        )

        # First run: Surveying the surveys fails in Stage 1; rest complete & checkpoint
        code1 = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code1 == 1  # partial error reported
        store = IssueStore(out_dir)
        mid = store.load_issue("2026-11-14")
        assert mid is not None
        assert mid.status.value == "partial_error"
        s1_first = len(mock_sdk.stage1_calls)
        s2_first = len(mock_sdk.stage2_calls)
        assert s2_first == 1  # only Billion-dollar baby reached Stage 2

        # Second run: retries ONLY the failed article (1 Stage 1 + 1 Stage 2)
        code2 = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code2 == 0
        assert len(mock_sdk.stage1_calls) == s1_first + 1
        assert len(mock_sdk.stage2_calls) == s2_first + 1
        assert (out_dir / "Surveying the surveys.pdf").is_file()
        done = store.load_issue("2026-11-14")
        assert done is not None
        assert done.status.value == "completed"

    def test_zero_selected_issue_and_force_reprocess_prunes_stale_export(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from economist_curator.judging.client import OpenRouterClient

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "openrouter"\n', encoding="utf-8")

        # First run selects 1 article
        sdk_select = self._make_mock_openrouter_sdk(select_none=False)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=sdk_select),
        )
        assert cli.main(["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]) == 0
        assert (out_dir / "Surveying the surveys.pdf").is_file()

        # Re-run with --force where 0 articles qualify -> completes cleanly & prunes stale PDF
        sdk_zero = self._make_mock_openrouter_sdk(select_none=True)
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=sdk_zero),
        )
        assert (
            cli.main(
                ["run", str(pdf), "--force", "--output", str(out_dir), "--config", str(cfg_file)]
            )
            == 0
        )
        assert not (out_dir / "Surveying the surveys.pdf").exists()

    def test_toc_llm_fallback_recovers_nonstandard_contents_page(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import pymupdf
        from economist_curator.judging.client import OpenRouterClient

        # Build minimal PDF whose Contents page has non-standard layout (<15 heuristic entries)
        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf_path = inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        doc = pymupdf.open()
        # Page 1: cover
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text((72, 100), "Cover", fontsize=20)
        # Page 2: non-standard Contents (no red headings -> heuristic finds 0 entries)
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text((40, 24), "The Economist November 14th 2026", fontsize=9)
        p2.insert_text((40, 60), "Contents", fontsize=18)
        p2.insert_text((40, 120), "Leaders - page 9 - Big idea", fontsize=10)
        # Page 3: editorial page printed p.9
        p3 = doc.new_page(width=595, height=842)
        p3.insert_text((40, 24), "9 Leaders   The Economist November 14th 2026", fontsize=9)
        p3.insert_text((40, 110), "Big idea headline", fontsize=20)
        p3.insert_text((40, 150), "Substantive editorial body text.", fontsize=10)
        doc.save(pdf_path)
        doc.close()

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "openrouter"\n', encoding="utf-8")

        mock_sdk = self._make_mock_openrouter_sdk(select_none=True)
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-or-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: OpenRouterClient(sdk_client=mock_sdk),
        )

        code = cli.main(["run", str(pdf_path), "--output", str(out_dir), "--config", str(cfg_file)])
        assert code == 0
        assert len(mock_sdk.toc_calls) == 1
        assert len(mock_sdk.stage1_calls) == 1

    def test_aihubmix_default_run_via_dotenv_switch_and_unprefixed_models(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from economist_curator.judging.client import AiHubMixClient
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")
        (tmp_path / ".env").write_text(
            "API_PROVIDER=aihubmix\nAIHUBMIX_API_KEY=test-ahm-key\nOPENROUTER_API_KEY=test-or-key\n",
            encoding="utf-8",
        )

        mock_ahm_sdk = self._make_mock_openrouter_sdk(
            expected_stage1_model="gpt-6-luna",
            expected_stage2_model="claude-sonnet-5-6",
            use_top_level_reasoning=True,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_ahm_sdk),
        )

        code = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "gpt-6-luna" in out
        assert "claude-sonnet-5-6" in out
        assert len(mock_ahm_sdk.stage1_calls) >= 10
        assert len(mock_ahm_sdk.stage2_calls) == 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()

        saved = IssueStore(out_dir).load_issue("2026-11-14")
        assert saved is not None
        assert saved.config_snapshot.provider == "aihubmix"
        assert saved.config_snapshot.stage1_model == "gpt-6-luna"
        assert saved.config_snapshot.stage2_model == "claude-sonnet-5-6"

    def test_google_provider_path_remains_intact_via_cli(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from economist_curator.judging.client import GeminiClient
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text('[models]\nprovider = "google"\n', encoding="utf-8")

        mock_google_sdk = self._make_mock_sdk()
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
        monkeypatch.setattr(
            cli,
            "create_gemini_client",
            lambda cfg: GeminiClient(sdk_client=mock_google_sdk),
        )

        code = cli.main(
            [
                "run",
                str(pdf),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        assert len(mock_google_sdk.stage1_calls) >= 10
        assert len(mock_google_sdk.stage2_calls) == 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()

        saved = IssueStore(out_dir).load_issue("2026-11-14")
        assert saved is not None
        assert saved.config_snapshot.provider == "google"
        assert saved.config_snapshot.stage1_model == "gemini-2.5-flash"
        assert saved.config_snapshot.stage2_model == "gemini-2.5-pro"

    def test_rebuild_retriage_repairs_headlines_and_tightens_cutoff_with_zero_api_calls(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        from economist_curator.judging.client import AiHubMixClient
        from economist_curator.models import ArticleStatus, ConfigSnapshot, IssueRecord, IssueStatus, Stage1Result
        from economist_curator.pdf.parser import parse_issue
        from economist_curator.storage.store import IssueStore

        inbox = tmp_path / "inbox"
        inbox.mkdir()
        out_dir = tmp_path / "output"
        pdf = self._build_synthetic_inbox_pdf(
            inbox / "The_Economist_Asia_Edition_-_14_November_2026.pdf"
        )
        parsed = parse_issue(pdf)

        records = []
        for idx, item in enumerate(parsed.articles):
            rec = item.record.model_copy(deep=True)
            if rec.headline == "Surveying the surveys":
                rec.stage1 = Stage1Result(
                    confirmed_headline="Agua Bonita",
                    article_type="data_analysis",
                    preliminary_score=8.2,
                    pass_to_stage2=True,
                    triage_reason="高分。",
                )
                rec.status = ArticleStatus.SCREENED_IN
            elif rec.headline == "Billion-dollar baby":
                rec.standfirst = "Fake standfirst subtitle"
                rec.stage1 = Stage1Result(
                    confirmed_headline="Fake standfirst subtitle",
                    article_type="investigation",
                    preliminary_score=8.1,
                    pass_to_stage2=True,
                    triage_reason="高分。",
                )
                rec.status = ArticleStatus.SCREENED_IN
            else:
                rec.stage1 = Stage1Result(
                    confirmed_headline=rec.headline,
                    article_type="analysis",
                    preliminary_score=7.8 if idx % 2 == 0 else 7.0,
                    pass_to_stage2=(idx % 2 == 0),
                    triage_reason="边缘。",
                )
                rec.status = (
                    ArticleStatus.SCREENED_IN if idx % 2 == 0 else ArticleStatus.SCREENED_OUT
                )
            records.append(rec)

        store = IssueStore(out_dir)
        store.save_issue(
            IssueRecord(
                issue_date=parsed.issue_date,
                source_filename=parsed.source_filename,
                source_sha256=parsed.source_sha256,
                page_count=parsed.page_count,
                status=IssueStatus.IN_PROGRESS,
                config_snapshot=ConfigSnapshot(
                    provider="aihubmix",
                    stage1_model="gpt-6-luna",
                    stage2_model="claude-sonnet-5-6",
                    stage1_cutoff=7.5,
                    threshold=9.0,
                ),
                articles=records,
            )
        )

        cfg_file = tmp_path / "config.toml"
        cfg_file.write_text("", encoding="utf-8")

        code = cli.main(
            [
                "rebuild",
                "--retriage",
                "--stage1-cutoff",
                "8.0",
                "--inbox",
                str(inbox),
                "--output",
                str(out_dir),
                "--config",
                str(cfg_file),
            ]
        )
        assert code == 0
        out = capsys.readouterr().out
        assert "retriage" in out.lower() or "candidates" in out.lower()

        reloaded = store.load_issue("2026-11-14")
        assert reloaded is not None
        screened_in = [a for a in reloaded.articles if a.status == ArticleStatus.SCREENED_IN]
        assert {a.headline for a in screened_in} == {"Surveying the surveys", "Billion-dollar baby"}
        by_hl = {a.headline: a for a in reloaded.articles}
        assert by_hl["Surveying the surveys"].stage1.confirmed_headline == "Surveying the surveys"
        assert by_hl["Billion-dollar baby"].stage1.confirmed_headline == "Billion-dollar baby"

        mock_sdk = self._make_mock_openrouter_sdk(
            expected_stage1_model="gpt-6-luna",
            expected_stage2_model="claude-sonnet-5-6",
            use_top_level_reasoning=True,
        )
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("API_PROVIDER", raising=False)
        monkeypatch.setenv("AIHUBMIX_API_KEY", "test-ahm-key")
        monkeypatch.setattr(
            cli,
            "create_llm_client",
            lambda cfg: AiHubMixClient(sdk_client=mock_sdk),
        )
        code_run = cli.main(
            ["run", str(pdf), "--output", str(out_dir), "--config", str(cfg_file)]
        )
        assert code_run == 0
        assert len(mock_sdk.stage1_calls) == 0
        assert len(mock_sdk.stage2_calls) == 2
        assert (out_dir / "Surveying the surveys.pdf").is_file()



