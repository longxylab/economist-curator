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


