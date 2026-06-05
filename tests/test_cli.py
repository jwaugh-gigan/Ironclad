import io
import json
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from ironclad.cli import _progress_printer, build_parser, dispatch
from ironclad.errors import IroncladError


class CliTests(unittest.TestCase):
    def test_trade_session_start_parser(self):
        args = build_parser().parse_args(["trade", "session", "start", "--config", "configs/bot.yaml", "--dry-run"])
        self.assertEqual(args.command, "trade")
        self.assertEqual(args.trade_command, "session")
        self.assertEqual(args.session_command, "start")
        self.assertTrue(args.dry_run)

    def test_trade_execute_parser(self):
        commands = (
            ["trade", "once", "--execute"],
            ["trade", "start", "--execute"],
            ["trade", "session", "start", "--execute"],
        )
        for command in commands:
            with self.subTest(command=command):
                args = build_parser().parse_args(command)
                self.assertFalse(args.dry_run)

    def test_trade_execution_mode_defaults_to_unspecified(self):
        commands = (
            ["trade", "once"],
            ["trade", "start"],
            ["trade", "session", "start"],
        )
        for command in commands:
            with self.subTest(command=command):
                args = build_parser().parse_args(command)
                self.assertIsNone(args.dry_run)

    def test_trade_dry_run_and_execute_are_mutually_exclusive(self):
        commands = (
            ["trade", "once", "--dry-run", "--execute"],
            ["trade", "start", "--dry-run", "--execute"],
            ["trade", "session", "start", "--dry-run", "--execute"],
        )
        for command in commands:
            with self.subTest(command=command):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    build_parser().parse_args(command)

    def test_trade_once_uses_config_dry_run_default(self):
        runtime = Mock()
        runtime.run_once.return_value = {"status": "submitted"}
        args = build_parser().parse_args(["trade", "once"])

        with redirect_stdout(io.StringIO()), self._mock_trade_dispatch(
            config={"state": {"database_path": ":memory:"}, "trading": {"dry_run_default": False}},
            runtime=runtime,
        ):
            self.assertEqual(dispatch(args), 0)

        runtime.run_once.assert_called_once_with(phase="all", dry_run=False)

    def test_trade_once_dry_run_fallback_is_true(self):
        runtime = Mock()
        runtime.run_once.return_value = {"status": "dry_run"}
        args = build_parser().parse_args(["trade", "once"])

        with redirect_stdout(io.StringIO()), self._mock_trade_dispatch(
            config={"state": {"database_path": ":memory:"}},
            runtime=runtime,
        ):
            self.assertEqual(dispatch(args), 0)

        runtime.run_once.assert_called_once_with(phase="all", dry_run=True)

    def test_trade_flags_override_config_default(self):
        runtime = Mock()
        runtime.run_once.return_value = {"status": "dry_run"}
        args = build_parser().parse_args(["trade", "once", "--dry-run"])

        with redirect_stdout(io.StringIO()), self._mock_trade_dispatch(
            config={"state": {"database_path": ":memory:"}, "trading": {"dry_run_default": False}},
            runtime=runtime,
        ):
            self.assertEqual(dispatch(args), 0)

        runtime.run_once.assert_called_once_with(phase="all", dry_run=True)

    def test_trade_start_uses_config_dry_run_default(self):
        runtime = Mock()
        args = build_parser().parse_args(["trade", "start"])

        with self._mock_trade_dispatch(
            config={"state": {"database_path": ":memory:"}, "trading": {"dry_run_default": False}},
            runtime=runtime,
        ):
            with patch("ironclad.cli._run_forever") as run_forever:
                self.assertEqual(dispatch(args), 0)

        run_forever.assert_called_once_with(runtime, dry_run=False)

    def test_trade_session_start_execute_overrides_config_default(self):
        runtime = Mock()
        args = build_parser().parse_args(["trade", "session", "start", "--execute"])

        with self._mock_trade_dispatch(
            config={"state": {"database_path": ":memory:"}, "trading": {"dry_run_default": True}},
            runtime=runtime,
        ):
            with patch("ironclad.cli._run_forever") as run_forever:
                self.assertEqual(dispatch(args), 0)

        run_forever.assert_called_once_with(runtime, dry_run=False)

    def test_config_validate_outputs_loaded_config(self):
        args = build_parser().parse_args(["config", "validate", "--config", "configs/bot.yaml"])

        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(dispatch(args), 0)

        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "valid")
        self.assertEqual(payload["config_path"], "configs/bot.yaml")
        self.assertEqual(payload["config"]["environment"], "paper")

    def test_report_daily_parser(self):
        args = build_parser().parse_args(["report", "daily", "--config", "configs/bot.yaml", "--date", "2026-01-02"])
        self.assertEqual(args.command, "report")
        self.assertEqual(args.report_command, "daily")
        self.assertEqual(args.date, "2026-01-02")

    def test_universe_validate_outputs_full_symbol_list(self):
        args = build_parser().parse_args(["universe", "validate", "--config", "configs/bot.yaml"])

        with redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(dispatch(args), 0)

        payload = json.loads(stdout.getvalue())
        self.assertGreater(payload["count"], 25)
        self.assertEqual(payload["count"], len(payload["symbols"]))
        self.assertEqual(payload["config"]["universe"]["mode"], "sp500")

    def test_train_dispatch_passes_progress_callback(self):
        args = build_parser().parse_args(["train", "--config", "configs/bot.yaml", "--profile", "single_gpu"])

        with patch("ironclad.modeling.trainer.train_model", return_value={"status": "trained"}) as train_model:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(dispatch(args), 0)

        self.assertEqual(train_model.call_args.args[1], "single_gpu")
        self.assertTrue(callable(train_model.call_args.kwargs["progress_callback"]))

    def test_progress_printer_writes_to_stderr(self):
        with redirect_stderr(io.StringIO()) as stderr:
            _progress_printer("data fetch")("fetch_hourly_finished", {"hourly_bars": 10})

        text = stderr.getvalue()
        self.assertIn("data fetch: fetch_hourly_finished", text)
        self.assertIn('"hourly_bars": 10', text)

    def test_model_approve_reports_failed_gate_reasons(self):
        args = build_parser().parse_args(["model", "approve", "run-1", "--config", "configs/bot.yaml"])
        store = Mock()
        store.get_model_run.return_value = {
            "run_id": "run-1",
            "passed_gate": 0,
            "metrics": {"gate_reasons": ["trading_rule_violations"]},
        }
        store.model_approval_blockers.return_value = []

        with patch.multiple(
            "ironclad.cli",
            load_config=Mock(return_value={"state": {"database_path": ":memory:"}}),
            StateStore=Mock(return_value=store),
        ):
            with self.assertRaises(IroncladError) as context:
                dispatch(args)

        self.assertIn("failed the backtest gate", str(context.exception))
        self.assertIn("trading_rule_violations", str(context.exception))

    def test_report_daily_rejects_bad_date(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_parser().parse_args(["report", "daily", "--date", "2026/01/02"])

    def test_api_doc_mentions_parser_command_surfaces(self):
        text = Path("docs/API.md").read_text(encoding="utf-8")
        for command in (
            "config validate",
            "universe validate",
            "data fetch",
            "features build",
            "train",
            "backtest",
            "model approve",
            "trade status",
            "trade once",
            "trade start",
            "trade session start",
            "trade stop",
            "report daily",
            "demo modules",
        ):
            self.assertIn(command, text)

    @contextmanager
    def _mock_trade_dispatch(self, config, runtime):
        store = Mock()
        with patch.multiple(
            "ironclad.cli",
            load_config=Mock(return_value=config),
            StateStore=Mock(return_value=store),
        ), patch("ironclad.trading.runtime.TradingRuntime.from_config", return_value=runtime):
            yield store


if __name__ == "__main__":
    unittest.main()
