"""Command-line interface for Ironclad."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import date, datetime, timezone
from typing import Any, Callable

from .config import get_path, load_config, load_training_profiles, validate_config
from .env import load_env
from .errors import ConfigError, IroncladError
from .state import StateStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ironclad")
    parser.add_argument("--env-file", default=".env")
    subparsers = parser.add_subparsers(dest="command", required=True)

    config = subparsers.add_parser("config")
    config_sub = config.add_subparsers(dest="config_command", required=True)
    config_validate = config_sub.add_parser("validate")
    config_validate.add_argument("--config", default="configs/bot.yaml")

    universe = subparsers.add_parser("universe")
    universe_sub = universe.add_subparsers(dest="universe_command", required=True)
    universe_validate = universe_sub.add_parser("validate")
    universe_validate.add_argument("--config", default="configs/bot.yaml")
    universe_validate.add_argument("--universe", choices=["watchlist", "sp500", "full_market"], default=None)

    data = subparsers.add_parser("data")
    data_sub = data.add_subparsers(dest="data_command", required=True)
    data_fetch = data_sub.add_parser("fetch")
    data_fetch.add_argument("--config", default="configs/bot.yaml")
    data_fetch.add_argument("--profile", choices=["macbook", "single_gpu", "dgx"], default="macbook")

    features = subparsers.add_parser("features")
    features_sub = features.add_subparsers(dest="features_command", required=True)
    features_build = features_sub.add_parser("build")
    features_build.add_argument("--config", default="configs/bot.yaml")
    features_build.add_argument("--profile", choices=["macbook", "single_gpu", "dgx"], default="macbook")

    train = subparsers.add_parser("train")
    train.add_argument("--config", default="configs/bot.yaml")
    train.add_argument("--profile", choices=["macbook", "single_gpu", "dgx"], default="macbook")

    backtest = subparsers.add_parser("backtest")
    backtest.add_argument("--config", default="configs/bot.yaml")
    backtest.add_argument("--model", required=False)

    model = subparsers.add_parser("model")
    model_sub = model.add_subparsers(dest="model_command", required=True)
    approve = model_sub.add_parser("approve")
    approve.add_argument("run_id")
    approve.add_argument("--config", default="configs/bot.yaml")

    trade = subparsers.add_parser("trade")
    trade_sub = trade.add_subparsers(dest="trade_command", required=True)
    trade_start = trade_sub.add_parser("start")
    trade_start.add_argument("--config", default="configs/bot.yaml")
    _add_execution_mode(trade_start)
    trade_stop = trade_sub.add_parser("stop")
    trade_stop.add_argument("--config", default="configs/bot.yaml")
    trade_status = trade_sub.add_parser("status")
    trade_status.add_argument("--config", default="configs/bot.yaml")
    trade_once = trade_sub.add_parser("once")
    trade_once.add_argument("--config", default="configs/bot.yaml")
    trade_once.add_argument("--phase", choices=["buy", "sell", "all"], default="all")
    _add_execution_mode(trade_once)
    trade_session = trade_sub.add_parser("session")
    trade_session_sub = trade_session.add_subparsers(dest="session_command", required=True)
    trade_session_start = trade_session_sub.add_parser("start")
    trade_session_start.add_argument("--config", default="configs/bot.yaml")
    _add_execution_mode(trade_session_start)

    report = subparsers.add_parser("report")
    report_sub = report.add_subparsers(dest="report_command", required=True)
    report_daily = report_sub.add_parser("daily")
    report_daily.add_argument("--config", default="configs/bot.yaml")
    report_daily.add_argument("--date", required=True, type=_report_date)

    demo = subparsers.add_parser("demo")
    demo_sub = demo.add_subparsers(dest="demo_command", required=True)
    demo_sub.add_parser("modules")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_env(args.env_file)
    _configure_ml_logging()
    try:
        return dispatch(args)
    except (ConfigError, IroncladError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def dispatch(args: argparse.Namespace) -> int:
    if args.command == "config" and args.config_command == "validate":
        config = load_config(args.config)
        errors = validate_config(config)
        if errors:
            raise ConfigError("; ".join(errors))
        print(json.dumps({"status": "valid", "config_path": args.config, "config": config}, indent=2, sort_keys=True))
        return 0

    if args.command == "trade":
        config = load_config(args.config)
        store = StateStore(get_path(config, "state.database_path"))
        try:
            if args.trade_command == "stop":
                store.enable_kill_switch("operator stop")
                canceled_open_orders: int | None = None
                cancel_error: str | None = None
                try:
                    from .trading.runtime import TradingRuntime

                    runtime = TradingRuntime.from_config(config, store=store)
                    if runtime.trading_adapter is not None:
                        canceled_open_orders = runtime.trading_adapter.cancel_open_orders()
                except IroncladError as exc:
                    cancel_error = str(exc)
                print(
                    json.dumps(
                        {
                            "kill_switch": "enabled",
                            "canceled_open_orders": canceled_open_orders,
                            "cancel_error": cancel_error,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
                return 0
            if args.trade_command == "status":
                print(json.dumps(store.status(), indent=2, sort_keys=True))
                return 0
            if args.trade_command == "once":
                from .trading.runtime import TradingRuntime

                runtime = TradingRuntime.from_config(config, store=store)
                result = runtime.run_once(phase=args.phase, dry_run=_effective_dry_run(config, args.dry_run))
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
            if args.trade_command == "start":
                from .trading.runtime import TradingRuntime

                runtime = TradingRuntime.from_config(config, store=store)
                _run_forever(runtime, dry_run=_effective_dry_run(config, args.dry_run))
                return 0
            if args.trade_command == "session" and args.session_command == "start":
                from .trading.runtime import TradingRuntime

                runtime = TradingRuntime.from_config(config, store=store)
                _run_forever(runtime, dry_run=_effective_dry_run(config, args.dry_run))
                return 0
        finally:
            store.close()

    if args.command == "report" and args.report_command == "daily":
        from .reporting import generate_daily_report

        config = load_config(args.config)
        store = StateStore(get_path(config, "state.database_path"))
        try:
            result = generate_daily_report(
                config,
                store,
                report_date=args.date,
                trading_adapter=_create_trading_adapter(),
            )
        finally:
            store.close()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "universe" and args.universe_command == "validate":
        config = load_config(args.config)
        if args.universe:
            config = _override_universe(config, args.universe)
        from .universe.service import UniverseService

        service = UniverseService(config)
        symbols = service.resolve()
        print(json.dumps({"count": len(symbols), "symbols": symbols, "config": config}, indent=2, sort_keys=True))
        return 0

    if args.command == "model" and args.model_command == "approve":
        config = load_config(args.config)
        store = StateStore(get_path(config, "state.database_path"))
        try:
            model_run = store.get_model_run(args.run_id)
            if model_run is None:
                raise IroncladError(f"model run not found: {args.run_id}")
            blockers = store.model_approval_blockers(args.run_id, config)
            if blockers:
                raise IroncladError(f"model '{args.run_id}' cannot be approved: {'; '.join(blockers)}")
            if int(model_run.get("passed_gate", 0)) != 1:
                gate_reasons = model_run.get("metrics", {}).get("gate_reasons") or ["approval gate did not pass"]
                raise IroncladError(
                    f"model '{args.run_id}' cannot be approved because it failed the backtest gate: "
                    f"{', '.join(str(reason) for reason in gate_reasons)}"
                )
            if not store.approve_model(args.run_id, current_config=config):
                raise IroncladError(f"model '{args.run_id}' could not be approved")
            print(f"approved model: {args.run_id}")
            return 0
        finally:
            store.close()

    if args.command == "data" and args.data_command == "fetch":
        config = load_config(args.config)
        profiles = load_training_profiles()
        try:
            from .alpaca_io.clients import AlpacaClientFactory
            from .alpaca_io.market_data import AlpacaMarketDataAdapter
            from .alpaca_io.trading import AlpacaTradingAdapter
            from .data import fetch_historical_data

            factory = AlpacaClientFactory()
            market_adapter = AlpacaMarketDataAdapter(
                factory.stock_data_client(),
                feed=get_path(config, "data.feed", "iex"),
            )
            trading_adapter = (
                AlpacaTradingAdapter(factory.trading_client())
                if config["universe"]["mode"] == "full_market"
                else None
            )
            result = fetch_historical_data(
                config,
                args.profile,
                market_adapter,
                trading_adapter,
                progress_callback=_progress_printer("data fetch"),
            )
        except IroncladError as exc:
            result = {
                "status": "blocked",
                "reason": str(exc),
                "profile": args.profile,
                "settings": profiles[args.profile],
                "universe": config["universe"]["mode"],
            }
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "features" and args.features_command == "build":
        from .features import build_features_from_parquet

        config = load_config(args.config)
        result = build_features_from_parquet(config, progress_callback=_progress_printer("features build"))
        result["profile"] = args.profile
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "train":
        from .modeling.trainer import train_model

        config = load_config(args.config)
        result = train_model(config, args.profile, progress_callback=_progress_printer("train"))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "backtest":
        from .backtest.gate import BacktestGate
        from .backtest.model_replay import run_model_replay

        config = load_config(args.config)
        store = StateStore(get_path(config, "state.database_path"))
        try:
            model_run = store.get_model_run(args.model) if args.model else store.get_latest_model_run()
            if model_run is None:
                target = args.model or "latest"
                raise IroncladError(f"model run not found: {target}")
            metrics = run_model_replay(config, model_run)
            metrics["model_run_id"] = model_run["run_id"]
            metrics["replay"] = "feature_parquet"
            metrics["starting_cash"] = 100000.0
            gate = BacktestGate.from_config(config)
            result = gate.evaluate(metrics)
            stored_metrics = dict(result.metrics)
            stored_metrics["gate_reasons"] = result.reasons
            stored_metrics["passed_gate"] = result.passed
            store.register_model(
                model_run["run_id"],
                model_run["artifact_path"],
                model_run["config"],
                stored_metrics,
                passed_gate=result.passed,
            )
        finally:
            store.close()
        print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
        return 0

    if args.command == "demo" and args.demo_command == "modules":
        from examples.module_showcase import run_demo

        run_demo()
        return 0

    raise IroncladError(f"unsupported command: {args.command}")


def _override_universe(config: dict, mode: str) -> dict:
    copied = dict(config)
    copied["universe"] = dict(copied["universe"])
    copied["universe"]["mode"] = mode
    return copied


def _add_execution_mode(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", dest="dry_run", action="store_const", const=True, default=None)
    mode.add_argument("--execute", dest="dry_run", action="store_const", const=False)


def _effective_dry_run(config: dict, cli_dry_run: bool | None) -> bool:
    if cli_dry_run is not None:
        return cli_dry_run
    return bool(get_path(config, "trading.dry_run_default", True))


def _configure_ml_logging() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _progress_printer(command: str) -> Callable[[str, dict[str, Any]], None]:
    def print_progress(step: str, details: dict[str, Any]) -> None:
        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        suffix = f" {json.dumps(details, default=str, sort_keys=True)}" if details else ""
        print(f"[{timestamp}] {command}: {step}{suffix}", file=sys.stderr, flush=True)

    return print_progress


def _report_date(value: str) -> str:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("date must use YYYY-MM-DD") from exc
    return value


def _create_trading_adapter():
    try:
        from .alpaca_io.clients import AlpacaClientFactory
        from .alpaca_io.trading import AlpacaTradingAdapter

        return AlpacaTradingAdapter(AlpacaClientFactory().trading_client())
    except IroncladError:
        return None


def _run_forever(runtime, dry_run: bool) -> None:
    try:
        runtime.run_forever(dry_run=dry_run)
    except KeyboardInterrupt:
        print(json.dumps({"status": "stopped", "reason": "keyboard_interrupt"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    raise SystemExit(main())
