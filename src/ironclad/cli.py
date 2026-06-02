"""Command-line interface for Ironclad."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    trade_start.add_argument("--dry-run", action="store_true")
    trade_stop = trade_sub.add_parser("stop")
    trade_stop.add_argument("--config", default="configs/bot.yaml")
    trade_status = trade_sub.add_parser("status")
    trade_status.add_argument("--config", default="configs/bot.yaml")
    trade_once = trade_sub.add_parser("once")
    trade_once.add_argument("--config", default="configs/bot.yaml")
    trade_once.add_argument("--phase", choices=["buy", "sell", "all"], default="all")
    trade_once.add_argument("--dry-run", action="store_true")

    demo = subparsers.add_parser("demo")
    demo_sub = demo.add_subparsers(dest="demo_command", required=True)
    demo_sub.add_parser("modules")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    load_env(args.env_file)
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
        print(f"valid config: {args.config}")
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
                result = runtime.run_once(phase=args.phase, dry_run=args.dry_run)
                print(json.dumps(result, indent=2, sort_keys=True))
                return 0
            if args.trade_command == "start":
                from .trading.runtime import TradingRuntime

                runtime = TradingRuntime.from_config(config, store=store)
                runtime.run_forever(dry_run=args.dry_run)
                return 0
        finally:
            store.close()

    if args.command == "universe" and args.universe_command == "validate":
        config = load_config(args.config)
        if args.universe:
            config = _override_universe(config, args.universe)
        from .universe.service import UniverseService

        service = UniverseService(config)
        symbols = service.resolve_without_remote()
        print(json.dumps({"count": len(symbols), "symbols": symbols[:25]}, indent=2))
        return 0

    if args.command == "model" and args.model_command == "approve":
        config = load_config(args.config)
        store = StateStore(get_path(config, "state.database_path"))
        try:
            if not store.approve_model(args.run_id):
                raise IroncladError(f"model '{args.run_id}' does not exist or did not pass the gate")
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
            result = fetch_historical_data(config, args.profile, market_adapter, trading_adapter)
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
        result = build_features_from_parquet(config)
        result["profile"] = args.profile
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "train":
        from .modeling.trainer import train_model

        config = load_config(args.config)
        result = train_model(config, args.profile)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

    if args.command == "backtest":
        from .backtest.gate import BacktestGate

        config = load_config(args.config)
        gate = BacktestGate.from_config(config)
        result = gate.evaluate({"total_return": 0.01, "sharpe": 0.3, "max_drawdown_pct": 10, "trades": 25})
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


if __name__ == "__main__":
    raise SystemExit(main())
