"""Scheduled trading runtime."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from ..alpaca_io.clients import AlpacaClientFactory
from ..alpaca_io.market_data import AlpacaMarketDataAdapter, MarketDataAdapter
from ..alpaca_io.trading import AlpacaTradingAdapter
from ..config import get_path
from ..errors import IroncladError, MissingDependencyError
from ..features import build_latest_feature_rows
from ..modeling.scoring import score_feature_rows
from ..risk import AccountSnapshot, OrderProposal, PositionSnapshot, RiskEngine
from ..state import StateStore
from ..universe import UniverseService
from .decision import Prediction, build_buy_proposals, build_fully_invested_buy_proposals, sell_eligibility
from .reconciliation import reconcile_alpaca_day


class TradingRuntime:
    def __init__(
        self,
        config: dict[str, Any],
        store: StateStore,
        trading_adapter: Any | None = None,
        market_data_adapter: MarketDataAdapter | None = None,
        account: AccountSnapshot | None = None,
        score_rows: Callable[[dict[str, Any], list[dict[str, Any]]], list[float]] | None = None,
        now: Callable[[], datetime] | None = None,
    ):
        self.config = config
        self.store = store
        self.trading_adapter = trading_adapter
        self.market_data_adapter = market_data_adapter
        self.account = account or AccountSnapshot(cash=100000.0, equity=100000.0)
        self.score_rows = score_rows or score_feature_rows
        self.now = now or (lambda: datetime.now(timezone.utc))
        self.risk_engine = RiskEngine(config)
        self.kill_file = Path("var/KILL_SWITCH")

    @classmethod
    def from_config(cls, config: dict[str, Any], store: StateStore) -> "TradingRuntime":
        adapter = None
        market_adapter = None
        factory = AlpacaClientFactory()
        try:
            client = factory.trading_client()
            adapter = AlpacaTradingAdapter(client)
        except (MissingDependencyError, IroncladError):
            adapter = None
        try:
            market_adapter = AlpacaMarketDataAdapter(
                factory.stock_data_client(),
                feed=get_path(config, "data.feed", "iex"),
            )
        except (MissingDependencyError, IroncladError):
            market_adapter = None
        return cls(config=config, store=store, trading_adapter=adapter, market_data_adapter=market_adapter)

    def kill_switch_enabled(self) -> bool:
        return self.store.kill_switch_enabled() or self.kill_file.exists()

    def run_once(self, phase: str = "all", dry_run: bool = True) -> dict[str, Any]:
        if self.kill_switch_enabled():
            return {"status": "blocked", "reason": "kill_switch_enabled", "phase": phase}
        approved_model = self.store.get_approved_model()
        if approved_model is None:
            return {"status": "blocked", "reason": "no_approved_model", "phase": phase}
        if not dry_run and self.trading_adapter is None:
            return {"status": "blocked", "reason": "alpaca_adapter_unavailable", "phase": phase}
        if self.market_data_adapter is None:
            return {"status": "blocked", "reason": "alpaca_market_data_unavailable", "phase": phase}

        market_clock_warning = None
        if get_path(self.config, "trading.regular_hours_only", True) and not _regular_market_hours(self.now()):
            market_clock_warning = "outside_regular_market_hours"
            if not dry_run:
                return {"status": "blocked", "reason": market_clock_warning, "phase": phase}

        reconciliation: dict[str, Any] | None = None
        open_order_keys: set[tuple[str, str]] = set()
        if not dry_run:
            try:
                reconciliation = reconcile_alpaca_day(
                    self.store,
                    self.trading_adapter,
                    _market_date(self.now()),
                )
            except Exception as exc:
                return {
                    "status": "blocked",
                    "reason": "alpaca_reconciliation_failed",
                    "phase": phase,
                    "detail": str(exc),
                }
            try:
                open_order_keys = self._open_order_keys()
            except Exception as exc:
                return {
                    "status": "blocked",
                    "reason": "alpaca_open_orders_unavailable",
                    "phase": phase,
                    "detail": str(exc),
                    "reconciliation": reconciliation,
                }

        try:
            feature_rows = self._latest_feature_rows()
        except IroncladError as exc:
            return {
                "status": "blocked",
                "reason": "market_data_error",
                "phase": phase,
                "detail": str(exc),
            }
        if not feature_rows:
            return {"status": "blocked", "reason": "no_inference_feature_rows", "phase": phase}
        scores = self.score_rows(approved_model, feature_rows)
        predictions = [
            Prediction(symbol=str(row["symbol"]), score=float(score), price=float(row["close"]))
            for row, score in zip(feature_rows, scores, strict=True)
        ]
        decision_time = max(str(row["timestamp"]) for row in feature_rows)
        rows_by_symbol = {str(row["symbol"]).upper(): row for row in feature_rows}
        ranks_by_symbol = {
            prediction.symbol.upper(): rank
            for rank, prediction in enumerate(sorted(predictions, key=lambda item: item.score, reverse=True), start=1)
        }
        for prediction in predictions:
            self.store.record_prediction(
                approved_model["run_id"],
                prediction.symbol,
                prediction.score,
                decision_time,
            )
            feature = rows_by_symbol.get(prediction.symbol.upper(), {})
            self.store.record_decision(
                decision_key=_decision_key(approved_model["run_id"], prediction.symbol, decision_time),
                run_id=approved_model["run_id"],
                symbol=prediction.symbol,
                decision_time=decision_time,
                rank=ranks_by_symbol.get(prediction.symbol.upper()),
                score=prediction.score,
                price=prediction.price,
                phase=phase,
                action_candidate=_action_candidate(prediction, self.config),
                feature_schema_version=str(get_path(self.config, "features.schema_version", "v1")),
                feature_hash=_feature_hash(feature),
                feature=feature,
                universe=self.config.get("universe", {}),
                thresholds={
                    "buy_score_threshold": get_path(self.config, "model.buy_score_threshold", 0),
                    "hold_score_threshold": get_path(self.config, "model.hold_score_threshold", 0),
                },
                risk_context=self.config.get("risk", {}),
            )

        account = self._account_snapshot(dry_run=dry_run)
        positions = self._position_snapshots()
        market_stats = _market_stats_by_symbol(feature_rows)
        result: dict[str, Any] = {
            "status": "dry_run" if dry_run else "submitted",
            "phase": phase,
            "approved_model": approved_model["run_id"],
            "decision_time": decision_time,
            "warnings": [market_clock_warning] if market_clock_warning else [],
            "predictions": [_prediction_dict(prediction) for prediction in predictions],
        }
        if reconciliation is not None:
            result["reconciliation"] = reconciliation
        if phase == "all":
            result["sell_orders"] = self._run_sell_phase(
                predictions=predictions,
                positions=positions,
                decision_time=decision_time,
                dry_run=dry_run,
                open_order_keys=open_order_keys,
            )
            result["buy_orders"] = self._run_buy_phase(
                predictions=predictions,
                account=account,
                positions=positions,
                market_stats=market_stats,
                decision_time=decision_time,
                dry_run=dry_run,
                open_order_keys=open_order_keys,
            )
            return result
        if phase == "buy":
            result["buy_orders"] = self._run_buy_phase(
                predictions=predictions,
                account=account,
                positions=positions,
                market_stats=market_stats,
                decision_time=decision_time,
                dry_run=dry_run,
                open_order_keys=open_order_keys,
            )
        if phase == "sell":
            result["sell_orders"] = self._run_sell_phase(
                predictions=predictions,
                positions=positions,
                decision_time=decision_time,
                dry_run=dry_run,
                open_order_keys=open_order_keys,
            )
        return result

    def run_forever(self, dry_run: bool = False) -> None:
        interval = int(get_path(self.config, "trading.scan_interval_minutes", 60)) * 60
        while True:
            result = self.run_once(phase="all", dry_run=dry_run)
            print(_format_loop_result(result), end="", flush=True)
            if self.kill_switch_enabled():
                return
            time.sleep(interval)

    def _latest_feature_rows(self) -> list[dict[str, Any]]:
        if self.market_data_adapter is None:
            return []
        symbols = UniverseService(self.config, trading_adapter=self.trading_adapter).resolve()
        max_symbols = int(get_path(self.config, "universe.max_symbols", len(symbols)))
        symbols = symbols[:max_symbols]
        if not symbols:
            return []
        end = self.now()
        start = end - timedelta(days=int(get_path(self.config, "trading.inference_history_days", 30)))
        daily = self.market_data_adapter.get_stock_bars(symbols, "1Day", start, end)
        hourly = self.market_data_adapter.get_stock_bars(symbols, "1Hour", start, end)
        return build_latest_feature_rows(
            hourly_bars=[_bar_record(bar) for bar in hourly],
            daily_bars=[_bar_record(bar) for bar in daily],
        )

    def _run_buy_phase(
        self,
        predictions: list[Prediction],
        account: AccountSnapshot,
        positions: list[PositionSnapshot],
        market_stats: dict[str, dict[str, float]],
        decision_time: str,
        dry_run: bool,
        open_order_keys: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        open_order_keys = open_order_keys or set()
        sizing_mode = str(self.config.get("position_sizing", {}).get("mode", "fixed")).lower()
        fully_invested = sizing_mode == "fully_invested"
        proposals = self._buy_proposals(predictions, account, positions)
        allow_top_up_existing = fully_invested and bool(
            self.config.get("position_sizing", {}).get("rebalance_existing_positions", True)
        )
        open_symbols = {position.symbol for position in positions if position.qty > 0}
        daily_buy_count = self.store.count_buy_orders_for_day(decision_time[:10])
        results: list[dict[str, Any]] = []
        for proposal in proposals:
            if (proposal.symbol.upper(), "buy") in open_order_keys:
                results.append(
                    {
                        "symbol": proposal.symbol,
                        "side": "buy",
                        "status": "skipped",
                        "reason": "duplicate_open_order",
                        "score": proposal.score,
                    }
                )
                continue
            if proposal.symbol in open_symbols and not allow_top_up_existing:
                results.append(
                    {
                        "symbol": proposal.symbol,
                        "side": "buy",
                        "status": "skipped",
                        "reason": "already_open",
                        "score": proposal.score,
                    }
                )
                continue
            stats = market_stats.get(proposal.symbol, {})
            decision = self.risk_engine.evaluate_order(
                proposal,
                account,
                positions,
                daily_buy_count=daily_buy_count,
                market_stats=stats,
            )
            self.store.record_risk_decision(
                proposal.symbol,
                "buy",
                decision.allowed,
                decision.reason,
                {"proposal": _proposal_dict(proposal), "details": decision.details},
            )
            item = {
                "symbol": proposal.symbol,
                "side": "buy",
                "notional": proposal.notional,
                "score": proposal.score,
                "reason": proposal.reason,
                "risk_reason": decision.reason,
            }
            if not decision.allowed:
                item["status"] = "blocked"
                results.append(item)
                continue
            notional = float(decision.details.get("notional", proposal.notional or 0))
            price = proposal.price or stats.get("price") or 0
            if dry_run:
                item["status"] = "would_submit"
                results.append(item)
                if price > 0 and notional > 0:
                    _add_or_update_position(
                        positions,
                        proposal.symbol,
                        notional=notional,
                        price=price,
                        opened_at=decision_time,
                    )
                    open_symbols.add(proposal.symbol)
                    account = AccountSnapshot(cash=account.cash - notional, equity=account.equity)
                    daily_buy_count += 1
                continue
            client_order_id = _client_order_id(
                proposal.symbol,
                "buy",
                decision_time,
                notional=notional,
            )
            order = self.trading_adapter.submit_market_order(
                proposal.symbol,
                "buy",
                notional=notional,
                client_order_id=client_order_id,
            )
            order_client_id = order.client_order_id or client_order_id
            self.store.record_order(
                symbol=proposal.symbol,
                side="buy",
                status=order.status,
                notional=notional,
                client_order_id=order_client_id,
                alpaca_order_id=order.alpaca_order_id,
                raw=order.raw,
            )
            order_status = order.status.lower()
            if not _is_terminal_order_status(order_status):
                open_symbols.add(proposal.symbol)
                open_order_keys.add((proposal.symbol.upper(), "buy"))
                account = AccountSnapshot(cash=account.cash - notional, equity=account.equity)
                daily_buy_count += 1
            item["status"] = order.status
            item["alpaca_order_id"] = order.alpaca_order_id
            item["client_order_id"] = order_client_id
            results.append(item)
        return results

    def _buy_proposals(
        self,
        predictions: list[Prediction],
        account: AccountSnapshot,
        positions: list[PositionSnapshot],
    ) -> list[OrderProposal]:
        sizing = self.config.get("position_sizing", {})
        if str(sizing.get("mode", "fixed")).lower() == "fully_invested":
            return build_fully_invested_buy_proposals(predictions, account, positions, self.config)
        return build_buy_proposals(
            predictions,
            default_notional=float(sizing["default_order_notional"]),
            top_n=int(self.config["trading"]["buy_top_n"]),
            min_score=float(self.config["model"].get("buy_score_threshold", 0)),
            confidence_scale=bool(sizing.get("confidence_scale", True)),
            min_notional=float(sizing.get("min_order_notional", 0)),
            max_notional=float(sizing.get("max_order_notional", 0)),
        )

    def _open_order_keys(self) -> set[tuple[str, str]]:
        keys: set[tuple[str, str]] = set()
        for order in self.store.list_open_orders():
            key = _open_order_key(order)
            if key is not None:
                keys.add(key)
        if self.trading_adapter is not None:
            for order in self.trading_adapter.list_orders(status="open", nested=True):
                key = _open_order_key(order)
                if key is not None:
                    keys.add(key)
        return keys

    def _run_sell_phase(
        self,
        predictions: list[Prediction],
        positions: list[PositionSnapshot],
        decision_time: str,
        dry_run: bool,
        open_order_keys: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        open_order_keys = open_order_keys or set()
        prices = {prediction.symbol: prediction.price for prediction in predictions if prediction.price is not None}
        scores = {prediction.symbol: prediction.score for prediction in predictions}
        results: list[dict[str, Any]] = []
        for position in positions:
            price = prices.get(position.symbol)
            if price is None:
                continue
            high_watermark = max(position.high_watermark or price, price)
            current_position = PositionSnapshot(
                symbol=position.symbol,
                qty=position.qty,
                avg_entry_price=position.avg_entry_price,
                opened_at=position.opened_at,
                market_value=position.qty * price,
                high_watermark=high_watermark,
            )
            if self.store.has_order_for_day(position.symbol, "buy", decision_time[:10]):
                self.store.record_risk_decision(
                    position.symbol,
                    "sell",
                    False,
                    "same_day_buy_order_blocked",
                    {"decision_time": decision_time},
                )
                results.append(
                    {
                        "symbol": position.symbol,
                        "side": "sell",
                        "qty": position.qty,
                        "status": "blocked",
                        "risk_reason": "same_day_buy_order_blocked",
                    }
                )
                continue
            if not sell_eligibility(position.opened_at, decision_time):
                self.store.record_risk_decision(
                    position.symbol,
                    "sell",
                    False,
                    "same_day_sell_blocked",
                    {"opened_at": position.opened_at, "decision_time": decision_time},
                )
                results.append(
                    {
                        "symbol": position.symbol,
                        "side": "sell",
                        "qty": position.qty,
                        "status": "blocked",
                        "risk_reason": "same_day_sell_blocked",
                    }
                )
                continue
            decision = self.risk_engine.evaluate_exit(
                current_position,
                current_price=price,
                model_score=scores.get(position.symbol),
                now=self.now(),
            )
            self.store.record_risk_decision(
                position.symbol,
                "sell",
                decision.allowed,
                decision.reason,
                {"price": price, "score": scores.get(position.symbol), "details": decision.details},
            )
            item = {
                "symbol": position.symbol,
                "side": "sell",
                "qty": position.qty,
                "score": scores.get(position.symbol),
                "risk_reason": decision.reason,
            }
            if not decision.allowed:
                item["status"] = "held"
                results.append(item)
                continue
            if dry_run:
                item["status"] = "would_submit"
                results.append(item)
                continue
            if (position.symbol.upper(), "sell") in open_order_keys:
                item["status"] = "skipped"
                item["reason"] = "duplicate_open_order"
                results.append(item)
                continue
            client_order_id = _client_order_id(
                position.symbol,
                "sell",
                decision_time,
                qty=position.qty,
            )
            order = self.trading_adapter.submit_market_order(
                position.symbol,
                "sell",
                qty=position.qty,
                client_order_id=client_order_id,
            )
            order_client_id = order.client_order_id or client_order_id
            self.store.record_order(
                symbol=position.symbol,
                side="sell",
                status=order.status,
                qty=position.qty,
                client_order_id=order_client_id,
                alpaca_order_id=order.alpaca_order_id,
                raw=order.raw,
            )
            if not _is_terminal_order_status(order.status):
                open_order_keys.add((position.symbol.upper(), "sell"))
            item["status"] = order.status
            item["alpaca_order_id"] = order.alpaca_order_id
            item["client_order_id"] = order_client_id
            results.append(item)
        return results

    def _account_snapshot(self, dry_run: bool) -> AccountSnapshot:
        if self.trading_adapter is None:
            return self.account
        try:
            account = self.trading_adapter.get_account()
        except Exception:
            if dry_run:
                return self.account
            raise
        return AccountSnapshot(
            cash=_read_float(account, "cash", self.account.cash),
            equity=_read_float(account, "equity", self.account.equity),
        )

    def _position_snapshots(self) -> list[PositionSnapshot]:
        snapshots: list[PositionSnapshot] = []
        for raw in self.store.list_positions():
            symbol = str(_read(raw, "symbol", "")).upper()
            if not symbol:
                continue
            qty = _read_float(raw, "qty", 0)
            if qty <= 0:
                continue
            avg_entry_price = _read_float(raw, "avg_entry_price", 0)
            market_value = _read_optional_float(raw, "market_value")
            high_watermark = _read_optional_float(raw, "high_watermark")
            opened_at = str(_read(raw, "opened_at", self.now().isoformat()))
            snapshots.append(
                PositionSnapshot(
                    symbol=symbol,
                    qty=qty,
                    avg_entry_price=avg_entry_price,
                    opened_at=opened_at,
                    market_value=market_value,
                    high_watermark=high_watermark,
                )
            )
        return snapshots


def _bar_record(bar: Any) -> dict[str, Any]:
    if isinstance(bar, dict):
        return bar
    return {
        "symbol": bar.symbol,
        "timestamp": bar.timestamp,
        "open": bar.open,
        "high": bar.high,
        "low": bar.low,
        "close": bar.close,
        "volume": bar.volume,
        "timeframe": bar.timeframe,
    }


def _market_stats_by_symbol(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for row in rows:
        symbol = str(row["symbol"])
        price = float(row["close"])
        stats[symbol] = {
            "price": price,
            "avg_dollar_volume": float(row.get("daily_close", price)) * float(row.get("daily_volume", 0)),
        }
    return stats


def _format_loop_result(result: dict[str, Any]) -> str:
    return json.dumps(result, indent=2, sort_keys=True) + "\n\n"


def _regular_market_hours(now: datetime) -> bool:
    eastern = now.astimezone(ZoneInfo("America/New_York"))
    if eastern.weekday() >= 5:
        return False
    minutes = eastern.hour * 60 + eastern.minute
    return 9 * 60 + 30 <= minutes < 16 * 60


def _market_date(now: datetime) -> str:
    return now.astimezone(ZoneInfo("America/New_York")).date().isoformat()


def _client_order_id(
    symbol: str,
    side: str,
    decision_time: str,
    notional: float | None = None,
    qty: float | None = None,
) -> str:
    normalized_symbol = symbol.upper()
    normalized_side = side.lower()
    payload = {
        "symbol": normalized_symbol,
        "side": normalized_side,
        "decision_time": decision_time,
        "notional": None if notional is None else f"{float(notional):.2f}",
        "qty": None if qty is None else f"{float(qty):.8f}",
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    date_token = "".join(ch for ch in decision_time[:10] if ch.isdigit()) or "00000000"
    symbol_token = "".join(ch for ch in normalized_symbol if ch.isalnum())[:8] or "UNKNOWN"
    side_token = normalized_side[:1] or "x"
    return f"ic-{date_token}-{side_token}-{symbol_token}-{digest[:16]}"


def _open_order_key(order: Any) -> tuple[str, str] | None:
    symbol = str(_read(order, "symbol", "")).upper()
    side = _normalized_text(_read(order, "side", ""))
    status = _normalized_text(_read(order, "status", ""))
    if not symbol or side not in {"buy", "sell"}:
        return None
    if _is_terminal_order_status(status):
        return None
    return symbol, side


def _is_terminal_order_status(status: Any) -> bool:
    return _normalized_text(status) in {
        "filled",
        "canceled",
        "cancelled",
        "expired",
        "rejected",
        "replaced",
        "done_for_day",
    }


def _decision_key(run_id: str, symbol: str, decision_time: str) -> str:
    return hashlib.sha256(f"{run_id}:{symbol.upper()}:{decision_time}".encode("utf-8")).hexdigest()


def _feature_hash(feature: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(feature, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _action_candidate(prediction: Prediction, config: dict[str, Any]) -> str:
    if prediction.score >= float(get_path(config, "model.buy_score_threshold", 0)):
        return "buy"
    if prediction.score <= float(get_path(config, "model.hold_score_threshold", 0)):
        return "sell_candidate"
    return "hold"


def _add_or_update_position(
    positions: list[PositionSnapshot],
    symbol: str,
    notional: float,
    price: float,
    opened_at: str,
) -> PositionSnapshot:
    added_qty = notional / price
    for index, position in enumerate(positions):
        if position.symbol != symbol:
            continue
        existing_value = position.qty * position.avg_entry_price
        new_qty = position.qty + added_qty
        avg_entry_price = (existing_value + notional) / new_qty if new_qty else price
        market_value = (position.market_value or position.qty * price) + notional
        updated = PositionSnapshot(
            symbol=symbol,
            qty=new_qty,
            avg_entry_price=avg_entry_price,
            opened_at=position.opened_at,
            market_value=market_value,
            high_watermark=max(position.high_watermark or price, price),
        )
        positions[index] = updated
        return updated
    created = PositionSnapshot(
        symbol=symbol,
        qty=added_qty,
        avg_entry_price=price,
        opened_at=opened_at,
        market_value=notional,
        high_watermark=price,
    )
    positions.append(created)
    return created


def _read(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _normalized_text(value: Any) -> str:
    if hasattr(value, "value"):
        value = value.value
    text = str(value)
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.lower()


def _read_float(value: Any, name: str, default: float) -> float:
    raw = _read(value, name, default)
    if raw is None:
        return default
    return float(raw)


def _read_optional_float(value: Any, name: str) -> float | None:
    raw = _read(value, name, None)
    if raw is None:
        return None
    return float(raw)


def _prediction_dict(prediction: Prediction) -> dict[str, Any]:
    return {
        "symbol": prediction.symbol,
        "score": prediction.score,
        "price": prediction.price,
    }


def _proposal_dict(proposal: OrderProposal) -> dict[str, Any]:
    return {
        "symbol": proposal.symbol,
        "side": proposal.side,
        "notional": proposal.notional,
        "qty": proposal.qty,
        "price": proposal.price,
        "score": proposal.score,
        "reason": proposal.reason,
    }
