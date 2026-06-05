"""Daily report generation."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ..config import get_path
from ..state import StateStore
from ..trading.reconciliation import reconcile_alpaca_day


CSV_FIELDS = [
    "report_date",
    "row_type",
    "timestamp",
    "decision_time",
    "run_id",
    "symbol",
    "side",
    "status",
    "allowed",
    "reason",
    "score",
    "rank",
    "qty",
    "notional",
    "price",
    "avg_entry_price",
    "current_price",
    "market_value",
    "unrealized_pl",
    "cash",
    "equity",
    "buying_power",
    "daily_pnl",
    "high_watermark",
    "entry_value",
    "order_id",
    "alpaca_order_id",
    "client_order_id",
    "fill_id",
    "filled_at",
    "opened_at",
    "updated_at",
    "context_json",
    "raw_json",
    "metric_name",
    "metric_scope",
    "metric_value",
    "metric_unit",
    "numerator",
    "denominator",
    "top_k",
    "outcome",
    "return_pct",
    "pnl",
    "slippage_bps",
    "turnover_pct",
    "drawdown_pct",
    "blocked_count",
    "predictions_count",
    "orders_count",
    "fills_count",
    "outcomes_count",
    "avg_score",
    "traded_notional",
    "latency_minutes",
    "next_hour_return",
    "next_close_return",
    "blocked_opportunity_return",
]


def generate_daily_report(
    config: dict[str, Any],
    store: StateStore,
    report_date: str,
    trading_adapter: Any | None = None,
) -> dict[str, Any]:
    """Reconcile optional Alpaca state and write daily Markdown/CSV reports."""

    date.fromisoformat(report_date)
    reconciliation = {"status": "skipped", "reason": "alpaca_adapter_unavailable"}
    if trading_adapter is not None:
        reconciliation = reconcile_alpaca_day(store, trading_adapter, report_date)
    _update_decision_outcomes_from_accounting(store, report_date)

    payload = _daily_payload(store, report_date, reconciliation)
    root = Path(get_path(config, "reports.root", "reports"))
    root.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    if bool(get_path(config, "reports.daily_markdown", True)):
        markdown_path = root / f"{report_date}.md"
        markdown_path.write_text(_render_markdown(payload), encoding="utf-8")
        outputs["markdown"] = str(markdown_path)
    if bool(get_path(config, "reports.daily_csv", True)):
        csv_path = root / f"{report_date}.csv"
        _write_csv(csv_path, payload["csv_rows"])
        outputs["csv"] = str(csv_path)
    return {
        "status": "reported",
        "date": report_date,
        "outputs": outputs,
        "reconciliation": reconciliation,
        "counts": payload["counts"],
    }


def _update_decision_outcomes_from_accounting(store: StateStore, report_date: str) -> None:
    decisions = store.list_decisions_for_day(report_date)
    orders_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fills_by_symbol: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for order in store.list_orders_for_day(report_date):
        if order.get("symbol"):
            orders_by_symbol[str(order["symbol"]).upper()].append(order)
    for fill in store.list_fills_for_day(report_date):
        if fill.get("symbol"):
            fills_by_symbol[str(fill["symbol"]).upper()].append(fill)

    for decision in decisions:
        symbol = str(decision.get("symbol", "")).upper()
        if not symbol:
            continue
        order = orders_by_symbol.get(symbol, [None])[-1]
        fill = fills_by_symbol.get(symbol, [None])[-1]
        if order is None and fill is None:
            continue
        decision_price = _float_or_none(decision.get("price"))
        fill_price = _float_or_none(fill.get("price")) if fill else None
        side = str((fill or order or {}).get("side", "buy")).lower()
        slippage = (
            _execution_slippage_bps(decision_price, fill_price, side)
            if decision_price is not None and fill_price is not None
            else None
        )
        store.upsert_decision_outcome(
            int(decision["id"]),
            fill_status=str((order or {}).get("status") or (fill and "filled") or ""),
            slippage=slippage,
            fill_latency_minutes=_latency_minutes(decision.get("decision_time"), fill.get("filled_at") if fill else None),
        )


def _daily_payload(store: StateStore, report_date: str, reconciliation: dict[str, Any]) -> dict[str, Any]:
    status = store.status()
    predictions = store.list_predictions_for_day(report_date)
    decisions = store.list_decisions_for_day(report_date)
    decision_outcomes = store.list_decision_outcomes_for_day(report_date)
    risk_decisions = store.list_risk_decisions_for_day(report_date)
    orders = store.list_orders_for_day(report_date)
    fills = store.list_fills_for_day(report_date)
    positions = store.list_positions()
    snapshots = store.list_account_snapshots_for_day(report_date)
    start_equity = _first_number(snapshots, "equity")
    end_equity = _last_number(snapshots, "equity")
    daily_pnl = end_equity - start_equity if start_equity is not None and end_equity is not None else None
    metrics = _compute_metrics(predictions, decision_outcomes, risk_decisions, orders, fills, snapshots)
    counts = {
        "predictions": len(predictions),
        "decisions": len(decisions),
        "decision_outcomes": len(decision_outcomes),
        "risk_decisions": len(risk_decisions),
        "blocked_decisions": metrics["summary"]["blocked_decisions"],
        "orders": len(orders),
        "fills": len(fills),
        "positions": len(positions),
        "account_snapshots": len(snapshots),
    }
    summary = {
        "report_date": report_date,
        "database_path": status["database_path"],
        "approved_model": (status["approved_model"] or {}).get("run_id"),
        "kill_switch": status["kill_switch"],
        "start_equity": start_equity,
        "end_equity": end_equity,
        "daily_pnl": daily_pnl,
        "cash": _last_number(snapshots, "cash"),
        "open_positions": len(positions),
        "hit_rate_pct": metrics["summary"]["hit_rate_pct"],
        "turnover_pct": metrics["summary"]["turnover_pct"],
        "max_drawdown_pct": metrics["summary"]["max_drawdown_pct"],
        "avg_slippage_bps": metrics["summary"]["avg_slippage_bps"],
        "blocked_decisions": metrics["summary"]["blocked_decisions"],
    }
    return {
        "report_date": report_date,
        "summary": summary,
        "counts": counts,
        "predictions": predictions,
        "decisions": decisions,
        "decision_outcomes": decision_outcomes,
        "risk_decisions": risk_decisions,
        "orders": orders,
        "fills": fills,
        "positions": positions,
        "account_snapshots": snapshots,
        "metrics": metrics,
        "reconciliation": reconciliation,
        "csv_rows": _csv_rows(
            report_date,
            summary,
            predictions,
            decisions,
            decision_outcomes,
            risk_decisions,
            orders,
            fills,
            positions,
            snapshots,
            metrics,
        ),
    }


def _csv_rows(
    report_date: str,
    summary: dict[str, Any],
    predictions: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
    decision_outcomes: list[dict[str, Any]],
    risk_decisions: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    fills: list[dict[str, Any]],
    positions: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
    metrics: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, value in summary.items():
        rows.append(_row(report_date, "summary", reason=key, status=value))
    ranks: dict[str, int] = defaultdict(int)
    for prediction in predictions:
        ranks[str(prediction["decision_time"])] += 1
        rows.append(
            _row(
                report_date,
                "prediction",
                timestamp=prediction.get("created_at"),
                decision_time=prediction.get("decision_time"),
                run_id=prediction.get("run_id"),
                symbol=prediction.get("symbol"),
                score=prediction.get("score"),
                rank=ranks[str(prediction["decision_time"])],
            )
        )
    for decision in decisions:
        rows.append(
            _row(
                report_date,
                "decision",
                timestamp=decision.get("created_at"),
                decision_time=decision.get("decision_time"),
                run_id=decision.get("run_id"),
                symbol=decision.get("symbol"),
                side=decision.get("action_candidate"),
                score=decision.get("score"),
                rank=decision.get("rank"),
                price=decision.get("price"),
                context_json=_json(decision.get("risk_context_json")),
                raw_json=_json(
                    {
                        "decision_key": decision.get("decision_key"),
                        "phase": decision.get("phase"),
                        "feature_schema_version": decision.get("feature_schema_version"),
                        "feature_hash": decision.get("feature_hash"),
                        "feature": decision.get("feature_json"),
                        "universe": decision.get("universe_json"),
                        "thresholds": decision.get("thresholds_json"),
                    }
                ),
            )
        )
    for outcome in decision_outcomes:
        rows.append(
            _row(
                report_date,
                "decision_outcome",
                timestamp=outcome.get("updated_at"),
                decision_time=outcome.get("decision_time"),
                run_id=outcome.get("run_id"),
                symbol=outcome.get("symbol"),
                side=outcome.get("action_candidate"),
                status=outcome.get("fill_status"),
                score=outcome.get("score"),
                rank=outcome.get("rank"),
                price=outcome.get("price"),
                outcome=_outcome_label(outcome),
                return_pct=_outcome_return_pct(outcome),
                pnl=outcome.get("realized_exit_pnl"),
                slippage_bps=outcome.get("slippage"),
                latency_minutes=outcome.get("fill_latency_minutes"),
                next_hour_return=outcome.get("next_hour_return"),
                next_close_return=outcome.get("next_close_return"),
                blocked_opportunity_return=outcome.get("blocked_opportunity_return"),
            )
        )
    for decision in risk_decisions:
        rows.append(
            _row(
                report_date,
                "risk_decision",
                timestamp=decision.get("created_at"),
                symbol=decision.get("symbol"),
                side=decision.get("action"),
                allowed=decision.get("allowed"),
                reason=decision.get("reason"),
                context_json=_json(decision.get("context_json")),
            )
        )
    for order in orders:
        rows.append(
            _row(
                report_date,
                "order",
                timestamp=order.get("submitted_at"),
                symbol=order.get("symbol"),
                side=order.get("side"),
                status=order.get("status"),
                qty=order.get("qty"),
                notional=order.get("notional"),
                order_id=order.get("id"),
                alpaca_order_id=order.get("alpaca_order_id"),
                client_order_id=order.get("client_order_id"),
                raw_json=_json(order.get("raw_json")),
            )
        )
    for fill in fills:
        rows.append(
            _row(
                report_date,
                "fill",
                timestamp=fill.get("filled_at"),
                symbol=fill.get("symbol"),
                side=fill.get("side"),
                qty=fill.get("qty"),
                price=fill.get("price"),
                order_id=fill.get("order_id"),
                alpaca_order_id=fill.get("alpaca_order_id"),
                fill_id=fill.get("id"),
                filled_at=fill.get("filled_at"),
                raw_json=_json(fill.get("raw_json")),
            )
        )
    for position in positions:
        qty = _float_or_none(position.get("qty"))
        avg = _float_or_none(position.get("avg_entry_price"))
        rows.append(
            _row(
                report_date,
                "position",
                timestamp=position.get("updated_at"),
                symbol=position.get("symbol"),
                qty=qty,
                avg_entry_price=avg,
                current_price=position.get("current_price"),
                market_value=position.get("market_value"),
                unrealized_pl=position.get("unrealized_pl"),
                high_watermark=position.get("high_watermark"),
                entry_value=qty * avg if qty is not None and avg is not None else None,
                opened_at=position.get("opened_at"),
                updated_at=position.get("updated_at"),
                raw_json=_json(position.get("raw_json")),
            )
        )
    for snapshot in snapshots:
        rows.append(
            _row(
                report_date,
                "account_snapshot",
                timestamp=snapshot.get("snapshot_at"),
                cash=snapshot.get("cash"),
                equity=snapshot.get("equity"),
                buying_power=snapshot.get("buying_power"),
                market_value=snapshot.get("portfolio_value"),
                raw_json=_json(snapshot.get("raw_json")),
            )
        )
    rows.extend(_metric_csv_rows(report_date, metrics))
    return rows


def _render_markdown(payload: dict[str, Any]) -> str:
    summary = payload["summary"]
    counts = payload["counts"]
    reconciliation = payload["reconciliation"]
    lines = [
        f"# Ironclad Daily Report - {payload['report_date']}",
        "",
        "## Summary",
        "",
        f"- Approved model: {_display(summary.get('approved_model'))}",
        f"- Start equity: {_money(summary.get('start_equity'))}",
        f"- End equity: {_money(summary.get('end_equity'))}",
        f"- Daily P&L: {_money(summary.get('daily_pnl'))}",
        f"- Cash: {_money(summary.get('cash'))}",
        f"- Open positions: {summary.get('open_positions', 0)}",
        f"- Orders / fills: {counts['orders']} / {counts['fills']}",
        f"- Predictions / decisions / outcomes: {counts['predictions']} / {counts['decisions']} / {counts['decision_outcomes']}",
        f"- Risk decisions / blocked: {counts['risk_decisions']} / {counts['blocked_decisions']}",
        f"- Hit rate: {_percent(summary.get('hit_rate_pct'))}",
        f"- Turnover: {_percent(summary.get('turnover_pct'))}",
        f"- Max drawdown: {_percent(summary.get('max_drawdown_pct'))}",
        f"- Avg slippage: {_bps(summary.get('avg_slippage_bps'))}",
        f"- Reconciliation: {reconciliation.get('status')}",
        "",
        "## What Happened Today",
        "",
        *_narrative(payload),
        "",
        "## Needs Attention",
        "",
        *_attention(payload),
        "",
        "## Report Metrics",
        "",
        *_metric_summary_table(payload["metrics"]),
        "",
        "## Top-K Outcomes",
        "",
        *_top_k_table(payload["metrics"]["top_k"]),
        "",
        "## Per-Symbol Metrics",
        "",
        *_per_symbol_table(payload["metrics"]["per_symbol"]),
        "",
        "## Decision Outcomes",
        "",
        *_decision_outcome_table(payload["decision_outcomes"]),
        "",
        "## Model Signals",
        "",
        *_prediction_table(payload["predictions"]),
        "",
        "## Orders",
        "",
        *_order_table(payload["orders"]),
        "",
        "## Fills",
        "",
        *_fill_table(payload["fills"]),
        "",
        "## Open Positions",
        "",
        *_position_table(payload["positions"]),
        "",
        "## Risk Notes",
        "",
        *_risk_summary(payload["risk_decisions"]),
        "",
    ]
    return "\n".join(lines)


def _narrative(payload: dict[str, Any]) -> list[str]:
    orders = payload["orders"]
    fills = payload["fills"]
    positions = payload["positions"]
    if not orders and not fills:
        return ["- No submitted orders or fills were recorded for this report date."]
    buys = sum(1 for order in orders if str(order.get("side")).lower() == "buy")
    sells = sum(1 for order in orders if str(order.get("side")).lower() == "sell")
    return [
        f"- Recorded {len(orders)} orders: {buys} buys and {sells} sells.",
        f"- Recorded {len(fills)} fill summaries from Alpaca reconciliation.",
        f"- Current Alpaca-synced open positions: {len(positions)}.",
    ]


def _attention(payload: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    if payload["reconciliation"].get("status") != "reconciled":
        notes.append("- Alpaca reconciliation did not run; accounting may only reflect local audit records.")
    if payload["orders"] and not payload["fills"]:
        notes.append("- Orders exist but no fills were recorded yet; check Alpaca order status.")
    if not payload["account_snapshots"]:
        notes.append("- No account snapshot was recorded, so daily P&L cannot be computed.")
    blocked = [decision for decision in payload["risk_decisions"] if not int(decision.get("allowed", 0))]
    if blocked:
        notes.append(f"- {len(blocked)} risk decisions blocked actions today.")
    return notes or ["- No report-level warnings."]


def _compute_metrics(
    predictions: list[dict[str, Any]],
    decision_outcomes: list[dict[str, Any]],
    risk_decisions: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    fills: list[dict[str, Any]],
    snapshots: list[dict[str, Any]],
) -> dict[str, Any]:
    eligible = [_outcome_hit(outcome) for outcome in decision_outcomes]
    eligible = [hit for hit in eligible if hit is not None]
    hit_count = sum(1 for hit in eligible if hit)
    blocked = [decision for decision in risk_decisions if not int(decision.get("allowed", 0))]
    slippage_records = _slippage_records(decision_outcomes, risk_decisions, fills)
    slippage_values = [record["slippage_bps"] for record in slippage_records]
    traded_notional = _traded_notional(fills, orders)
    end_equity = _last_number(snapshots, "equity")
    turnover_pct = traded_notional / end_equity * 100 if end_equity and end_equity > 0 else None
    top_k = _top_k_metrics(decision_outcomes)
    return {
        "summary": {
            "hit_rate_pct": _rate(hit_count, len(eligible)),
            "hit_count": hit_count,
            "hit_sample_count": len(eligible),
            "turnover_pct": turnover_pct,
            "traded_notional": traded_notional,
            "max_drawdown_pct": _max_drawdown_pct(snapshots),
            "avg_slippage_bps": _average(slippage_values),
            "slippage_sample_count": len(slippage_values),
            "blocked_decisions": len(blocked),
        },
        "top_k": top_k,
        "blocked_by_reason": _blocked_counts(blocked, "reason"),
        "blocked_by_symbol": _blocked_counts(blocked, "symbol"),
        "per_symbol": _per_symbol_metrics(
            predictions,
            decision_outcomes,
            risk_decisions,
            orders,
            fills,
            slippage_records,
        ),
    }


def _metric_csv_rows(report_date: str, metrics: dict[str, Any]) -> list[dict[str, Any]]:
    summary = metrics["summary"]
    rows = [
        _row(
            report_date,
            "metric",
            metric_name="hit_rate_pct",
            metric_scope="overall",
            metric_value=summary.get("hit_rate_pct"),
            metric_unit="pct",
            numerator=summary.get("hit_count"),
            denominator=summary.get("hit_sample_count"),
        ),
        _row(
            report_date,
            "metric",
            metric_name="turnover_pct",
            metric_scope="overall",
            metric_value=summary.get("turnover_pct"),
            metric_unit="pct",
            turnover_pct=summary.get("turnover_pct"),
            traded_notional=summary.get("traded_notional"),
        ),
        _row(
            report_date,
            "metric",
            metric_name="max_drawdown_pct",
            metric_scope="overall",
            metric_value=summary.get("max_drawdown_pct"),
            metric_unit="pct",
            drawdown_pct=summary.get("max_drawdown_pct"),
        ),
        _row(
            report_date,
            "metric",
            metric_name="avg_slippage_bps",
            metric_scope="overall",
            metric_value=summary.get("avg_slippage_bps"),
            metric_unit="bps",
            denominator=summary.get("slippage_sample_count"),
            slippage_bps=summary.get("avg_slippage_bps"),
        ),
        _row(
            report_date,
            "metric",
            metric_name="blocked_decisions",
            metric_scope="overall",
            metric_value=summary.get("blocked_decisions"),
            metric_unit="count",
            blocked_count=summary.get("blocked_decisions"),
        ),
    ]
    for item in metrics["top_k"]:
        rows.append(
            _row(
                report_date,
                "top_k_metric",
                metric_name="hit_rate_pct",
                metric_scope="top_k",
                metric_value=item.get("hit_rate_pct"),
                metric_unit="pct",
                numerator=item.get("hits"),
                denominator=item.get("count"),
                top_k=item.get("k"),
            )
        )
    for item in metrics["blocked_by_reason"]:
        rows.append(
            _row(
                report_date,
                "blocked_count",
                metric_name="blocked_decisions",
                metric_scope="reason",
                reason=item["name"],
                metric_value=item["count"],
                metric_unit="count",
                blocked_count=item["count"],
            )
        )
    for item in metrics["per_symbol"]:
        rows.append(
            _row(
                report_date,
                "per_symbol_metric",
                symbol=item["symbol"],
                metric_name="symbol_summary",
                metric_scope="symbol",
                metric_value=item.get("hit_rate_pct"),
                metric_unit="pct",
                predictions_count=item.get("predictions_count"),
                orders_count=item.get("orders_count"),
                fills_count=item.get("fills_count"),
                outcomes_count=item.get("outcomes_count"),
                blocked_count=item.get("blocked_count"),
                avg_score=item.get("avg_score"),
                traded_notional=item.get("traded_notional"),
                slippage_bps=item.get("avg_slippage_bps"),
                return_pct=item.get("avg_return_pct"),
                pnl=item.get("pnl"),
            )
        )
    return rows


def _metric_summary_table(metrics: dict[str, Any]) -> list[str]:
    summary = metrics["summary"]
    rows = [
        ("Hit rate", _percent(summary.get("hit_rate_pct")), _ratio(summary.get("hit_count"), summary.get("hit_sample_count"))),
        ("Turnover", _percent(summary.get("turnover_pct")), _money(summary.get("traded_notional"))),
        ("Max drawdown", _percent(summary.get("max_drawdown_pct")), "equity snapshots"),
        ("Avg slippage", _bps(summary.get("avg_slippage_bps")), _sample(summary.get("slippage_sample_count"))),
        ("Blocked decisions", _display(summary.get("blocked_decisions")), "risk decisions"),
    ]
    lines = ["| Metric | Value | Basis |", "|---|---:|---|"]
    for name, value, basis in rows:
        lines.append(f"| {name} | {value} | {basis} |")
    return lines


def _top_k_table(items: list[dict[str, Any]]) -> list[str]:
    if not items:
        return ["No decision outcome returns recorded for top-k analysis."]
    lines = ["| K | Hit Rate | Hits | Sample |", "|---:|---:|---:|---:|"]
    for item in items:
        lines.append(
            f"| {item['k']} | {_percent(item.get('hit_rate_pct'))} | {item.get('hits', 0)} | {item.get('count', 0)} |"
        )
    return lines


def _per_symbol_table(items: list[dict[str, Any]]) -> list[str]:
    if not items:
        return ["No per-symbol activity recorded."]
    lines = [
        "| Symbol | Signals | Orders | Fills | Outcomes | Blocked | Hit Rate | Turnover Notional | Avg Score | Avg Slippage | P&L |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in items:
        lines.append(
            f"| {_display(item.get('symbol'))} | {item.get('predictions_count', 0)} | {item.get('orders_count', 0)} | "
            f"{item.get('fills_count', 0)} | {item.get('outcomes_count', 0)} | {item.get('blocked_count', 0)} | "
            f"{_percent(item.get('hit_rate_pct'))} | {_money(item.get('traded_notional'))} | "
            f"{_number(item.get('avg_score'))} | {_bps(item.get('avg_slippage_bps'))} | {_money(item.get('pnl'))} |"
        )
    return lines


def _decision_outcome_table(outcomes: list[dict[str, Any]]) -> list[str]:
    if not outcomes:
        return ["No decision outcomes recorded."]
    lines = [
        "| Time | Rank | Symbol | Action | Outcome | Return | Slippage | P&L | Latency |",
        "|---|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for outcome in outcomes:
        lines.append(
            f"| {_display(outcome.get('decision_time'))} | {_display(outcome.get('rank'))} | "
            f"{_display(outcome.get('symbol'))} | {_display(outcome.get('action_candidate'))} | "
            f"{_display(_outcome_label(outcome))} | {_percent(_outcome_return_pct(outcome))} | "
            f"{_bps(outcome.get('slippage'))} | {_money(outcome.get('realized_exit_pnl'))} | "
            f"{_display(outcome.get('fill_latency_minutes'))} |"
        )
    return lines


def _prediction_table(predictions: list[dict[str, Any]]) -> list[str]:
    if not predictions:
        return ["No model signals recorded."]
    lines = ["| Time | Rank | Symbol | Score |", "|---|---:|---|---:|"]
    ranks: dict[str, int] = defaultdict(int)
    for prediction in predictions:
        decision_time = str(prediction["decision_time"])
        ranks[decision_time] += 1
        lines.append(
            f"| {decision_time} | {ranks[decision_time]} | {prediction['symbol']} | {_number(prediction['score'])} |"
        )
    return lines


def _order_table(orders: list[dict[str, Any]]) -> list[str]:
    if not orders:
        return ["No orders recorded."]
    lines = ["| Time | Symbol | Side | Status | Qty | Notional | Alpaca ID |", "|---|---|---|---|---:|---:|---|"]
    for order in orders:
        lines.append(
            "| "
            + " | ".join(
                [
                    _display(order.get("submitted_at")),
                    _display(order.get("symbol")),
                    _display(order.get("side")),
                    _display(order.get("status")),
                    _display(order.get("qty")),
                    _money(order.get("notional")),
                    _display(order.get("alpaca_order_id")),
                ]
            )
            + " |"
        )
    return lines


def _fill_table(fills: list[dict[str, Any]]) -> list[str]:
    if not fills:
        return ["No fills recorded."]
    lines = ["| Filled At | Symbol | Side | Qty | Price |", "|---|---|---|---:|---:|"]
    for fill in fills:
        lines.append(
            f"| {_display(fill.get('filled_at'))} | {_display(fill.get('symbol'))} | {_display(fill.get('side'))} | "
            f"{_display(fill.get('qty'))} | {_money(fill.get('price'))} |"
        )
    return lines


def _position_table(positions: list[dict[str, Any]]) -> list[str]:
    if not positions:
        return ["No open positions recorded."]
    lines = [
        "| Symbol | Qty | Avg Entry | Current Price | Market Value | Unrealized P&L | High Watermark |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for position in positions:
        lines.append(
            f"| {_display(position.get('symbol'))} | {_display(position.get('qty'))} | "
            f"{_money(position.get('avg_entry_price'))} | {_money(position.get('current_price'))} | "
            f"{_money(position.get('market_value'))} | {_money(position.get('unrealized_pl'))} | "
            f"{_money(position.get('high_watermark'))} |"
        )
    return lines


def _risk_summary(decisions: list[dict[str, Any]]) -> list[str]:
    if not decisions:
        return ["No risk decisions recorded."]
    counts = Counter((decision.get("action"), int(decision.get("allowed", 0)), decision.get("reason")) for decision in decisions)
    lines = ["| Action | Allowed | Reason | Count |", "|---|---|---|---:|"]
    for (action, allowed, reason), count in sorted(counts.items(), key=lambda item: str(item[0])):
        lines.append(f"| {_display(action)} | {bool(allowed)} | {_display(reason)} | {count} |")
    return lines


def _top_k_metrics(outcomes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for top_k in (1, 3, 5, 10):
        eligible: list[bool] = []
        for outcome in outcomes:
            rank = _int_or_none(outcome.get("rank"))
            if rank is None or rank > top_k:
                continue
            hit = _outcome_hit(outcome)
            if hit is not None:
                eligible.append(hit)
        if eligible:
            hits = sum(1 for hit in eligible if hit)
            rows.append({"k": top_k, "hit_rate_pct": _rate(hits, len(eligible)), "hits": hits, "count": len(eligible)})
    return rows


def _per_symbol_metrics(
    predictions: list[dict[str, Any]],
    outcomes: list[dict[str, Any]],
    risk_decisions: list[dict[str, Any]],
    orders: list[dict[str, Any]],
    fills: list[dict[str, Any]],
    slippage_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    symbols = sorted(
        {
            str(row.get("symbol"))
            for rows in (predictions, outcomes, risk_decisions, orders, fills)
            for row in rows
            if row.get("symbol")
        }
    )
    output: list[dict[str, Any]] = []
    for symbol in symbols:
        symbol_predictions = [row for row in predictions if row.get("symbol") == symbol]
        symbol_outcomes = [row for row in outcomes if row.get("symbol") == symbol]
        symbol_risk = [row for row in risk_decisions if row.get("symbol") == symbol]
        symbol_orders = [row for row in orders if row.get("symbol") == symbol]
        symbol_fills = [row for row in fills if row.get("symbol") == symbol]
        hit_values = [_outcome_hit(row) for row in symbol_outcomes]
        hit_values = [hit for hit in hit_values if hit is not None]
        return_values = [_outcome_return_pct(row) for row in symbol_outcomes]
        return_values = [value for value in return_values if value is not None]
        slippage_values = [
            record["slippage_bps"]
            for record in slippage_records
            if record.get("symbol") == symbol and record.get("slippage_bps") is not None
        ]
        output.append(
            {
                "symbol": symbol,
                "predictions_count": len(symbol_predictions),
                "orders_count": len(symbol_orders),
                "fills_count": len(symbol_fills),
                "outcomes_count": len(symbol_outcomes),
                "blocked_count": sum(1 for row in symbol_risk if not int(row.get("allowed", 0))),
                "hit_rate_pct": _rate(sum(1 for hit in hit_values if hit), len(hit_values)),
                "avg_return_pct": _average(return_values),
                "avg_score": _average([_float_or_none(row.get("score")) for row in symbol_predictions]),
                "traded_notional": _sum_notional(symbol_fills),
                "avg_slippage_bps": _average(slippage_values),
                "pnl": sum(_float_or_none(row.get("realized_exit_pnl")) or 0 for row in symbol_outcomes),
            }
        )
    return output


def _slippage_records(
    outcomes: list[dict[str, Any]],
    risk_decisions: list[dict[str, Any]],
    fills: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    records = [
        {"symbol": outcome.get("symbol"), "slippage_bps": value}
        for outcome in outcomes
        if (value := _float_or_none(outcome.get("slippage"))) is not None
    ]
    if records:
        return records

    references: dict[tuple[str, str], list[float]] = defaultdict(list)
    for decision in risk_decisions:
        context = decision.get("context_json") if isinstance(decision.get("context_json"), dict) else {}
        proposal = context.get("proposal") if isinstance(context.get("proposal"), dict) else {}
        price = _float_or_none(proposal.get("price"))
        symbol = decision.get("symbol")
        action = decision.get("action")
        if symbol and action and price is not None:
            references[(str(symbol), str(action).lower())].append(price)

    for fill in fills:
        symbol = fill.get("symbol")
        side = str(fill.get("side", "")).lower()
        fill_price = _float_or_none(fill.get("price"))
        reference_prices = references.get((str(symbol), side), [])
        if not symbol or fill_price is None or not reference_prices:
            continue
        reference_price = reference_prices[-1]
        slippage = _execution_slippage_bps(reference_price, fill_price, side)
        if slippage is not None:
            records.append({"symbol": symbol, "slippage_bps": slippage})
    return records


def _blocked_counts(rows: list[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    counts = Counter(str(row.get(field) or "unknown") for row in rows)
    return [{"name": name, "count": count} for name, count in sorted(counts.items())]


def _traded_notional(fills: list[dict[str, Any]], orders: list[dict[str, Any]]) -> float:
    filled_notional = _sum_notional(fills)
    if filled_notional > 0:
        return filled_notional
    total = 0.0
    for order in orders:
        filled_qty = _float_or_none(order.get("filled_qty"))
        filled_avg_price = _float_or_none(order.get("filled_avg_price"))
        if filled_qty is not None and filled_avg_price is not None:
            total += abs(filled_qty * filled_avg_price)
            continue
        if str(order.get("status", "")).lower() == "filled":
            total += abs(_float_or_none(order.get("notional")) or 0)
    return total


def _sum_notional(fills: list[dict[str, Any]]) -> float:
    total = 0.0
    for fill in fills:
        qty = _float_or_none(fill.get("qty"))
        price = _float_or_none(fill.get("price"))
        if qty is not None and price is not None:
            total += abs(qty * price)
    return total


def _max_drawdown_pct(snapshots: list[dict[str, Any]]) -> float | None:
    equities = [_float_or_none(snapshot.get("equity")) for snapshot in snapshots]
    equities = [equity for equity in equities if equity is not None and equity > 0]
    if not equities:
        return None
    peak = equities[0]
    max_drawdown = 0.0
    for equity in equities:
        peak = max(peak, equity)
        drawdown = equity / peak - 1
        max_drawdown = min(max_drawdown, drawdown)
    return abs(max_drawdown) * 100


def _outcome_label(outcome: dict[str, Any]) -> str:
    fill_status = outcome.get("fill_status")
    if fill_status:
        return str(fill_status)
    if outcome.get("blocked_opportunity_return") is not None:
        return "blocked"
    if outcome.get("realized_exit_pnl") is not None:
        return "realized"
    return "recorded"


def _outcome_hit(outcome: dict[str, Any]) -> bool | None:
    value = _outcome_return(outcome)
    if value is not None:
        return value > 0
    pnl = _float_or_none(outcome.get("realized_exit_pnl"))
    if pnl is None:
        return None
    return pnl > 0


def _outcome_return_pct(outcome: dict[str, Any]) -> float | None:
    value = _outcome_return(outcome)
    if value is None:
        return None
    return value * 100


def _outcome_return(outcome: dict[str, Any]) -> float | None:
    for field in ("next_close_return", "next_hour_return", "blocked_opportunity_return"):
        value = _float_or_none(outcome.get(field))
        if value is not None:
            return value
    return None


def _execution_slippage_bps(reference_price: float, filled_price: float, side: str) -> float | None:
    if reference_price <= 0:
        return None
    if side.lower() == "sell":
        return (reference_price - filled_price) / reference_price * 10000
    return (filled_price - reference_price) / reference_price * 10000


def _latency_minutes(start: Any, end: Any) -> float | None:
    if start is None or end is None:
        return None
    try:
        start_time = _parse_datetime(start)
        end_time = _parse_datetime(end)
    except ValueError:
        return None
    return (end_time - start_time).total_seconds() / 60


def _parse_datetime(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _rate(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return numerator / denominator * 100


def _average(values: list[float | None]) -> float | None:
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return sum(numbers) / len(numbers)


def _ratio(numerator: Any, denominator: Any) -> str:
    if numerator is None or denominator is None:
        return "n/a"
    return f"{numerator}/{denominator}"


def _sample(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{value} samples"


def _int_or_none(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})


def _row(report_date: str, row_type: str, **values: Any) -> dict[str, Any]:
    row = {field: "" for field in CSV_FIELDS}
    row["report_date"] = report_date
    row["row_type"] = row_type
    for key, value in values.items():
        if key in row and value is not None:
            row[key] = value
    return row


def _first_number(rows: list[dict[str, Any]], field: str) -> float | None:
    for row in rows:
        value = _float_or_none(row.get(field))
        if value is not None:
            return value
    return None


def _last_number(rows: list[dict[str, Any]], field: str) -> float | None:
    for row in reversed(rows):
        value = _float_or_none(row.get(field))
        if value is not None:
            return value
    return None


def _float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _money(value: Any) -> str:
    numeric = _float_or_none(value)
    if numeric is None:
        return "n/a"
    return f"${numeric:,.2f}"


def _number(value: Any) -> str:
    numeric = _float_or_none(value)
    if numeric is None:
        return "n/a"
    return f"{numeric:.6f}"


def _percent(value: Any) -> str:
    numeric = _float_or_none(value)
    if numeric is None:
        return "n/a"
    return f"{numeric:.2f}%"


def _bps(value: Any) -> str:
    numeric = _float_or_none(value)
    if numeric is None:
        return "n/a"
    return f"{numeric:.2f} bps"


def _display(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    return str(value)


def _json(value: Any) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True)
