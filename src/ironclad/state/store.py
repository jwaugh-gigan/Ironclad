"""SQLite operational state store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_OPEN_ORDER_STATUSES = (
    "accepted",
    "new",
    "partially_filled",
    "pending_cancel",
    "pending_new",
    "submitted",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """Transactional bot state, audit, and model registry storage."""

    def __init__(self, database_path: str | Path):
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.database_path)
        self._conn.row_factory = sqlite3.Row
        self.migrate()

    def close(self) -> None:
        self._conn.close()

    def migrate(self) -> None:
        self._conn.executescript(
            """
            create table if not exists bot_flags (
              key text primary key,
              value text not null,
              updated_at text not null
            );

            create table if not exists orders (
              id integer primary key autoincrement,
              client_order_id text,
              alpaca_order_id text,
              symbol text not null,
              side text not null,
              qty real,
              notional real,
              status text not null,
              submitted_at text not null,
              raw_json text
            );

            create table if not exists fills (
              id integer primary key autoincrement,
              order_id integer,
              symbol text not null,
              side text not null,
              qty real not null,
              price real not null,
              filled_at text not null,
              raw_json text,
              foreign key(order_id) references orders(id)
            );

            create table if not exists positions (
              symbol text primary key,
              qty real not null,
              avg_entry_price real not null,
              opened_at text not null,
              updated_at text not null,
              high_watermark real
            );

            create table if not exists model_runs (
              run_id text primary key,
              artifact_path text not null,
              config_json text not null,
              metrics_json text not null,
              approval_metadata_json text,
              passed_gate integer not null default 0,
              approved integer not null default 0,
              created_at text not null,
              approved_at text
            );

            create table if not exists risk_decisions (
              id integer primary key autoincrement,
              symbol text not null,
              action text not null,
              allowed integer not null,
              reason text not null,
              context_json text not null,
              created_at text not null
            );

            create table if not exists predictions (
              id integer primary key autoincrement,
              run_id text not null,
              symbol text not null,
              score real not null,
              decision_time text not null,
              created_at text not null
            );

            create table if not exists account_snapshots (
              id integer primary key autoincrement,
              cash real not null,
              equity real not null,
              buying_power real,
              portfolio_value real,
              snapshot_at text not null,
              raw_json text not null
            );

            create table if not exists decisions (
              id integer primary key autoincrement,
              decision_key text not null unique,
              run_id text not null,
              symbol text not null,
              decision_time text not null,
              rank integer,
              score real not null,
              price real,
              phase text,
              action_candidate text,
              feature_schema_version text,
              feature_hash text,
              feature_json text,
              universe_json text,
              thresholds_json text,
              risk_context_json text,
              created_at text not null
            );

            create table if not exists decision_outcomes (
              id integer primary key autoincrement,
              decision_id integer not null unique,
              next_hour_return real,
              next_close_return real,
              fill_status text,
              slippage real,
              fill_latency_minutes real,
              realized_exit_pnl real,
              blocked_opportunity_return real,
              updated_at text not null,
              foreign key(decision_id) references decisions(id)
            );
            """
        )
        self._ensure_column("orders", "filled_qty", "real")
        self._ensure_column("orders", "filled_avg_price", "real")
        self._ensure_column("orders", "updated_at", "text")
        self._ensure_column("fills", "alpaca_order_id", "text")
        self._ensure_column("positions", "market_value", "real")
        self._ensure_column("positions", "current_price", "real")
        self._ensure_column("positions", "unrealized_pl", "real")
        self._ensure_column("positions", "raw_json", "text")
        self._ensure_column("model_runs", "approval_metadata_json", "text")
        self._conn.execute("create index if not exists idx_orders_status_symbol_side on orders(status, symbol, side)")
        self._conn.execute("create index if not exists idx_decisions_day on decisions(decision_time, symbol)")
        self._conn.commit()

    def _ensure_column(self, table: str, column: str, column_type: str) -> None:
        columns = {
            str(row["name"])
            for row in self._conn.execute(f"pragma table_info({table})").fetchall()
        }
        if column not in columns:
            self._conn.execute(f"alter table {table} add column {column} {column_type}")

    def set_flag(self, key: str, value: str) -> None:
        self._conn.execute(
            """
            insert into bot_flags(key, value, updated_at)
            values (?, ?, ?)
            on conflict(key) do update set value=excluded.value, updated_at=excluded.updated_at
            """,
            (key, value, utc_now()),
        )
        self._conn.commit()

    def get_flag(self, key: str, default: str | None = None) -> str | None:
        row = self._conn.execute("select value from bot_flags where key = ?", (key,)).fetchone()
        return default if row is None else str(row["value"])

    def enable_kill_switch(self, reason: str = "operator stop") -> None:
        self.set_flag("kill_switch", "on")
        self.set_flag("kill_switch_reason", reason)

    def disable_kill_switch(self) -> None:
        self.set_flag("kill_switch", "off")

    def kill_switch_enabled(self) -> bool:
        return self.get_flag("kill_switch", "off") == "on"

    def record_order(
        self,
        symbol: str,
        side: str,
        status: str,
        qty: float | None = None,
        notional: float | None = None,
        client_order_id: str | None = None,
        alpaca_order_id: str | None = None,
        raw: dict[str, Any] | None = None,
    ) -> int:
        if alpaca_order_id or client_order_id:
            return self.upsert_order(
                symbol=symbol,
                side=side,
                status=status,
                qty=qty,
                notional=notional,
                alpaca_order_id=alpaca_order_id,
                client_order_id=client_order_id,
                raw=raw,
            )
        now = utc_now()
        cursor = self._conn.execute(
            """
            insert into orders(client_order_id, alpaca_order_id, symbol, side, qty, notional, status, submitted_at, raw_json)
            values (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                client_order_id,
                alpaca_order_id,
                symbol,
                side,
                qty,
                notional,
                status,
                now,
                json.dumps(raw or {}, sort_keys=True),
            ),
        )
        self._conn.execute("update orders set updated_at = ? where id = ?", (now, int(cursor.lastrowid)))
        self._conn.commit()
        return int(cursor.lastrowid)

    def upsert_order(
        self,
        symbol: str,
        side: str,
        status: str,
        qty: float | None = None,
        notional: float | None = None,
        alpaca_order_id: str | None = None,
        client_order_id: str | None = None,
        submitted_at: str | None = None,
        filled_qty: float | None = None,
        filled_avg_price: float | None = None,
        raw: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        submitted_at = submitted_at or now
        existing = None
        if alpaca_order_id:
            existing = self._conn.execute(
                "select id from orders where alpaca_order_id = ?",
                (alpaca_order_id,),
            ).fetchone()
        if existing is None and client_order_id:
            existing = self._conn.execute(
                "select id from orders where client_order_id = ?",
                (client_order_id,),
            ).fetchone()
        if existing is not None:
            order_id = int(existing["id"])
            self._conn.execute(
                """
                update orders set
                  client_order_id=coalesce(?, client_order_id),
                  alpaca_order_id=coalesce(?, alpaca_order_id),
                  symbol=?,
                  side=?,
                  qty=?,
                  notional=?,
                  status=?,
                  submitted_at=coalesce(?, submitted_at),
                  raw_json=?,
                  filled_qty=?,
                  filled_avg_price=?,
                  updated_at=?
                where id = ?
                """,
                (
                    client_order_id,
                    alpaca_order_id,
                    symbol,
                    side,
                    qty,
                    notional,
                    status,
                    submitted_at,
                    json.dumps(raw or {}, sort_keys=True),
                    filled_qty,
                    filled_avg_price,
                    now,
                    order_id,
                ),
            )
        else:
            cursor = self._conn.execute(
                """
                insert into orders(
                  client_order_id, alpaca_order_id, symbol, side, qty, notional, status,
                  submitted_at, raw_json, filled_qty, filled_avg_price, updated_at
                )
                values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    client_order_id,
                    alpaca_order_id,
                    symbol,
                    side,
                    qty,
                    notional,
                    status,
                    submitted_at,
                    json.dumps(raw or {}, sort_keys=True),
                    filled_qty,
                    filled_avg_price,
                    now,
                ),
            )
            order_id = int(cursor.lastrowid)
        self._conn.commit()
        return order_id

    def replace_order_fills(
        self,
        order_id: int,
        symbol: str,
        side: str,
        fills: list[dict[str, Any]],
        alpaca_order_id: str | None = None,
    ) -> None:
        self._conn.execute("delete from fills where order_id = ?", (order_id,))
        for fill in fills:
            self._conn.execute(
                """
                insert into fills(order_id, alpaca_order_id, symbol, side, qty, price, filled_at, raw_json)
                values (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order_id,
                    alpaca_order_id,
                    symbol,
                    side,
                    float(fill["qty"]),
                    float(fill["price"]),
                    str(fill["filled_at"]),
                    json.dumps(fill.get("raw", {}), sort_keys=True),
                ),
            )
        self._conn.commit()

    def has_order_for_day(self, symbol: str, side: str, day: str) -> bool:
        row = self._conn.execute(
            """
            select 1 from orders
            where upper(symbol) = ?
              and lower(side) = ?
              and date(submitted_at) = date(?)
            limit 1
            """,
            (symbol.upper(), side.lower(), day),
        ).fetchone()
        return row is not None

    def list_open_orders(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            f"""
            select * from orders
            where lower(status) in ({_placeholders(_OPEN_ORDER_STATUSES)})
            order by submitted_at, id
            """,
            tuple(_OPEN_ORDER_STATUSES),
        ).fetchall()
        return [_decode_json_fields(row, "raw_json") for row in rows]

    def upsert_position(
        self,
        symbol: str,
        qty: float,
        avg_entry_price: float,
        opened_at: str | None = None,
        high_watermark: float | None = None,
        market_value: float | None = None,
        current_price: float | None = None,
        unrealized_pl: float | None = None,
        raw: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        opened_at = opened_at or now
        self._conn.execute(
            """
            insert into positions(
              symbol, qty, avg_entry_price, opened_at, updated_at, high_watermark,
              market_value, current_price, unrealized_pl, raw_json
            )
            values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(symbol) do update set
              qty=excluded.qty,
              avg_entry_price=excluded.avg_entry_price,
              updated_at=excluded.updated_at,
              high_watermark=coalesce(excluded.high_watermark, positions.high_watermark),
              market_value=excluded.market_value,
              current_price=excluded.current_price,
              unrealized_pl=excluded.unrealized_pl,
              raw_json=excluded.raw_json
            """,
            (
                symbol,
                qty,
                avg_entry_price,
                opened_at,
                now,
                high_watermark,
                market_value,
                current_price,
                unrealized_pl,
                json.dumps(raw or {}, sort_keys=True),
            ),
        )
        self._conn.commit()

    def list_positions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("select * from positions order by symbol").fetchall()
        return [dict(row) for row in rows]

    def sync_positions(self, positions: list[dict[str, Any]]) -> None:
        active_symbols = {str(position["symbol"]).upper() for position in positions}
        if active_symbols:
            placeholders = ",".join("?" for _ in active_symbols)
            self._conn.execute(
                f"delete from positions where symbol not in ({placeholders})",
                tuple(sorted(active_symbols)),
            )
        else:
            self._conn.execute("delete from positions")
        for position in positions:
            symbol = str(position["symbol"]).upper()
            existing = self._conn.execute(
                "select opened_at, high_watermark from positions where symbol = ?",
                (symbol,),
            ).fetchone()
            opened_at = position.get("opened_at") or (str(existing["opened_at"]) if existing else utc_now())
            existing_high = float(existing["high_watermark"]) if existing and existing["high_watermark"] is not None else None
            current_price = position.get("current_price")
            high_watermark = position.get("high_watermark")
            if high_watermark is None and current_price is not None:
                high_watermark = max(existing_high or float(current_price), float(current_price))
            self.upsert_position(
                symbol=symbol,
                qty=float(position.get("qty", 0)),
                avg_entry_price=float(position.get("avg_entry_price", 0)),
                opened_at=str(opened_at),
                high_watermark=float(high_watermark) if high_watermark is not None else existing_high,
                market_value=_optional_float(position.get("market_value")),
                current_price=_optional_float(current_price),
                unrealized_pl=_optional_float(position.get("unrealized_pl")),
                raw=position.get("raw") if isinstance(position.get("raw"), dict) else None,
            )
        self._conn.commit()

    def record_account_snapshot(
        self,
        cash: float,
        equity: float,
        buying_power: float | None = None,
        portfolio_value: float | None = None,
        snapshot_at: str | None = None,
        raw: dict[str, Any] | None = None,
    ) -> int:
        cursor = self._conn.execute(
            """
            insert into account_snapshots(cash, equity, buying_power, portfolio_value, snapshot_at, raw_json)
            values (?, ?, ?, ?, ?, ?)
            """,
            (
                cash,
                equity,
                buying_power,
                portfolio_value,
                snapshot_at or utc_now(),
                json.dumps(raw or {}, sort_keys=True),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def record_risk_decision(
        self,
        symbol: str,
        action: str,
        allowed: bool,
        reason: str,
        context: dict[str, Any] | None = None,
        created_at: str | None = None,
    ) -> None:
        self._conn.execute(
            """
            insert into risk_decisions(symbol, action, allowed, reason, context_json, created_at)
            values (?, ?, ?, ?, ?, ?)
            """,
            (symbol, action, int(allowed), reason, json.dumps(context or {}, sort_keys=True), created_at or utc_now()),
        )
        self._conn.commit()

    def register_model(
        self,
        run_id: str,
        artifact_path: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        passed_gate: bool,
        approval_metadata: dict[str, Any] | None = None,
    ) -> None:
        if approval_metadata is None:
            from ..modeling.metadata import build_model_approval_metadata

            approval_metadata = build_model_approval_metadata(config, artifact_path)
        self._conn.execute(
            """
            insert into model_runs(
              run_id, artifact_path, config_json, metrics_json, approval_metadata_json,
              passed_gate, approved, created_at
            )
            values (?, ?, ?, ?, ?, ?, 0, ?)
            on conflict(run_id) do update set
              artifact_path=excluded.artifact_path,
              config_json=excluded.config_json,
              metrics_json=excluded.metrics_json,
              approval_metadata_json=excluded.approval_metadata_json,
              passed_gate=excluded.passed_gate
            """,
            (
                run_id,
                artifact_path,
                json.dumps(config, sort_keys=True),
                json.dumps(metrics, sort_keys=True),
                json.dumps(approval_metadata, sort_keys=True),
                int(passed_gate),
                utc_now(),
            ),
        )
        self._conn.commit()

    def approve_model(
        self,
        run_id: str,
        current_config: dict[str, Any] | None = None,
        current_feature_metadata: dict[str, Any] | None = None,
    ) -> bool:
        row = self._conn.execute(
            "select passed_gate from model_runs where run_id = ?", (run_id,)
        ).fetchone()
        if row is None or int(row["passed_gate"]) != 1:
            return False
        if current_config is not None and self.model_approval_blockers(
            run_id,
            current_config,
            current_feature_metadata=current_feature_metadata,
        ):
            return False
        self._conn.execute("update model_runs set approved = 0")
        self._conn.execute(
            "update model_runs set approved = 1, approved_at = ? where run_id = ?",
            (utc_now(), run_id),
        )
        self._conn.commit()
        return True

    def model_approval_blockers(
        self,
        run_id: str,
        current_config: dict[str, Any],
        current_feature_metadata: dict[str, Any] | None = None,
    ) -> list[str]:
        model_run = self.get_model_run(run_id)
        if model_run is None:
            return [f"model run not found: {run_id}"]
        from ..modeling.metadata import approval_metadata_blockers, build_current_approval_metadata

        saved_metadata = model_run.get("approval_metadata", {})
        current_metadata = build_current_approval_metadata(
            current_config,
            stored_approval_metadata=saved_metadata,
            current_feature_metadata=current_feature_metadata,
        )
        blockers = approval_metadata_blockers(saved_metadata, current_metadata)
        metrics = model_run.get("metrics", {})
        if not metrics.get("holdout_replay"):
            blockers.append("missing holdout replay metrics")
        return blockers

    def get_model_run(self, run_id: str) -> dict[str, Any] | None:
        row = self._conn.execute("select * from model_runs where run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        return self._model_row(row)

    def get_latest_model_run(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "select * from model_runs order by created_at desc limit 1"
        ).fetchone()
        if row is None:
            return None
        return self._model_row(row)

    def get_approved_model(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "select * from model_runs where approved = 1 order by approved_at desc limit 1"
        ).fetchone()
        if row is None:
            return None
        return self._model_row(row)

    def record_prediction(self, run_id: str, symbol: str, score: float, decision_time: str) -> None:
        self._conn.execute(
            """
            insert into predictions(run_id, symbol, score, decision_time, created_at)
            values (?, ?, ?, ?, ?)
            """,
            (run_id, symbol, score, decision_time, utc_now()),
        )
        self._conn.commit()

    def record_decision(
        self,
        decision_key: str,
        run_id: str,
        symbol: str,
        decision_time: str,
        score: float,
        rank: int | None = None,
        price: float | None = None,
        phase: str | None = None,
        action_candidate: str | None = None,
        feature_schema_version: str | None = None,
        feature_hash: str | None = None,
        feature: dict[str, Any] | None = None,
        universe: dict[str, Any] | None = None,
        thresholds: dict[str, Any] | None = None,
        risk_context: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        cursor = self._conn.execute(
            """
            insert into decisions(
              decision_key, run_id, symbol, decision_time, rank, score, price, phase,
              action_candidate, feature_schema_version, feature_hash, feature_json,
              universe_json, thresholds_json, risk_context_json, created_at
            )
            values (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(decision_key) do update set
              rank=excluded.rank,
              score=excluded.score,
              price=excluded.price,
              phase=excluded.phase,
              action_candidate=excluded.action_candidate,
              feature_schema_version=excluded.feature_schema_version,
              feature_hash=excluded.feature_hash,
              feature_json=excluded.feature_json,
              universe_json=excluded.universe_json,
              thresholds_json=excluded.thresholds_json,
              risk_context_json=excluded.risk_context_json
            returning id
            """,
            (
                decision_key,
                run_id,
                symbol,
                decision_time,
                rank,
                score,
                price,
                phase,
                action_candidate,
                feature_schema_version,
                feature_hash,
                json.dumps(feature or {}, sort_keys=True),
                json.dumps(universe or {}, sort_keys=True),
                json.dumps(thresholds or {}, sort_keys=True),
                json.dumps(risk_context or {}, sort_keys=True),
                now,
            ),
        )
        row = cursor.fetchone()
        self._conn.commit()
        return int(row["id"])

    def upsert_decision_outcome(
        self,
        decision_id: int,
        next_hour_return: float | None = None,
        next_close_return: float | None = None,
        fill_status: str | None = None,
        slippage: float | None = None,
        fill_latency_minutes: float | None = None,
        realized_exit_pnl: float | None = None,
        blocked_opportunity_return: float | None = None,
    ) -> None:
        self._conn.execute(
            """
            insert into decision_outcomes(
              decision_id, next_hour_return, next_close_return, fill_status, slippage,
              fill_latency_minutes, realized_exit_pnl, blocked_opportunity_return, updated_at
            )
            values (?, ?, ?, ?, ?, ?, ?, ?, ?)
            on conflict(decision_id) do update set
              next_hour_return=coalesce(excluded.next_hour_return, decision_outcomes.next_hour_return),
              next_close_return=coalesce(excluded.next_close_return, decision_outcomes.next_close_return),
              fill_status=coalesce(excluded.fill_status, decision_outcomes.fill_status),
              slippage=coalesce(excluded.slippage, decision_outcomes.slippage),
              fill_latency_minutes=coalesce(excluded.fill_latency_minutes, decision_outcomes.fill_latency_minutes),
              realized_exit_pnl=coalesce(excluded.realized_exit_pnl, decision_outcomes.realized_exit_pnl),
              blocked_opportunity_return=coalesce(
                excluded.blocked_opportunity_return,
                decision_outcomes.blocked_opportunity_return
              ),
              updated_at=excluded.updated_at
            """,
            (
                decision_id,
                next_hour_return,
                next_close_return,
                fill_status,
                slippage,
                fill_latency_minutes,
                realized_exit_pnl,
                blocked_opportunity_return,
                utc_now(),
            ),
        )
        self._conn.commit()

    def count_buy_orders_for_day(self, day: str) -> int:
        row = self._conn.execute(
            """
            select count(*) as count
            from orders
            where side = 'buy' and date(submitted_at) = date(?)
            """,
            (day,),
        ).fetchone()
        return int(row["count"]) if row is not None else 0

    def list_orders_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from orders
            where date(submitted_at) = date(?)
            order by submitted_at, id
            """,
            (day,),
        ).fetchall()
        return [_decode_json_fields(row, "raw_json") for row in rows]

    def list_fills_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from fills
            where date(filled_at) = date(?)
            order by filled_at, id
            """,
            (day,),
        ).fetchall()
        return [_decode_json_fields(row, "raw_json") for row in rows]

    def list_predictions_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from predictions
            where date(decision_time) = date(?)
            order by decision_time, score desc, symbol
            """,
            (day,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_decisions_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from decisions
            where date(decision_time) = date(?)
            order by decision_time, rank, score desc, symbol
            """,
            (day,),
        ).fetchall()
        return [_decode_json_fields(row, "feature_json", "universe_json", "thresholds_json", "risk_context_json") for row in rows]

    def list_decision_outcomes_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select
              o.*,
              d.decision_key,
              d.run_id,
              d.symbol,
              d.decision_time,
              d.rank,
              d.score,
              d.price,
              d.phase,
              d.action_candidate
            from decision_outcomes o
            join decisions d on d.id = o.decision_id
            where date(d.decision_time) = date(?)
            order by d.decision_time, d.rank, d.symbol
            """,
            (day,),
        ).fetchall()
        return [dict(row) for row in rows]

    def list_risk_decisions_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from risk_decisions
            where date(created_at) = date(?)
            order by created_at, id
            """,
            (day,),
        ).fetchall()
        return [_decode_json_fields(row, "context_json") for row in rows]

    def list_account_snapshots_for_day(self, day: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            """
            select * from account_snapshots
            where date(snapshot_at) = date(?)
            order by snapshot_at, id
            """,
            (day,),
        ).fetchall()
        return [_decode_json_fields(row, "raw_json") for row in rows]

    def _model_row(self, row: sqlite3.Row) -> dict[str, Any]:
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        result["metrics"] = json.loads(result.pop("metrics_json"))
        result["approval_metadata"] = _loads_json(result.pop("approval_metadata_json", None))
        return result

    def status(self) -> dict[str, Any]:
        return {
            "database_path": str(self.database_path),
            "kill_switch": self.kill_switch_enabled(),
            "kill_switch_reason": self.get_flag("kill_switch_reason", ""),
            "open_positions": len(self.list_positions()),
            "approved_model": self.get_approved_model(),
        }


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _loads_json(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    try:
        decoded = json.loads(str(value))
    except json.JSONDecodeError:
        return {}
    return decoded if isinstance(decoded, dict) else {}


def _placeholders(values: tuple[str, ...]) -> str:
    return ",".join("?" for _ in values)


def _decode_json_fields(row: sqlite3.Row, *fields: str) -> dict[str, Any]:
    result = dict(row)
    for field in fields:
        if field in result:
            try:
                result[field] = json.loads(result[field] or "{}")
            except json.JSONDecodeError:
                result[field] = {}
    return result
