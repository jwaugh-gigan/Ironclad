"""SQLite operational state store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
            """
        )
        self._conn.commit()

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
                utc_now(),
                json.dumps(raw or {}, sort_keys=True),
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def upsert_position(
        self,
        symbol: str,
        qty: float,
        avg_entry_price: float,
        opened_at: str | None = None,
        high_watermark: float | None = None,
    ) -> None:
        now = utc_now()
        opened_at = opened_at or now
        self._conn.execute(
            """
            insert into positions(symbol, qty, avg_entry_price, opened_at, updated_at, high_watermark)
            values (?, ?, ?, ?, ?, ?)
            on conflict(symbol) do update set
              qty=excluded.qty,
              avg_entry_price=excluded.avg_entry_price,
              updated_at=excluded.updated_at,
              high_watermark=coalesce(excluded.high_watermark, positions.high_watermark)
            """,
            (symbol, qty, avg_entry_price, opened_at, now, high_watermark),
        )
        self._conn.commit()

    def list_positions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("select * from positions order by symbol").fetchall()
        return [dict(row) for row in rows]

    def record_risk_decision(
        self,
        symbol: str,
        action: str,
        allowed: bool,
        reason: str,
        context: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """
            insert into risk_decisions(symbol, action, allowed, reason, context_json, created_at)
            values (?, ?, ?, ?, ?, ?)
            """,
            (symbol, action, int(allowed), reason, json.dumps(context or {}, sort_keys=True), utc_now()),
        )
        self._conn.commit()

    def register_model(
        self,
        run_id: str,
        artifact_path: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        passed_gate: bool,
    ) -> None:
        self._conn.execute(
            """
            insert into model_runs(run_id, artifact_path, config_json, metrics_json, passed_gate, approved, created_at)
            values (?, ?, ?, ?, ?, 0, ?)
            on conflict(run_id) do update set
              artifact_path=excluded.artifact_path,
              config_json=excluded.config_json,
              metrics_json=excluded.metrics_json,
              passed_gate=excluded.passed_gate
            """,
            (
                run_id,
                artifact_path,
                json.dumps(config, sort_keys=True),
                json.dumps(metrics, sort_keys=True),
                int(passed_gate),
                utc_now(),
            ),
        )
        self._conn.commit()

    def approve_model(self, run_id: str) -> bool:
        row = self._conn.execute(
            "select passed_gate from model_runs where run_id = ?", (run_id,)
        ).fetchone()
        if row is None or int(row["passed_gate"]) != 1:
            return False
        self._conn.execute("update model_runs set approved = 0")
        self._conn.execute(
            "update model_runs set approved = 1, approved_at = ? where run_id = ?",
            (utc_now(), run_id),
        )
        self._conn.commit()
        return True

    def get_approved_model(self) -> dict[str, Any] | None:
        row = self._conn.execute(
            "select * from model_runs where approved = 1 order by approved_at desc limit 1"
        ).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["config"] = json.loads(result.pop("config_json"))
        result["metrics"] = json.loads(result.pop("metrics_json"))
        return result

    def status(self) -> dict[str, Any]:
        return {
            "database_path": str(self.database_path),
            "kill_switch": self.kill_switch_enabled(),
            "kill_switch_reason": self.get_flag("kill_switch_reason", ""),
            "open_positions": len(self.list_positions()),
            "approved_model": self.get_approved_model(),
        }
