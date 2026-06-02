"""Scheduled trading runtime."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from ..alpaca_io.clients import AlpacaClientFactory
from ..alpaca_io.trading import AlpacaTradingAdapter
from ..config import get_path
from ..errors import IroncladError, MissingDependencyError
from ..risk import AccountSnapshot, RiskEngine
from ..state import StateStore


class TradingRuntime:
    def __init__(
        self,
        config: dict[str, Any],
        store: StateStore,
        trading_adapter: Any | None = None,
        account: AccountSnapshot | None = None,
    ):
        self.config = config
        self.store = store
        self.trading_adapter = trading_adapter
        self.account = account or AccountSnapshot(cash=100000.0, equity=100000.0)
        self.risk_engine = RiskEngine(config)
        self.kill_file = Path("var/KILL_SWITCH")

    @classmethod
    def from_config(cls, config: dict[str, Any], store: StateStore) -> "TradingRuntime":
        adapter = None
        try:
            client = AlpacaClientFactory().trading_client()
            adapter = AlpacaTradingAdapter(client)
        except (MissingDependencyError, IroncladError):
            adapter = None
        return cls(config=config, store=store, trading_adapter=adapter)

    def kill_switch_enabled(self) -> bool:
        return self.store.kill_switch_enabled() or self.kill_file.exists()

    def run_once(self, phase: str = "all", dry_run: bool = True) -> dict[str, Any]:
        if self.kill_switch_enabled():
            return {"status": "blocked", "reason": "kill_switch_enabled", "phase": phase}
        approved_model = self.store.get_approved_model()
        if approved_model is None:
            return {"status": "blocked", "reason": "no_approved_model", "phase": phase}
        if dry_run:
            return {"status": "dry_run", "phase": phase, "approved_model": approved_model["run_id"]}
        if self.trading_adapter is None:
            return {"status": "blocked", "reason": "alpaca_adapter_unavailable", "phase": phase}
        return {"status": "ready", "phase": phase, "orders_submitted": 0}

    def run_forever(self, dry_run: bool = False) -> None:
        interval = int(get_path(self.config, "trading.scan_interval_minutes", 60)) * 60
        while True:
            result = self.run_once(phase="all", dry_run=dry_run)
            print(result)
            if self.kill_switch_enabled():
                return
            time.sleep(interval)
