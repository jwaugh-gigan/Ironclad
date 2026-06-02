"""Config loading and validation."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from .errors import ConfigError
from .simple_yaml import load_yaml


VALID_UNIVERSE_MODES = {"watchlist", "sp500", "full_market"}


def load_config(path: str | Path = "configs/bot.yaml") -> dict[str, Any]:
    config = load_yaml(path)
    if not isinstance(config, dict):
        raise ConfigError("Top-level config must be a mapping")
    errors = validate_config(config)
    if errors:
        raise ConfigError("; ".join(errors))
    return config


def load_training_profiles(path: str | Path = "configs/training_profiles.yaml") -> dict[str, Any]:
    profiles = load_yaml(path)
    if not isinstance(profiles, dict) or not isinstance(profiles.get("profiles"), dict):
        raise ConfigError("Training profiles file must contain a 'profiles' mapping")
    return profiles["profiles"]


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if config.get("environment") != "paper":
        errors.append("environment must be 'paper' for v1")
    universe = config.get("universe")
    if not isinstance(universe, dict):
        errors.append("universe section is required")
    else:
        mode = universe.get("mode")
        if mode not in VALID_UNIVERSE_MODES:
            errors.append(f"universe.mode must be one of {sorted(VALID_UNIVERSE_MODES)}")
        if mode == "watchlist" and not universe.get("watchlist"):
            errors.append("universe.watchlist must be non-empty when mode is watchlist")
    state = config.get("state")
    if not isinstance(state, dict) or not state.get("database_path"):
        errors.append("state.database_path is required")
    risk = config.get("risk")
    if not isinstance(risk, dict):
        errors.append("risk section is required")
    else:
        for key in (
            "max_open_positions",
            "max_single_position_exposure_pct",
            "max_gross_exposure_pct",
            "min_cash_reserve_pct",
            "max_daily_buy_orders",
        ):
            if key not in risk:
                errors.append(f"risk.{key} is required")
    model = config.get("model")
    if not isinstance(model, dict):
        errors.append("model section is required")
    return errors


def get_path(config: dict[str, Any], dotted_path: str, default: Any = None) -> Any:
    value: Any = config
    for part in dotted_path.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def with_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(config)
    for dotted_path, value in overrides.items():
        cursor = merged
        parts = dotted_path.split(".")
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = value
    errors = validate_config(merged)
    if errors:
        raise ConfigError("; ".join(errors))
    return merged
