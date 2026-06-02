"""Environment loading helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AlpacaEnv:
    api_key_id: str
    api_secret_key: str
    base_url: str
    environment: str

    @property
    def paper(self) -> bool:
        return self.environment == "paper" and "paper-api.alpaca.markets" in self.base_url


def load_env(path: str | Path = ".env", override: bool = False) -> dict[str, str]:
    """Load a simple dotenv file into ``os.environ``.

    python-dotenv is not required for core tests; this parser handles the
    project `.env.example` shape.
    """

    path = Path(path)
    if not path.exists():
        return {}
    loaded: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def get_alpaca_env() -> AlpacaEnv:
    return AlpacaEnv(
        api_key_id=os.environ.get("APCA_API_KEY_ID", ""),
        api_secret_key=os.environ.get("APCA_API_SECRET_KEY", ""),
        base_url=os.environ.get("APCA_API_BASE_URL", "https://paper-api.alpaca.markets"),
        environment=os.environ.get("IRONCLAD_ENV", "paper"),
    )
