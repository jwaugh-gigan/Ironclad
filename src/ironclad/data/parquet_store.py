"""Parquet research data store."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from ..errors import MissingDependencyError


class ParquetStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def table_path(self, table: str, partition: str | None = None) -> Path:
        path = self.root / table
        if partition:
            path = path / partition
        return path

    def write_records(self, table: str, records: Iterable[dict[str, Any]], partition: str | None = None) -> Path:
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install pandas and pyarrow to write Parquet data") from exc
        path = self.table_path(table, partition)
        path.mkdir(parents=True, exist_ok=True)
        output = path / "part-000.parquet"
        dataframe = pd.DataFrame(list(records))
        dataframe.to_parquet(output, index=False)
        return output

    def read_records(self, table: str, partition: str | None = None) -> list[dict[str, Any]]:
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError as exc:
            raise MissingDependencyError("Install pandas and pyarrow to read Parquet data") from exc
        path = self.table_path(table, partition)
        dataframe = pd.read_parquet(path)
        return list(dataframe.to_dict(orient="records"))
