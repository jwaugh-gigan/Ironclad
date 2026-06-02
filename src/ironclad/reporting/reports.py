"""Simple report writers."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def write_daily_report(root: str | Path, report_date: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    markdown_path = root / f"{report_date}.md"
    csv_path = root / f"{report_date}.csv"
    markdown_lines = [f"# Ironclad Daily Report - {report_date}", ""]
    for row in rows:
        markdown_lines.append(f"- {row}")
    markdown_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")
    fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else ["message"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return {"markdown": str(markdown_path), "csv": str(csv_path)}
