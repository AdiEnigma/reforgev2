"""Publication-ready Markdown, CSV, and LaTeX table formatters."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def format_markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def _cell(v: Any) -> str:
        if v is None:
            return "N/A"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v).replace("|", "\\|")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    return "\n".join(lines)


def format_latex_table(headers: list[str], rows: list[list[Any]], caption: str, label: str) -> str:
    def _esc(v: Any) -> str:
        if v is None:
            return "N/A"
        s = f"{v:.4f}" if isinstance(v, float) else str(v)
        return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")

    col_spec = "l" * len(headers)
    body = ["\\begin{table}[ht]", "\\centering", f"\\caption{{{_esc(caption)}}}", f"\\label{{{label}}}", f"\\begin{{tabular}}{{{col_spec}}}", "\\hline"]
    body.append(" & ".join(_esc(h) for h in headers) + " \\\\ \\hline")
    for row in rows:
        body.append(" & ".join(_esc(v) for v in row) + " \\\\")
    body.extend(["\\hline", "\\end{tabular}", "\\end{table}"])
    return "\n".join(body)


def write_csv_table(path: str | Path, headers: list[str], rows: list[list[Any]]) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)
    return dest
