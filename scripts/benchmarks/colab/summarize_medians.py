#!/usr/bin/env python3
"""Summarize aw-smart-classifier EvalReport JSON files using median and IQR.

Stdlib-only (no pip installs required). Works on both Colab results named
`eval-<version>-<slug>-b<batch>-c<ctx>-<cache>-run<n>.json` and local
`.cache/eval-*.json` files.
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

VERSION_RE = re.compile(r"^eval-(v\d+)-", re.IGNORECASE)


def iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    if len(values) == 2:
        return abs(values[1] - values[0]) / 2.0
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q3 - q1


def fmt_pct(values: list[float]) -> str:
    med = statistics.median(values) * 100.0
    if len(values) == 1:
        return f"{med:.1f}%"
    spread = iqr(values) * 100.0
    return f"{med:.1f}% (±{spread:.1f})"


def detect_version(path: Path) -> str:
    m = VERSION_RE.match(path.name)
    return m.group(1) if m else "-"


def main() -> int:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    files = sorted(target.glob("eval-*.json")) if target.is_dir() else [target]
    if not files:
        print(f"No eval-*.json files found in {target}", file=sys.stderr)
        return 1

    groups: dict[tuple[str, str, int, str, str], list[dict]] = defaultdict(list)
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            metrics = data["metrics"]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            print(f"[warn] skipping {path.name}: {exc}", file=sys.stderr)
            continue

        key = (
            detect_version(path),
            str(metrics.get("model", "")),
            int(metrics.get("batch_size", 0)),
            str(metrics.get("cache_type", "")),
            str(metrics.get("explain") or "-"),
        )
        groups[key].append(metrics)

    if not groups:
        print("No valid EvalReport JSON files found.", file=sys.stderr)
        return 1

    print(
        "| Version | Model | Batch | Cache | Explain | n | Exact (med ± IQR) | Accept | Top-Level | Action | Must-Match | Regex | FP | Missing | Median s |"
    )
    print("|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    ordered = sorted(
        groups.items(),
        key=lambda item: (item[0][0], -statistics.median([m.get("accept_rate", 0.0) for m in item[1]]), item[0][1]),
    )
    for (ver, model, batch, cache, explain), items in ordered:
        n = len(items)
        elapsed_med = statistics.median([float(m.get("elapsed_seconds", 0.0)) for m in items])
        row = [
            ver,
            f"`{model}`",
            str(batch),
            f"`{cache}`",
            f"`{explain}`",
            str(n),
            fmt_pct([float(m.get("exact_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("accept_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("top_level_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("action_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("must_match_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("regex_valid_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("false_positive_rate", 0.0)) for m in items]),
            fmt_pct([float(m.get("missing_rate", 0.0)) for m in items]),
            f"{elapsed_med:.1f}s",
        ]
        print("| " + " | ".join(row) + " |")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
