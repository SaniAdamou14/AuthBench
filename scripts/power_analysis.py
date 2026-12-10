"""Campaigns needed to separate two detectors' campaign recall, from a published run (exploratory).

    python scripts/power_analysis.py reports/runs/20261022T102638Z reports/power

Reads each protocol's `positives_ledger.csv` (arrival-order ranks) and writes, per protocol, every
pair of non-floor detectors at every budget: discordant campaigns, the McNemar p-value, and the
campaigns needed for 80% power at alpha 0.05 and at alpha 0.05 / pairs (Bonferroni), each with the
exact conditional test and with its mid-p version (columns ending in `_mid_p`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

from authbench.evaluate.power import power_table

BUDGETS = [10, 50, 100, 500]
FLOORS = {"M0a_random", "M0b_always_fail"}
ALPHA = 0.05


def main(run_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for protocol in ("harmonised", "temporal"):
        ledger = pl.read_csv(run_dir / protocol / "tables" / "positives_ledger.csv")
        models = sorted(set(ledger["model"].to_list()) - FLOORS)
        n_pairs = len(models) * (len(models) - 1) // 2
        rows = power_table(ledger, BUDGETS, models, alpha=ALPHA)
        strict = power_table(ledger, BUDGETS, models, alpha=ALPHA / n_pairs)
        for row, other in zip(rows, strict, strict=True):
            for test in ("", "_mid_p"):
                row[f"campaigns_for_80_percent_power_bonferroni{test}"] = other[
                    f"campaigns_for_80_percent_power{test}"
                ]
        record = {
            "source": (run_dir / protocol / "tables" / "positives_ledger.csv").as_posix(),
            "rank": "arrival order (column `rank`)",
            "alpha": ALPHA,
            "tests": "exact conditional McNemar; mid-p McNemar (Fagerland et al., 2013)",
            "n_pairs": n_pairs,
            "rows": rows,
        }
        (out_dir / f"{protocol}.json").write_text(json.dumps(record, indent=2))
        print(f"{protocol}: {len(rows)} rows, {n_pairs} pairs")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
