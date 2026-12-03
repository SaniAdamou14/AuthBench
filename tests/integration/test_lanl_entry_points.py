"""The LANL entry points (`build_features.main`, `train_eval.main`) run end to end on the demo.

Both protocols, real Hydra configuration. Every labelled test event is in each model's ledger, day
sizes cover the test partition, and each first detection is its ledger's smallest rank.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from authbench.ingest.to_parquet import to_parquet_partitioned
from authbench.pipeline import build_features, train_eval
from authbench.pipeline.build_features import CONF_DIR

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def converted(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("lanl_entry_points")
    (base / "raw").mkdir()
    (base / "raw" / "redteam.txt.gz").write_bytes(
        gzip.compress((ROOT / "data" / "demo" / "redteam_demo.txt").read_bytes())
    )
    to_parquet_partitioned(
        ROOT / "data" / "demo" / "auth_demo.txt",
        base / "interim" / "auth",
        check_disk_space=False,
    )
    return base


def _run(base: Path, split: str) -> Path:
    out = base / split
    overrides = [
        "dataset=demo",
        f"split={split}",
        f"paths.raw_dir={base / 'raw'}",
        f"paths.interim_dir={base / 'interim'}",
        f"paths.processed_dir={out / 'processed'}",
        f"paths.reports_dir={out / 'reports'}",
        f"paths.figures_dir={out / 'reports' / 'figures'}",
        f"paths.tables_dir={out / 'reports' / 'tables'}",
        f"mlflow.tracking_uri=sqlite:///{(out / 'mlruns.db').as_posix()}",
        "eval.bootstrap.n_resamples=200",
        "eval.ledger.n_resamples=100",
        "eval.ledger.n_simulations=100",
        "eval.tuning.n_configs=3",
        "eval.fit_variance.seeds=[42,7]",
    ]
    if split == "harmonised":
        # Its test runs to LANL's last hour; the demo log holds days 0 to 11.
        overrides.append("split.test_hours=[41,288]")
        # The LANL run scores in several processes: exercised here through Hydra.
        overrides.append("runtime.scoring_jobs=2")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config", overrides=overrides)
    build_features.main(cfg)
    train_eval.main(cfg)
    return out


@pytest.mark.parametrize("split", ["demo_temporal", "harmonised"])
def test_build_features_then_train_eval_agree(converted: Path, split: str) -> None:
    out = _run(converted, split)
    tables = out / "reports" / "tables"
    for name in (
        "positives_ledger.csv",
        "day_sizes.csv",
        "budget_summary.json",
        "fit_variance.json",
        "bootstrap_sensitivity.json",
        "rolling_thresholds.json",
        "unseen_computers.json",
    ):
        assert (tables / name).exists(), name
    sensitivity = json.loads((tables / "bootstrap_sensitivity.json").read_text())
    assert [r["scheme"]["benign"] for r in sensitivity] == ["independent", "fixed", "common"]
    unseen = json.loads((tables / "unseen_computers.json").read_text())
    assert (
        unseen["n_test_events"]
        == pl.read_parquet(
            next((out / "processed" / "features").iterdir()) / "test" / "*.parquet"
        ).height
    )
    rolling = json.loads((tables / "rolling_thresholds.json").read_text())
    for records in rolling.values():
        # Four budgets, two windows, fixed and adaptive.
        assert len(records) == 16
        assert all(sum(r["alerts_per_day"]) >= 0 for r in records)

    (store,) = (out / "processed" / "features").iterdir()
    test = pl.read_parquet(store / "test" / "*.parquet")
    ledger = pl.read_csv(tables / "positives_ledger.csv")
    sizes = pl.read_csv(tables / "day_sizes.csv")
    assert int(test["is_malicious"].sum()) > 0
    assert sizes["events"].sum() == test.height
    assert sizes["positives"].sum() == int(test["is_malicious"].sum())

    labelled = set(test.filter(pl.col("is_malicious"))["event_id"].to_list())
    summary = json.loads((out / "reports" / "metrics_summary.json").read_text())
    assert summary, "no model was evaluated"
    for row in summary:
        rows = ledger.filter(pl.col("model") == row["model"])
        assert set(rows["event_id"].to_list()) == labelled, row["model"]
        assert row["operational"]["budget_for_first_detection"] == rows["rank"].min()

    has_validation = (store / "val").exists()
    assert has_validation == (split == "demo_temporal")
    if split == "demo_temporal":
        assert (tables / "r2_semi_supervised" / "positives_ledger.csv").exists()
