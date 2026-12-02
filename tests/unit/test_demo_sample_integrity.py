"""The demo sample carries positives, and enough campaigns, in every partition.

With none in validation, M1's weight search scores every candidate 0 and keeps an arbitrary draw.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from authbench.evaluate.stats_tests import MIN_CAMPAIGNS_FOR_SIGNIFICANCE
from authbench.models.rules import RULES, NoPositivesInValidationError, RulesScorer
from authbench.pipeline.tuning import tune_and_fit
from authbench.split.temporal import TemporalSplitConfig

DEMO_REDTEAM = "data/demo/redteam_demo.txt"
DEMO_SPLIT_CONF = "conf/split/demo_temporal.yaml"
SECONDS_PER_DAY = 86_400


def _redteam_days() -> set[int]:
    frame = pl.read_csv(
        DEMO_REDTEAM,
        has_header=False,
        new_columns=["time", "user_at_domain", "src_computer", "dst_computer"],
    )
    return set((frame["time"] // SECONDS_PER_DAY).to_list())


def _redteam_frame() -> pl.DataFrame:
    return pl.read_csv(
        DEMO_REDTEAM,
        has_header=False,
        new_columns=["time", "user_at_domain", "src_computer", "dst_computer"],
    ).with_columns((pl.col("time") // SECONDS_PER_DAY).alias("day"))


def _campaigns_in(partition: str) -> int:
    """A partition's campaign count: its distinct `user@domain` (one user per demo campaign)."""
    config = TemporalSplitConfig.from_hydra(OmegaConf.load(DEMO_SPLIT_CONF))
    start, end = getattr(config, f"{partition}_days")
    window = _redteam_frame().filter(pl.col("day").is_between(start, end))
    return int(window["user_at_domain"].n_unique())


@pytest.mark.parametrize("partition", ["train", "val", "test"])
def test_every_demo_partition_contains_redteam_activity(partition: str) -> None:
    config = TemporalSplitConfig.from_hydra(OmegaConf.load(DEMO_SPLIT_CONF))
    start, end = getattr(config, f"{partition}_days")
    days_in_partition = {d for d in _redteam_days() if start <= d <= end}

    assert days_in_partition, (
        f"The demo sample has no red-team events in the {partition} partition "
        f"(days {start}-{end}). Regenerate it with scripts/generate_demo_data.py — "
        "an empty validation window silently reduces M1's weight calibration to a "
        "single arbitrary random draw."
    )


def test_the_test_split_carries_enough_campaigns_to_estimate_significance() -> None:
    """The test split holds at least `MIN_CAMPAIGNS_FOR_SIGNIFICANCE` campaigns.

    Campaigns are the bootstrap's unit: with one, every p-value sits on the floor `2/(R+1)`.
    """
    n_campaigns = _campaigns_in("test")

    assert n_campaigns >= MIN_CAMPAIGNS_FOR_SIGNIFICANCE, (
        f"The demo test split holds {n_campaigns} campaign(s); the bootstrap needs at "
        f"least {MIN_CAMPAIGNS_FOR_SIGNIFICANCE} for significance to be estimable at all. "
        "Raise _CAMPAIGNS_PER_PARTITION['test'] in scripts/generate_demo_data.py."
    )


def test_validation_carries_more_than_one_campaign_for_m1_calibration() -> None:
    """Validation holds at least two campaigns, else M1's weight search is near degenerate."""
    assert _campaigns_in("val") >= 2


def test_tuning_rejects_a_validation_set_with_no_positives() -> None:
    """Tuning M1 on a validation set without positives raises and leaves the weights uniform."""
    n = 64
    rng = np.random.default_rng(0)
    features = pl.LazyFrame(
        {
            "event_id": np.arange(n),
            "time": np.arange(n) * 60,
            "day": np.zeros(n, dtype=np.int64),
            "src_user": ["U1"] * n,
            "auth_type": ["Kerberos"] * n,
            "src_computer": ["C1"] * n,
            "dst_computer": ["C2"] * n,
            "pair_is_new": rng.integers(0, 2, n).astype(bool),
            "src_user_1h_n_distinct_dst": rng.integers(0, 5, n),
            "dst_computer_1h_n_failures": rng.integers(0, 3, n),
            "is_success": rng.integers(0, 2, n).astype(bool),
            "hour_deviation_from_profile": rng.random(n),
            "src_user_is_machine": np.zeros(n, dtype=bool),
            "pair_global_rarity": rng.random(n),
            "user_src_is_new": np.zeros(n, dtype=bool),
            "user_auth_is_new": rng.integers(0, 2, n).astype(bool),
            "prev_dst_is_src": rng.integers(0, 2, n).astype(bool),
            "hours_since_prev_event_same_user": rng.random(n),
            "is_malicious": np.zeros(n, dtype=bool),
            "campaign_id": pl.Series([None] * n, dtype=pl.Int64),
        }
    )

    scorer = RulesScorer()
    with pytest.raises(NoPositivesInValidationError, match="validation"):
        tune_and_fit([scorer], features, features, n_configs=5, seed=0)

    # The weights must be left at their uniform prior, not half-mutated.
    assert scorer.weights == pytest.approx({r.id: 1.0 / len(RULES) for r in RULES})
