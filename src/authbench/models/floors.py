"""M0: comparison floors that every other model must beat."""

from __future__ import annotations

import numpy as np
import polars as pl

from authbench.models.base import BaseAnomalyScorer

_MASK64 = (1 << 64) - 1


def _splitmix64_uniform(keys: np.ndarray, seed: int) -> np.ndarray:
    """Uniform [0, 1) doubles from 64-bit keys through SplitMix64 (Steele et al., 2014)."""
    z = keys.astype(np.uint64) + np.uint64((seed * 0x9E3779B97F4A7C15) & _MASK64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0**-53


class RandomScorer(BaseAnomalyScorer):
    """M0a: uniform random score, a hash of `event_id` and seed so it is the same in any batch."""

    name = "M0a_random"
    requires_labels = False
    scores_row_locally = True

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def fit(self, train: pl.LazyFrame) -> None:
        return None

    def score(self, data: pl.LazyFrame) -> pl.Series:
        keys = data.select("event_id").collect().to_series().to_numpy()
        return pl.Series(self.name, _splitmix64_uniform(keys, self.seed))


class AlwaysFailScorer(BaseAnomalyScorer):
    """M0b: alert on every authentication failure, the realistic naive floor."""

    name = "M0b_always_fail"
    requires_labels = False
    scores_row_locally = True

    def fit(self, train: pl.LazyFrame) -> None:
        return None

    def score(self, data: pl.LazyFrame) -> pl.Series:
        return (
            data.select((~pl.col("success")).cast(pl.Float64).alias(self.name))
            .collect()
            .to_series()
        )
