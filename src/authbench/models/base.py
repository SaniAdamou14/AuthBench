"""The contract every model in the catalog satisfies.

Evaluation uses only the rank of `score()`, so scores of any scale compare without calibration.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import polars as pl

logger = logging.getLogger(__name__)


@runtime_checkable
class AnomalyScorer(Protocol):
    name: str
    requires_labels: bool
    #: True when `score()` depends only on the row, so scoring day by day equals scoring whole.
    #: Cross-row state (e.g. M1's R6, R7) must come precomputed from features, or it resets daily.
    scores_row_locally: bool

    def fit(self, train: pl.LazyFrame) -> None:
        """Fit on the training partition (split boundary enforced upstream, `split.temporal`)."""
        ...

    def score(self, data: pl.LazyFrame) -> pl.Series:
        """One score per event, same row order; higher is more anomalous, only rank matters."""
        ...


#: Default fit-sample size for vector-space models: bounds memory; every event is still scored.
DEFAULT_FIT_SAMPLE_SIZE = 5_000_000


def sample_for_fit(train: pl.LazyFrame, sample_size: int | None, seed: int) -> pl.LazyFrame:
    """Seeded sample of at most `sample_size` training rows; `None` means no limit."""
    if sample_size is None:
        return train

    n_rows = train.select(pl.len()).collect().item()
    if n_rows <= sample_size:
        return train

    logger.info("Fitting on a seeded sample of %d/%d training rows.", sample_size, n_rows)
    return train.collect().sample(n=sample_size, seed=seed, shuffle=False).lazy()


class BaseAnomalyScorer:
    """Optional base class with the `AnomalyScorer` attributes; subclasses implement fit/score."""

    name: str = "base"
    requires_labels: bool = False
    # Off by default: a wrong claim gives plausible numbers, not an error.
    scores_row_locally: bool = False

    def fit(self, train: pl.LazyFrame) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def score(self, data: pl.LazyFrame) -> pl.Series:  # pragma: no cover - overridden
        raise NotImplementedError
