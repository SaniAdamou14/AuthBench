"""Exact McNemar power: against scipy, closed forms and a simulation."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom, binomtest

from authbench.evaluate.power import (
    campaign_detection,
    mcnemar_p_value,
    mcnemar_power,
    power_table,
    required_campaigns,
)


@pytest.mark.parametrize("d", range(1, 31))
def test_the_p_value_is_scipys_exact_binomial_test(d: int) -> None:
    for x in range(d + 1):
        expected = binomtest(x, d, 0.5, alternative="two-sided").pvalue
        assert mcnemar_p_value(x, d - x) == pytest.approx(expected, rel=1e-12, abs=1e-15)


def test_with_equal_discordance_the_test_rejects_at_most_alpha() -> None:
    for n in (10, 37, 100, 400):
        assert mcnemar_power(n, 0.1, 0.1, 0.05) <= 0.05


def test_one_sided_discordance_matches_the_closed_form() -> None:
    # Only A ever wins: the test rejects once 2 x 0.5^d <= 0.05, that is from d = 6 on.
    n, p = 20, 0.3
    assert mcnemar_power(n, p, 0.0, 0.05) == pytest.approx(binom.sf(5, n, p), rel=1e-12)


def test_power_agrees_with_a_simulation() -> None:
    rng = np.random.default_rng(0)
    n, p10, p01, alpha = 60, 0.15, 0.05, 0.05
    draws = rng.multinomial(n, [p10, p01, 1 - p10 - p01], size=20_000)
    rejected = np.mean([mcnemar_p_value(int(a), int(b)) <= alpha for a, b, _ in draws])
    assert mcnemar_power(n, p10, p01, alpha) == pytest.approx(rejected, abs=0.015)


def test_required_campaigns_is_none_without_a_difference_and_stays_powered_beyond() -> None:
    assert required_campaigns(0.1, 0.1, 0.05) is None
    assert required_campaigns(0.0, 0.0, 0.05) is None
    grid = list(range(10, 400, 10))
    n = required_campaigns(0.2, 0.05, 0.05, grid=grid)
    assert n is not None
    assert all(mcnemar_power(m, 0.2, 0.05, 0.05) >= 0.8 for m in grid if m >= n)
    assert mcnemar_power(n - 10, 0.2, 0.05, 0.05) < 0.8 or n == grid[0]


def test_a_campaign_is_detected_when_its_best_rank_is_within_the_budget() -> None:
    ledger = pl.DataFrame(
        {
            "model": ["A", "A", "A", "B", "B", "B"],
            "campaign_id": [1, 1, 2, 1, 1, 2],
            "rank": [50, 8, 200, 12, 30, 5],
        }
    )
    detected = campaign_detection(ledger, [10, 100])
    assert detected["detected_at_10"].to_list() == [True, False, False, True]
    assert detected["detected_at_100"].to_list() == [True, False, True, True]
    (row,) = [r for r in power_table(ledger, [10], ["A", "B"], alpha=0.05)]
    # Campaign 1: A only (rank 8 against 12); campaign 2: B only (5 against 200).
    assert (row["detected_by_a_only"], row["detected_by_b_only"]) == (1, 1)
    assert row["n_campaigns"] == 2
