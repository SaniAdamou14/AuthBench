"""McNemar power, exact and mid-p: against scipy, a published table, closed forms and simulations."""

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


@pytest.mark.parametrize(
    ("favour_a", "favour_b", "exact", "mid_p"),
    # Fagerland, Lydersen and Laake (2013), table 6: the Bentur et al. and Cavo et al. examples.
    [(1, 7, 0.0703, 0.0391), (7, 1, 0.0703, 0.0391), (6, 16, 0.0525, 0.0347)],
)
def test_p_values_match_the_published_examples(
    favour_a: int, favour_b: int, exact: float, mid_p: float
) -> None:
    assert mcnemar_p_value(favour_a, favour_b) == pytest.approx(exact, abs=5e-5)
    assert mcnemar_p_value(favour_a, favour_b, "mid_p") == pytest.approx(mid_p, abs=5e-5)


@pytest.mark.parametrize("d", range(1, 31))
def test_mid_p_is_the_exact_p_value_less_the_point_probability(d: int) -> None:
    for x in range(d + 1):
        point = binom.pmf(x, d, 0.5)
        # Their eq. (6) when both directions are equal, eq. (5) otherwise.
        balanced = 2 * x == d
        expected = 1 - point / 2 if balanced else binomtest(x, d, 0.5).pvalue - point
        assert mcnemar_p_value(x, d - x, "mid_p") == pytest.approx(expected, rel=1e-12, abs=1e-15)
        assert mcnemar_p_value(x, d - x, "mid_p") <= mcnemar_p_value(x, d - x)


def test_mid_p_one_sided_discordance_matches_the_closed_form() -> None:
    # Only A ever wins: the mid-p value is 0.5^d, at most 0.05 from d = 5 on (exact: d = 6).
    n, p = 20, 0.3
    assert mcnemar_power(n, p, 0.0, 0.05, "mid_p") == pytest.approx(binom.sf(4, n, p), rel=1e-12)


def test_mid_p_is_at_least_as_powerful_and_near_the_level_under_the_null() -> None:
    for n in (10, 20, 60, 200):
        for p10, p01 in ((0.15, 0.05), (0.1, 0.1), (0.3, 0.1)):
            assert mcnemar_power(n, p10, p01, 0.05, "mid_p") >= mcnemar_power(n, p10, p01, 0.05)
    # Not guaranteed (their abstract): at n = 20 and 40% discordance it rejects 5.02% of the time.
    sizes = [mcnemar_power(n, q, q, 0.05, "mid_p") for n in (10, 20, 60, 200) for q in (0.05, 0.2)]
    assert max(sizes) < 0.051


def test_mid_p_power_agrees_with_a_simulation() -> None:
    rng = np.random.default_rng(1)
    n, p10, p01, alpha = 60, 0.15, 0.05, 0.05
    draws = rng.multinomial(n, [p10, p01, 1 - p10 - p01], size=20_000)
    rejected = np.mean([mcnemar_p_value(int(a), int(b), "mid_p") <= alpha for a, b, _ in draws])
    assert mcnemar_power(n, p10, p01, alpha, "mid_p") == pytest.approx(rejected, abs=0.015)


def test_mid_p_needs_no_more_campaigns_than_the_exact_test() -> None:
    grid = list(range(10, 400, 10))
    exact = required_campaigns(0.2, 0.05, 0.05, grid=grid)
    mid_p = required_campaigns(0.2, 0.05, 0.05, grid=grid, test="mid_p")
    assert exact is not None and mid_p is not None and mid_p <= exact


def test_an_unknown_test_is_refused() -> None:
    with pytest.raises(ValueError, match="test must be one of"):
        mcnemar_p_value(1, 2, "asymptotic")
    with pytest.raises(ValueError, match="test must be one of"):
        mcnemar_p_value(0, 0, "asymptotic")


def test_the_power_table_reports_both_tests() -> None:
    ledger = pl.DataFrame(
        {
            "model": ["A"] * 8 + ["B"] * 8,
            "campaign_id": list(range(8)) * 2,
            # A finds campaign 0 only; B finds campaigns 1 to 7: the (1, 7) example above.
            "rank": [1] + [900] * 7 + [900] + [1] * 7,
        }
    )
    (row,) = power_table(ledger, [10], ["A", "B"], alpha=0.05)
    assert (row["detected_by_a_only"], row["detected_by_b_only"]) == (1, 7)
    assert row["p_value_exact"] == pytest.approx(0.0703, abs=5e-5)
    assert row["p_value_mid_p"] == pytest.approx(0.0391, abs=5e-5)
    assert "campaigns_for_80_percent_power_mid_p" in row
