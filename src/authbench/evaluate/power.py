"""Power of a paired campaign-recall comparison, and the campaigns it would need (exploratory).

Two detectors are compared at budget k by an exact McNemar test on the campaigns one detects and
the other misses. With campaigns drawn independently, discordances are binomial, so power is exact
(no simulation). Plug-in rates come from one run: the answer is about campaigns like those, not a
property of the detectors, and it plans a future evaluation; it does not interpret this one.

Two versions of the test: the exact conditional one, and its mid-p version (Fagerland, Lydersen and
Laake, 2013, BMC Medical Research Methodology 13:91), which they found less conservative and still
within the nominal level in every scenario they studied.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import polars as pl
from scipy.stats import binom

TESTS = ("exact", "mid_p")


def _p_values(d: int, test: str) -> np.ndarray:
    """Two-sided p-values for x = 0..d campaigns favouring A among d discordant ones."""
    if test not in TESTS:
        raise ValueError(f"test must be one of {TESTS}, got {test!r}")
    x = np.arange(d + 1)
    lower = np.minimum(binom.cdf(x, d, 0.5), binom.sf(x - 1, d, 0.5))
    if test == "exact":
        return np.asarray(np.minimum(1.0, 2 * lower))
    # Mid-p: half the point probability off the one-sided exact p-value, then doubled (their
    # eq. 5); 1 - f/2 when both directions are equal (their eq. 6).
    point = binom.pmf(x, d, 0.5)
    p = np.minimum(1.0, 2 * (lower - point / 2))
    return np.asarray(np.where(2 * x == d, 1 - point / 2, p))


@lru_cache(maxsize=8192)
def _rejection(d: int, alpha: float, test: str = "exact") -> np.ndarray:
    """For x = 0..d campaigns favouring A among d discordant ones: does the test reject?"""
    return np.asarray(_p_values(d, test) <= alpha, dtype=bool)


def mcnemar_p_value(favour_a: int, favour_b: int, test: str = "exact") -> float:
    """Two-sided McNemar p-value of `favour_a` among the discordant pairs, exact or mid-p."""
    d = favour_a + favour_b
    if test not in TESTS:
        raise ValueError(f"test must be one of {TESTS}, got {test!r}")
    if d == 0:
        return 1.0
    return float(_p_values(d, test)[favour_a])


def mcnemar_power(n: int, p10: float, p01: float, alpha: float, test: str = "exact") -> float:
    """Probability that the test rejects with `n` independent campaigns.

    `p10`: a campaign is detected by A and missed by B; `p01`: the reverse.
    """
    discordant = p10 + p01
    if n <= 0 or discordant <= 0:
        return 0.0
    q = p10 / discordant
    power = 0.0
    for d, weight in enumerate(binom.pmf(np.arange(n + 1), n, discordant)):
        if weight < 1e-15 or d == 0:
            continue
        reject = _rejection(d, alpha, test)
        power += weight * float(binom.pmf(np.arange(d + 1), d, q)[reject].sum())
    return power


def required_campaigns(
    p10: float,
    p01: float,
    alpha: float,
    target: float = 0.8,
    grid: list[int] | None = None,
    test: str = "exact",
) -> int | None:
    """Smallest grid size from which power stays at or above `target`; `None` within the grid.

    Exact tests have saw-toothed power, so a size counts only if every larger grid size also does.
    """
    sizes = grid or [*range(10, 200, 10), *range(200, 1000, 50), *range(1000, 5001, 250)]
    answer = None
    # From the largest size down, stopping at the first one below target: the same answer.
    for n in reversed(sizes):
        if mcnemar_power(n, p10, p01, alpha, test) < target:
            break
        answer = n
    return answer


def campaign_detection(
    ledger: pl.DataFrame, budgets: list[int], rank_column: str = "rank"
) -> pl.DataFrame:
    """One row per model and campaign: is it detected at each budget (its best rank within k)?"""
    best = ledger.group_by("model", "campaign_id").agg(pl.col(rank_column).min().alias("best"))
    return best.with_columns((pl.col("best") <= k).alias(f"detected_at_{k}") for k in budgets).sort(
        "model", "campaign_id"
    )


def power_table(
    ledger: pl.DataFrame,
    budgets: list[int],
    models: list[str],
    *,
    alpha: float,
    rank_column: str = "rank",
) -> list[dict[str, object]]:
    """For each pair and budget: observed discordances, p-values and campaigns needed.

    Both tests: `exact` columns keep their v3.0.0 names; mid-p columns end in `_mid_p`.
    """
    detected = campaign_detection(ledger, budgets, rank_column)
    rows = []
    for i, a in enumerate(models):
        for b in models[i + 1 :]:
            pair = detected.filter(pl.col("model") == a).join(
                detected.filter(pl.col("model") == b), on="campaign_id", suffix="_b"
            )
            n = pair.height
            for k in budgets:
                hit_a = pair[f"detected_at_{k}"].to_numpy()
                hit_b = pair[f"detected_at_{k}_b"].to_numpy()
                n10, n01 = int((hit_a & ~hit_b).sum()), int((~hit_a & hit_b).sum())
                rows.append(
                    {
                        "model_a": a,
                        "model_b": b,
                        "budget": k,
                        "n_campaigns": n,
                        "detected_by_a_only": n10,
                        "detected_by_b_only": n01,
                        "p_value_exact": mcnemar_p_value(n10, n01),
                        "p_value_mid_p": mcnemar_p_value(n10, n01, "mid_p"),
                        "campaigns_for_80_percent_power": (
                            required_campaigns(n10 / n, n01 / n, alpha) if n else None
                        ),
                        "campaigns_for_80_percent_power_mid_p": (
                            required_campaigns(n10 / n, n01 / n, alpha, test="mid_p") if n else None
                        ),
                    }
                )
    return rows
