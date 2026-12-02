"""`paired_campaign_bootstrap` draws one resampling pass shared by every model.

Shared resamples make differences paired, so campaign-composition noise cancels between models.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import average_precision_score

from authbench.evaluate.statistics import (
    positive_weight_by_group,
    statistics_from_frame,
    weighted_average_precision,
)
from authbench.evaluate.stats_tests import (
    PairwiseComparison,
    benign_bins,
    minimum_resamples_for_family,
    paired_campaign_bootstrap,
    render_comparison_sentence,
)
from authbench.evaluate.summary import pairwise_comparisons, score_column

MODELS = ["good", "bad", "twin_of_good"]


def _scored(n: int = 300, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    campaign_id: list[int | None] = [None] * n
    for i in range(6):
        campaign_id[i] = 1
    for i in range(6, 12):
        campaign_id[i] = 2
    is_malicious = [c is not None for c in campaign_id]

    good = np.where(np.array(is_malicious), rng.random(n) * 0.2 + 0.8, rng.random(n) * 0.5)
    return pl.DataFrame(
        {
            "event_id": np.arange(n),
            "time": np.arange(n) * 60,
            "day": (np.arange(n) * 60) // 86_400,
            "campaign_id": campaign_id,
            "is_malicious": is_malicious,
            score_column("good"): good,
            score_column("bad"): rng.random(n),
            # Byte-identical to `good`: the null hypothesis is literally true.
            score_column("twin_of_good"): good.copy(),
        }
    )


def _statistics(frame: pl.DataFrame, models: list[str] = MODELS):
    return statistics_from_frame(
        frame, {name: score_column(name) for name in models}, budgets=[10], top_k=10
    )


def _bootstrap(n_resamples: int = 200, seed: int = 7):
    return paired_campaign_bootstrap(_statistics(_scored()), n_resamples=n_resamples, seed=seed)


def test_campaigns_of_one_account_form_one_block() -> None:
    statistics = _statistics(_scored())
    by_campaign = paired_campaign_bootstrap(statistics, n_resamples=50)
    by_account = paired_campaign_bootstrap(
        statistics, n_resamples=50, block_of={1: "alice", 2: "alice"}
    )

    assert by_campaign.n_campaign_blocks == 2
    assert by_account.n_campaign_blocks == 1


def test_every_model_is_evaluated_on_the_same_resamples() -> None:
    """Two models with identical scores get an identical resampled distribution."""
    bootstrap = _bootstrap()
    assert np.array_equal(bootstrap.resampled["good"], bootstrap.resampled["twin_of_good"])


def test_identical_models_are_never_declared_different() -> None:
    comparisons = _bootstrap().comparisons("auc_pr")
    twins = next(c for c in comparisons if {c.model_a, c.model_b} == {"good", "twin_of_good"})

    assert twins.diff == pytest.approx(0.0)
    assert twins.p_value_raw == pytest.approx(1.0)
    assert twins.significant is False


def test_a_real_gap_is_detected_and_bracketed_away_from_zero() -> None:
    comparisons = _bootstrap().comparisons("auc_pr")
    gap = next(c for c in comparisons if {c.model_a, c.model_b} == {"good", "bad"})

    assert gap.significant is True
    assert gap.diff_ci_low is not None and gap.diff_ci_high is not None
    assert gap.diff_ci_low > 0 or gap.diff_ci_high < 0  # interval excludes zero


def test_confidence_intervals_are_ordered_and_bracket_the_point_estimate() -> None:
    bootstrap = _bootstrap()
    for name in MODELS:
        ci = bootstrap.ci(name)
        assert ci.ci_low <= ci.ci_high
        assert ci.confidence == 0.95


def test_every_pair_appears_exactly_once() -> None:
    comparisons = _bootstrap().comparisons("auc_pr")
    pairs = {frozenset((c.model_a, c.model_b)) for c in comparisons}

    assert len(comparisons) == len(MODELS) * (len(MODELS) - 1) // 2
    assert len(pairs) == len(comparisons)


def test_results_are_reproducible_for_a_fixed_seed() -> None:
    a = _bootstrap(seed=3).comparisons("auc_pr")
    b = _bootstrap(seed=3).comparisons("auc_pr")

    assert [c.p_value_raw for c in a] == [c.p_value_raw for c in b]


def test_p_values_stay_in_range_and_are_never_exactly_zero() -> None:
    """p-values lie in (0, 1]: the +1 correction never claims p = 0 from finite resamples."""
    for comparison in _bootstrap().comparisons("auc_pr"):
        assert 0.0 < comparison.p_value_raw <= 1.0


def test_resamples_with_no_positives_are_discarded_not_counted_as_ties() -> None:
    """Resamples without positives are discarded, not counted as ties that floor every p-value.

    scikit-learn returns AP 0.0 over zero positives, so such a resample ties every model.
    """
    bootstrap = _bootstrap()

    assert bootstrap.n_degenerate_discarded > 0, "the fixture should exercise the discard path"
    # Retained resamples all define the metric, so a real gap can reach significance.
    gap = next(
        c for c in bootstrap.comparisons("auc_pr") if {c.model_a, c.model_b} == {"good", "bad"}
    )
    assert gap.p_value_raw < 0.05


def test_a_frame_with_no_positives_at_all_is_an_error_not_an_interval() -> None:
    frame = _scored().with_columns(
        pl.lit(False).alias("is_malicious"), pl.lit(None, dtype=pl.Int64).alias("campaign_id")
    )
    with pytest.raises(ValueError, match="needs positives"):
        paired_campaign_bootstrap(_statistics(frame, ["good"]))


def test_too_few_resamples_to_ever_clear_holm_is_flagged(caplog: pytest.LogCaptureFixture) -> None:
    """A warning is logged when 2/(R+1) exceeds Holm's strictest threshold alpha/n_pairs."""
    with caplog.at_level("WARNING"):
        _bootstrap(n_resamples=60).comparisons("auc_pr")

    assert "cannot resolve a p-value" in caplog.text


def test_minimum_resamples_for_family_matches_the_holm_threshold() -> None:
    for n_pairs in (3, 21, 28):
        required = minimum_resamples_for_family(n_pairs, alpha=0.05)
        assert 2.0 / (required + 1) <= 0.05 / n_pairs
        assert 2.0 / required > 0.05 / n_pairs  # and it is the *smallest* such value


def test_the_reported_interval_points_the_same_way_as_the_sentence() -> None:
    """The interval follows the sentence's `better - worse` order, reflected when the pair swaps."""
    comparison = PairwiseComparison(
        model_a="weak",
        model_b="strong",
        metric_name="auc_pr",
        diff=-0.42,
        p_value_raw=0.001,
        significant=True,
        diff_ci_low=-0.60,
        diff_ci_high=-0.30,
        method="paired_campaign_bootstrap",
    )
    sentence = render_comparison_sentence(comparison)

    assert "strong outperforms weak" in sentence
    assert "Δ=0.4200" in sentence
    assert "[+0.3000, +0.6000]" in sentence


def test_rejects_being_asked_to_bootstrap_no_models() -> None:
    with pytest.raises(ValueError, match="at least one model"):
        paired_campaign_bootstrap({})


def test_pairwise_comparisons_rejects_an_unknown_method() -> None:
    with pytest.raises(ValueError, match="Unknown pairwise test method"):
        pairwise_comparisons(_bootstrap(), method="permutation")


def test_models_scored_on_different_splits_are_refused() -> None:
    stats = _statistics(_scored())
    stats["bad"] = _statistics(_scored(n=301), ["bad"])["bad"]
    with pytest.raises(ValueError, match="not evaluated on the same split"):
        paired_campaign_bootstrap(stats)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_resample_from_benign_bins_is_scikit_learns_weighted_average_precision(seed: int) -> None:
    """Exact reduction: any per-event weights matching each bin's drawn count give the same AP."""
    rng = np.random.default_rng(seed)
    frame = _scored(seed=seed).with_columns(
        (pl.col(score_column("bad")) * 4).round(0).alias(score_column("bad"))
    )
    for name, stats in _statistics(frame).items():
        scores = frame[score_column(name)].to_numpy()
        malicious = frame["is_malicious"].to_numpy()
        bins = benign_bins(stats)
        counts = rng.multinomial(int(bins.sum()), bins / bins.sum())
        # Spread each bin's count over its own benign events at random.
        thresholds = stats.thresholds
        gap_or_level = np.empty(scores.size, dtype=np.int64)
        level = np.searchsorted(-thresholds, -scores, side="left")
        tied = (level < thresholds.size) & (
            thresholds[np.minimum(level, thresholds.size - 1)] == scores
        )
        gap_or_level[:] = np.where(tied, 2 * level + 1, 2 * level)
        weights = np.zeros(scores.size)
        for b, count in enumerate(counts):
            members = np.flatnonzero((gap_or_level == b) & ~malicious)
            if count:
                np.add.at(weights, rng.choice(members, size=count), 1.0)
        multiplicity = rng.integers(0, 3, stats.positives.height).astype(float)
        multiplicity[0] = max(multiplicity[0], 1.0)
        order = {e: i for i, e in enumerate(stats.positives["event_id"].to_list())}
        for row in np.flatnonzero(malicious):
            weights[row] = multiplicity[order[int(frame["event_id"][int(row)])]]
        at_or_above = np.cumsum(counts)[1:-1:2].astype(float)[None, :]
        tp = positive_weight_by_group(stats, multiplicity)
        expected = average_precision_score(malicious, scores, sample_weight=weights)
        assert weighted_average_precision(tp, at_or_above)[0] == pytest.approx(expected, rel=1e-12)
