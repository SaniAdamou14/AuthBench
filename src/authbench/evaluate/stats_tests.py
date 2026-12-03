"""Statistical uncertainty: a paired block bootstrap with Holm-Bonferroni correction.

Positives cluster in few campaigns, so a block is one account's (or campaign's) positives, each
benign event a singleton; blocks are pooled, not stratified, so the positive count varies.
"""

from __future__ import annotations

import logging
import zlib
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.stats import norm

from authbench.evaluate.statistics import (
    ModelStatistics,
    average_precision,
    positive_weight_by_group,
    weighted_average_precision,
)

logger = logging.getLogger(__name__)

# With one positive block every p-value sits on the resolution floor: significance is not estimable.
MIN_CAMPAIGNS_FOR_SIGNIFICANCE = 2


def minimum_resamples_for_family(n_comparisons: int, alpha: float = 0.05) -> int:
    """Smallest R with `2 / (R + 1) <= alpha / m`; below it Holm rejects nothing, by arithmetic."""
    return int(np.ceil(2 * n_comparisons / alpha)) - 1


def p_value_monte_carlo_se(p: float, n_resamples: int) -> float:
    """Monte Carlo standard error of the percentile-inversion p-value, sqrt(2p (1 - p/2) / R).

    p is about 2t/R with t, the smaller tail count, binomial with probability p/2.
    """
    return float(np.sqrt(2 * p * (1 - p / 2) / n_resamples))


@dataclass
class BootstrapResult:
    point_estimate: float
    ci_low: float
    ci_high: float
    confidence: float
    #: "bca", or "percentile" where the BCa correction is undefined (see `bca_interval`).
    method: str = "percentile"
    #: Order statistics bracketing each endpoint with 95% Monte Carlo coverage (seed sensitivity).
    ci_low_mc: tuple[float, float] | None = None
    ci_high_mc: tuple[float, float] | None = None


def _quantile_mc_range(ordered: np.ndarray, q: float) -> tuple[float, float]:
    """Order statistics around the q-quantile of `ordered` covering it with 95% probability."""
    r = ordered.size
    half = 1.96 * np.sqrt(r * q * (1 - q))
    low = int(np.clip(np.floor(r * q - half), 0, r - 1))
    high = int(np.clip(np.ceil(r * q + half), 0, r - 1))
    return float(ordered[low]), float(ordered[high])


def bca_interval(
    resampled: np.ndarray,
    point: float,
    jackknife_values: np.ndarray,
    jackknife_weights: np.ndarray,
    confidence: float,
) -> BootstrapResult:
    """Bias-corrected and accelerated interval (Efron, 1987; Efron and Tibshirani, 1993, ch. 14).

    Bias correction: share of resamples below the estimate, ties half; acceleration: skewness of the
    weighted leave-one-unit-out values. Falls back to percentile (and says so) when either is
    undefined: all resamples on one side, or a unit whose removal leaves no positive.
    """
    alpha = 1 - confidence
    levels = np.array([alpha / 2, 1 - alpha / 2])
    method = "percentile"
    share = (
        np.count_nonzero(resampled < point) + 0.5 * np.count_nonzero(resampled == point)
    ) / resampled.size
    if 0 < share < 1 and jackknife_values.size and np.isfinite(jackknife_values).all():
        centre = np.average(jackknife_values, weights=jackknife_weights)
        spread = centre - jackknife_values
        variance = float(np.sum(jackknife_weights * spread**2))
        acceleration = (
            float(np.sum(jackknife_weights * spread**3)) / (6 * variance**1.5)
            if variance > 0
            else 0.0
        )
        z0, z = norm.ppf(share), norm.ppf(levels)
        denominator = 1 - acceleration * (z0 + z)
        if (denominator > 0).all():
            levels, method = norm.cdf(z0 + (z0 + z) / denominator), "bca"
    low, high = np.quantile(resampled, levels)
    ordered = np.sort(resampled)
    return BootstrapResult(
        point_estimate=point,
        ci_low=float(low),
        ci_high=float(high),
        confidence=confidence,
        method=method,
        ci_low_mc=_quantile_mc_range(ordered, float(levels[0])),
        ci_high_mc=_quantile_mc_range(ordered, float(levels[1])),
    )


@dataclass
class PairedBootstrap:
    """One block-bootstrap resampling pass, shared by every model.

    Every model is scored on the same resample, so differences are paired and the campaign noise
    that dominates variance cancels between two models.
    """

    model_names: list[str]
    point_estimates: dict[str, float]
    resampled: dict[str, np.ndarray]
    confidence: float
    n_resamples: int
    n_degenerate_discarded: int = 0
    # Positive blocks (accounts or campaigns) in the split: the bootstrap's sample size.
    n_campaign_blocks: int = 0
    #: Per model, the leave-one-unit-out values and their multiplicities, for BCa.
    jackknife: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    #: How benign events were drawn and whether block counts were fixed (`BENIGN_SCHEMES`).
    scheme: dict[str, object] = field(
        default_factory=lambda: {"benign": "common", "stratified": False}
    )

    @property
    def minimum_resolvable_p_value(self) -> float:
        """The smallest p-value this many resamples can express, two-sided."""
        return 2.0 / (self.n_resamples + 1)

    def ci(self, model_name: str) -> BootstrapResult:
        values, weights = self.jackknife.get(model_name, (np.empty(0), np.empty(0)))
        return bca_interval(
            self.resampled[model_name],
            self.point_estimates[model_name],
            values,
            weights,
            self.confidence,
        )

    def comparisons(self, metric_name: str, *, alpha: float = 0.05) -> list[PairwiseComparison]:
        """Every pairwise comparison, Holm-Bonferroni corrected across the whole family.

        Two-sided percentile-bootstrap p-value for H0: Δ = 0, with the +1 correction; ties count in
        both tails, sound only because degenerate resamples are redrawn. The difference interval is
        percentile, so it excludes zero exactly when the test rejects.
        """
        pairs = [(a, b) for i, a in enumerate(self.model_names) for b in self.model_names[i + 1 :]]
        ci_alpha = 1 - self.confidence

        required = minimum_resamples_for_family(len(pairs), alpha)
        if self.n_resamples < required:
            logger.warning(
                "%d resamples cannot resolve a p-value below %.5f, but Holm-Bonferroni over "
                "%d pairs demands %.5f. Every comparison will come back non-significant by "
                "arithmetic alone: indistinguishable from a real null result. Raise "
                "eval.bootstrap.n_resamples to at least %d.",
                self.n_resamples,
                self.minimum_resolvable_p_value,
                len(pairs),
                alpha / len(pairs),
                required,
            )

        raw_p_values, diffs, intervals, at_floor = [], [], [], []
        for a, b in pairs:
            delta = self.resampled[a] - self.resampled[b]
            n_le = int(np.count_nonzero(delta <= 0))
            n_ge = int(np.count_nonzero(delta >= 0))
            tail = min(n_le, n_ge)
            raw_p_values.append(min(1.0, 2.0 * (tail + 1) / (self.n_resamples + 1)))
            # `tail == 0`: no resample crossed zero, so p is the floor 2/(R+1), an upper bound.
            at_floor.append(tail == 0)

            diffs.append(self.point_estimates[a] - self.point_estimates[b])
            lo, hi = np.quantile(delta, [ci_alpha / 2, 1 - ci_alpha / 2])
            intervals.append((float(lo), float(hi)))

        significances = holm_bonferroni(raw_p_values, alpha=alpha)
        adjusted_p_values = holm_adjusted_p_values(raw_p_values)

        # Below two positive blocks every resample holds the same attack: each p is the floor.
        if self.n_campaign_blocks < MIN_CAMPAIGNS_FOR_SIGNIFICANCE:
            logger.warning(
                "%d positive block(s) in the resampled split: a block bootstrap has "
                "no block-level variation to draw on, so every pairwise p-value collapses "
                "onto its own resolution floor (%.5f). All %d comparisons are reported as "
                "not significant; the point estimates and intervals still stand, the "
                "significance verdict does not.",
                self.n_campaign_blocks,
                self.minimum_resolvable_p_value,
                len(pairs),
            )
            significances = [False] * len(pairs)

        return [
            PairwiseComparison(
                model_a=a,
                model_b=b,
                metric_name=metric_name,
                diff=diff,
                p_value_raw=p,
                significant=sig,
                p_value_holm_adjusted=adjusted,
                at_resolution_floor=floored,
                diff_ci_low=ci[0],
                diff_ci_high=ci[1],
                method="paired_block_bootstrap",
                p_value_mc_se=p_value_monte_carlo_se(p, self.n_resamples),
            )
            for (a, b), diff, p, adjusted, sig, ci, floored in zip(
                pairs,
                diffs,
                raw_p_values,
                adjusted_p_values,
                significances,
                intervals,
                at_floor,
                strict=True,
            )
        ]


def _shared_draws(
    n_campaigns: int, n_benign: int, n_resamples: int, seed: int, max_attempts: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """Campaign multiplicities and benign draw count per kept resample, and the number redrawn.

    Blocks drawn with replacement: the campaign count is binomial, then multiplicities multinomial
    and uniform; a resample with no campaign is redrawn.
    """
    rng = np.random.default_rng(seed)
    n_blocks = n_campaigns + n_benign
    campaign_draws: list[np.ndarray] = []
    multiplicities: list[np.ndarray] = []
    n_kept = drawn = 0
    while n_kept < n_resamples and drawn < max_attempts:
        batch = min(n_resamples, max_attempts - drawn)
        n_campaign_draws = rng.binomial(n_blocks, n_campaigns / n_blocks, size=batch)
        campaign_draws.append(n_campaign_draws)
        multiplicities.append(
            rng.multinomial(n_campaign_draws, np.full(n_campaigns, 1 / n_campaigns))
        )
        n_kept += int((n_campaign_draws > 0).sum())
        drawn += batch
    all_draws = np.concatenate(campaign_draws)
    kept = np.flatnonzero(all_draws > 0)
    if kept.size < n_resamples:
        raise ValueError(
            f"Only {kept.size}/{n_resamples} non-degenerate resamples in {drawn} attempts. "
            "The test split has too few positive blocks for a block bootstrap to say "
            "anything; report the point estimates without intervals rather than intervals "
            "nobody should trust."
        )
    kept = kept[:n_resamples]
    n_degenerate = int(kept[-1] + 1 - n_resamples)
    return np.concatenate(multiplicities)[kept], n_blocks - all_draws[kept], n_degenerate


def _stratified_draws(
    n_campaigns: int, n_benign: int, n_resamples: int, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """`_shared_draws` with as many positive blocks and benign events per resample as the split."""
    rng = np.random.default_rng(seed)
    multiplicity = rng.multinomial(
        n_campaigns, np.full(n_campaigns, 1 / n_campaigns), size=n_resamples
    )
    return multiplicity, np.full(n_resamples, n_benign), 0


#: Benign draws: one generator for every model (v2), one per model, or none (counts held fixed).
BENIGN_SCHEMES = ("common", "independent", "fixed")


def benign_bins(stats: ModelStatistics) -> np.ndarray:
    """Benign counts per bin: gap above and level with each threshold in turn, then the rest."""
    above, level = stats.benign_above, stats.benign_level
    gaps = above - np.concatenate([[0], above[:-1] + level[:-1]])
    rest = stats.n_benign - (int(above[-1] + level[-1]) if above.size else 0)
    bins = np.empty(2 * above.size + 1, dtype=np.int64)
    bins[0:-1:2], bins[1:-1:2], bins[-1] = gaps, level, rest
    if (bins < 0).any():
        raise ValueError(f"{stats.model_name}: benign counts are inconsistent with its thresholds.")
    return bins


def jackknife(
    stats: ModelStatistics, positive_block: np.ndarray, n_blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """AUC-PR with each resampling unit left out, and how many units give each value.

    Units are the positive blocks and the benign events; a benign event's effect depends only on its
    bin, so each non-empty bin gives one value weighted by its size (exact).
    """
    at_or_above = (stats.benign_above + stats.benign_level).astype(np.float64)
    m = at_or_above.size
    without_block = 1.0 - (positive_block[None, :] == np.arange(n_blocks)[:, None])
    block_values = weighted_average_precision(
        positive_weight_by_group(stats, without_block), np.broadcast_to(at_or_above, (n_blocks, m))
    )
    bins = benign_bins(stats)
    occupied = np.flatnonzero(bins)
    # Bin b (gap j at 2j, level j at 2j + 1) is counted at threshold j when b <= 2j + 1.
    counted = occupied[:, None] <= 2 * np.arange(m)[None, :] + 1
    all_positives = positive_weight_by_group(stats, np.ones(stats.positives.height))
    bin_values = weighted_average_precision(
        np.broadcast_to(all_positives, (occupied.size, m)), at_or_above[None, :] - counted
    )
    return (
        np.concatenate([block_values, bin_values]),
        np.concatenate([np.ones(n_blocks), bins[occupied].astype(np.float64)]),
    )


def paired_campaign_bootstrap(
    statistics: dict[str, ModelStatistics],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    max_attempts_factor: int = 20,
    block_of: dict[int, str] | None = None,
    benign: str = "common",
    stratified: bool = False,
) -> PairedBootstrap:
    """AUC-PR of every model on `n_resamples` block resamples of the split.

    `block_of` maps each campaign to its block (its account in the reported runs, since campaigns of
    one account are not independent); without it each campaign is a block. Benign draws are a
    multinomial over `benign_bins`, exactly the per-event scheme's distribution for AUC-PR, from the
    same seed for every model; campaign draws are shared, so comparisons are paired exactly in the
    campaign component, which carries the variance. Resamples with no campaign are redrawn, since
    AUC-PR over zero positives is undefined (counted in `n_degenerate_discarded`).

    A common seed couples two models' benign draws without pairing benign events: sensitivity
    variants draw them per model (`independent`) or hold them fixed (`fixed`), and `stratified`
    fixes the number of positive blocks and benign events in every resample.
    """
    if benign not in BENIGN_SCHEMES:
        raise ValueError(f"benign={benign!r} is not one of {BENIGN_SCHEMES}.")
    if not statistics:
        raise ValueError("paired_campaign_bootstrap needs at least one model to evaluate.")
    names = list(statistics)
    reference = statistics[names[0]]
    if not reference.positives.height:
        raise ValueError(
            "paired_campaign_bootstrap needs positives: the split has none, so every ranking "
            "metric on it is undefined. This is a split bug, not a result."
        )
    for name in names[1:]:
        other = statistics[name]
        if other.n_benign != reference.n_benign or not other.positives["event_id"].equals(
            reference.positives["event_id"]
        ):
            raise ValueError(f"{name} was not evaluated on the same split as {names[0]}.")

    campaign = reference.positives["campaign_id"].to_list()
    keys = [str(block_of[c]) if block_of is not None else str(c) for c in campaign]
    blocks, positive_block = np.unique(np.array(keys), return_inverse=True)
    multiplicity, benign_draws, n_degenerate = (
        _stratified_draws(blocks.size, reference.n_benign, n_resamples, seed)
        if stratified
        else _shared_draws(
            blocks.size, reference.n_benign, n_resamples, seed, n_resamples * max_attempts_factor
        )
    )
    positive_weight = multiplicity[:, positive_block]

    resampled = {}
    for name in names:
        stats = statistics[name]
        bins = benign_bins(stats)
        if benign == "fixed":
            at_or_above = np.broadcast_to(
                (stats.benign_above + stats.benign_level).astype(np.float64),
                (n_resamples, stats.thresholds.size),
            )
        else:
            rng = np.random.default_rng(
                [seed, 1] if benign == "common" else [seed, 2, zlib.crc32(name.encode())]
            )
            draws = (
                rng.multinomial(benign_draws, bins / stats.n_benign)
                if stats.n_benign
                else np.zeros((n_resamples, bins.size), dtype=np.int64)
            )
            at_or_above = np.cumsum(draws, axis=1)[:, 1:-1:2].astype(np.float64)
        resampled[name] = weighted_average_precision(
            positive_weight_by_group(stats, positive_weight), at_or_above
        )
    logger.info(
        "Bootstrap: %d resamples x %d models over %d positive blocks, %d degenerate draws redrawn.",
        n_resamples,
        len(names),
        blocks.size,
        n_degenerate,
    )
    return PairedBootstrap(
        model_names=names,
        point_estimates={name: average_precision(statistics[name]) for name in names},
        resampled=resampled,
        confidence=confidence,
        n_resamples=n_resamples,
        n_degenerate_discarded=n_degenerate,
        n_campaign_blocks=int(blocks.size),
        jackknife={
            name: jackknife(statistics[name], positive_block, int(blocks.size)) for name in names
        },
        scheme={"benign": benign, "stratified": stratified},
    )


def holm_bonferroni(p_values: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm-Bonferroni step-down: per original index, significant at family-wise `alpha` or not."""
    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    reject = [False] * m
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[idx] <= threshold:
            reject[idx] = True
        else:
            break
    return reject


def holm_adjusted_p_values(p_values: list[float]) -> list[float]:
    """Holm-adjusted p-values per original index: the smallest alpha at which each is rejected.

    Running max of `(m - j) * p_(j)` in ascending order, clipped to 1, so `adjusted <= alpha`
    agrees with `holm_bonferroni` for every alpha < 1, not at 1 (`tests/unit/test_stats_tests.py`).
    """
    m = len(p_values)
    if m == 0:
        return []

    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(np.argsort(p_values, kind="stable")):
        running = max(running, (m - rank) * p_values[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


@dataclass
class PairwiseComparison:
    model_a: str
    model_b: str
    metric_name: str
    diff: float
    #: The uncorrected two-sided p-value for this pair alone.
    p_value_raw: float
    significant: bool
    #: `p_value_raw` Holm-adjusted across the family; `None` on routes that report no family.
    p_value_holm_adjusted: float | None = None
    #: True when no resample crossed zero: the p-value is the floor, an upper bound, written `<=`.
    at_resolution_floor: bool = False
    diff_ci_low: float | None = None
    diff_ci_high: float | None = None
    method: str = "paired_block_bootstrap"
    #: Monte Carlo standard error of `p_value_raw` (see `p_value_monte_carlo_se`).
    p_value_mc_se: float | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "metric": self.metric_name,
            "diff": self.diff,
            "diff_ci_low": self.diff_ci_low,
            "diff_ci_high": self.diff_ci_high,
            "p_value_raw": self.p_value_raw,
            "p_value_raw_mc_se": self.p_value_mc_se,
            "p_value_holm_adjusted": self.p_value_holm_adjusted,
            "at_resolution_floor": self.at_resolution_floor,
            "significant": self.significant,
            "method": self.method,
            "sentence": render_comparison_sentence(self),
        }


def render_p_value(comparison: PairwiseComparison) -> str:
    """The p-value as printed: Holm-adjusted when available, with `<=` at the resolution floor."""
    adjusted = comparison.p_value_holm_adjusted
    label, value = (
        ("Holm-adjusted p", adjusted) if adjusted is not None else ("p", comparison.p_value_raw)
    )
    relation = "<=" if comparison.at_resolution_floor else "="
    return f"{label} {relation} {value:.4f}"


def render_comparison_sentence(comparison: PairwiseComparison) -> str:
    """The comparison as a sentence; "outperforms" appears only on the `significant` branch."""
    swapped = comparison.diff < 0
    better, worse = (
        (comparison.model_b, comparison.model_a)
        if swapped
        else (comparison.model_a, comparison.model_b)
    )

    interval = ""
    if comparison.diff_ci_low is not None and comparison.diff_ci_high is not None:
        # |Δ| is reported as better - worse, so a swapped pair reflects its interval through zero.
        low, high = (
            (-comparison.diff_ci_high, -comparison.diff_ci_low)
            if swapped
            else (comparison.diff_ci_low, comparison.diff_ci_high)
        )
        interval = f", 95% CI [{low:+.4f}, {high:+.4f}]"
    p_value = render_p_value(comparison)
    if comparison.significant:
        return (
            f"{better} outperforms {worse} on {comparison.metric_name} "
            f"(Δ={abs(comparison.diff):.4f}{interval}, {p_value})."
        )
    return (
        f"{comparison.model_a} and {comparison.model_b} are not significantly different "
        f"on {comparison.metric_name} (Δ={comparison.diff:.4f}{interval}, {p_value})."
    )


def cluster_average_precision(stats: ModelStatistics, multiplicity: np.ndarray) -> np.ndarray:
    """AUC-PR per row r when each event of cluster u counts `multiplicity[r, u]` times."""
    assert stats.benign_cluster_bins is not None
    cluster, bins, counts = stats.benign_cluster_bins
    by_cluster = sparse.csr_matrix(
        (counts.astype(np.float64), (cluster, bins)),
        shape=(stats.n_clusters, 2 * stats.thresholds.size + 1),
    )
    benign = np.asarray((by_cluster.T @ multiplicity.T.astype(np.float64)).T)
    at_or_above = np.cumsum(benign, axis=1)[:, 1:-1:2]
    weights = multiplicity[:, stats.positive_cluster]
    return weighted_average_precision(positive_weight_by_group(stats, weights), at_or_above)


def cluster_bootstrap(
    statistics: dict[str, ModelStatistics],
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
    chunk: int = 256,
    max_attempts_factor: int = 20,
) -> PairedBootstrap:
    """Sensitivity analysis: resample source users, every event of a user moving with it.

    Benign events of one user are correlated, which `paired_campaign_bootstrap` ignores. Users are
    drawn uniformly with replacement, redrawn if none has a positive, in chunks shared by every
    model so comparisons are paired; the intervals are percentile.
    """
    names = list(statistics)
    reference = statistics[names[0]]
    if reference.benign_cluster_bins is None:
        raise ValueError("cluster_bootstrap needs statistics accumulated with a cluster column.")
    n = reference.n_clusters
    has_positive = np.zeros(n, dtype=bool)
    has_positive[reference.positive_cluster] = True
    rng = np.random.default_rng(seed)
    resampled: dict[str, list[np.ndarray]] = {name: [] for name in names}
    kept = degenerate = drawn = 0
    while kept < n_resamples and drawn < n_resamples * max_attempts_factor:
        multiplicity = rng.multinomial(n, np.full(n, 1.0 / n), size=chunk)
        drawn += chunk
        usable = np.flatnonzero((multiplicity[:, has_positive] > 0).any(axis=1))
        take = usable[: n_resamples - kept]
        last = int(take[-1]) + 1 if take.size else chunk
        degenerate += last - take.size
        kept += take.size
        for name in names:
            resampled[name].append(cluster_average_precision(statistics[name], multiplicity[take]))
    if kept < n_resamples:
        raise ValueError(f"Only {kept}/{n_resamples} resamples held a user with a positive.")
    return PairedBootstrap(
        model_names=names,
        point_estimates={name: average_precision(statistics[name]) for name in names},
        resampled={name: np.concatenate(parts) for name, parts in resampled.items()},
        confidence=confidence,
        n_resamples=n_resamples,
        n_degenerate_discarded=degenerate,
        n_campaign_blocks=int(has_positive.sum()),
    )


def cluster_bootstrap_record(bootstrap: PairedBootstrap, *, alpha: float) -> dict[str, object]:
    """The user-cluster sensitivity analysis as written to `bootstrap_user_clusters.json`."""
    models = {}
    for name in bootstrap.model_names:
        ci = bootstrap.ci(name)
        models[name] = {
            "auc_pr": ci.point_estimate,
            "ci_low": ci.ci_low,
            "ci_high": ci.ci_high,
            "method": ci.method,
        }
    comparisons = bootstrap.comparisons("auc_pr", alpha=alpha)
    return {
        "unit": "source user",
        "n_users_with_positives": bootstrap.n_campaign_blocks,
        "n_resamples": bootstrap.n_resamples,
        "n_degenerate_discarded": bootstrap.n_degenerate_discarded,
        "n_significant": sum(c.significant for c in comparisons),
        "models": models,
        "comparisons": [c.to_dict() for c in comparisons],
    }


def bootstrap_sensitivity(
    statistics: dict[str, ModelStatistics],
    reference: PairedBootstrap,
    variants: list[dict[str, object]],
    *,
    alpha: float,
    **options: object,
) -> list[dict[str, object]]:
    """Each variant's intervals and Holm verdicts, and the pairs whose verdict differs from `reference`.

    `options` are `paired_campaign_bootstrap`'s (resamples, confidence, seed, blocks).
    """
    verdict = {
        (c.model_a, c.model_b): c.significant for c in reference.comparisons("auc_pr", alpha=alpha)
    }
    records = []
    for variant in variants:
        result = paired_campaign_bootstrap(
            statistics,
            benign=str(variant.get("benign", "common")),
            stratified=bool(variant.get("stratified", False)),
            **options,  # type: ignore[arg-type]
        )
        comparisons = result.comparisons("auc_pr", alpha=alpha)
        records.append(
            {
                "scheme": result.scheme,
                "n_degenerate_discarded": result.n_degenerate_discarded,
                "intervals": {
                    name: {"ci_low": ci.ci_low, "ci_high": ci.ci_high, "method": ci.method}
                    for name in result.model_names
                    for ci in [result.ci(name)]
                },
                "n_significant": sum(c.significant for c in comparisons),
                "n_pairs": len(comparisons),
                "verdict_changed": [
                    [c.model_a, c.model_b, c.significant]
                    for c in comparisons
                    if c.significant != verdict[(c.model_a, c.model_b)]
                ],
            }
        )
    return records
