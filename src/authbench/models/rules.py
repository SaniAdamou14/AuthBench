"""M1: heuristic rule engine; each rule is mapped to [0, 1] by its ECDF on the last training day.

The eight scores are summed with weights tuned on validation (`pipeline.tuning`, same candidate
budget as other models); M1u keeps uniform weights. Each rule carries a MITRE ATT&CK mapping.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import polars as pl

from authbench.models.base import BaseAnomalyScorer


class NoPositivesInValidationError(ValueError):
    """Tuning on a validation period with no malicious event, where AUC-PR is degenerate."""


@dataclass(frozen=True)
class RuleSpec:
    id: str
    mitre: str
    description: str


RULES: list[RuleSpec] = [
    RuleSpec("R1_new_pair", "T1078", "First-ever (user, destination) pair"),
    RuleSpec("R2_host_burst", "T1078", "Distinct hosts in 1h beyond user's 99.9th percentile"),
    RuleSpec("R3_fail_then_success", "T1110", "Failure burst on a destination followed by success"),
    RuleSpec("R4_offhours", "T1078", "Authentication outside the user's usual hours"),
    RuleSpec("R5_machine_account_anomaly", "T1550", "Machine account behaving atypically"),
    RuleSpec("R6_new_auth_type", "T1550", "Auth type never used before by this user"),
    RuleSpec("R7_lateral_chain", "T1021", "A→B then B→C chain, same user, short window"),
    RuleSpec("R8_new_source", "T1021", "First use of a source computer by this user"),
]


def _ecdf(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Mid-rank empirical CDF of `values` against a sorted training reference, in [0, 1]."""
    below = np.searchsorted(reference, values, side="left")
    at_or_below = np.searchsorted(reference, values, side="right")
    return (below + at_or_below) / (2.0 * reference.size)


def _rule_r1(features: pl.LazyFrame) -> pl.Expr:
    return pl.col("pair_is_new").cast(pl.Float64)


def _rule_r2(features: pl.LazyFrame, thresholds: dict[str, float]) -> pl.Expr:
    default = float(np.mean(list(thresholds.values()))) if thresholds else 0.0
    threshold_map = (
        pl.col("src_user")
        .cast(pl.Utf8)
        .replace_strict(thresholds, default=default, return_dtype=pl.Float64)
    )
    return (pl.col("src_user_1h_n_distinct_dst") - threshold_map).clip(lower_bound=0)


def _rule_r3(features: pl.LazyFrame) -> pl.Expr:
    return pl.col("dst_computer_1h_n_failures").cast(pl.Float64) * pl.col("is_success").cast(
        pl.Float64
    )


def _rule_r4(features: pl.LazyFrame) -> pl.Expr:
    return pl.col("hour_deviation_from_profile")


def _rule_r5(features: pl.LazyFrame) -> pl.Expr:
    return pl.col("src_user_is_machine").cast(pl.Float64) * pl.col("pair_global_rarity")


class RulesScorer(BaseAnomalyScorer):
    """M1; the frames passed to `fit` and `score` must already hold the F1-F4 columns."""

    name = "M1_rules"
    # Unsupervised fit, but the weights are chosen on validation labels (`pipeline.tuning`).
    requires_labels = True
    # R6, R7 come precomputed from F3/F4 and the scales from training, so scoring is row-local.
    scores_row_locally = True

    def __init__(
        self,
        chain_window_seconds: int = 1800,
        percentile_threshold: float = 99.9,
        normalization_days: int = 1,
        normalization_sample_size: int = 2_000_000,
        seed: int = 42,
    ) -> None:
        self.chain_window_seconds = chain_window_seconds
        self.percentile_threshold = percentile_threshold
        self.normalization_days = normalization_days
        self.normalization_sample_size = normalization_sample_size
        self.seed = seed
        self._user_host_thresholds: dict[str, float] = {}
        self._reference: dict[str, np.ndarray] = {}
        self.weights: dict[str, float] = {r.id: 1.0 / len(RULES) for r in RULES}

    def fit(self, train: pl.LazyFrame) -> None:
        """Learn each user's R2 threshold and each rule's ECDF reference from training only."""
        per_user = (
            train.group_by("src_user")
            .agg(pl.col("src_user_1h_n_distinct_dst").quantile(self.percentile_threshold / 100.0))
            .collect()
        )
        self._user_host_thresholds = dict(
            zip(
                per_user["src_user"].cast(pl.Utf8).to_list(),
                per_user["src_user_1h_n_distinct_dst"].to_list(),
                strict=True,
            )
        )
        # Rule scales come from the last training days, so no scored event depends on another.
        last_day = train.select(pl.col("day").max()).collect().item()
        window = train.filter(pl.col("day") > last_day - self.normalization_days)
        raw = self._raw_rule_scores(window).collect()
        if raw.height > self.normalization_sample_size:
            raw = raw.sample(n=self.normalization_sample_size, seed=self.seed)
        self._reference = {r.id: np.sort(raw[r.id].to_numpy()) for r in RULES}

    def _raw_rule_scores(self, features: pl.LazyFrame) -> pl.LazyFrame:
        chain = pl.col("prev_dst_is_src") & (
            pl.col("hours_since_prev_event_same_user") * 3600 <= self.chain_window_seconds
        )
        return features.select(
            "event_id",
            _rule_r1(features).alias("R1_new_pair"),
            _rule_r2(features, self._user_host_thresholds).alias("R2_host_burst"),
            _rule_r3(features).alias("R3_fail_then_success"),
            _rule_r4(features).alias("R4_offhours"),
            _rule_r5(features).alias("R5_machine_account_anomaly"),
            pl.col("user_auth_is_new").cast(pl.Float64).alias("R6_new_auth_type"),
            chain.cast(pl.Float64).alias("R7_lateral_chain"),
            pl.col("user_src_is_new").cast(pl.Float64).alias("R8_new_source"),
        )

    def rule_scores(self, features: pl.LazyFrame) -> pl.DataFrame:
        """Per-rule scores on the training-fitted empirical CDF of each rule."""
        if not self._reference:
            raise RuntimeError("RulesScorer.fit() must run before rule_scores().")
        raw = self._raw_rule_scores(features).collect()
        return raw.select("event_id").with_columns(
            pl.Series(r.id, _ecdf(raw[r.id].to_numpy(), self._reference[r.id])) for r in RULES
        )

    def with_weights(self, weights: np.ndarray) -> RulesScorer:
        """This fitted engine with other rule weights, in `RULES` order; the fit is shared."""
        variant = copy.copy(self)
        variant.weights = dict(zip([r.id for r in RULES], weights.tolist(), strict=True))
        return variant

    def score(self, data: pl.LazyFrame) -> pl.Series:
        scores_df = self.rule_scores(data)
        rule_ids = [r.id for r in RULES]
        combined = np.zeros(scores_df.height)
        for rid in rule_ids:
            combined += scores_df[rid].to_numpy() * self.weights.get(rid, 0.0)
        return pl.Series(self.name, combined)


class UniformRulesScorer(RulesScorer):
    """M1u: the eight rules with uniform weights, reading no label (isolates what tuning adds)."""

    name = "M1u_rules_uniform"
    requires_labels = False


def rule_discrimination(model: RulesScorer, features: pl.DataFrame) -> pl.DataFrame:
    """Per-rule mean raw score on benign vs malicious events, next to the weight M1 gave the rule.

    A very high separation can mean the rule matches how the data were generated (see
    `reports/demo/RUN.md`), which the aggregate score cannot show.
    """
    raw = model._raw_rule_scores(features.lazy()).collect()
    labelled = raw.join(features.select(["event_id", "is_malicious"]), on="event_id")
    benign_rows = labelled.filter(~pl.col("is_malicious"))
    malicious_rows = labelled.filter(pl.col("is_malicious"))

    def _mean(frame: pl.DataFrame, column: str) -> float:
        if not frame.height:
            return 0.0
        # `select` rather than `Series.mean()`, whose union return type cannot be narrowed.
        mean = frame.select(pl.col(column).cast(pl.Float64).mean()).item()
        return float(mean) if mean is not None else 0.0

    rows = [
        {
            "rule": rule.id,
            "mitre": rule.mitre,
            "description": rule.description,
            "mean_score_benign": _mean(benign_rows, rule.id),
            "mean_score_malicious": _mean(malicious_rows, rule.id),
            # Null, not infinity, when the rule never fires on benign events.
            "separation_ratio": (
                _mean(malicious_rows, rule.id) / _mean(benign_rows, rule.id)
                if _mean(benign_rows, rule.id)
                else None
            ),
            "calibrated_weight": model.weights.get(rule.id, 0.0),
        }
        for rule in RULES
    ]
    # Rounded so the committed table does not depend on the platform's last float digit.
    return (
        pl.DataFrame(rows)
        .with_columns(pl.col(pl.Float64).round(12))
        .sort("calibrated_weight", descending=True)
    )
