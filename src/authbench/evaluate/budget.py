"""Recall under a daily alert budget: the alerts are the top-k events of each day, not of the period.

Equal scores are ordered by arrival (`ALERT_ORDER_TIE_BREAK`, label-free), and how much a different
order could move a number is reported (`tie_exposure`, `campaign_recall_bracket`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import polars as pl

DEFAULT_BUDGETS: list[int] = [10, 50, 100, 500]

#: Order of equal scores: arrival time, then `event_id` to make it total (timestamps repeat).
ALERT_ORDER_TIE_BREAK: list[str] = ["time", "event_id"]

#: `queue` is the reported order; `against_model` reads labels and only bounds the number.
TieBreak = Literal["queue", "against_model"]

_RANK = "_rank_in_day"
_ORDER = "_alert_order"


def _sort_keys(tie_break: TieBreak) -> tuple[list[str], list[bool]]:
    if tie_break == "queue":
        return ([*ALERT_ORDER_TIE_BREAK], [False, False])
    # Benign first inside a tie group.
    return (["is_malicious", *ALERT_ORDER_TIE_BREAK], [False, False, False])


def _ranked(frame: pl.DataFrame, score_col: str, tie_break: TieBreak = "queue") -> pl.DataFrame:
    """`frame` plus each event's 1-based position in its own day's alert queue."""
    tie_keys, tie_descending = _sort_keys(tie_break)
    ordered = frame.sort([score_col, *tie_keys], descending=[True, *tie_descending])

    # Ranked on a unique position, not on the score, so a rank is never shared.
    return ordered.with_row_index(_ORDER).with_columns(
        pl.col(_ORDER).rank(method="ordinal").over("day").alias(_RANK)
    )


def alerts_at_budget(
    frame: pl.DataFrame, score_col: str, k: int, *, tie_break: TieBreak = "queue"
) -> pl.DataFrame:
    """The top-`k` events of each day under the given tie order."""
    return _ranked(frame, score_col, tie_break).filter(pl.col(_RANK) <= k)


def event_recall_at_budget(
    frame: pl.DataFrame, score_col: str, k: int, *, tie_break: TieBreak = "queue"
) -> float:
    """Fraction of malicious events in the daily top-k."""
    total_positives = frame.filter(pl.col("is_malicious")).height
    if total_positives == 0:
        return 0.0
    alerts = alerts_at_budget(frame, score_col, k, tie_break=tie_break)
    n_true_positives = alerts.filter(pl.col("is_malicious")).height
    return n_true_positives / total_positives


def campaign_recall_at_budget(
    frame: pl.DataFrame, score_col: str, k: int, *, tie_break: TieBreak = "queue"
) -> float:
    """Fraction of campaigns with at least one event in the daily top-k."""
    total_campaigns = frame.filter(pl.col("campaign_id").is_not_null())["campaign_id"].n_unique()
    if total_campaigns == 0:
        return 0.0
    alerts = alerts_at_budget(frame, score_col, k, tie_break=tie_break)
    detected_campaigns = alerts.filter(pl.col("campaign_id").is_not_null())[
        "campaign_id"
    ].n_unique()
    return detected_campaigns / total_campaigns


def best_tie_campaign_recall(positives: pl.DataFrame, k: int) -> float:
    """The highest campaign recall any tie order gives at daily budget `k`.

    `positives` holds `campaign_id`, `day`, `rank_best`, `rank_worst`. Each day has at most one tie
    group crossing the budget, with `k - rank_best + 1` places; assigning them to the campaigns not
    already detected is a bipartite matching, solved exactly by augmenting paths.
    """
    n_campaigns = positives["campaign_id"].n_unique()
    if not n_campaigns:
        return 0.0
    certain = set(positives.filter(pl.col("rank_worst") <= k)["campaign_id"].to_list())
    contested = positives.filter((pl.col("rank_best") <= k) & (pl.col("rank_worst") > k))
    places: dict[int, int] = {}
    days_of: dict[int, set[int]] = {}
    for campaign, day, best in contested.select("campaign_id", "day", "rank_best").iter_rows():
        places[day] = k - best + 1
        if campaign not in certain:
            days_of.setdefault(campaign, set()).add(day)
    taken: dict[int, list[int]] = {day: [] for day in places}

    def place(campaign: int, seen: set[int]) -> bool:
        for day in days_of[campaign]:
            if day in seen:
                continue
            seen.add(day)
            if len(taken[day]) < places[day]:
                taken[day].append(campaign)
                return True
            for i, other in enumerate(taken[day]):
                if place(other, seen):
                    taken[day][i] = campaign
                    return True
        return False

    matched = sum(place(campaign, set()) for campaign in days_of)
    return (len(certain) + matched) / n_campaigns


def campaign_recall_bracket(frame: pl.DataFrame, score_col: str, k: int) -> tuple[float, float]:
    """Campaign recall with ties broken against the model (low) and for it (high).

    The high end is the exact maximum over tie orders. The low end puts benign events first in each
    tie group: it is the minimum only when those benign events fill the contested places, and
    otherwise one achievable order, not necessarily the lowest.
    """
    ranks = frame.select(
        "campaign_id",
        "day",
        pl.col(score_col).rank("min", descending=True).over("day").alias("rank_best"),
        pl.col(score_col).rank("max", descending=True).over("day").alias("rank_worst"),
    ).filter(pl.col("campaign_id").is_not_null())
    return (
        campaign_recall_at_budget(frame, score_col, k, tie_break="against_model"),
        best_tie_campaign_recall(ranks, k),
    )


@dataclass(frozen=True)
class TieExposure:
    """Places of a budget-`k` alert set decided by a tie, summed over the days where the tie is contested."""

    budget: int
    #: Alert slots left once every strictly-higher-scored event is in.
    n_contested_slots: int = 0
    #: Events sharing the threshold score and competing for those slots.
    n_contenders: int = 0
    #: Days on which that competition happened.
    n_contested_days: int = 0

    @property
    def is_contested(self) -> bool:
        return self.n_contenders > self.n_contested_slots


def tie_exposure(frame: pl.DataFrame, score_col: str, k: int) -> TieExposure:
    """The tie at the budget-`k` threshold, summed over days."""
    if k <= 0:
        return TieExposure(budget=k)

    ranked = _ranked(frame, score_col, "queue")
    contested_slots = contenders = contested_days = 0

    for (_day,), day_frame in ranked.group_by("day", maintain_order=True):
        if day_frame.height <= k:
            # The whole day fits in the budget: no order decides anything.
            continue
        threshold = day_frame.filter(pl.col(_RANK) == k)[score_col].item()
        n_above = day_frame.filter(pl.col(score_col) > threshold).height
        n_tied = day_frame.filter(pl.col(score_col) == threshold).height
        slots = k - n_above
        if n_tied <= slots:
            continue
        contested_slots += slots
        contenders += n_tied
        contested_days += 1

    return TieExposure(
        budget=k,
        n_contested_slots=contested_slots,
        n_contenders=contenders,
        n_contested_days=contested_days,
    )


def campaign_detection_budgets(frame: pl.DataFrame, score_col: str) -> pl.DataFrame:
    """Per campaign, the smallest daily budget that detects it: the minimum queue rank of its events in their day."""
    ranked = _ranked(frame, score_col, "queue")
    return (
        ranked.filter(pl.col("campaign_id").is_not_null())
        .group_by("campaign_id")
        .agg(pl.col(_RANK).min().cast(pl.Int64).alias("budget_for_detection"))
        .sort("budget_for_detection", "campaign_id")
    )


def budget_for_first_detection(frame: pl.DataFrame, score_col: str) -> int | None:
    """The smallest daily budget that detects any campaign; `None` only when the split has no campaign."""
    budgets = campaign_detection_budgets(frame, score_col)
    if not budgets.height:
        return None
    return int(budgets["budget_for_detection"].min())  # type: ignore[arg-type]


@dataclass
class BudgetCurve:
    model_name: str
    budgets: list[int]
    event_recall: list[float]
    campaign_recall: list[float]
    #: Bracket of `campaign_recall` over tie orders, per budget (see `campaign_recall_bracket`).
    campaign_recall_min: list[float] = field(default_factory=list)
    campaign_recall_max: list[float] = field(default_factory=list)
    #: One `TieExposure` per budget, in the same order.
    tie_exposure: list[TieExposure] = field(default_factory=list)
    #: See `budget_for_first_detection`.
    budget_for_first_detection: int | None = None


def compute_budget_curve(
    frame: pl.DataFrame, score_col: str, model_name: str, budgets: list[int] | None = None
) -> BudgetCurve:
    """Recalls, tie brackets and tie exposure at every budget, and the first-detection budget."""
    budgets = budgets or DEFAULT_BUDGETS
    brackets = [campaign_recall_bracket(frame, score_col, k) for k in budgets]
    return BudgetCurve(
        model_name=model_name,
        budgets=budgets,
        event_recall=[event_recall_at_budget(frame, score_col, k) for k in budgets],
        campaign_recall=[campaign_recall_at_budget(frame, score_col, k) for k in budgets],
        campaign_recall_min=[low for low, _ in brackets],
        campaign_recall_max=[high for _, high in brackets],
        tie_exposure=[tie_exposure(frame, score_col, k) for k in budgets],
        budget_for_first_detection=budget_for_first_detection(frame, score_col),
    )


def random_first_detection_survival(days: list[tuple[int, int]], budget: int) -> float:
    """P(b* > budget) for a uniformly random ranking, given (events, positives) per day.

    Within a day the p positives take a uniformly random subset of the N ranks, so the best one
    exceeds `budget` with probability C(N - budget, p) / C(N, p); days are independent.
    """
    log_survival = 0.0
    for n_events, n_positives in days:
        if n_positives == 0:
            continue
        if budget > n_events - n_positives:
            return 0.0
        log_survival += sum(math.log1p(-budget / (n_events - i)) for i in range(n_positives))
    return math.exp(log_survival)


def random_first_detection_quantile(days: list[tuple[int, int]], q: float) -> int:
    """Smallest budget b with P(b* <= b) >= q under a uniformly random ranking."""
    low, high = 0, max(n for n, _ in days)
    while low < high:
        mid = (low + high) // 2
        if 1.0 - random_first_detection_survival(days, mid) >= q:
            high = mid
        else:
            low = mid + 1
    return low
