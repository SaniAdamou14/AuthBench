"""F2: per-entity history (source user, source and destination machine) over trailing windows.

Every window is strictly prior to the event (`features.causal`): no event counts in its own value.
"""

from __future__ import annotations

import polars as pl

from authbench.features.causal import (
    causal_distinct_count,
    causal_prior_events,
    causal_rolling_count,
    causal_rolling_sum,
    shannon_entropy_expr,
    sort_for_causal,
)

DEFAULT_WINDOWS_HOURS: list[int] = [1, 24, 168]
DEFAULT_ENTITIES: list[str] = ["src_user", "src_computer", "dst_computer"]

# The only (entity, window) pair whose diversity column is read downstream (M1's rule R2).
DEFAULT_DIVERSITY_PAIRS: list[tuple[str, int]] = [("src_user", 1)]

# The entities and windows whose F2 columns `FEATURE_STORE_COLUMNS` reads; nothing reads the rest.
DEFAULT_F2_ENTITIES: list[str] = ["src_user", "dst_computer"]
DEFAULT_F2_WINDOWS_HOURS: list[int] = [1, 24]


def _window_suffix(hours: int) -> str:
    if hours % 24 == 0 and hours >= 24:
        return f"{hours // 24}d"
    return f"{hours}h"


def compute_f2_for_entity_window(
    events: pl.LazyFrame,
    *,
    entity_col: str,
    window_hours: int,
    with_diversity: bool = True,
    with_distribution_stats: bool = False,
) -> pl.LazyFrame:
    """Return `event_id` plus the F2 columns for one (entity, window) pair.

    `with_diversity` adds the distinct-partner count; `with_distribution_stats` adds entropy and
    distinct auth types, which need the costly pairwise self-join.
    """
    window_seconds = window_hours * 3600
    suffix = _window_suffix(window_hours)
    prefix = f"{entity_col}_{suffix}"

    sorted_events = sort_for_causal(events, entity_col, "time")

    n_events = causal_rolling_count(
        sorted_events, entity_col=entity_col, time_col="time", window_seconds=window_seconds
    )
    n_failures = causal_rolling_sum(
        sorted_events,
        entity_col=entity_col,
        time_col="time",
        value_col="_is_failure",
        window_seconds=window_seconds,
    )

    with_counts = sorted_events.with_columns(
        [
            n_events.alias(f"{prefix}_n_events"),
            n_failures.alias(f"{prefix}_n_failures"),
        ]
    ).with_columns(
        (
            pl.col(f"{prefix}_n_failures")
            / pl.when(pl.col(f"{prefix}_n_events") > 0)
            .then(pl.col(f"{prefix}_n_events"))
            .otherwise(1)
        ).alias(f"{prefix}_failure_ratio")
    )

    counts = with_counts.select(
        ["event_id", f"{prefix}_n_events", f"{prefix}_n_failures", f"{prefix}_failure_ratio"]
    )
    if not with_diversity:
        return counts

    # Interval sweep, not self-join: same count in O(n log n) (`tests/unit/test_distinct_count.py`).
    distinct = causal_distinct_count(
        events,
        entity_col=entity_col,
        partner_col=_diversity_partner_column(entity_col),
        time_col="time",
        id_col="event_id",
        window_seconds=window_seconds,
        out_col=f"{prefix}_n_distinct_dst",
    )
    result = counts.join(distinct, on="event_id", how="left").with_columns(
        pl.col(f"{prefix}_n_distinct_dst").fill_null(0)
    )
    if not with_distribution_stats:
        return result

    # Entropy and distinct auth types need the pairwise self-join: off by default, small samples.
    stats = _compute_distribution_stats(
        events, entity_col=entity_col, window_seconds=window_seconds, prefix=prefix
    )
    return result.join(stats, on="event_id", how="left").with_columns(
        [
            pl.col(f"{prefix}_dst_entropy").fill_null(0.0),
            pl.col(f"{prefix}_n_distinct_auth_type").fill_null(0),
        ]
    )


def _diversity_partner_column(entity_col: str) -> str:
    """The counterpart whose diversity is counted: the destination, or the user of a destination."""
    return "src_user" if entity_col == "dst_computer" else "dst_computer"


def _compute_distribution_stats(
    events: pl.LazyFrame, *, entity_col: str, window_seconds: int, prefix: str
) -> pl.LazyFrame:
    """Partner entropy and distinct auth types over strictly prior events (self-join)."""
    partner_col = _diversity_partner_column(entity_col)
    joined = causal_prior_events(
        events,
        entity_col=entity_col,
        time_col="time",
        id_col="event_id",
        carry_cols=[partner_col, "auth_type"],
        window_seconds=window_seconds,
        namespace=prefix,
    )

    dst_counts = (
        joined.group_by(["_current_id", partner_col])
        .agg(pl.len().alias("_n"))
        .group_by("_current_id")
        .agg(shannon_entropy_expr("_n").alias(f"{prefix}_dst_entropy"))
    )

    auth_type_counts = joined.group_by("_current_id").agg(
        pl.col("auth_type").n_unique().alias(f"{prefix}_n_distinct_auth_type")
    )

    result = dst_counts.join(auth_type_counts, on="_current_id", how="full", coalesce=True)
    return result.rename({"_current_id": "event_id"}).with_columns(
        [
            pl.col(f"{prefix}_dst_entropy").fill_null(0.0),
            pl.col(f"{prefix}_n_distinct_auth_type").fill_null(0),
        ]
    )


def compute_f2(
    events: pl.LazyFrame,
    *,
    entities: list[str] | None = None,
    windows_hours: list[int] | None = None,
    diversity_for: list[tuple[str, int]] | None = None,
) -> pl.LazyFrame:
    """F2 for every entity x window, joined onto `events` by `event_id`.

    `diversity_for`: the (entity, window_hours) pairs that get the distinct count; `None` means all.
    """
    entities = entities or DEFAULT_ENTITIES
    windows_hours = windows_hours or DEFAULT_WINDOWS_HOURS
    wanted = None if diversity_for is None else {tuple(pair) for pair in diversity_for}

    base = events.with_columns((~pl.col("success")).cast(pl.Int32).alias("_is_failure"))

    result = events
    for entity_col in entities:
        for window_hours in windows_hours:
            feat = compute_f2_for_entity_window(
                base,
                entity_col=entity_col,
                window_hours=window_hours,
                with_diversity=wanted is None or (entity_col, window_hours) in wanted,
            )
            result = result.join(feat, on="event_id", how="left")

    return result
