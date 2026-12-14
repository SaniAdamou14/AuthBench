"""Shared causal-window primitives: every windowed feature in F2/F3/F5 goes through this module.

Windows are `[t - window, t)` (`closed="left"`): the current event's own timestamp is never seen.
"""

from __future__ import annotations

import polars as pl


def sort_for_causal(df: pl.LazyFrame, entity_col: str, time_col: str) -> pl.LazyFrame:
    """Sort by entity then time, the order every causal primitive below assumes."""
    return df.sort([entity_col, time_col, "event_id"])


def causal_rolling_count(
    df: pl.LazyFrame, *, entity_col: str, time_col: str, window_seconds: int
) -> pl.Expr:
    """Number of prior events of the same entity strictly within the window."""
    return (
        pl.repeat(1, pl.len(), dtype=pl.Int32)
        .rolling_sum_by(time_col, window_size=f"{window_seconds}i", closed="left")
        .over(entity_col)
        .fill_null(0)
    )


def causal_rolling_sum(
    df: pl.LazyFrame,
    *,
    entity_col: str,
    time_col: str,
    value_col: str,
    window_seconds: int,
) -> pl.Expr:
    """Sum of `value_col` over prior events of the same entity within the window."""
    return (
        pl.col(value_col)
        .cast(pl.Int32)
        .rolling_sum_by(time_col, window_size=f"{window_seconds}i", closed="left")
        .over(entity_col)
        .fill_null(0)
    )


def causal_prior_events(
    events: pl.LazyFrame,
    *,
    entity_col: str,
    time_col: str,
    id_col: str,
    carry_cols: list[str],
    window_seconds: int,
    namespace: str = "",
) -> pl.LazyFrame:
    """Self-join: one row per (event, strictly-prior event of the same entity in the window) pair.

    `namespace` must be unique per call site within one lazy query, or Polars' planner can reject
    the duplicate temporary column names. Cost grows with events per entity per window.
    """
    t_current, t_prior = f"_{namespace}_t_current", f"_{namespace}_t_prior"
    current_id, prior_id = f"_{namespace}_current_id", f"_{namespace}_prior_id"

    current = events.select([entity_col, time_col, id_col]).rename(
        {time_col: t_current, id_col: current_id}
    )
    prior = events.select([entity_col, time_col, id_col, *carry_cols]).rename(
        {time_col: t_prior, id_col: prior_id}
    )

    joined = current.join(prior, on=entity_col, how="left").filter(
        (pl.col(t_prior) < pl.col(t_current))
        & (pl.col(t_prior) >= pl.col(t_current) - window_seconds)
    )
    return joined.rename({current_id: "_current_id", prior_id: "_prior_id"})


def causal_distinct_count(
    events: pl.LazyFrame,
    *,
    entity_col: str,
    partner_col: str,
    time_col: str,
    id_col: str,
    window_seconds: int,
    out_col: str,
) -> pl.LazyFrame:
    """Exact distinct `partner_col` count per `entity_col` over the prior window, without self-join.

    Event `e` counts at query time T iff it is its partner's first occurrence in the window, i.e.
    T in (max(t_e, prev_e + W), t_e + W]; the count is an interval sweep (+1 open, -1 close).
    """
    base = events.select([id_col, entity_col, partner_col, time_col])

    with_prev = base.sort([entity_col, partner_col, time_col, "event_id"]).with_columns(
        pl.col(time_col).shift(1).over([entity_col, partner_col]).alias("_prev_pair_time")
    )
    bounds = with_prev.select(
        [
            entity_col,
            # Opens at the later of the event and the previous sighting leaving the window.
            pl.max_horizontal(
                pl.col(time_col),
                pl.col("_prev_pair_time") + window_seconds,
            )
            .fill_null(pl.col(time_col))
            .alias("_open"),
            (pl.col(time_col) + window_seconds).alias("_close"),
        ]
    )

    # Queries (`_kind` 0) are read before same-time deltas, keeping the window half-open.
    opens = bounds.select(
        [pl.col(entity_col), pl.col("_open").alias("_t"), pl.lit(1, dtype=pl.Int32).alias("_delta")]
    )
    closes = bounds.select(
        [
            pl.col(entity_col),
            pl.col("_close").alias("_t"),
            pl.lit(-1, dtype=pl.Int32).alias("_delta"),
        ]
    )
    queries = base.select(
        [
            pl.col(entity_col),
            pl.col(time_col).alias("_t"),
            pl.lit(0, dtype=pl.Int32).alias("_delta"),
            pl.col(id_col),
        ]
    )

    deltas = pl.concat([opens, closes], how="vertical").with_columns(
        pl.lit(1, dtype=pl.Int8).alias("_kind"),
        pl.lit(None, dtype=base.collect_schema()[id_col]).alias(id_col),
    )
    sweep = (
        pl.concat(
            [queries.with_columns(pl.lit(0, dtype=pl.Int8).alias("_kind")), deltas], how="diagonal"
        )
        .sort([entity_col, "_t", "_kind", "event_id"])
        .with_columns(pl.col("_delta").cum_sum().over(entity_col).alias(out_col))
    )

    return sweep.filter(pl.col("_kind") == 0).select([id_col, pl.col(out_col).cast(pl.Int32)])


def causal_first_occurrence(
    events: pl.LazyFrame, *, group_cols: list[str], time_col: str, id_col: str
) -> pl.LazyFrame:
    """Per event: first occurrence of `group_cols`, prior occurrence count, seconds since last."""
    key = pl.concat_str([pl.col(c).cast(pl.Utf8) for c in group_cols], separator="::").alias(
        "_group_key"
    )
    with_key = events.select([id_col, time_col, *group_cols]).with_columns(key)
    sorted_ = with_key.sort(["_group_key", time_col, id_col])
    with_idx = sorted_.with_columns(
        [
            pl.int_range(0, pl.len()).over("_group_key").alias("_occurrence_index"),
            pl.col(time_col).shift(1).over("_group_key").alias("_prev_time"),
        ]
    )
    return with_idx.select(
        [
            id_col,
            (pl.col("_occurrence_index") == 0).alias("is_new"),
            pl.col("_occurrence_index").alias("occurrence_index"),
            (pl.col(time_col) - pl.col("_prev_time")).alias("seconds_since_prev"),
        ]
    )


def shannon_entropy_expr(count_col: str) -> pl.Expr:
    """Shannon entropy (nats) of a distribution given per-category counts in `count_col`."""
    total = pl.col(count_col).sum()
    p = pl.col(count_col) / total
    return (-(p * p.log()).sum()).fill_nan(0.0)
