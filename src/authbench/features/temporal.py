"""F4: temporal features.

LANL time is a raw second counter, so hour of day is time modulo 86 400; the night window is
calibrated from the activity trough on the training split only, to avoid leakage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import polars as pl

from authbench.features.causal import sort_for_causal
from authbench.parse.schema import SECONDS_PER_DAY

TWO_PI = 2 * math.pi


@dataclass(frozen=True)
class NightWindow:
    """A calibrated low-activity window, in seconds-of-day, possibly wrapping midnight."""

    start_second: int
    end_second: int

    def contains_expr(self, second_of_day_col: str) -> pl.Expr:
        s, e = self.start_second, self.end_second
        col = pl.col(second_of_day_col)
        if s <= e:
            return col.is_between(s, e, closed="left")
        return (col >= s) | (col < e)


def calibrate_night_window(
    train_events: pl.LazyFrame, *, width_hours: int = 6, n_buckets: int = 96
) -> NightWindow:
    """The contiguous `width_hours` window of lowest event volume; call on training data only."""
    bucket_seconds = SECONDS_PER_DAY // n_buckets
    counts = (
        train_events.with_columns(
            ((pl.col("time") % SECONDS_PER_DAY) // bucket_seconds).alias("_bucket")
        )
        .group_by("_bucket")
        .agg(pl.len().alias("_n"))
        .collect()
        .sort("_bucket")
    )

    bucket_n = [0] * n_buckets
    for row in counts.iter_rows(named=True):
        bucket_n[int(row["_bucket"])] = row["_n"]

    width_buckets = max(1, round(width_hours * 3600 / bucket_seconds))
    best_start, best_sum = 0, None
    for start in range(n_buckets):
        window_sum = sum(bucket_n[(start + i) % n_buckets] for i in range(width_buckets))
        if best_sum is None or window_sum < best_sum:
            best_sum, best_start = window_sum, start

    start_second = best_start * bucket_seconds
    end_second = (start_second + width_buckets * bucket_seconds) % SECONDS_PER_DAY
    return NightWindow(start_second=start_second, end_second=end_second)


def with_hour_angles(events: pl.LazyFrame, night_window: NightWindow) -> pl.LazyFrame:
    """Row-local F4: hour on the unit circle, night flag, and the `_angle` the profile reads."""
    return (
        events.with_columns((pl.col("time") % SECONDS_PER_DAY).alias("_second_of_day"))
        .with_columns(((pl.col("_second_of_day") / SECONDS_PER_DAY) * TWO_PI).alias("_angle"))
        .with_columns(
            pl.col("_angle").sin().alias("hour_sin"),
            pl.col("_angle").cos().alias("hour_cos"),
            night_window.contains_expr("_second_of_day").alias("is_night_window"),
        )
    )


def profile_columns() -> list[pl.Expr]:
    """F4 profile columns from the `_*_prior` and `_prev_*_same_user` helpers (both paths)."""
    profile_angle = pl.arctan2("_cum_sin_prior", "_cum_cos_prior")
    return [
        # 0.0 (the most typical value) for a first event is a known bias (docs/limitations.md).
        ((pl.col("_angle") - profile_angle + math.pi) % TWO_PI - math.pi)
        .abs()
        .fill_null(0.0)
        .alias("hour_deviation_from_profile"),
        ((pl.col("time") - pl.col("_prev_time_same_user")) / 3600.0)
        .fill_null(float("inf"))
        .alias("hours_since_prev_event_same_user"),
        # The user's previous destination is this event's source: a lateral-chain hop (R7).
        (pl.col("_prev_dst_same_user").cast(pl.Utf8) == pl.col("src_computer").cast(pl.Utf8))
        .fill_null(False)
        .alias("prev_dst_is_src"),
    ]


PROFILE_HELPERS = [
    "_second_of_day",
    "_angle",
    "_cum_sin_prior",
    "_cum_cos_prior",
    "_prev_time_same_user",
    "_prev_dst_same_user",
]


def compute_f4(events: pl.LazyFrame, night_window: NightWindow) -> pl.LazyFrame:
    """Add cyclic hour, causal per-user hour deviation, inter-event delay, hop and night flags."""
    with_angle = with_hour_angles(events, night_window)
    by_user = sort_for_causal(with_angle, "src_user", "time")
    with_profile = by_user.with_columns(
        [
            pl.col("hour_sin").cum_sum().shift(1).over("src_user").alias("_cum_sin_prior"),
            pl.col("hour_cos").cum_sum().shift(1).over("src_user").alias("_cum_cos_prior"),
            pl.col("time").shift(1).over("src_user").alias("_prev_time_same_user"),
            pl.col("dst_computer").shift(1).over("src_user").alias("_prev_dst_same_user"),
        ]
    )

    return with_profile.with_columns(profile_columns()).drop(PROFILE_HELPERS)
