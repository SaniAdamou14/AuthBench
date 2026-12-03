"""Test events touching a computer absent from training: the nodes Euler (M5c) maps to its unseen node.

Training nodes are every source and destination computer of the training events, as `EulerScorer`
builds them; no score and no model is read. Counted one day at a time to bound memory.
"""

from __future__ import annotations

import polars as pl

_SOURCE = pl.col("src_computer").cast(pl.Utf8)
_DESTINATION = pl.col("dst_computer").cast(pl.Utf8)


def _days(frame: pl.LazyFrame) -> list[int | None]:
    if "day" not in frame.collect_schema().names():
        return [None]
    return frame.select(pl.col("day").unique().sort()).collect().to_series().to_list()


def _by_day(frame: pl.LazyFrame) -> list[pl.LazyFrame]:
    return [frame if d is None else frame.filter(pl.col("day") == d) for d in _days(frame)]


def _nodes(frame: pl.LazyFrame) -> set[str]:
    nodes: set[str] = set()
    for day in _by_day(frame):
        pair = day.select(_SOURCE.alias("s"), _DESTINATION.alias("d")).collect()
        nodes.update(pair["s"].unique().to_list(), pair["d"].unique().to_list())
    return nodes


def unseen_computers(train: pl.LazyFrame, test: pl.LazyFrame) -> dict[str, object]:
    """Counts and shares of test events, and of red-team test events, with an unseen endpoint."""
    seen = _nodes(train)
    known = pl.Series(sorted(seen), dtype=pl.Utf8)
    source = ~_SOURCE.is_in(known)
    destination = ~_DESTINATION.is_in(known)
    either = source | destination
    red = pl.col("is_malicious")
    totals = dict.fromkeys(("events", "source", "destination", "either", "red", "red_either"), 0)
    for day in _by_day(test):
        row = (
            day.select(
                pl.len().alias("events"),
                source.sum().alias("source"),
                destination.sum().alias("destination"),
                either.sum().alias("either"),
                red.sum().alias("red"),
                (either & red).sum().alias("red_either"),
            )
            .collect()
            .row(0, named=True)
        )
        for key in totals:
            totals[key] += int(row[key] or 0)
    n_events, n_red = totals["events"], totals["red"]
    return {
        "n_training_nodes": len(seen),
        "n_test_nodes_unseen": len(_nodes(test) - seen),
        "n_test_events": n_events,
        "n_test_events_unseen_source": totals["source"],
        "n_test_events_unseen_destination": totals["destination"],
        "n_test_events_unseen_either": totals["either"],
        "share_test_events_unseen_either": totals["either"] / n_events if n_events else None,
        "n_red_team_events": n_red,
        "n_red_team_events_unseen_either": totals["red_either"],
        "share_red_team_events_unseen_either": totals["red_either"] / n_red if n_red else None,
    }
