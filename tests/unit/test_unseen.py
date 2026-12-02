"""C4: the share of test events touching a computer that training never saw, counted by hand."""

from __future__ import annotations

import polars as pl


def _events(rows: list[tuple[str, str, bool]]) -> pl.LazyFrame:
    return pl.DataFrame(
        rows, schema=["src_computer", "dst_computer", "is_malicious"], orient="row"
    ).lazy()


def test_unseen_counts_events_with_an_endpoint_outside_the_training_nodes() -> None:
    from authbench.evaluate.unseen import unseen_computers

    train = _events([("C1", "C2", False), ("C2", "C3", True)])
    test = _events(
        [
            ("C1", "C3", False),  # both seen
            ("C9", "C1", False),  # new source
            ("C2", "C8", True),  # new destination, red team
            ("C9", "C8", True),  # both new, red team
            ("C3", "C1", False),  # seen as a destination only: still seen
        ]
    )
    record = unseen_computers(train, test)
    assert record == {
        "n_training_nodes": 3,
        "n_test_nodes_unseen": 2,
        "n_test_events": 5,
        "n_test_events_unseen_source": 2,
        "n_test_events_unseen_destination": 2,
        "n_test_events_unseen_either": 3,
        "share_test_events_unseen_either": 0.6,
        "n_red_team_events": 2,
        "n_red_team_events_unseen_either": 2,
        "share_red_team_events_unseen_either": 1.0,
    }


def test_without_red_team_events_the_red_team_share_is_none() -> None:
    from authbench.evaluate.unseen import unseen_computers

    record = unseen_computers(_events([("C1", "C2", False)]), _events([("C1", "C5", False)]))
    assert record["n_red_team_events"] == 0
    assert record["share_red_team_events_unseen_either"] is None


def test_counting_day_by_day_equals_counting_at_once() -> None:
    from authbench.evaluate.unseen import unseen_computers

    rows = [("C1", "C2", False), ("C9", "C1", True), ("C2", "C8", False), ("C7", "C7", True)]
    flat = _events(rows)
    by_day = flat.with_columns(pl.Series("day", [0, 0, 1, 2]))
    train = _events([("C1", "C2", False)])
    assert unseen_computers(train, by_day) == unseen_computers(train, flat)
