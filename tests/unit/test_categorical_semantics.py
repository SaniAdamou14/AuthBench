"""Polars `Categorical` joins and comparisons resolve by string value, not by physical code.

`label.redteam_join` joins categoricals cast in separate frames and `compute_f1` compares two
categorical columns; no string cache is used, and the pinned Polars range does not guarantee this.
"""

from __future__ import annotations

import polars as pl


def test_categoricals_from_separate_frames_join_by_value_not_by_code() -> None:
    """Categoricals of two frames with different encodings join by value (`redteam_join`)."""
    left = pl.DataFrame({"k": ["zeta", "alpha", "mid"], "v": [1, 2, 3]}).with_columns(
        pl.col("k").cast(pl.Categorical)
    )
    right = pl.DataFrame({"k": ["alpha", "mid", "zeta"], "flag": [True, True, True]}).with_columns(
        pl.col("k").cast(pl.Categorical)
    )

    assert left["k"].to_physical().to_list() != right["k"].to_physical().to_list(), (
        "the fixture must have mismatched encodings or it tests nothing"
    )

    joined = left.join(right, on="k", how="left").sort("v")

    assert joined["flag"].to_list() == [True, True, True]


def test_a_categorical_join_that_should_miss_does_miss() -> None:
    """A categorical key absent from the right frame stays null after a left join."""
    left = pl.DataFrame({"k": ["alpha", "absent"], "v": [1, 2]}).with_columns(
        pl.col("k").cast(pl.Categorical)
    )
    right = pl.DataFrame({"k": ["alpha"], "flag": [True]}).with_columns(
        pl.col("k").cast(pl.Categorical)
    )

    joined = left.join(right, on="k", how="left").sort("v")

    assert joined["flag"].to_list() == [True, None]


def test_two_categorical_columns_compare_by_value_within_one_frame() -> None:
    """Two differently encoded categorical columns of one frame compare by value (`compute_f1`)."""
    frame = pl.DataFrame(
        {
            "src_user": ["alice", "bob", "carol", "dave"],
            "dst_user": ["zoe", "bob", "alice", "dave"],
        }
    ).select(pl.col("src_user").cast(pl.Categorical), pl.col("dst_user").cast(pl.Categorical))

    assert frame["src_user"].to_physical().to_list() != frame["dst_user"].to_physical().to_list(), (
        "the fixture must have mismatched encodings or it tests nothing"
    )

    same = frame.with_columns((pl.col("src_user") == pl.col("dst_user")).alias("same"))["same"]

    assert same.to_list() == [False, True, False, True]


def test_categorical_inequality_is_the_negation_of_equality() -> None:
    """Categorical `!=` is the negation of `==` (`domain_crossing` uses `!=`)."""
    frame = pl.DataFrame(
        {"src_domain": ["DOM1", "DOM2", "DOM1"], "dst_domain": ["DOM1", "DOM1", "DOM3"]}
    ).select(pl.col("src_domain").cast(pl.Categorical), pl.col("dst_domain").cast(pl.Categorical))

    crossing = frame.with_columns(
        (pl.col("src_domain") != pl.col("dst_domain")).alias("domain_crossing"),
        (pl.col("src_domain") == pl.col("dst_domain")).alias("same_domain"),
    )

    assert crossing["domain_crossing"].to_list() == [False, True, True]
    assert crossing["same_domain"].to_list() == [
        not x for x in crossing["domain_crossing"].to_list()
    ]
