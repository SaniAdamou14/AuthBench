"""F1: event-level features, no history needed.

Frequency encodings are fitted on the training split only (fitting on the encoded frame leaks the
future) and applied unchanged to every split.
"""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

F1_COLUMNS: list[str] = [
    "is_success",
    "auth_type_is_null",
    "logon_type_is_null",
    "src_user_is_machine",
    "src_dst_user_same",
    "src_dst_computer_same",
    "domain_crossing",
    "auth_type_freq",
    "logon_type_freq",
    "auth_orientation_freq",
]

# Frequency encoding, not one-hot: these categoricals are high-cardinality.
FREQUENCY_ENCODED_COLUMNS: list[str] = ["auth_type", "logon_type", "auth_orientation"]

# A category absent from training has a training frequency of zero by definition.
UNSEEN_CATEGORY_FREQUENCY = 0.0


@dataclass(frozen=True)
class FrequencyEncoding:
    """Fitted category -> relative-frequency tables, one per encoded column.

    `null_rates` is separate because null is an informative category but cannot be a
    `replace_strict` key.
    """

    tables: dict[str, dict[str, float]]
    null_rates: dict[str, float]

    def expr(self, column: str) -> pl.Expr:
        """The `<column>_freq` expression for this fitted encoding."""
        table = self.tables[column]
        as_string = pl.col(column).cast(pl.Utf8)
        known = (
            as_string.replace_strict(
                table, default=UNSEEN_CATEGORY_FREQUENCY, return_dtype=pl.Float64
            )
            if table
            else pl.lit(UNSEEN_CATEGORY_FREQUENCY, dtype=pl.Float64)
        )
        return (
            pl.when(pl.col(column).is_null())
            .then(pl.lit(self.null_rates[column], dtype=pl.Float64))
            .otherwise(known)
            .alias(f"{column}_freq")
        )


def fit_frequency_encoding(
    train: pl.LazyFrame, columns: list[str] | None = None
) -> FrequencyEncoding:
    """Learn each column's category frequencies from the training split, once, for every split."""
    columns = columns or FREQUENCY_ENCODED_COLUMNS

    n_rows = train.select(pl.len()).collect().item()
    if n_rows == 0:
        raise ValueError("Cannot fit a frequency encoding on an empty training split.")

    tables: dict[str, dict[str, float]] = {}
    null_rates: dict[str, float] = {}
    for column in columns:
        counts = (
            train.group_by(column).agg(pl.len().alias("_n")).collect().sort(column, nulls_last=True)
        )
        table: dict[str, float] = {}
        null_rate = 0.0
        for category, n in zip(
            counts[column].cast(pl.Utf8).to_list(), counts["_n"].to_list(), strict=True
        ):
            if category is None:
                null_rate = n / n_rows
            else:
                table[category] = n / n_rows
        tables[column] = table
        null_rates[column] = null_rate

    return FrequencyEncoding(tables=tables, null_rates=null_rates)


def compute_f1(events: pl.LazyFrame, encoding: FrequencyEncoding) -> pl.LazyFrame:
    """Add the F1 columns; `encoding` must be fitted on the training split (no leakage)."""
    return events.with_columns(
        [
            pl.col("success").alias("is_success"),
            pl.col("auth_type_is_null"),
            pl.col("logon_type_is_null"),
            pl.col("src_user_is_machine"),
            (pl.col("src_user") == pl.col("dst_user")).alias("src_dst_user_same"),
            (pl.col("src_computer") == pl.col("dst_computer")).alias("src_dst_computer_same"),
            (pl.col("src_domain") != pl.col("dst_domain")).alias("domain_crossing"),
            *[encoding.expr(column) for column in FREQUENCY_ENCODED_COLUMNS],
        ]
    )
