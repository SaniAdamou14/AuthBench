"""Single source of truth for the LANL schema, raw and typed: import it, never redeclare it."""

from __future__ import annotations

import polars as pl

# --- Raw auth.txt: 9 comma-separated fields, no header. ------------------------------

RAW_AUTH_COLUMNS: list[str] = [
    "time",
    "src_user_at_domain",
    "dst_user_at_domain",
    "src_computer",
    "dst_computer",
    "auth_type",
    "logon_type",
    "auth_orientation",
    "success_failure",
]

RAW_AUTH_SCHEMA: dict[str, type[pl.DataType]] = {name: pl.Utf8 for name in RAW_AUTH_COLUMNS}
# `parse.clean` casts it to Int32 strictly: a time out of range fails instead of wrapping.
RAW_AUTH_SCHEMA["time"] = pl.Int64

# --- Raw redteam.txt: 4 comma-separated fields, no header. --------------------------

RAW_REDTEAM_COLUMNS: list[str] = [
    "time",
    "user_at_domain",
    "src_computer",
    "dst_computer",
]

RAW_REDTEAM_SCHEMA: dict[str, type[pl.DataType]] = {name: pl.Utf8 for name in RAW_REDTEAM_COLUMNS}
RAW_REDTEAM_SCHEMA["time"] = pl.Int64

# --- Typed auth event, post `parse.clean`. ------------------------------------------
#
# `time` is Int32: LANL's largest time is far below 2^31 seconds.
# Identifiers stay `Categorical`; each feature or model chooses its own encoding downstream.
# Null indicators exist because nullity is informative here and must never be silently imputed.

TYPED_AUTH_SCHEMA: dict[str, type[pl.DataType]] = {
    "time": pl.Int32,
    "day": pl.Int16,
    "src_user": pl.Categorical,
    "src_domain": pl.Categorical,
    "dst_user": pl.Categorical,
    "dst_domain": pl.Categorical,
    "src_computer": pl.Categorical,
    "dst_computer": pl.Categorical,
    "auth_type": pl.Categorical,
    "auth_type_is_null": pl.Boolean,
    "logon_type": pl.Categorical,
    "logon_type_is_null": pl.Boolean,
    "auth_orientation": pl.Categorical,
    "success": pl.Boolean,
    "src_user_is_machine": pl.Boolean,
    "dst_user_is_machine": pl.Boolean,
    "event_id": pl.UInt64,
}

TYPED_REDTEAM_SCHEMA: dict[str, type[pl.DataType]] = {
    "time": pl.Int32,
    "day": pl.Int16,
    "user": pl.Categorical,
    "domain": pl.Categorical,
    "src_computer": pl.Categorical,
    "dst_computer": pl.Categorical,
}

# Nullable string sentinel LANL uses for missing auth_type / logon_type.
LANL_NULL_TOKEN = "?"

# Join key for exact label attribution: the quadruplet, never time alone.
LABEL_JOIN_KEYS: list[str] = ["time", "user_at_domain", "src_computer", "dst_computer"]

SECONDS_PER_DAY = 86_400
