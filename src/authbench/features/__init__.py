"""Feature families F1 to F6, and the single design matrix the vector-space models are fitted on.

`MODEL_FEATURE_COLUMNS` is defined once so `authbench demo` and the DVC stage fit the same models.
"""

from __future__ import annotations

# F1: event-local, including the three training-fitted frequency encodings (`features.event`).
_F1_COLUMNS: list[str] = [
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

# F2 subset: source user's 1h and 24h volume and failure ratio; the other F2 columns are collinear.
_F2_COLUMNS: list[str] = [
    "src_user_1h_n_events",
    "src_user_1h_failure_ratio",
    "src_user_1d_n_events",
    "src_user_1d_failure_ratio",
]

# F3: pair novelty and rarity. `days_since_pair_last_seen` is excluded: its first-pair sentinel is
# +inf (not standardizable), and `pair_is_new` carries the same information.
_F3_COLUMNS: list[str] = [
    "pair_is_new",
    "pair_global_rarity",
    "user_new_host_count_24h",
    "host_new_user_count_24h",
    "user_src_is_new",
    "user_src_rarity",
    "src_dst_is_new",
    "src_dst_rarity",
]

# F4: temporal. `hours_since_prev_event_same_user` is excluded for the same +inf reason.
_F4_COLUMNS: list[str] = [
    "hour_sin",
    "hour_cos",
    "hour_deviation_from_profile",
]

MODEL_FEATURE_COLUMNS: list[str] = [
    *_F1_COLUMNS,
    *_F2_COLUMNS,
    *_F3_COLUMNS,
    *_F4_COLUMNS,
]

# Identity, time and label columns every stage after `split` needs (`EVAL_COLUMNS` plus join key).
_IDENTITY_COLUMNS: list[str] = [
    "event_id",
    "time",
    "day",
    "is_malicious",
    "campaign_id",
]

# Columns read by name outside the design matrix: M1's rule inputs and M0b's outcome.
_MODEL_INPUT_COLUMNS: list[str] = [
    "src_user",  # M1 R2 threshold lookup, R6 grouping, R7 partitioning
    "src_computer",  # M1 R7: does this event start where the last one ended?
    "dst_computer",  # M1 R7
    "auth_type",  # M1 R6
    "success",  # M0b always-fail
    "src_user_1h_n_distinct_dst",  # M1 R2
    "dst_computer_1h_n_failures",  # M1 R3
    "user_auth_is_new",  # M1 R6
    "prev_dst_is_src",  # M1 R7
    "hours_since_prev_event_same_user",  # M1 R7
]

#: Columns `pipeline.build_features` writes: only those a downstream stage reads, to save disk.
#: The rest are unwritten, not lost: rerunning the stage with another projection regenerates them.
FEATURE_STORE_COLUMNS: list[str] = list(
    dict.fromkeys([*_IDENTITY_COLUMNS, *MODEL_FEATURE_COLUMNS, *_MODEL_INPUT_COLUMNS])
)

__all__ = ["FEATURE_STORE_COLUMNS", "MODEL_FEATURE_COLUMNS"]
