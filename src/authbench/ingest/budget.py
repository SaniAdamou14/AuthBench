"""Disk and RAM cost of a full-dataset run, estimated before it starts.

Per-event sizes are measured (on the demo sample or on LANL, as noted) and scaled by event count.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from authbench.features import MODEL_FEATURE_COLUMNS
from authbench.ingest.download import free_space_bytes

# --- Measured sizes ---------------------------------------------------------

#: Raw LANL-shaped text, bytes per auth event (demo sample).
RAW_TEXT_BYTES_PER_EVENT = 68.7

#: Day-partitioned ZSTD Parquet of the typed 17-column schema, bytes per event.
#: Measured on LANL (days 0-13) and divided by `CARDINALITY_PENALTY`, which multiplies it back.
INTERIM_PARQUET_BYTES_PER_EVENT = 6.9

#: ZSTD Parquet feature store (`FEATURE_STORE_COLUMNS`, F1-F4), bytes per event.
#: Measured on LANL (a three-day feature build) and divided by `CARDINALITY_PENALTY`.
FEATURE_STORE_BYTES_PER_EVENT = 25.4

#: Columns in `features.MODEL_FEATURE_COLUMNS`, as float64, in RAM.
MODEL_MATRIX_BYTES_PER_EVENT = len(MODEL_FEATURE_COLUMNS) * 8

#: Peak RSS of day-by-day featurisation per event of the largest day, carried state included.
#: Measured on LANL (remote LogOn, days 0-2); carried state grows, so a long run sits above it.
FEATURIZE_BYTES_PER_DAY_EVENT = 713

#: Peak RSS of scoring one day and folding it into the statistics, per event of the day.
#: Measured on LANL (day 12); the scoring chunk is a fixed cost, so larger days cost less per event.
EVALUATION_BYTES_PER_DAY_EVENT = 872

#: Largest day over the mean day, measured over LANL days 0-13 (slightly higher for remote LogOn).
LANL_DAY_PEAK_FACTOR = 1.216

# --- Assumptions ------------------------------------------------------------

#: LANL's auth.txt.gz over its decompressed size: real file size over an estimated raw text size.
ASSUMED_GZIP_RATIO = 0.106

#: Inflates every measured per-event size so the estimate errs high.
#: The demo has fewer distinct users and machines than LANL, and Parquet dictionaries favour that.
CARDINALITY_PENALTY = 1.4

#: PyOD/sklearn estimators copy the design matrix (scaled, then transformed); peak is a multiple.
ESTIMATOR_COPY_FACTOR = 3.0

LANL_TOTAL_EVENTS = 1_051_430_459
LANL_DAYS = 58


@dataclass(frozen=True)
class StageBudget:
    """What one pipeline stage adds to disk and needs in memory."""

    stage: str
    disk_bytes: int
    peak_rss_bytes: int
    note: str


def largest_day_events(n_events: int, n_days: int = LANL_DAYS) -> int:
    """Events in the largest day of a run of `n_events` over `n_days`."""
    return int(n_events / max(1, n_days) * LANL_DAY_PEAK_FACTOR)


def lanl_budget(
    n_events: int = LANL_TOTAL_EVENTS,
    *,
    n_days: int = LANL_DAYS,
    fit_sample_size: int = 5_000_000,
    scoring_chunk_rows: int = 2_000_000,
) -> list[StageBudget]:
    """Per-stage disk and memory budget for a run over `n_events` auth events in `n_days` days.

    Memory follows the largest day, not the run: features and evaluation go one day at a time.
    """
    penalty = CARDINALITY_PENALTY
    largest_day = largest_day_events(n_events, n_days)

    return [
        StageBudget(
            stage="download (auth.txt.gz + redteam.txt.gz)",
            # Not scaled by `n_events`: LANL serves whole files, so any slice downloads every day.
            disk_bytes=int(LANL_TOTAL_EVENTS * RAW_TEXT_BYTES_PER_EVENT * ASSUMED_GZIP_RATIO),
            peak_rss_bytes=64 * 1024**2,
            note="whole file: LANL serves no day ranges",
        ),
        StageBudget(
            stage="to_parquet (data/interim/auth)",
            disk_bytes=int(n_events * INTERIM_PARQUET_BYTES_PER_EVENT * penalty),
            peak_rss_bytes=2 * 1024**3,
            note="bounded by --block-bytes, not by file size",
        ),
        StageBudget(
            stage="label_split_features (data/processed/features)",
            disk_bytes=int(n_events * FEATURE_STORE_BYTES_PER_EVENT * penalty),
            peak_rss_bytes=int(largest_day * FEATURIZE_BYTES_PER_DAY_EVENT),
            note=f"one day at a time; largest day about {largest_day / 1e6:.1f}M events",
        ),
        StageBudget(
            stage="train_eval (design matrix in RAM)",
            disk_bytes=64 * 1024**2,
            # Bounded by the fitting sample and the scoring chunk, not by the split.
            peak_rss_bytes=int(
                max(fit_sample_size, scoring_chunk_rows)
                * MODEL_MATRIX_BYTES_PER_EVENT
                * ESTIMATOR_COPY_FACTOR
            ),
            note="fit on a bounded sample, score in fixed-size chunks",
        ),
        StageBudget(
            stage="train_eval (score and evaluate by day)",
            disk_bytes=0,
            peak_rss_bytes=int(largest_day * EVALUATION_BYTES_PER_DAY_EVENT),
            note="sufficient statistics per day; the bootstrap is small",
        ),
    ]


def total_disk_bytes(budget: list[StageBudget]) -> int:
    """Peak disk: the sum, since no stage deletes its inputs (DVC may re-run any stage)."""
    return sum(stage.disk_bytes for stage in budget)


def peak_rss_bytes(budget: list[StageBudget]) -> int:
    """Peak memory: stages run one at a time, so this is the largest, not the sum."""
    return max(stage.peak_rss_bytes for stage in budget)


def max_events_for_disk(available_bytes: int, *, margin_bytes: int = 5 * 1024**3) -> int:
    """Largest `n_events` whose disk budget fits in `available_bytes` (inverts `lanl_budget`)."""
    per_event = (
        INTERIM_PARQUET_BYTES_PER_EVENT + FEATURE_STORE_BYTES_PER_EVENT
    ) * CARDINALITY_PENALTY
    # The whole compressed source is downloaded however few days are kept: a fixed cost.
    download = LANL_TOTAL_EVENTS * RAW_TEXT_BYTES_PER_EVENT * ASSUMED_GZIP_RATIO
    usable = max(0, available_bytes - margin_bytes - download)
    return int(usable / per_event)


def max_day_events_for_memory(available_bytes: int) -> int:
    """Largest day, in events, that featurisation and evaluation fit in `available_bytes`."""
    per_event = max(FEATURIZE_BYTES_PER_DAY_EVENT, EVALUATION_BYTES_PER_DAY_EVENT)
    return int(available_bytes / per_event)


def available_memory_bytes() -> int:
    """Physical RAM installed, or 0 if psutil is unavailable."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a declared dependency
        return 0
    return int(psutil.virtual_memory().total)


def free_memory_bytes() -> int:
    """RAM available right now, or 0 if psutil is unavailable."""
    try:
        import psutil
    except ImportError:  # pragma: no cover - psutil is a declared dependency
        return 0
    return int(psutil.virtual_memory().available)


def available_disk_bytes(path: Path) -> int:
    return free_space_bytes(path)
