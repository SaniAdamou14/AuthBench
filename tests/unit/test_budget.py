"""The cost model behind `authbench preflight` (measured constants, see `docs/scaling.md`).

It scales with the event count, inverts consistently and errs high rather than low.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest

from authbench.ingest.budget import (
    LANL_TOTAL_EVENTS,
    available_disk_bytes,
    available_memory_bytes,
    lanl_budget,
    largest_day_events,
    max_day_events_for_memory,
    max_events_for_disk,
    peak_rss_bytes,
    total_disk_bytes,
)


def test_the_budget_covers_every_stage_that_writes_data() -> None:
    stages = [stage.stage for stage in lanl_budget()]

    assert any("download" in s for s in stages)
    assert any("to_parquet" in s for s in stages)
    assert any("label_split_features" in s for s in stages)
    assert any("train_eval" in s for s in stages)


def test_disk_is_cumulative_and_memory_is_the_largest_single_stage() -> None:
    budget = lanl_budget()

    assert total_disk_bytes(budget) == sum(s.disk_bytes for s in budget)
    assert peak_rss_bytes(budget) == max(s.peak_rss_bytes for s in budget)


def _fixed_disk_bytes() -> int:
    """Disk that does not scale with event count: the whole gzip source and train_eval's outputs."""
    budget = lanl_budget()
    scaling = {"to_parquet", "label_split_features"}
    return sum(s.disk_bytes for s in budget if not any(k in s.stage for k in scaling))


def test_only_the_per_event_terms_scale_with_the_event_count() -> None:
    """Converted data scales with the event count; the download (one whole gzip stream) does not."""
    fixed = _fixed_disk_bytes()
    small = total_disk_bytes(lanl_budget(100_000_000)) - fixed
    large = total_disk_bytes(lanl_budget(1_000_000_000)) - fixed

    assert 9.9 < large / small < 10.1

    download = next(s for s in lanl_budget() if "download" in s.stage).disk_bytes
    assert (
        next(s for s in lanl_budget(10_000_000) if "download" in s.stage).disk_bytes == download
    ), "the download does not shrink with the day window"


def test_the_pipeline_still_costs_several_times_the_download() -> None:
    """The whole pipeline needs several times the download's disk (`docs/scaling.md`).

    Loose on purpose: the claim is that the download alone is not enough, not a given multiple.
    """
    budget = lanl_budget(LANL_TOTAL_EVENTS)
    download = next(s for s in budget if "download" in s.stage)

    assert download.disk_bytes < 10 * 1024**3, "the download itself is under 10 GB"
    assert total_disk_bytes(budget) > 3 * download.disk_bytes


def test_max_events_for_disk_inverts_the_disk_budget() -> None:
    """Whatever `max_events_for_disk` reports must actually fit."""
    available = 40 * 1024**3
    fits = max_events_for_disk(available)

    # It leaves out train_eval's fixed overhead but keeps a margin, so the answer fits.
    assert total_disk_bytes(lanl_budget(fits)) < available
    assert total_disk_bytes(lanl_budget(int(fits * 1.5))) > available


def test_max_events_for_disk_never_goes_negative() -> None:
    assert max_events_for_disk(0) == 0
    assert max_events_for_disk(1024) == 0


def test_memory_follows_the_largest_day_not_the_run() -> None:
    """More days at the same daily volume cost disk, not memory (both stages run day by day)."""
    two_weeks = lanl_budget(239_000_000, n_days=14)
    four_weeks = lanl_budget(478_000_000, n_days=28)
    assert peak_rss_bytes(two_weeks) == peak_rss_bytes(four_weeks)
    assert total_disk_bytes(four_weeks) > total_disk_bytes(two_weeks)


def test_a_day_that_fits_is_one_the_budget_accepts() -> None:
    available = 16 * 1024**3
    day = max_day_events_for_memory(available)
    assert peak_rss_bytes(lanl_budget(day * 58, n_days=58)) <= available * 1.25
    assert largest_day_events(1_051_430_459) > 20_000_000


def test_all_of_lanl_by_day_needs_more_than_the_reference_laptop() -> None:
    """Measured: every event of a LANL day exhausted 8 GB; remote LogOn alone fit."""
    assert peak_rss_bytes(lanl_budget()) > 8 * 1024**3


def test_available_disk_and_memory_are_readable_here(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "authbench.ingest.download.shutil.disk_usage",
        lambda _: types.SimpleNamespace(total=100, used=0, free=12345),
    )

    assert available_disk_bytes(tmp_path) == 12345
    assert available_memory_bytes() > 0


def test_model_matrix_size_follows_the_model_feature_columns() -> None:
    """The RAM estimate counts every column the models read, as float64."""
    from authbench.features import MODEL_FEATURE_COLUMNS
    from authbench.ingest.budget import MODEL_MATRIX_BYTES_PER_EVENT

    assert len(MODEL_FEATURE_COLUMNS) * 8 == MODEL_MATRIX_BYTES_PER_EVENT
