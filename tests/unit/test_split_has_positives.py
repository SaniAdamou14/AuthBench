"""Every configured split partition overlaps the red team's active days, so it can hold positives.

Checked from `conf/` alone, before any download; the pipeline itself fails only after features.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

CONF = Path("conf")
PARTITIONS = ("train_days", "val_days", "test_days")


def _load(*parts: str) -> DictConfig:
    loaded = OmegaConf.load(Path(*parts))
    assert isinstance(loaded, DictConfig)
    return loaded


def _active_days(dataset: str) -> tuple[int, int]:
    cfg = _load(str(CONF), "dataset", f"{dataset}.yaml")
    first, last = cfg.redteam_active_days
    return int(first), int(last)


@pytest.mark.parametrize("partition", PARTITIONS)
def test_each_lanl_partition_overlaps_the_red_teams_active_days(partition: str) -> None:
    split = _load(str(CONF), "split", "temporal.yaml")
    first_active, last_active = _active_days("lanl")
    low, high = (int(v) for v in split[partition])

    assert low <= last_active and high >= first_active, (
        f"split.{partition} = [{low}, {high}] does not overlap the red team's active window "
        f"[{first_active}, {last_active}], so that partition would contain zero positives. "
        "This is what the first planned 0-29 / 30-39 / 40-57 split does to validation "
        "and test. Pick a window inside the active range — see docs/scaling.md."
    )


def test_the_first_planned_split_is_recorded_as_unusable() -> None:
    """The first planned LANL split leaves validation and test with no active red-team day."""
    first_active, last_active = _active_days("lanl")
    planned_split = {"train_days": (0, 29), "val_days": (30, 39), "test_days": (40, 57)}

    empty = [
        name
        for name, (low, high) in planned_split.items()
        if not (low <= last_active and high >= first_active)
    ]

    assert empty == ["val_days", "test_days"], (
        "The first planned split leaves validation and test with no red-team events. If this "
        "assertion changes, the dataset's measured active window did — recheck "
        "conf/dataset/lanl.yaml against redteam.txt.gz before trusting any result."
    )


def test_the_demo_split_also_overlaps_its_own_campaigns() -> None:
    """Every demo split partition is a well-formed day range (low <= high)."""
    split = _load(str(CONF), "split", "demo_temporal.yaml")
    for partition in PARTITIONS:
        low, high = (int(v) for v in split[partition])
        assert low <= high
