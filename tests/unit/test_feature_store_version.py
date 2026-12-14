"""The feature-store key changes with everything that changes the store's content."""

from __future__ import annotations

from omegaconf import OmegaConf

from authbench.pipeline.build_features import CONF_DIR, feature_store_version


def _cfg(split: str, dataset: str = "lanl", gap: int | None = None):  # type: ignore[no-untyped-def]
    cfg = OmegaConf.create(
        {
            "features": OmegaConf.load(CONF_DIR / "features" / "base.yaml"),
            "split": OmegaConf.load(CONF_DIR / "split" / f"{split}.yaml"),
            "dataset": OmegaConf.load(CONF_DIR / "dataset" / f"{dataset}.yaml"),
        }
    )
    if gap is not None:
        cfg.dataset.campaign_gap_hours = gap
    return cfg


def test_same_configuration_gives_the_same_key() -> None:
    assert feature_store_version(_cfg("temporal")) == feature_store_version(_cfg("temporal"))


def test_splits_sharing_a_feature_block_get_different_keys() -> None:
    keys = {feature_store_version(_cfg(s)) for s in ("temporal", "demo_temporal")}
    assert len(keys) == 2


def test_dataset_and_campaign_gap_enter_the_key() -> None:
    base = feature_store_version(_cfg("temporal"))
    assert feature_store_version(_cfg("temporal", dataset="demo")) != base
    assert feature_store_version(_cfg("temporal", gap=6)) != base


def test_settings_that_do_not_touch_the_store_leave_the_key_alone() -> None:
    cfg = _cfg("temporal")
    other = _cfg("temporal")
    other.eval = {"budgets": [1, 2, 3]}
    other.paths = {"processed_dir": "elsewhere"}
    assert feature_store_version(cfg) == feature_store_version(other)
