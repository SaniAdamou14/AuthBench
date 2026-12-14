"""Scoring each model in its own process gives the statistics of scoring them in one, bit for bit."""

from __future__ import annotations

import dataclasses

import numpy as np
import polars as pl
import pytest
from tests.unit.test_row_locality import _featurized

from authbench.evaluate.statistics import ModelStatistics
from authbench.pipeline.train_eval import build_model_catalog, fit_models, score_split


def _assert_same(a: ModelStatistics, b: ModelStatistics) -> None:
    for field in dataclasses.fields(ModelStatistics):
        x, y = getattr(a, field.name), getattr(b, field.name)
        if isinstance(x, pl.DataFrame):
            assert x.equals(y), field.name
        elif isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=field.name)
        elif isinstance(x, tuple):
            for u, v in zip(x, y, strict=True):
                np.testing.assert_array_equal(u, v, err_msg=field.name)
        else:
            assert x == y, field.name


def test_scoring_in_several_processes_equals_scoring_in_one() -> None:
    frame = _featurized()
    budgets = [1, 5, 20]
    models, _ = fit_models(build_model_catalog(fit_sample_size=None), frame.lazy(), frame.lazy())
    common = {
        "budgets": budgets,
        "top_k": 20,
        "chunk_rows": 13,
        "cluster_column": "src_user",
        "with_units": True,
        "alert_thresholds": {m.name: np.array([0.5, 0.9]) for m in models},
    }
    one, skipped_one = score_split(models, frame.lazy(), **common)
    several, skipped_several = score_split(models, frame.lazy(), n_jobs=3, **common)
    assert not skipped_one
    assert skipped_several == skipped_one
    assert list(several) == list(one)
    for name in one:
        _assert_same(several[name], one[name])


def test_deep_models_and_euler_score_identically_in_another_process() -> None:
    """Torch forward passes and Euler's on-disk store give the same bits in a fresh process."""
    pytest.importorskip("torch")
    frame = _featurized()
    catalog = build_model_catalog(fit_sample_size=None, deep_models=True, euler=True)
    models = [m for m in catalog if m.name in ("M4a_autoencoder", "M4b_vae", "M5c_euler")]
    for model in models:
        model.fit(frame.lazy())
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare([frame.lazy()])
    common = {"budgets": [1, 5], "top_k": 10, "cluster_column": "src_user", "with_units": True}
    one, _ = score_split(models, frame.lazy(), **common)
    several, _ = score_split(models, frame.lazy(), n_jobs=3, **common)
    assert list(several) == list(one) == [m.name for m in models]
    for name in one:
        _assert_same(several[name], one[name])
