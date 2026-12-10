"""Each tunable model gets the same candidate budget, default included, chosen on validation."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from tests.unit.test_row_locality import _featurized

from authbench.features import MODEL_FEATURE_COLUMNS
from authbench.models.classical import HBOSScorer, IsolationForestScorer
from authbench.models.rules import RulesScorer, UniformRulesScorer
from authbench.models.stats import PairRarityScorer, PCAReconstructionScorer
from authbench.pipeline.tuning import GRIDS, is_tunable, tune_and_fit


def _catalog() -> list:  # type: ignore[type-arg]
    return [
        RulesScorer(),
        UniformRulesScorer(),
        PCAReconstructionScorer(MODEL_FEATURE_COLUMNS),
        IsolationForestScorer(MODEL_FEATURE_COLUMNS),
        HBOSScorer(MODEL_FEATURE_COLUMNS),
        PairRarityScorer(),
    ]


def test_every_tunable_model_gets_the_same_budget_with_its_default_first() -> None:
    frame = _featurized()
    fitted, records = tune_and_fit(_catalog(), frame.lazy(), frame.lazy(), n_configs=5, seed=1)
    assert [r.model for r in records] == [
        "M1_rules",
        "M2b_pca_reconstruction",
        "M3a_iforest",
        "M3b_hbos",
    ]
    assert all(len(r.configs) == 5 for r in records)
    assert records[0].configs[0]["weights"] == pytest.approx(
        {k: 1 / 8 for k in records[0].configs[0]["weights"]}
    )
    for record in records[1:]:
        assert record.configs[0] == GRIDS[record.model][0]
    # The chosen candidate is the best on validation, and is the model returned.
    for record in records:
        assert record.validation_auc_pr[record.chosen] == max(record.validation_auc_pr)
    assert [type(m) for m in fitted] == [type(m) for m in _catalog()]


def test_without_validation_nothing_is_tuned_and_m1_keeps_uniform_weights() -> None:
    frame = _featurized()
    fitted, records = tune_and_fit(_catalog(), frame.lazy(), None, n_configs=5, seed=1)
    assert records == []
    rules = next(m for m in fitted if type(m) is RulesScorer)
    assert np.allclose(list(rules.weights.values()), 1 / 8)


def test_the_label_free_rules_are_never_tuned() -> None:
    assert not is_tunable(UniformRulesScorer())
    assert is_tunable(RulesScorer())
    assert not is_tunable(PairRarityScorer())


def test_candidates_do_not_depend_on_the_catalog_order() -> None:
    frame = _featurized()
    _, forward = tune_and_fit(_catalog(), frame.lazy(), frame.lazy(), n_configs=4, seed=3)
    _, backward = tune_and_fit(_catalog()[::-1], frame.lazy(), frame.lazy(), n_configs=4, seed=3)
    by_name = {r.model: r.configs for r in backward}
    for record in forward:
        assert record.configs == by_name[record.model]


def test_a_tuned_hbos_scores_with_its_chosen_bins() -> None:
    frame = _featurized()
    fitted, records = tune_and_fit(
        [HBOSScorer(MODEL_FEATURE_COLUMNS)], frame.lazy(), frame.lazy(), n_configs=12, seed=0
    )
    chosen = records[0].configs[records[0].chosen]
    assert (fitted[0].n_bins, fitted[0].tol) == (chosen["n_bins"], chosen["tol"])
    assert fitted[0].score(frame.lazy()).len() == frame.height
    assert pl.Series(records[0].validation_auc_pr).is_finite().all()


def test_reseeding_keeps_the_configuration_and_changes_only_the_seed() -> None:
    from authbench.pipeline.tuning import reseed

    frame = _featurized()
    fitted, records = tune_and_fit(_catalog(), frame.lazy(), frame.lazy(), n_configs=5, seed=1)
    forest = next(m for m in fitted if isinstance(m, IsolationForestScorer))
    copy = reseed(forest, 7)
    assert (copy.n_estimators, copy.max_samples, copy.seed) == (
        forest.n_estimators,
        forest.max_samples,
        7,
    )
    rules = next(m for m in fitted if type(m) is RulesScorer)
    assert reseed(rules, 7).weights == rules.weights


def test_fit_variance_reports_every_seed_of_every_seeded_model() -> None:
    from authbench.pipeline.tuning import fit_variance

    frame = _featurized()
    fitted, _ = tune_and_fit(_catalog(), frame.lazy(), frame.lazy(), n_configs=3, seed=1)
    variance = fit_variance(fitted, frame.lazy(), frame.lazy(), seeds=[1, 2, 3], budgets=[1, 5])
    assert set(variance) == {"M1_rules", "M2b_pca_reconstruction", "M3a_iforest", "M3b_hbos"}
    for summary in variance.values():
        assert [r["seed"] for r in summary["runs"]] == [1, 2, 3]
        assert summary["auc_pr"]["min"] <= summary["auc_pr"]["max"]
    # A forest grown with another seed is another forest.
    assert len({r["auc_pr"] for r in variance["M3a_iforest"]["runs"]}) > 1


def test_fit_variance_covers_the_autoencoders_and_euler_from_their_configuration(
    tmp_path: object,
) -> None:
    """Seeded too: initial weights, batches, negatives. Euler variants keep their own store."""
    pytest.importorskip("torch")
    from pathlib import Path

    from authbench.pipeline.train_eval import build_model_catalog
    from authbench.pipeline.tuning import SEEDED, fit_variance, reseed

    frame = _featurized()
    catalog = build_model_catalog(
        fit_sample_size=None, deep_models=True, euler=True, cache_dir=str(tmp_path)
    )
    models = [m for m in catalog if m.name in ("M4a_autoencoder", "M4b_vae", "M5c_euler")]
    assert {m.name for m in models} <= set(SEEDED)
    for model in models:
        model.fit(frame.lazy())
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare([frame.lazy()])
    euler = next(m for m in models if m.name == "M5c_euler")
    copy = reseed(euler, 7)
    assert (type(copy), copy.seed, copy.unknown_alpha) == (type(euler), 7, euler.unknown_alpha)
    assert Path(copy.cache_dir) != Path(euler.cache_dir)
    before = euler.score(frame.lazy()).to_numpy()
    variance = fit_variance(
        models, frame.lazy(), frame.lazy(), seeds=[42, 7], budgets=[1, 5], timeline=[frame.lazy()]
    )
    assert set(variance) == {"M4a_autoencoder", "M4b_vae", "M5c_euler"}
    # Refitting seed 42 must not overwrite the reported model's store.
    np.testing.assert_array_equal(euler.score(frame.lazy()).to_numpy(), before)


def test_tuning_in_two_processes_chooses_and_scores_as_in_one() -> None:
    frame = _featurized()
    one, records_one = tune_and_fit(_catalog(), frame.lazy(), frame.lazy(), n_configs=3, seed=1)
    two, records_two = tune_and_fit(
        _catalog(), frame.lazy(), frame.lazy(), n_configs=3, seed=1, n_jobs=2
    )
    assert [r.to_dict() for r in records_two] == [r.to_dict() for r in records_one]
    assert [m.name for m in two] == [m.name for m in one]
