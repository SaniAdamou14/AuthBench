"""`params.yaml` (DVC) mirrors `conf/` (the stages), so `dvc params diff` reports the real run."""

from __future__ import annotations

from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(*parts: str) -> object:
    return OmegaConf.load(REPO_ROOT.joinpath(*parts))


def test_split_bounds_match() -> None:
    params = _load("params.yaml")
    conf = _load("conf", "split", "temporal.yaml")

    for key in ("train_days", "val_days", "test_days"):
        assert list(params.split[key]) == list(conf[key]), f"split.{key} drifted"  # type: ignore[index,union-attr]
    assert params.split.history == conf.history  # type: ignore[union-attr]


def test_evaluation_knobs_match() -> None:
    params = _load("params.yaml")
    conf = _load("conf", "eval", "default.yaml")

    assert list(params.eval.budgets) == list(conf.budgets)  # type: ignore[union-attr]
    assert list(params.eval.fpr_targets) == list(conf.fpr_targets)  # type: ignore[union-attr]
    assert params.eval.bootstrap_resamples == conf.bootstrap.n_resamples  # type: ignore[union-attr]
    assert params.eval.bootstrap_confidence == conf.bootstrap.confidence  # type: ignore[union-attr]
    assert params.eval.pairwise_alpha == conf.pairwise_test.alpha  # type: ignore[union-attr]
    assert params.eval.ledger_k_max == conf.ledger.k_max  # type: ignore[union-attr]
    assert params.eval.ledger_resamples == conf.ledger.n_resamples  # type: ignore[union-attr]
    assert params.eval.ledger_simulations == conf.ledger.n_simulations  # type: ignore[union-attr]
    assert list(params.eval.ledger_campaign_gap_hours) == list(conf.ledger.campaign_gap_hours)  # type: ignore[union-attr]
    assert params.eval.tuning_configs == conf.tuning.n_configs  # type: ignore[union-attr]
    assert list(params.eval.fit_variance_seeds) == list(conf.fit_variance.seeds)  # type: ignore[union-attr]


def test_feature_knobs_match() -> None:
    params = _load("params.yaml")
    conf = _load("conf", "features", "base.yaml")

    assert list(params.features.f2_windows_hours) == list(conf.f2_history.windows_hours)  # type: ignore[union-attr]
    assert params.features.f5_graph_enabled == conf.f5_graph.enabled  # type: ignore[union-attr]
    assert params.features.f6_sequence_enabled == conf.f6_sequence.enabled  # type: ignore[union-attr]
    assert params.features.f6_context_length == conf.f6_sequence.context_length  # type: ignore[union-attr]
    # The number of earlier days each split scans for history.
    assert params.features.history_warmup_days == conf.history_warmup_days  # type: ignore[union-attr]
    assert params.features.universe == conf.universe  # type: ignore[union-attr]


def test_the_split_lies_inside_the_converted_day_window() -> None:
    """Every split partition lies inside `to_parquet_days`, else it is missing, not empty."""
    params = _load("params.yaml")
    window = str(params.to_parquet_days).strip()  # type: ignore[union-attr]
    if not window:
        return  # every day converted; nothing to check

    first, last = (int(part) for part in window.split(":"))
    conf = _load("conf", "split", "temporal.yaml")
    for key in ("train_days", "val_days", "test_days"):
        low, high = (int(v) for v in conf[key])  # type: ignore[index]
        assert first <= low <= high <= last, (
            f"split.{key} = [{low}, {high}] falls outside the converted window {window}"
        )


def test_runtime_knobs_match() -> None:
    params = _load("params.yaml")
    conf = _load("conf", "config.yaml")

    assert params.runtime.fit_sample_size == conf.runtime.fit_sample_size  # type: ignore[union-attr]


def test_dataset_knobs_match() -> None:
    params = _load("params.yaml")
    conf = _load("conf", "dataset", f"{_load('params.yaml').dataset}.yaml")  # type: ignore[union-attr]

    assert params.campaign_gap_hours == conf.campaign_gap_hours  # type: ignore[union-attr]


def test_the_configured_resamples_can_resolve_a_significant_result() -> None:
    """The configured resamples can resolve Holm's strictest threshold for the catalog's pairs.

    A percentile bootstrap cannot report p below 2/(R+1); below that, every pair is non-significant.
    """
    from authbench.evaluate.stats_tests import minimum_resamples_for_family
    from authbench.pipeline.train_eval import build_model_catalog

    n_models = len(build_model_catalog())
    n_pairs = n_models * (n_models - 1) // 2
    conf = _load("conf", "eval", "default.yaml")

    required = minimum_resamples_for_family(n_pairs, float(conf.pairwise_test.alpha))  # type: ignore[union-attr]
    assert int(conf.bootstrap.n_resamples) >= required, (  # type: ignore[union-attr]
        f"{n_models} models = {n_pairs} pairs needs >= {required} resamples"
    )


def test_the_demo_resamples_can_resolve_a_significant_result_too() -> None:
    """The demo's own `DEMO_BOOTSTRAP_RESAMPLES` also resolves Holm's threshold for its pairs."""
    from authbench.cli import DEMO_BOOTSTRAP_RESAMPLES, demo_model_catalog
    from authbench.evaluate.stats_tests import minimum_resamples_for_family

    n_models = len(demo_model_catalog())
    n_pairs = n_models * (n_models - 1) // 2
    alpha = float(_load("conf", "eval", "default.yaml").pairwise_test.alpha)  # type: ignore[union-attr]

    required = minimum_resamples_for_family(n_pairs, alpha)
    assert required <= DEMO_BOOTSTRAP_RESAMPLES, (
        f"the demo's {n_models} models = {n_pairs} pairs needs >= {required} resamples, "
        f"DEMO_BOOTSTRAP_RESAMPLES is {DEMO_BOOTSTRAP_RESAMPLES}"
    )
