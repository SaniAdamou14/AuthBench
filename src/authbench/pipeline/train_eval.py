"""DVC `train_eval` stage: feature store -> fitted models -> evaluation tables and figures.

Autoencoders (M4a, M4b) join only with `runtime.deep_models` and the `deep` extra. Test is scored by
day into sufficient statistics (memory bounded by the largest day), positives first.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from authbench.evaluate.ledger import campaign_users, write_ledger_outputs
from authbench.evaluate.metrics import ROC_AUC_WARNING
from authbench.evaluate.plots import CAMPAIGN_RECALL_FIGURE, plot_campaign_recall_vs_budget
from authbench.evaluate.rolling import RollingAlerts, RollingPolicy
from authbench.evaluate.staffing import staffing_table
from authbench.evaluate.statistics import (
    POSITIVE_KEYS,
    ModelStatistics,
    SplitAccumulator,
    alert_thresholds,
)
from authbench.evaluate.stats_tests import (
    bootstrap_sensitivity,
    cluster_bootstrap,
    cluster_bootstrap_record,
    paired_campaign_bootstrap,
)
from authbench.evaluate.summary import (
    EVAL_COLUMNS,
    evaluate_model,
    pairwise_comparisons,
    score_column,
)
from authbench.evaluate.unseen import unseen_computers
from authbench.features import MODEL_FEATURE_COLUMNS
from authbench.models.base import DEFAULT_FIT_SAMPLE_SIZE, AnomalyScorer
from authbench.models.classical import ECODScorer, HBOSScorer, IsolationForestScorer
from authbench.models.floors import AlwaysFailScorer, RandomScorer
from authbench.models.rules import RulesScorer, UniformRulesScorer
from authbench.models.stats import (
    PairRarityScorer,
    PCAReconstructionScorer,
    SourceRarityScorer,
)
from authbench.pipeline.build_features import CONF_DIR, feature_store_version
from authbench.pipeline.tracking import open_tracker
from authbench.pipeline.tuning import TuningRecord, fit_variance, tune_and_fit
from authbench.split.temporal import verify_temporal_order

logger = logging.getLogger(__name__)

#: Rows scored at once by the row-local models: bounds design-matrix memory, never changes a score.
DEFAULT_SCORING_CHUNK_ROWS = 2_000_000
#: Hydra's console format, for the logs of scoring processes, which Hydra does not configure.
LOG_FORMAT = "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s"

# Descriptive keys of `conf/model/*.yaml` that are not constructor arguments.
_MODEL_CONFIG_METADATA = frozenset({"name", "id", "family", "requires_labels"})

# The design matrix is `features.MODEL_FEATURE_COLUMNS`, shared with the demo: never redeclare it.


def build_model_catalog(
    fit_sample_size: int | None = DEFAULT_FIT_SAMPLE_SIZE,
    *,
    exclude: set[str] | None = None,
    deep_models: bool = False,
    euler: bool = False,
    cache_dir: str | None = None,
) -> list[AnomalyScorer]:
    """The model catalog, unfitted.

    `fit_sample_size` bounds the vector-space models' fitting rows (`None`: all). `exclude` drops
    models the machine cannot afford: `score_split` catches a `MemoryError`, not a kernel OOM kill.
    """
    catalog: list[AnomalyScorer] = [
        RandomScorer(),
        AlwaysFailScorer(),
        PairRarityScorer(),
        SourceRarityScorer(),
        PCAReconstructionScorer(MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size),
        IsolationForestScorer(MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size),
        ECODScorer(MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size),
        HBOSScorer(MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size),
        RulesScorer(),
        UniformRulesScorer(),
    ]
    if deep_models:
        catalog.extend(_deep_catalog(fit_sample_size))
    if euler:
        from authbench.models.euler import EulerScorer

        catalog.append(EulerScorer(**_model_params("euler"), cache_dir=cache_dir))
    if exclude:
        catalog = [m for m in catalog if m.name not in exclude]
    return catalog


def _deep_catalog(fit_sample_size: int | None) -> list[AnomalyScorer]:
    """M4a and M4b, configured from `conf/model/ae.yaml` and `conf/model/vae.yaml`."""
    from authbench.models.deep import AutoencoderScorer, VAEScorer

    return [
        AutoencoderScorer(
            MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size, **_model_params("ae")
        ),
        VAEScorer(MODEL_FEATURE_COLUMNS, fit_sample_size=fit_sample_size, **_model_params("vae")),
    ]


def _model_params(name: str) -> dict[str, Any]:
    """Constructor arguments from `conf/model/<name>.yaml`."""
    cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "model" / f"{name}.yaml"))
    assert isinstance(cfg, dict)
    return {str(k): v for k, v in cfg.items() if k not in _MODEL_CONFIG_METADATA}


R1 = "r1_unsupervised"
R2 = "r2_semi_supervised"


def regime_train(train: pl.LazyFrame, regime: str) -> pl.LazyFrame:
    """The training rows of a regime: R1 keeps red-team events (an unaware defender), R2 drops them.

    Features include them in both: a defender cannot clean history of an attack not yet found.
    """
    if regime == R1:
        return train
    if regime == R2:
        return train.filter(~pl.col("is_malicious"))
    raise ValueError(f"Unknown regime {regime!r}; expected {R1!r} or {R2!r}.")


def fit_models(
    models: list[AnomalyScorer],
    train: pl.LazyFrame,
    val: pl.LazyFrame | None,
    *,
    n_configs: int = 20,
    seed: int = 42,
    n_jobs: int = 1,
) -> tuple[list[AnomalyScorer], list[TuningRecord]]:
    """Fit every model on train; each tunable one picks among `n_configs` candidates on validation.

    Without a validation partition nothing is tuned and no label is read (`pipeline.tuning`).
    """
    return tune_and_fit(models, train, val, n_configs=n_configs, seed=seed, n_jobs=n_jobs)


def _score(model: AnomalyScorer, frame: pl.DataFrame, chunk_rows: int) -> np.ndarray:
    parts = [
        model.score(frame.slice(offset, chunk_rows).lazy()).to_numpy()
        for offset in range(0, frame.height, chunk_rows)
    ]
    return np.concatenate(parts) if parts else np.empty(0)


def score_split(
    models: list[AnomalyScorer],
    test: pl.LazyFrame,
    *,
    budgets: list[int],
    top_k: int,
    chunk_rows: int = DEFAULT_SCORING_CHUNK_ROWS,
    names: list[str] | None = None,
    alert_thresholds: dict[str, np.ndarray] | None = None,
    cluster_column: str | None = None,
    with_units: bool = False,
    n_jobs: int = 1,
    rolling: list[RollingPolicy] | None = None,
    warmup: pl.LazyFrame | None = None,
) -> tuple[dict[str, ModelStatistics], dict[str, str]]:
    """Score `test` by day into each model's statistics; return them and the skipped models.

    Positives are scored first, alone, and each day must reproduce their scores bit for bit. A model
    out of memory is excluded with its reason. `names` labels models that share a class. With
    `n_jobs` > 1 each model is scored in its own process; a model's statistics never read another's.
    `rolling` policies also run day by day, after the `warmup` days that precede the split.
    """
    labels = names or [m.name for m in models]
    not_row_local = [
        label
        for label, m in zip(labels, models, strict=True)
        if not getattr(m, "scores_row_locally", False)
    ]
    if not_row_local:
        raise ValueError(f"{not_row_local} are not row-local and cannot be scored by day.")
    options = {
        "budgets": budgets,
        "top_k": top_k,
        "chunk_rows": chunk_rows,
        "alert_thresholds": alert_thresholds,
        "cluster_column": cluster_column,
        "with_units": with_units,
        "rolling": rolling or [],
        "warmup": warmup,
    }
    if n_jobs > 1 and len(models) > 1:
        statistics: dict[str, ModelStatistics] = {}
        skipped: dict[str, str] = {}
        # Spawn, not fork: forking a process that runs Polars threads can deadlock.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(n_jobs, len(models)), mp_context=context) as pool:
            jobs = [
                pool.submit(_score_models, [model], test, [label], options)
                for model, label in zip(models, labels, strict=True)
            ]
            for job in jobs:
                part, part_skipped = job.result()
                statistics.update(part)
                skipped.update(part_skipped)
        statistics = {label: statistics[label] for label in labels if label in statistics}
    else:
        statistics, skipped = _score_models(models, test, labels, options)
    if not statistics:
        raise RuntimeError("Every model failed to score; there is nothing to report.")
    return statistics, skipped


def _score_models(
    models: list[AnomalyScorer], test: pl.LazyFrame, labels: list[str], options: dict[str, Any]
) -> tuple[dict[str, ModelStatistics], dict[str, str]]:
    """`score_split` in this process; an empty result if every model failed."""
    budgets, top_k = options["budgets"], options["top_k"]
    chunk_rows, cluster_column = options["chunk_rows"], options["cluster_column"]
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    skipped: dict[str, str] = {}
    positives = test.filter(pl.col("is_malicious")).collect()
    positive_scores = positives.select(
        *POSITIVE_KEYS, *([cluster_column] if cluster_column is not None else [])
    )
    for label, model in zip(labels, models, strict=True):
        try:
            positive_column = _score(model, positives, chunk_rows)
        except MemoryError as exc:
            skipped[label] = f"{type(exc).__name__}: {exc}"
            continue
        positive_scores = positive_scores.with_columns(
            pl.Series(score_column(label), positive_column)
        )
    active = {label: m for label, m in zip(labels, models, strict=True) if label not in skipped}
    accumulator = SplitAccumulator(
        positive_scores,
        {label: score_column(label) for label in active},
        budgets=budgets,
        top_k=top_k,
        alert_thresholds=options["alert_thresholds"],
        cluster_column=cluster_column,
        with_units=options["with_units"],
    )
    days = test.select(pl.col("day").unique().sort()).collect().to_series().to_list()
    trackers = {
        label: RollingAlerts(options["rolling"], positives.select("event_id", "campaign_id"))
        for label in active
        if options["rolling"]
    }
    if trackers and options["warmup"] is not None and days:
        warmup = options["warmup"].filter(pl.col("day") < days[0])
        # Whole days before the split only: a day cut by the split boundary is left out.
        for day in warmup.select(pl.col("day").unique().sort()).collect().to_series().to_list():
            frame = warmup.filter(pl.col("day") == day).collect()
            for label, model in list(active.items()):
                try:
                    warm = _score(model, frame, chunk_rows)
                except MemoryError as exc:
                    skipped[label] = f"{type(exc).__name__}: {exc}"
                    logger.error("%s failed on warm-up day %s and is EXCLUDED: %s", label, day, exc)
                    accumulator.drop(label)
                    del active[label], trackers[label]
                    continue
                trackers[label].add_day(day, frame, warm, counted=False)
            del frame
    for day in days:
        frame = test.filter(pl.col("day") == day).collect()
        scores: dict[str, np.ndarray] = {}
        for label, model in list(active.items()):
            try:
                scores[label] = _score(model, frame, chunk_rows)
            except MemoryError as exc:
                skipped[label] = f"{type(exc).__name__}: {exc}"
                logger.error("%s failed on day %s and is EXCLUDED: %s", label, day, exc)
                accumulator.drop(label)
                del active[label]
        accumulator.add_day(frame.select(EVAL_COLUMNS), scores)
        for label in active.keys() & trackers.keys():
            trackers[label].add_day(day, frame, scores[label], counted=True)
        logger.info(
            "Scored day %s: %d events, %d models (%s).",
            day,
            frame.height,
            len(active),
            ", ".join(active),
        )
        del frame
    statistics = accumulator.finish() if active else {}
    return {
        label: (
            dataclasses.replace(stats, rolling_alerts=trackers[label].finish())
            if label in trackers
            else stats
        )
        for label, stats in statistics.items()
    }, skipped


def calibrate_alert_thresholds(
    models: list[AnomalyScorer],
    calibration: pl.LazyFrame,
    budgets: list[int],
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Per model, thresholds giving each budget's daily alerts on `calibration` (label-free)."""
    n_days = int(calibration.select(pl.col("day").n_unique()).collect().item())
    stats, _ = score_split(
        models, calibration, budgets=[1], top_k=max(budgets) * n_days, n_jobs=n_jobs
    )
    return {name: alert_thresholds(s, budgets) for name, s in stats.items()}


@hydra.main(version_base=None, config_path=str(CONF_DIR), config_name="config")
def main(cfg: DictConfig) -> None:
    block = str(cfg.eval.bootstrap.block)
    if block not in ("account", "campaign"):
        raise ValueError(
            f"eval.bootstrap.block={block!r} is not supported; use 'account' or 'campaign'. "
            "Events within a campaign are strongly dependent, and resampling them "
            "independently would understate every confidence interval in the report."
        )

    processed_dir = Path(cfg.paths.processed_dir) / "features"
    version = feature_store_version(cfg)
    version_dir = processed_dir / version

    # Scanned, not read: each step pulls only what it needs (a sampled fit, a day of scoring).
    train, val, test = (
        pl.scan_parquet(version_dir / name / "*.parquet") if (version_dir / name).exists() else None
        for name in ("train", "val", "test")
    )
    if train is None or test is None:
        raise FileNotFoundError(
            f"No train or test day files under {version_dir}; run build_features."
        )
    # On the written partitions: every timestamp of one precedes every timestamp of the next.
    verify_temporal_order(train, val, test)

    tracker = open_tracker(str(cfg.mlflow.tracking_uri), str(cfg.mlflow.experiment_name))
    report_roc_auc = bool(cfg.eval.roc_auc.report)
    if report_roc_auc and bool(cfg.eval.roc_auc.warn):
        logger.warning("%s", str(cfg.eval.roc_auc.warning_message).strip() or ROC_AUC_WARNING)

    # A machine-specific affordability call, not a methodological default.
    exclude_models = {
        name.strip()
        for name in os.environ.get("AUTHBENCH_EXCLUDE_MODELS", "").split(",")
        if name.strip()
    }
    if exclude_models:
        logger.warning(
            "Excluding from this run (AUTHBENCH_EXCLUDE_MODELS): %s", sorted(exclude_models)
        )
    users = campaign_users(
        test.filter(pl.col("is_malicious"))
        .select("campaign_id", "src_user", "is_malicious")
        .collect()
    )
    regimes = [str(r) for r in cfg.split.get("regimes", [R1])]
    for index, regime in enumerate(regimes):
        # The first regime is reported and keeps DVC's paths; the others are written beside it.
        suffix = Path() if index == 0 else Path(regime)
        logger.info("Regime %s", regime)
        evaluate_regime(
            cfg,
            regime,
            regime_train(train, regime),
            val,
            test,
            users,
            # Temporal models observe all events up to the scored one, whatever they trained on.
            timeline=[f for f in (train, val, test) if f is not None],
            tables_dir=Path(cfg.paths.tables_dir) / suffix,
            figures_dir=Path(cfg.paths.figures_dir) / suffix,
            metrics_path=Path(cfg.paths.reports_dir) / suffix / "metrics_summary.json",
            block_of=dict(users.iter_rows()) if block == "account" else None,
            exclude_models=exclude_models,
            tracker=tracker,
            version=version,
            # The fit variance of the reported regime only: each seed refits and rescores.
            fit_variance_seeds=(
                [int(x) for x in cfg.eval.get("fit_variance", {}).get("seeds", [])]
                if index == 0
                else None
            ),
        )


def evaluate_regime(
    cfg: DictConfig,
    regime: str,
    train: pl.LazyFrame,
    val: pl.LazyFrame | None,
    test: pl.LazyFrame,
    users: pl.DataFrame,
    *,
    tables_dir: Path,
    figures_dir: Path,
    metrics_path: Path,
    block_of: dict[int, str] | None,
    exclude_models: set[str],
    tracker: Any,
    version: str,
    fit_variance_seeds: list[int] | None = None,
    timeline: list[pl.LazyFrame] | None = None,
) -> None:
    """Fit a fresh catalog on `train`, score `test` by day, and write every table and the figure."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    budgets = list(cfg.eval.budgets)
    # Read before any fit or score: which test events Euler sees through its unseen node.
    (tables_dir / "unseen_computers.json").write_text(
        json.dumps(unseen_computers(train, test), indent=2)
    )
    models = build_model_catalog(
        fit_sample_size=int(cfg.runtime.fit_sample_size) or None,
        exclude=exclude_models,
        deep_models=bool(cfg.runtime.get("deep_models", False)),
        euler=bool(cfg.runtime.get("euler", False)),
        # Per split and regime: protocols may run side by side on one machine.
        cache_dir=str(Path(cfg.paths.processed_dir) / "euler" / str(cfg.split.name) / regime),
    )
    tuning_cfg = cfg.eval.get("tuning", {})
    models, tuning = fit_models(
        models,
        train,
        val,
        n_configs=int(tuning_cfg.get("n_configs", 20)),
        seed=int(tuning_cfg.get("seed", 42)),
        n_jobs=int(cfg.runtime.get("scoring_jobs", 1)),
    )
    (tables_dir / "tuning.json").write_text(json.dumps([r.to_dict() for r in tuning], indent=2))
    for model in models:
        prepare = getattr(model, "prepare", None)
        if prepare is not None:
            prepare(timeline or [train, test])
    n_jobs = int(cfg.runtime.get("scoring_jobs", 1))
    rolling_cfg = cfg.eval.get("rolling", {})
    policies = [
        RollingPolicy(int(k), int(w), float(g))
        for k in budgets
        for w in rolling_cfg.get("windows_days", [])
        for g in rolling_cfg.get("gammas", [0.0])
    ]
    thresholds = calibrate_alert_thresholds(
        models, val if val is not None else train, budgets, n_jobs=n_jobs
    )
    statistics, skipped = score_split(
        models,
        test,
        budgets=budgets,
        top_k=max(budgets),
        alert_thresholds=thresholds,
        cluster_column="src_user",
        with_units=True,
        n_jobs=n_jobs,
        rolling=policies,
        # The partition just before test, unfiltered: an operator's recent history.
        warmup=timeline[-2] if timeline and len(timeline) >= 2 else None,
    )
    if policies:
        (tables_dir / "rolling_thresholds.json").write_text(
            json.dumps({name: s.rolling_alerts for name, s in statistics.items()}, indent=2)
        )
    if fit_variance_seeds:
        variance = fit_variance(
            models,
            train,
            test,
            seeds=fit_variance_seeds,
            budgets=budgets,
            n_jobs=n_jobs,
            timeline=timeline,
        )
        (tables_dir / "fit_variance.json").write_text(json.dumps(variance, indent=2))
    model_names = list(statistics)
    if skipped:
        logger.error(
            "%d of %d models were not evaluated: %s",
            len(skipped),
            len(models),
            "; ".join(f"{k} ({v})" for k, v in skipped.items()),
        )
    bootstrap = paired_campaign_bootstrap(
        statistics,
        n_resamples=int(cfg.eval.bootstrap.n_resamples),
        confidence=float(cfg.eval.bootstrap.confidence),
        seed=int(cfg.eval.bootstrap.seed),
        block_of=block_of,
    )
    variants = OmegaConf.to_container(cfg.eval.bootstrap.get("sensitivity", []), resolve=True)
    if variants:
        assert isinstance(variants, list)
        sensitivity = bootstrap_sensitivity(
            statistics,
            bootstrap,
            [dict(v) for v in variants],
            alpha=float(cfg.eval.pairwise_test.alpha),
            n_resamples=int(cfg.eval.bootstrap.n_resamples),
            confidence=float(cfg.eval.bootstrap.confidence),
            seed=int(cfg.eval.bootstrap.seed),
            block_of=block_of,
        )
        (tables_dir / "bootstrap_sensitivity.json").write_text(json.dumps(sensitivity, indent=2))

    by_user = cluster_bootstrap(
        statistics,
        n_resamples=int(cfg.eval.bootstrap.n_resamples),
        confidence=float(cfg.eval.bootstrap.confidence),
        seed=int(cfg.eval.bootstrap.seed),
    )
    (tables_dir / "bootstrap_user_clusters.json").write_text(
        json.dumps(
            cluster_bootstrap_record(by_user, alpha=float(cfg.eval.pairwise_test.alpha)), indent=2
        )
    )

    summary_rows = []
    curves = []
    for name in model_names:
        evaluation = evaluate_model(
            statistics[name],
            budgets=budgets,
            fpr_targets=list(cfg.eval.fpr_targets),
            report_roc_auc=bool(cfg.eval.roc_auc.report),
            # The caveat is logged once, from the config's text, not per model.
            warn_roc_auc=False,
            auc_pr_ci=bootstrap.ci(name),
        )
        curves.append(evaluation.curve)
        summary_rows.append({"regime": regime, **evaluation.to_dict()})

        with tracker.run(f"{regime}/{name}"):
            tracker.log_param("feature_store_version", version)
            tracker.log_param("seed", cfg.seed)
            tracker.log_param("regime", regime)
            tracker.log_metric("auc_pr", evaluation.auc_pr)
            assert evaluation.auc_pr_ci is not None
            tracker.log_metric("auc_pr_ci_low", evaluation.auc_pr_ci.ci_low)
            tracker.log_metric("auc_pr_ci_high", evaluation.auc_pr_ci.ci_high)
            if evaluation.roc_auc is not None:
                tracker.log_metric("roc_auc", evaluation.roc_auc)
            for k, recall in zip(
                evaluation.curve.budgets, evaluation.curve.campaign_recall, strict=True
            ):
                tracker.log_metric(f"campaign_recall_at_{k}", recall)
            for ttd in evaluation.time_to_detection:
                tracker.log_metric(
                    f"campaigns_never_detected_at_{ttd.budget}", ttd.n_never_detected
                )
                if ttd.median_delay_seconds is not None:
                    tracker.log_metric(
                        f"median_ttd_seconds_at_{ttd.budget}", ttd.median_delay_seconds
                    )

        logger.info(
            "%s %s: AUC-PR=%.4f [%.4f, %.4f]",
            regime,
            name,
            evaluation.auc_pr,
            evaluation.auc_pr_ci.ci_low,
            evaluation.auc_pr_ci.ci_high,
        )

    # Beside reports/tables/, not inside: DVC rejects a metric nested in a tracked output directory.
    metrics_path.write_text(json.dumps(summary_rows, indent=2))

    comparisons = pairwise_comparisons(
        bootstrap,
        method=str(cfg.eval.pairwise_test.method),
        alpha=float(cfg.eval.pairwise_test.alpha),
    )
    # Published, not only logged: readers must see which competitors are missing and why.
    excluded = {
        name: "excluded before fitting (AUTHBENCH_EXCLUDE_MODELS)"
        for name in sorted(exclude_models)
    }
    (tables_dir / "skipped_models.json").write_text(json.dumps({**excluded, **skipped}, indent=2))
    (tables_dir / "pairwise_comparisons.json").write_text(
        json.dumps([c.to_dict() for c in comparisons], indent=2)
    )
    logger.info(
        "%s: %d/%d pairwise AUC-PR differences significant at alpha=%s after %s correction.",
        regime,
        sum(1 for c in comparisons if c.significant),
        len(comparisons),
        cfg.eval.pairwise_test.alpha,
        cfg.eval.pairwise_test.correction,
    )

    (tables_dir / "staffing.json").write_text(json.dumps(staffing_table(budgets), indent=2))
    ledger_cfg = cfg.eval.ledger
    write_ledger_outputs(
        statistics,
        users,
        tables_dir,
        k_max=int(ledger_cfg.k_max),
        n_resamples=int(ledger_cfg.n_resamples),
        n_simulations=int(ledger_cfg.n_simulations),
        confidence=float(ledger_cfg.confidence),
        seed=int(ledger_cfg.seed),
        gaps_hours=[float(g) for g in ledger_cfg.get("campaign_gap_hours", [])],
        budgets=budgets,
    )

    reference = statistics[model_names[0]]
    n_campaigns = reference.positives["campaign_id"].n_unique()
    figure_path = plot_campaign_recall_vs_budget(
        curves,
        figures_dir / CAMPAIGN_RECALL_FIGURE,
        subtitle=(
            f"{cfg.dataset.name} test split, {regime}: {n_campaigns} campaigns, "
            f"{reference.n_events:,} events."
        ),
    )
    logger.info("Wrote headline figure to %s", figure_path)


if __name__ == "__main__":
    main()
