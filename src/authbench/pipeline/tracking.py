"""Optional experiment tracking: MLflow when it can be opened, a logged no-op otherwise.

Results in `reports/tables/` never depend on MLflow (the `tracking` extra).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class Tracker(Protocol):
    """What `train_eval` needs from an experiment tracker."""

    def run(self, run_name: str) -> contextlib.AbstractContextManager[Any]: ...

    def log_param(self, key: str, value: Any) -> None: ...

    def log_metric(self, key: str, value: float) -> None: ...


class NullTracker:
    """Discards everything. Used when MLflow is not installed."""

    def run(self, run_name: str) -> contextlib.AbstractContextManager[Any]:
        return contextlib.nullcontext()

    def log_param(self, key: str, value: Any) -> None:
        return None

    def log_metric(self, key: str, value: float) -> None:
        return None


class MlflowTracker:
    """Thin adapter over the MLflow fluent API."""

    def __init__(self, tracking_uri: str, experiment_name: str) -> None:
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

    @contextlib.contextmanager
    def run(self, run_name: str) -> Iterator[Any]:
        with self._mlflow.start_run(run_name=run_name) as active:
            yield active

    def log_param(self, key: str, value: Any) -> None:
        self._mlflow.log_param(key, value)

    def log_metric(self, key: str, value: float) -> None:
        self._mlflow.log_metric(key, value)


def open_tracker(tracking_uri: str, experiment_name: str) -> Tracker:
    """An MLflow tracker if one can be opened, else a no-op with the reason logged.

    Every exception is caught, not only `ImportError`: some MLflow versions refuse `file:` stores.
    """
    try:
        tracker = MlflowTracker(tracking_uri, experiment_name)
    except ImportError:
        logger.warning(
            "MLflow is not installed — run metrics will be written to reports/tables/ but "
            "not tracked. Install the extra with `uv pip install -e '.[tracking]'` to enable "
            "tracking at %s.",
            tracking_uri,
        )
        return NullTracker()
    except Exception as exc:  # noqa: BLE001 - tracking must never fail the run
        logger.warning(
            "MLflow could not be opened at %s (%s: %s) — continuing without tracking. "
            "Results are unaffected and still written to reports/tables/.",
            tracking_uri,
            type(exc).__name__,
            exc,
        )
        return NullTracker()
    logger.info("MLflow tracking to %s (experiment %r).", tracking_uri, experiment_name)
    return tracker
