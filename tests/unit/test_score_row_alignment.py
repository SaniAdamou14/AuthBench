"""Every catalog model's score belongs to the row it was computed from, in any input order.

Callers attach scores by position, while several models compute on re-sorted frames joined back.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from tests.unit.test_row_locality import _featurized

from authbench.cli import demo_model_catalog
from authbench.models.base import BaseAnomalyScorer
from authbench.models.floors import RandomScorer
from authbench.pipeline.train_eval import build_model_catalog


def _scores_by_event(model: object, frame: pl.DataFrame) -> dict[int, float]:
    scores = model.score(frame.lazy())  # type: ignore[attr-defined]
    assert len(scores) == frame.height, (
        f"{model.name} returned {len(scores)} scores for {frame.height} rows"
    )  # type: ignore[attr-defined]
    return dict(zip(frame["event_id"].to_list(), scores.to_list(), strict=True))


def _catalog() -> list[object]:
    """Every model either entry point runs, de-duplicated by name."""
    seen: dict[str, object] = {}
    for model in [*build_model_catalog(fit_sample_size=None), *demo_model_catalog()]:
        seen.setdefault(model.name, model)  # type: ignore[attr-defined]
    return list(seen.values())


@pytest.mark.parametrize(
    ("catalog_name", "catalog"),
    [
        ("train_eval.build_model_catalog", build_model_catalog(fit_sample_size=None)),
        ("cli.demo_model_catalog", demo_model_catalog()),
    ],
    ids=["train_eval", "demo"],
)
def test_model_names_are_unique_within_a_catalog(catalog_name: str, catalog: list[object]) -> None:
    """Model names are unique per catalog (`with_columns` would replace a duplicate's scores)."""
    names = [model.name for model in catalog]  # type: ignore[attr-defined]
    duplicates = {name for name in names if names.count(name) > 1}

    assert not duplicates, f"{catalog_name} has duplicate model names: {duplicates}"


@pytest.mark.parametrize("model", _catalog(), ids=lambda m: str(m.name))
def test_every_catalog_model_satisfies_the_scorer_contract(model: object) -> None:
    """Every catalog model meets the `AnomalyScorer` protocol, checked structurally."""
    assert isinstance(getattr(model, "name", None), str) and model.name, (  # type: ignore[attr-defined]
        "a model needs a name: it is the key its scores are stored under"
    )
    assert isinstance(getattr(model, "requires_labels", None), bool)
    assert isinstance(getattr(model, "scores_row_locally", None), bool)
    assert callable(getattr(model, "fit", None))
    assert callable(getattr(model, "score", None))


@pytest.mark.parametrize("model", _catalog(), ids=lambda m: str(m.name))
def test_every_score_follows_its_own_row_through_a_shuffle(model: object) -> None:
    frame = _featurized()
    model.fit(frame.lazy())  # type: ignore[attr-defined]

    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=19)
    assert shuffled["event_id"].to_list() != frame["event_id"].to_list(), "the shuffle did nothing"

    assert _scores_by_event(model, frame) == _scores_by_event(model, shuffled)


def test_the_random_floor_scores_an_event_not_a_position() -> None:
    """M0a scores by `event_id`, not position: distinct uniform scores that survive a shuffle."""
    frame = _featurized()
    model = RandomScorer()
    shuffled = frame.sample(fraction=1.0, shuffle=True, seed=19)

    assert _scores_by_event(model, frame) == _scores_by_event(model, shuffled)
    scores = model.score(frame.lazy()).to_numpy()
    assert scores.min() >= 0.0 and scores.max() < 1.0
    assert np.unique(scores).size == scores.size
    assert RandomScorer(seed=1).score(frame.lazy()).to_list() != scores.tolist()


@pytest.mark.parametrize("model", _catalog(), ids=lambda m: str(m.name))
def test_scoring_is_repeatable_for_a_fixed_frame(model: object) -> None:
    """Same model, same frame, twice: bit-identical scores."""
    frame = _featurized()
    model.fit(frame.lazy())  # type: ignore[attr-defined]

    first = model.score(frame.lazy()).to_list()  # type: ignore[attr-defined]
    second = model.score(frame.lazy()).to_list()  # type: ignore[attr-defined]

    assert first == second


@pytest.mark.parametrize("model", _catalog(), ids=lambda m: str(m.name))
def test_every_catalog_model_declares_whether_it_is_row_local(model: object) -> None:
    """Each catalog model declares `scores_row_locally` above `BaseAnomalyScorer`'s default.

    A shared intermediate class such as `_PyODScorer` counts; a wrong value gives plausible numbers.
    """
    owners = [
        klass.__name__
        for klass in type(model).__mro__
        if "scores_row_locally" in vars(klass) and klass is not BaseAnomalyScorer
    ]

    assert owners, (
        f"{model.name} falls through to BaseAnomalyScorer's conservative default "  # type: ignore[attr-defined]
        "instead of declaring scores_row_locally. Chunked scoring is a correctness "
        "question, and a default is not an answer to it."
    )
