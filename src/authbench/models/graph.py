"""M5: graph-based anomaly scores (`authbench[graph]` extra).

M5a: Isolation Forest on the user's node2vec embedding from the trailing-window graph (RQ3).
M5b (GNN link prediction) is optional and not implemented.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from authbench.models.base import BaseAnomalyScorer


class Node2VecIsolationForestScorer(BaseAnomalyScorer):
    """M5a: Isolation Forest on the acting user's node2vec embedding in the day's trailing graph."""

    name = "M5a_node2vec_iforest"
    requires_labels = False
    scores_row_locally = True

    def __init__(self, embedding_col: str = "graph_user_embedding", seed: int = 42) -> None:
        self.embedding_col = embedding_col
        self.seed = seed
        self._model: object | None = None

    def _matrix(self, data: pl.LazyFrame) -> np.ndarray:
        embeddings = data.select(self.embedding_col).collect()[self.embedding_col].to_list()
        return np.array(embeddings, dtype=np.float64)

    def fit(self, train: pl.LazyFrame) -> None:
        from pyod.models.iforest import IForest

        self._model = IForest(random_state=self.seed)
        self._model.fit(self._matrix(train))  # type: ignore[union-attr]

    def score(self, data: pl.LazyFrame) -> pl.Series:
        assert self._model is not None
        raw_scores = self._model.decision_function(self._matrix(data))  # type: ignore[attr-defined]
        return pl.Series(self.name, raw_scores)


class GNNLinkPredictionScorer(BaseAnomalyScorer):
    """M5b: GNN link prediction (optional); not implemented, so never reported as measured."""

    name = "M5b_gnn_link_prediction"
    requires_labels = False

    def fit(self, train: pl.LazyFrame) -> None:
        raise NotImplementedError(
            "M5b (GNN link prediction) is not implemented; it is an optional model. "
            "Implement it with PyTorch Geometric."
        )

    def score(self, data: pl.LazyFrame) -> pl.Series:
        raise NotImplementedError("See fit().")
