"""M2: single-statistic baselines."""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from authbench.models.base import BaseAnomalyScorer, sample_for_fit
from authbench.models.rowwise import affine, row_sum


class PairRarityScorer(BaseAnomalyScorer):
    """M2a: `pair_global_rarity` from F3 (user-destination pair rarity), no fitting."""

    name = "M2a_pair_rarity"
    requires_labels = False
    scores_row_locally = True

    def fit(self, train: pl.LazyFrame) -> None:
        return None

    def score(self, data: pl.LazyFrame) -> pl.Series:
        return data.select(pl.col("pair_global_rarity").alias(self.name)).collect().to_series()


class SourceRarityScorer(BaseAnomalyScorer):
    """M2c: `user_src_rarity`, a continuous "known source pc" rule (Garchery, Granitzer, 2020)."""

    name = "M2c_source_rarity"
    requires_labels = False
    scores_row_locally = True

    def fit(self, train: pl.LazyFrame) -> None:
        return None

    def score(self, data: pl.LazyFrame) -> pl.Series:
        return data.select(pl.col("user_src_rarity").alias(self.name)).collect().to_series()


class PCAReconstructionScorer(BaseAnomalyScorer):
    """M2b: PCA reconstruction error, the linear baseline for the autoencoders."""

    name = "M2b_pca_reconstruction"
    requires_labels = False
    scores_row_locally = True

    def __init__(
        self,
        feature_cols: list[str],
        n_components: float = 0.95,
        seed: int = 42,
        fit_sample_size: int | None = None,
    ) -> None:
        self.feature_cols = feature_cols
        self.n_components = n_components
        self.seed = seed
        self.fit_sample_size = fit_sample_size
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components, random_state=seed)

    def _matrix(self, data: pl.LazyFrame) -> np.ndarray:
        return data.select(self.feature_cols).collect().to_numpy().astype(np.float64)

    def fit(self, train: pl.LazyFrame) -> None:
        # Principal axes are distribution estimates: a fit sample suffices; every event is scored.
        x = self._matrix(sample_for_fit(train, self.fit_sample_size, self.seed))
        x_scaled = self.scaler.fit_transform(x)
        self.pca.fit(x_scaled)

    def score(self, data: pl.LazyFrame) -> pl.Series:
        x_scaled = self.scaler.transform(self._matrix(data))
        # transform then inverse_transform in `rowwise` arithmetic: batch-independent scores.
        components = self.pca.components_
        projected = affine(x_scaled - self.pca.mean_, components)
        reconstructed = affine(projected, components.T, self.pca.mean_)
        error = row_sum((x_scaled - reconstructed) ** 2) / x_scaled.shape[1]
        return pl.Series(self.name, error)
