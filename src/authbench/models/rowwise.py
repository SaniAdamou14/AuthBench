"""Linear algebra whose result for a row depends on that row alone, to the last bit.

BLAS kernels pick their summation order from the matrix shape; summing one column at a time
fixes the order, so scores (and ranks) do not depend on the batch size.
"""

from __future__ import annotations

import numpy as np


def affine(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
    """`x @ weight.T + bias`, each output summed over the inputs in column order."""
    n_rows, n_out = x.shape[0], weight.shape[0]
    out = (
        np.zeros((n_rows, n_out)) if bias is None else np.tile(bias.astype(np.float64), (n_rows, 1))
    )
    weight = weight.astype(np.float64)
    for k in range(x.shape[1]):
        out += x[:, k, None] * weight[None, :, k]
    return out


def row_sum(x: np.ndarray) -> np.ndarray:
    """Sum of each row, added in column order."""
    out = np.zeros(x.shape[0])
    for k in range(x.shape[1]):
        out += x[:, k]
    return out
