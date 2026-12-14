"""Do the neural detectors' scores depend on torch's thread count or on its CPU kernels?

Usage (from the repository root, in the project environment):

    python reports/checks/20261210_torch_threads/thread_check.py > output.txt

Part 1 fits the autoencoder (M4a) and the VAE (M4b) with the same seed and the same data
under 1, 2, 6 and 12 intra-op threads and compares the scores bit for bit. Part 2 repeats
the single-thread fit in fresh processes with torch's CPU kernel family forced through the
ATEN_CPU_CAPABILITY environment variable, which torch reads at start-up. A capability the
CPU cannot run is skipped and reported as such.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import polars as pl
import torch

from authbench.models.deep import AutoencoderScorer, VAEScorer

N_COLUMNS = 30
COLUMNS = [f"c{i}" for i in range(N_COLUMNS)]
SETTINGS = ((600, 64), (200_000, 4096))  # (training rows, batch size)
THREADS = (1, 2, 6, 12)
CAPABILITIES = ("default", "avx2", "avx512")


def _data(n: int, seed: int) -> pl.LazyFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, N_COLUMNS))
    x[:, 5:10] = x[:, 0:5] * 2 + rng.normal(size=(n, 5)) * 0.1
    return pl.DataFrame(x, schema=COLUMNS, orient="row").lazy()


def _fit_score(model_class: type, n_train: int, batch: int, threads: int) -> np.ndarray:
    torch.set_num_threads(threads)
    model = model_class(
        COLUMNS, epochs=6, batch_size=batch, learning_rate=1e-2, fit_sample_size=n_train
    )
    model.fit(_data(n_train, 0))
    return np.asarray(model.score(_data(5000, 1)).to_numpy())


def _same_order(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.array_equal(np.argsort(a, kind="stable"), np.argsort(b, kind="stable")))


def _worker(path: str) -> None:
    scores = {
        (cls.__name__, n): _fit_score(cls, n, batch, 1)
        for cls in (AutoencoderScorer, VAEScorer)
        for n, batch in SETTINGS
    }
    with open(path, "wb") as handle:
        pickle.dump(scores, handle)


def main() -> None:
    print(f"torch {torch.__version__}, default intra-op threads {torch.get_num_threads()}")
    print(f"CPU kernel family in use: {torch.backends.cpu.get_cpu_capability()}")
    print("\nPart 1: thread count (same process, same seed, scores compared bit for bit)")
    for cls in (AutoencoderScorer, VAEScorer):
        for n, batch in SETTINGS:
            start = time.time()
            reference = _fit_score(cls, n, batch, 1)
            again = _fit_score(cls, n, batch, 1)
            line = f"{cls.__name__} rows={n}: 1 thread twice identical={np.array_equal(reference, again)}"
            for threads in THREADS[1:]:
                other = _fit_score(cls, n, batch, threads)
                line += (
                    f"; {threads} threads identical={np.array_equal(reference, other)}"
                    f" (max abs diff {np.abs(reference - other).max():.2e})"
                )
            print(f"{line} [{time.time() - start:.0f}s]")

    print("\nPart 2: CPU kernel family (fresh processes, 1 thread)")
    runs: dict[str, dict[tuple[str, int], np.ndarray]] = {}
    with tempfile.TemporaryDirectory() as folder:
        for capability in CAPABILITIES:
            path = os.path.join(folder, f"{capability}.pkl")
            env = dict(os.environ, ATEN_CPU_CAPABILITY=capability)
            done = subprocess.run(
                [sys.executable, __file__, "--worker", path], env=env, capture_output=True
            )
            if done.returncode != 0 or not os.path.exists(path):
                print(f"{capability}: could not run on this CPU (exit code {done.returncode})")
                continue
            with open(path, "rb") as handle:
                runs[capability] = pickle.load(handle)
    base = runs["default"]
    for capability, scores in runs.items():
        for key, values in scores.items():
            print(
                f"{capability} vs default, {key[0]} rows={key[1]}: "
                f"identical={np.array_equal(base[key], values)}, "
                f"max abs diff {np.abs(base[key] - values).max():.2e}, "
                f"same ranking={_same_order(base[key], values)}"
            )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker(sys.argv[2])
    else:
        main()
