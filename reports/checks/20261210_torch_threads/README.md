# Torch threads and CPU kernels: do the neural scores move?

Question (from the December 2026 review of the report): is the difference between the
previous version's neural scores and this version's caused by the machines' thread counts
(16 virtual CPUs then, 32 now)?

Run on 10 December 2026, on a laptop with an AMD Ryzen 5 5600U (6 cores, 12 threads, AVX2,
no AVX-512), torch 2.14.1+cpu, with `thread_check.py` in this folder. `output.txt` is its
complete output. It is a local check, not a LANL run: the data are synthetic Gaussian
columns (30 features), the detectors are the project's autoencoder (M4a) and VAE (M4b) with
the same seed and the same data, 6 epochs, one fit per setting.

## Result

- **Thread count has no effect here.** Scores are bit-identical with 1, 2, 6 and 12
  intra-op threads, for 600 and for 200,000 training rows, for both detectors. A test of
  this (`tests/unit/test_deep_models.py`) guards it.
- **The CPU kernel family does.** The same fit with torch's generic kernels and with its
  AVX2 kernels (selected with `ATEN_CPU_CAPABILITY`) gives different scores: the largest
  absolute difference is 1.1e-2 for the autoencoder and 1.2e-1 for the VAE at 200,000 rows,
  and the ranking of the 5,000 scored rows changes in three of the four settings.
- AVX-512 could not be run on this CPU.

## What this does and does not show

- It does not support the thread-count explanation that the report's earlier text gave as
  the likely cause: on this machine and torch build, threads do not move the scores.
- It shows that scores can differ between machines whose CPUs select different kernels.
  It does not show that this is what separated the two LANL runs: the v3 run's machine was
  an AMD EPYC-Milan with 32 CPUs (`reports/runs/20261208T230608Z/machine/machine_extra.txt`),
  and the CPU model of the previous version's run was not recorded, so the cause of the
  difference between the two runs is not established.
- The Euler detector (M5c, graph code) was not checked.
- Linux builds of torch were not checked.
