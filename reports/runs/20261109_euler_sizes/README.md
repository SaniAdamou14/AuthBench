# The authors' Euler code with hidden and embedding sizes 64 and 32 (9 November 2026)

An exploratory run, outside the analysis plan of report v3 and before it was written. It is reported
in section 9 of the report as exploratory; no decision rule applies to it.

- **Why.** On 23 October 2026 the first author of Euler indicated that the published row probably
  used hidden and embedding sizes of 64 and 32 with a learning rate of 0.01 (report, section 9).
- **Code.** `iHeartGraph/Euler` at commit `b6ab8fd` (`commit.txt`), edited only where its README asks
  for paths, as in the October run (`../20261022T102638Z/euler_original/`); CPython 3.10.22 with
  torch 1.13.1 (CPU), PyG 2.2.0 and the versions of its `requirements.txt`, installed with `uv pip`.
- **Command.** `run.py -H 64 -z 32 --lr 0.01`, otherwise the defaults of the run script: GCN encoder,
  GRU, predictor mode, 4 workers, 5 repetitions, patience 5 (not the paper's 10). The first line of
  `results.txt` is the argument namespace the code printed.
- **Machine.** A rented Hetzner CCX43 (16 virtual CPUs, 64 GB), Ubuntu 24.04; run from
  2026-11-09T13:47:29Z to 16:22:12Z, exit code 0.
- **Data.** The LANL authentication and red-team files from the Imperial College mirror, preprocessed
  by the authors' released scripts. The SHA-256 of the raw files were compared by hand with the
  October run's (`../20261022T102638Z/raw_sha256.txt`) and found identical; that comparison is not
  recorded in a file of this run.
- **Not included.** The run logs, which hold paths of the rented machine; they add nothing to
  `results.txt`.

The code scored 514 anomalous edges in every repetition (TP / TPR), as in the October run and C5.
