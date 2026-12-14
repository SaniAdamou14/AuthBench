# Run 20261208T230608Z (report v3)

Provenance of the full LANL run behind report v3. Written on 14 December 2026, after the run, from
the files in this folder; the analysis plan is `docs/preregistration_v3.md`, whose section 8 logs
every departure from it (D1 to D16, U1 to U5).

| Item | Value |
|---|---|
| Code | tag `v3.0.1-freeze`, commit `5b92be25476a702435efab24711f219b5f188372` (`machine/authbench_commit.txt`), checked by `machine/serveur_v3_preparer.sh` before any step and by `machine/autopilot.sh` before the full run |
| Command | `scripts/run_lanl.sh`, started by `machine/autopilot.sh` with `REUSE_INTERIM=1 SCORING_JOBS=4` (D13) |
| Start, end | 2026-12-08T23:06:08Z, 2026-12-09T13:26:46Z: 14.34 hours (`run.log`, `run.json`) |
| Machine | rented virtual server, 32 virtual CPUs (AMD EPYC-Milan, AVX2, no AVX-512), 122 GiB of memory, Ubuntu 24.04, Python 3.12.3 for the tools and 3.11 for the run (`machine.txt`, `machine/machine_extra.txt`, `run.log`); deleted after the run |
| Raw data | `auth.txt.gz` and `redteam.txt.gz` from the Imperial College mirror of the LANL data, downloaded 2026-12-08; SHA-256 in `raw_sha256.txt`, identical to those of the October run (D14) |
| Authors' Euler code | `iHeartGraph/Euler` at `b6ab8fdf0adbc7fb1ad1e8968b2dff3ce7245b02` (`machine/euler_original_commit.txt`), path edits only (`machine/euler_original_authors_code_diff.patch`); outputs in `euler_original/lr0.005` and `euler_original/lr0.01` (C5) |
| Rehearsal | run `20261208T170201Z` on two test days, 6.06 hours, used only to fix the number of scoring processes (D12, D13); archived as `20261208T170201Z.tar.gz`, SHA-256 `ce63ff9081ad64402ce9e468ffe93671fbb0032f1969e21ac38c735c53017552` (`machine/console_logs/autopilot.log`), not committed |
| Cost | USD 18.03 for preparation, rehearsal and run, as the provider's console showed it (0% VAT; D12) |

## Notes

**`dirty: 2 changed paths` in `machine.txt`.** The run script counts every line of
`git status --porcelain`, untracked paths included. Which two paths it counted was not recorded;
they are most likely the untracked folders of the rehearsal and of this run, which exist when the
count is taken. The launch script checked that no path outside `reports/runs/` and `data/` was
modified before it started the run, and logged no warning (`machine/console_logs/autopilot.log`).

**Currency in `run.json`.** The run script names its price argument `HOURLY_EUR`, but the price
passed to it, 0.857 an hour, is the provider console's price in US dollars. The fields
`hourly_eur` and `cost_eur` of `run.json`, and the last line of `run.log`, therefore hold dollars
despite their names: USD 12.29 for the full run alone.

**Translated files.** Four files of `machine/` were written in French during the run and committed
as such in `f210ba2`. Their messages and comments were translated into English on 14 December 2026;
nothing else in them changed. SHA-256 of the committed originals:

| File | SHA-256 of the original |
|---|---|
| `machine/serveur_v3_preparer.sh` | `34a0e48b2db949e2f15ec26884903e502348a3f1f5989f7102c090ab6ce1f604` |
| `machine/autopilot.sh` | `677acfe9b2a9b024d2d65f62058749c620c432d1d2dc8a9b7b87f9f4cc48a06e` |
| `machine/console_logs/autopilot.log` | `1559c9610cd8706989b34dfe020ecbdcdc2bc76d15e1369b8c77e370267c21dd` |
| `machine/console_logs/prep.log` | `9421bf681d46f381d90466148397bd1934fc85e5697a226664ddd3abf603b5ef` |

One message of the preparation script told the operator to send its output to Claude, the AI
assistant used for the run's preparation (see the report's AI use disclosure), if the data hashes
differed; they did not.

## Outputs

- `harmonised/`, `temporal/`: metrics, tables (`*/tables/*.json`, `*.csv`) and figures of each
  protocol; `temporal/` holds both regimes.
- `euler_fidelity_*.json`, `euler_fidelity.log`: the fidelity check, seed 42 only (D15).
- `euler_original/`: the authors' Euler code at the paper's patience (C5).
- `*.log`, `memory.log`, `preflight.log`: the run's logs; `machine/console_logs/`: the console of
  the preparation, the rehearsal, the launch script and the full run.

`scripts/paper_assets.py` reads these outputs and regenerates every number, table and figure of the
report; continuous integration fails if one differs from the committed `reports/paper/generated/`.
