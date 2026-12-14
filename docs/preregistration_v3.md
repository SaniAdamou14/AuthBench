# AuthBench v3: analysis plan, filed before the run

**Status.** Draft, filed before any v3 result exists. The commit that adds this file to the public
repository is its timestamp; the run uses the code at the tag named in section 7, created after
this commit. Anything done differently from this plan is reported as a dated deviation (section 8).

**Data already seen.** This is not a blind study. The author has seen the LANL authentication data
(Kent, 2015) and every output of the v2 runs: the run of 22 October 2026 published in report v2
(DOI 10.5281/zenodo.23687498) and the reruns of 9 November 2026. Following Nosek et al. (2018),
the confirmatory part of this plan is therefore restricted to quantities that **no earlier run
has measured** (section 4). Everything v2 already measured is re-estimated in v3 and reported as
**exploratory** (section 5), whatever it shows.

## 1. Questions

1. Can a label-free, causal threshold keep each detector's daily alert volume near the budget an
   analyst can handle, and what campaign recall does it leave? (v2 ranked each day's events after
   the fact; an operator cannot.)
2. Which v2 pairwise verdicts depend on the resampling scheme, and which on the training seed of
   the neural detectors?
3. How much of the harmonised test set involves a computer never seen in training, the case in
   which the v2 reimplementation of Euler (M5c) scored events with an untrained embedding?
4. Does the authors' own Euler code reach the AP published by King and Huang (2022) when run with
   the patience the paper states (10), instead of its code's default (5)?

## 2. Data and protocols (unchanged from v2.2.0)

LANL "Comprehensive, Multi-Source Cyber-Security Events" authentication log and red-team file,
converted and labelled as in v2.2.0. Two protocols, as in v2: `temporal` (`conf/split/temporal.yaml`,
train days 0 to 7, validation 8 to 10, test 11 to 13, regimes R1 and R2) and `harmonised`
(`conf/split/harmonised.yaml`, train hours 0 to 41, test hours 41 to 1392, regime R1, after
Larroche, 2026).
Budgets k = 10, 50, 100 and 500 alerts a day (`conf/eval/default.yaml`). The detectors are the v2
catalog (M0a, M0b, M1, M1u, M2a, M2b, M2c, M3a, M3b as ECOD and HBOS, M4a, M4b, M5c) with the changes
below.

## 3. Code changes since v2.2.0

Each change has a test that failed before it and passes after it, or, for new modules, tests
against hand-computed values.

| Change | Effect on results |
|---|---|
| M5c: the shared node for computers unseen in training is trained by word dropout: each epoch, a training node stands in for it with probability alpha / (count + alpha), alpha = 0.25 (Kiperwasser and Goldberg, 2016, Table 2), in inputs, targets and negative samples | M5c scores change; v2 M5c scored unseen computers with a random, never-trained embedding |
| M5c: the unseen node is typed as a computer (it was typed as a non-computer) | M5c scores change for events touching unseen computers |
| Bootstrap sensitivity variants (section 4, C2) | New table; the reported scheme is unchanged |
| Causal rolling thresholds (section 4, C1) | New table |
| Fit variance extended to M4a, M4b and M5c, seeds 42, 7, 13, 21, 99 | New rows |
| Feature-store key covers the split and the dataset; memory estimate counts the 25 model columns | No result changes (the October run was not affected) |
| Models scored in parallel processes | None: statistics are identical bit for bit to sequential scoring (tested) |
| Comments shortened; AI-simulated reviews grouped and labelled | None (code identical by syntax tree comparison) |

## 4. Confirmatory analyses (first measured in v3)

The primary protocol for C1 to C3 is `harmonised`, regime R1: its test spans 56 days, enough for
seven-day windows. `temporal` (three test days) is reported descriptively only.

**C1. Causal rolling thresholds** (`evaluate/rolling.py`, output `rolling_thresholds.json`).
For each detector, budget k, window W in {1, 7} days and quota rule: each day's threshold is the
score of rank k x W among the previous W days' scores; events at or above it alert, ties
included. Fixed rule: the quota stays k. Adaptive rule (after Gibbs and Candès, 2021): the
quota moves by gamma x (k minus the previous day's alerts), gamma = 0.5, kept within [1, 10 k].
gamma was fixed before any rolling output existed and is not tuned. Whole days before the test
split feed the windows and are not reported; days whose window is not yet full are reported but
left out of the summaries.

- Estimands, on full-window days: median and maximum of daily alerts / k; share of days with more
  than 2k alerts; campaign recall (a campaign is detected when one of its events meets its day's
  threshold).
- Reporting rule, fixed in advance: a detector **keeps the budget** under a policy when the median
  of alerts / k lies in [0.5, 2] and at most 10% of days exceed 2k. Every detector and policy is
  reported, whether it keeps the budget or not.
- The loss due to causality is reported as the difference between this campaign recall and the v2
  per-day top-k campaign recall at the same k, for the same run. No significance test: the test
  red team is one operation, and these differences are descriptive.

**C2. Resampling-scheme sensitivity** (`bootstrap_sensitivity.json`). The reported scheme is v2's:
a paired block bootstrap, blocks by account, 10,000 resamples, seed 42, campaign draws shared by
all detectors, benign draws from one common generator, Holm correction at alpha = 0.05 (Holm,
1979). It is repeated with benign draws from one generator per detector, with benign counts held
fixed, and with as many positive blocks and benign events in every resample as in the split.
Rule: the text calls a pairwise AUC-PR difference significant **only if** it is significant under
the reported scheme and under all three variants; any other significant pair is labelled
"scheme-sensitive". The v2 sentence calling the comparisons "conservative" (report v2, section on statistical
uncertainty) is withdrawn: sharing a seed couples benign draws without pairing benign events, and
no direction of the resulting bias has been shown.

**C3. Seed sensitivity of the neural detectors** (`fit_variance.json`). M4a, M4b and M5c are
refitted with the five seeds above, their configuration fixed. Rule: a pairwise ordering between
two seeded detectors is called **seed-robust** when the lowest AUC-PR over one detector's five
seeds exceeds the highest over the other's; otherwise the ordering is reported as seed-dependent,
whatever the bootstrap says.

**C4. Unseen computers.** The share of test events, and of red-team events, whose source or
destination computer never appears in the training window, per protocol. Computed from the feature
store by a script added before the code freeze, without reading any score.

**C5. The authors' Euler code at the paper's patience** (`scripts/euler_original.sh`). The
authors' code (iHeartGraph/Euler at commit b6ab8fd, only the paths its README asks for edited),
GCN encoder, GRU, predictor mode, five repetitions, patience 10, at learning rates 0.005 (their
code's default) and 0.01 (M5c's, from the paper's grid). Rule: the published AP (0.0155, table VI)
is called **reproduced** at a learning rate when it lies within the mean plus or minus two standard
deviations of the five repetitions; otherwise not reproduced. The October run (patience 5) gave
0.0058 plus or minus 0.0018.

## 5. Exploratory analyses

Everything v2 reported, re-estimated on the v3 run: AUC-PR with BCa intervals, campaign recall by
budget with the tie bracket, budget for first detection, user-cluster bootstrap, ledgers, staffing,
the fidelity check of M5c against the authors' setting, and R2. These are not confirmatory: the
author chose the v3 changes after seeing their v2 values. A power analysis (how many independent
campaigns would separate two detectors at a given budget) is computed from the published v2
outputs, without new data, and is exploratory.

## 6. What will not be done

No hyperparameter is tuned on test data. No detector, budget, window, seed or threshold is added
or removed after the run. No result is dropped because it is unfavourable. M5c's dropout (0.1) is
kept for comparability with v2, although the authors' code uses 0.25 and DropEdge 0.8; C5 runs
their code as it is.

## 7. Run, budget and failure policy

- Code freeze: tag `v3.0.0-freeze` on the commit that follows this plan; the run checks out that
  tag. The tag's commit and the machine are recorded in the run folder, as in v2.
- Machine: Hetzner, cost ceiling 25 USD for the whole rental. A rehearsal of about 20 minutes on
  two test days (`REHEARSAL=1`) measures time and memory first; its outputs are archived and used
  only to choose the number of scoring processes, which does not change any result (section 3).
- If the estimated cost exceeds the ceiling, steps are dropped in this order, and reported as
  dropped: C5 at learning rate 0.01, then C5 at 0.005, then the `temporal` protocol's R2 regime.
- A step that fails for a technical reason (memory, crash) is fixed and rerun; the failure, the fix
  and the rerun are all reported. A partial run is never mixed with a complete one.

## 8. Deviations

Any departure from this plan, including a corrected bug, is listed here with its date and reason
before the v3 report is written, and repeated in the report.

- 2 December 2026, before the code freeze: C4 is computed by `train_eval` for each protocol and
  regime (`unseen_computers.json`, module `evaluate/unseen.py`), not by a separate script. The
  quantity is the one defined in C4; training nodes are those of the regime's training events,
  the ones M5c is fitted on. No score is read.
- 3 December 2026, before the code freeze: tuning candidates are scored in parallel processes;
  the chosen candidates and their validation AUC-PR are identical to sequential scoring (tested).
- 3 December 2026, before the code freeze: the fidelity check's `ntlm` and `all` configurations
  now use M5c's word-dropout rate (alpha 0.25, read from `conf/model/euler.yaml`); they used the
  class default (0), that is, the v2 behaviour, so they would not have checked M5c as configured.
  The configurations with a vocabulary keep 0: every node has its own identifier there.
- 3 December 2026: the power analysis of section 5 is computed (`scripts/power_analysis.py`,
  `reports/power/`) from the October 2026 ledgers; exploratory, as planned.
- 3 December 2026: section 7 said the rehearsal takes about 20 minutes. From the October step
  times (conversion 12 min, feature stores 24 and 30 min), it takes about one hour; the full run
  then reuses its conversion (`REUSE_INTERIM=1`). Nothing else changes.
- 2 December 2026, after the code freeze (tag `v3.0.0-freeze`, commit `9283b27`): the four
  entries above dated 3 December 2026 were written on 2 December 2026, as their commits show
  (`2c6429a`, `2e8bcda`, `53abf5d`, `9283b27`). Only the date was wrong; they are left as written.
  This correction changes no code; the run starts from the tag.
- 3 December 2026, after the code freeze: the exploratory power analysis of section 5 also
  reports the mid-p McNemar test beside the exact conditional one, which Fagerland, Lydersen and
  Laake (2013) found highly conservative (`evaluate/power.py`, `reports/power/`, columns ending in
  `_mid_p`; the exact columns are unchanged). With mid-p, 10 to 30% fewer campaigns are needed and
  more pairs reach p <= 0.05 without correction (7 against 6 on `harmonised`, 8 against 0 on
  `temporal`); none does after the Bonferroni correction, on either protocol, with either test.
  Section 5 fixed no test, and the run does not use this module.
- 3 December 2026, after the code freeze, before the run: two differences between C1 as planned
  and the frozen code (`v3.0.0-freeze`) were found while writing the methods, and corrected, each
  with tests that fail on the frozen code. (1) C1 lists campaign recall among the estimands on
  full-window days, but the code counted campaigns detected on any reported day. `campaign_recall`
  is now the planned estimand: the campaigns with an event on a full-window day, detected when one
  of those events meets its day's threshold. The recall over every reported day is kept beside it
  (`campaign_recall_all_days`), with the campaign identifiers of both, so that the per-day top-k
  recall it is compared with can be computed on the same campaigns from the run's ledger. (2) The
  adaptive rule treated the first warm-up day, which has no earlier score and so no threshold, as a
  day with no alert, and started the quota at 1.5 k instead of k; a day without a threshold now
  leaves the quota unchanged. Neither change touches the fixed rule's thresholds or alerts, nor any
  other analysis. The run uses the tag `v3.0.1-freeze`, on the commit that makes these changes;
  `v3.0.0-freeze` stays where it is.
- 3 December 2026, wording: section 4 says the `harmonised` test spans 56 days. It spans 57
  calendar days, days 1 to 57 (hours 41 to 1391), of which the first is partial (hours 41 to 47).
  Days before day 1 that feed the windows are day 0 only. Nothing else changes.
- 3 December 2026, precision on the entry above: `v3.0.1-freeze` is on commit `5b92be2`, which
  follows the commit that makes the two changes (`7564461`) with a comment-only edit of
  `conf/eval/default.yaml`; continuous integration passed on `5b92be2`.

- 9 December 2026, after the run (tag `v3.0.1-freeze`, commit `5b92be2`, run `20261208T230608Z`):
  section 3 lists M5c as the only model whose scores change, and the neural code is unchanged
  (the syntax trees of `models/deep.py` and `models/torch_base.py` are identical to those of the
  October commit `bd833eb`, docstrings aside). The v3 AUC-PR of M4a and M4b nevertheless differs from
  the October run on `harmonised` (M4a 3.94e-5 to 1.72e-5; M4b 5.53e-5 to 8.33e-5) and on
  `temporal` (M4a 2.17e-3 to 2.09e-3; M4b 7.80e-4 to 1.01e-3), while the ten other detectors, the
  classical seeded ones included, give the same AUC-PR and campaign recall to the last digit in
  all three regimes. The October run used 16 vCPU and this one 32. The likely cause, not tested, is
  that neural training is not bit-reproducible across machines. The tables therefore show the v3
  values; the October values of M4a and M4b are one draw of that variation, and the report says so.
  Of the six October values (M4a, M4b and M5c, on the two protocols), four lie inside the range of
  the five v3 seeds and two lie outside it (M4a on `harmonised` above, M5c on `temporal` below).
  No analysis of section 4 is changed.
- 9 December 2026, after the run: the rehearsal took 6.06 h and the full run 14.34 h (`run.json`),
  not the 20 minutes of section 7 or the one hour of the 3 December entry above: fitting and
  re-fitting the neural detectors on 133 million training rows of `temporal` dominates. No step
  was dropped; the rental cost is added here once the invoice is read.

### Deviations table (9 December 2026, after the run)

The dated entries above are left as written. Following Willroth and Atherton (2024), this table
gives each of them a type, a reason, the moment it arose and its effect on how the results should
be read; the report repeats it. Sections 1 to 7 are unchanged since the tag `v3.0.1-freeze`: the
only changes to this file since then are additions to this section. Moments: (a) before the code
freeze; (b) after the freeze, before the run; (c) after the run, with its results known. No moment
is blind to the data: the LANL data and the v2 outputs were seen before this plan was written (see
the header).

**D1. C4 computed by the evaluation step** (entry of 2 December). Plan, section 4, C4: "Computed
from the feature store by a script added before the code freeze, without reading any score."
Type: implementation of an analysis. Reason: the training nodes are taken from each regime's
training events, the vocabulary M5c is fitted on, and the file is written before any model is
fitted (commit `2abdba8`). Moment: (a).
Effect on the reading: none on the quantity, whose definition is unchanged and which reads no
score; it is now also reported for each regime of `temporal`.

**D2. Tuning candidates scored in parallel** (entry dated 3 December, written 2 December). Plan,
section 3, lists parallel scoring of the models, not of the tuning candidates. Type:
implementation. Reason: run time (scoring the candidates one after another took about 1 h 45 per
regime of `temporal` in October, commit `2c6429a`). Moment: (a). Effect: none; a test checks that
one and two processes choose the same candidates with the same validation AUC-PR.

**D3. Fidelity check with M5c's word-dropout rate** (entry dated 3 December, written 2 December).
Plan, section 5: "the fidelity check of M5c against the authors' setting". Type: configuration of
an exploratory analysis. Reason: error in the code; with the class default (0) the `ntlm` and `all`
configurations would not have checked M5c as configured. Moment: (a). Effect: exploratory only;
these two configurations are not comparable with the v2 rows of the same name, which had no word
dropout. No confirmatory analysis uses the check.

**D4. Power analysis computed** (entry dated 3 December, written 2 December). Not a deviation:
section 5 plans it from the published v2 outputs, which are the October ledgers. Recorded for
completeness.

**D5. Rehearsal estimated at one hour, not 20 minutes** (entry dated 3 December, written
2 December). Plan, section 7: "A rehearsal of about 20 minutes". Type: run procedure (estimate).
Reason: error in the plan's estimate. Moment: (a). Effect: none on any result. The actual duration
is in D11.

**D6. Wrong dates on four entries** (entry of 2 December, after the freeze). Type: error in this
log. Reason: typing error. Moment: (b). Effect: none; the commits give the true dates.

**D7. Mid-p McNemar test added to the power analysis** (entry of 3 December). Plan, section 5,
fixes no test. Type: addition to an exploratory analysis. Reason: new knowledge (Fagerland et al.,
2013). Moment: (b), and after the exact-test results of the same analysis were known, so the
addition depends on the data. Effect: limited; the exact columns are unchanged and reported beside
the mid-p ones, no pair passes the Bonferroni correction with either test, and the run does not use
the module.

**D8. Two corrections to C1 and a new freeze tag** (entry of 3 December). Plan, section 4, C1:
campaign recall is an estimand "on full-window days"; the adaptive quota "moves by gamma x (k
minus the previous day's alerts)"; section 7: "tag `v3.0.0-freeze` [...] the run checks out that
tag". Type: computation of a confirmatory estimand. Reason: the frozen code did not do what the
plan says (recall counted on every reported day; the first warm-up day counted as a day without
alerts, so the quota started at 1.5 k). Moment: (b), before any C1 output of the LANL data existed.
Effect: the run computes C1 as planned, from tag `v3.0.1-freeze`. The recall over every reported
day is kept beside it (`campaign_recall_all_days`): of the 208 detector and policy cells, it
differs from the planned estimand in 39 on `harmonised` (by at most 0.0185) and in 104 on
`temporal` (by at most 0.231). The fixed rule's thresholds and alerts are not affected.

**D9. Length of the `harmonised` test** (entry of 3 December). Plan, section 4: "its test spans 56
days". Type: wording. Reason: error in the plan. Moment: (b). Effect: none; the code used the 57
days of the split.

**D10. Commit of the tag** (entry of 3 December). Not a deviation: it names the commit of
`v3.0.1-freeze` (`5b92be2`). Recorded for completeness.

**D11. M4a and M4b differ from the October run** (entry of 9 December). Plan, section 3: M5c's
rows are the only ones whose effect on results is a change of scores. Type: an expectation of the
plan did not hold. Reason: not tested; the likely cause is that neural training is not
bit-reproducible across machines (16 vCPU in October, 32 here). Moment: (c). Effect: (1) none on
C1 to C5, which are computed within this run and do not use the October values. (2) The v2 to v3
change of M5c mixes the planned change (word dropout) with the variation that also moved M4a and
M4b: on `harmonised` the October value of M5c (7.19e-4) lies inside the range of its five v3 seeds
(1.45e-4 to 3.23e-3), so this run does not show that the change moved M5c's AUC-PR; on `temporal` it
lies below (8.12e-4, against 8.94e-4 to 1.27e-3). (3) C3 measures the variation due to the seed on
one machine, not between machines. (4) The ten other detectors give the same values as in October
to the last digit, so their comparison with v2 is exact.

**D12. Durations** (entry of 9 December). Plan, section 7, and D5. Type: run procedure. Reason:
the rehearsal (6.06 h) and the full run (14.34 h) took longer than estimated. Moment: (c). Effect:
none; no step was dropped. The rental cost is added here once the invoice is read.
Added 9 December 2026: the provider's console shows USD 18.03 for the month's usage of the project
(preparation, rehearsal and run; 0% VAT), within the ceiling of USD 25 of section 7. The run's own
estimate (EUR 12.29 in `run.json`) covers the full run only. The server has been deleted.

**D13. Number of scoring processes fixed before the rehearsal ended.** Plan, section 7: the
rehearsal's outputs "are archived and used only to choose the number of scoring processes". The
launch script (`machine/autopilot.sh` in the run folder) was written before the rehearsal ended
and fixed 4 processes, the number the rehearsal used; it started the full run once the rehearsal
had produced `run.json`, reported no failed protocol, and the commit was unchanged. Type: run
procedure. Reason: the full run was launched unattended. Moment: (b). Effect: none on any result:
scoring in parallel gives the same statistics bit for bit (section 3). The rehearsal's outputs were
archived (`20261208T170201Z.tar.gz`, SHA-256 `ce63ff90...7552`) and used for nothing else.

**D14. Source of the raw data.** Not a deviation: the raw files were downloaded from the Imperial
College mirror of the LANL data (`run.log` records it), and their SHA-256 hashes, in
`raw_sha256.txt`, are identical to those of the October run. Recorded for completeness.

**D15. Fidelity check on one seed.** Plan, section 5: everything v2 reported is re-estimated,
including "the fidelity check of M5c against the authors' setting". v2 reported each configuration
as a mean and standard deviation over five seeds (42 to 46). Those came from a rerun made after
the October run (`machine/fidelity_rerun.sh` in its folder, `--seeds 42,43,44,45,46`); the frozen
`run_lanl.sh` calls `scripts/euler_fidelity.py` without `--seeds`, so the v3 run checked each
configuration with its default seed, 42, only. Type: execution of an exploratory analysis. Reason:
the October rerun step was not carried into the run script. Moment: (c), found while generating
the report's numbers. Effect: exploratory only; the v3 fidelity values have no spread and are one
draw, to be compared with v2's five-seed means as such; for `ntlm` and `all` the configuration
also changed (D3). No confirmatory analysis uses the check.

**D16. Days that fill the C1 windows in `temporal`** (entry of 14 December 2026). Plan, section 4,
C1: "Whole days before the test split feed the windows". The frozen code feeds them from the
partition just before the test only (`warmup=timeline[-2]` in `train_eval.py`): day 0 in
`harmonised`, but in `temporal` the three validation days, not the training days before them. Type:
execution of a confirmatory analysis. Reason: the code passes one partition as warm-up; the gap
between it and the plan's wording was not noticed before the freeze. Moment: (a), in the frozen
code; found on 14 December 2026 in a review after the run. Effect: none on `harmonised`, the
primary protocol. In `temporal`, which the plan calls descriptive, a seven-day window is never full
on the three test days, so only W = 1 is summarised; with the training days 4 to 7 added, W = 7
could have been summarised there.

### Unregistered steps (9 December 2026, after the run)

Choices the plan left open, made by the author, each with the moment it was made.

**U1. Scope of C3.** Plan, section 4, C3: "a pairwise ordering between two seeded detectors". The
run refits eight detectors with the five seeds: M1, PCA, Isolation Forest, ECOD and HBOS as in v2,
and M4a, M4b and M5c. Read literally, C3 covers their 28 pairs; read with question 2 ("the training
seed of the neural detectors"), it covers the 18 pairs that include M4a, M4b or M5c, or only the 3
pairs among them. Moment: (c); the 28 pairs were computed first, and the ambiguity was noticed while
comparing the plan with the report draft. The report gives the literal reading as the confirmatory
result, because it is the plan's text and the reading that calls the most pairs seed-dependent, and
the two narrower counts beside it. Effect, on `harmonised`: 8 of the 28 pairs are seed-dependent,
4 of them significant under the bootstrap; 6 of the 18, 3 of them significant; 0 of the 3. The
statement that some significant bootstrap orderings depend on the seed holds under the two wider
readings and not under the narrowest.

**U2. Standard deviation in C5.** The plan says "two standard deviations of the five repetitions"
without naming the estimator. The figure it quotes for October (0.0058 plus or minus 0.0018) is the
sample standard deviation (divisor n - 1); the authors' code prints the standard error. The report
uses the divisor n - 1. Moment: (c). Effect: none on the verdict; with either divisor the upper
bound (0.0136 or 0.0130 at learning rate 0.005; 0.0106 or 0.0103 at 0.01) lies below the published
0.0155.

**U3. Rank of the adaptive threshold in C1.** The plan gives the rank as k x W, a whole number for
the fixed rule only. The frozen code uses max(1, round(quota x days in the window)), Python's
rounding (halves to the even number), and lets every event of a day alert when the window holds
fewer scores than that rank. Moment: (a), in the frozen code. Effect: the rank differs from the
unrounded value by at most one half.

**U4. Comparison of M4a and M4b with October.** Not planned; made after the results were known to
document D11 (values, syntax trees of the neural code, position of the October values in the v3
seed ranges). Moment: (c). Effect: descriptive; no verdict uses it.

**U5. The per-day top-k recall that C1 is compared with.** The plan compares the causal recall
"with the v2 per-day top-k campaign recall at the same k, for the same run"; D8 adds that it is
computed on the same campaigns. Which days count was left open: the report counts a campaign as
detected by the per-day top-k when one of its events on a full-window day ranks within the day's
top k (ties in arrival order, as in v2), so both recalls use the same campaigns and the same days.
Moment: (c). Effect: with a one-day window every test day is full and this is the v2 estimand
itself (`scripts/paper_assets.py` checks it); with a seven-day window it leaves out the first six
days of `harmonised`.

**Correction, 9 December 2026.** U2 above gives 0.0103 as the upper bound with divisor n at learning
rate 0.01. That figure was computed from AP values rounded to six decimals; from the values in
`results.txt` it is 0.0102. The verdict is unchanged.

**Correction, 14 December 2026.** D12 above calls the run's own estimate "EUR 12.29". The hourly
price passed to the run script (`HOURLY_EUR=0.857`, `machine/autopilot.sh`) was the provider
console's price, shown in US dollars, so the fields `hourly_eur` and `cost_eur` of `run.json` hold
dollars despite their names: the estimate is USD 12.29 for the full run alone, beside the USD 18.03
the console shows for preparation, rehearsal and run.

## 9. AI use

This plan and the code changes of section 3 were drafted with Claude (Anthropic) and reviewed by
the author; an audit of the v2 repository by Gemini (Google) was checked claim by claim before any
change was made. The questions, the decisions recorded here and the responsibility for them are the
author's. The v3 report's AI use disclosure will say the same.

## References

- Fagerland, M. W., Lydersen, S., and Laake, P. (2013). The McNemar test for binary matched-pairs
  data: mid-p and asymptotic are better than exact conditional. *BMC Medical Research
  Methodology*, 13, 91. https://doi.org/10.1186/1471-2288-13-91
- Gibbs, I., and Candès, E. (2021). Adaptive conformal inference under distribution shift.
  *Advances in Neural Information Processing Systems 34*. arXiv:2106.00170.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal
  of Statistics*, 6(2), 65-70.
- Kent, A. D. (2015). Comprehensive, multi-source cyber-security events data set (LA-UR-15-23810).
  Los Alamos National Laboratory. https://doi.org/10.17021/1179829
- King, I. J., and Huang, H. H. (2022). Euler: Detecting network lateral movement via scalable
  temporal graph link prediction. *NDSS 2022*. https://doi.org/10.14722/ndss.2022.24107
- Kiperwasser, E., and Goldberg, Y. (2016). Simple and accurate dependency parsing using
  bidirectional LSTM feature representations. *TACL*, 4, 313-327.
  https://doi.org/10.1162/tacl_a_00101
- Larroche, C. (2026). On fair and realistic performance evaluations for graph-based lateral
  movement detectors. ANUBIS 2026 workshop, co-located with ESORICS 2026. arXiv:2607.29390.
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., and Mellor, D. T. (2018). The preregistration
  revolution. *PNAS*, 115(11), 2600-2606. https://doi.org/10.1073/pnas.1708274114
- Willroth, E. C., and Atherton, O. E. (2024). Best laid plans: A guide to reporting preregistration
  deviations. *Advances in Methods and Practices in Psychological Science*, 7(1), 25152459231213802.
  https://doi.org/10.1177/25152459231213802
