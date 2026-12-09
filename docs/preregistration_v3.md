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
