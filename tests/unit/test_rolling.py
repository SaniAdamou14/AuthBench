"""Causal rolling thresholds, checked against hand-computed days."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from authbench.evaluate.rolling import ADAPTIVE_CAP, RollingAlerts, RollingPolicy

POSITIVES = pl.DataFrame({"event_id": [101, 102], "campaign_id": [1, 2]})


def _day(scores: list[float], first_id: int, malicious: dict[int, int] | None = None) -> tuple:
    """A day frame of `len(scores)` events; `malicious` maps a row to its event id."""
    ids = [first_id + i for i in range(len(scores))]
    flags = [False] * len(scores)
    for row, event_id in (malicious or {}).items():
        ids[row], flags[row] = event_id, True
    return pl.DataFrame({"event_id": ids, "is_malicious": flags}), np.array(scores, dtype=float)


def _run(policy: RollingPolicy, days: list[list[float]], **kwargs: object) -> dict:
    tracker = RollingAlerts([policy], POSITIVES)
    for number, scores in enumerate(days):
        frame, s = _day(scores, 1000 * (number + 1))
        tracker.add_day(number, frame, s, counted=True)
    return tracker.finish()[0]


def test_one_day_window_takes_yesterdays_kth_score_and_counts_ties() -> None:
    record = _run(RollingPolicy(budget=1, window_days=1), [[5, 4, 3], [4.5, 6, 1], [5.9, 6, 6.1]])
    # Day 0 has no history (no alert); day 1 threshold 5; day 2 threshold 6, met by 6 and 6.1.
    assert record["alerts_per_day"] == [0, 1, 2]
    assert record["complete_window"] == [False, True, True]
    assert record["mean_alerts_over_budget"] == 1.5


def test_a_two_day_window_pools_both_days() -> None:
    record = _run(RollingPolicy(budget=1, window_days=2), [[5, 4, 3], [4.5, 6, 1], [5.9, 6, 6.1]])
    # Day 2: the 2nd largest of {5, 4, 3, 4.5, 6, 1} is 5, so all three events alert.
    assert record["alerts_per_day"] == [0, 1, 3]
    assert record["complete_window"] == [False, False, True]


def test_every_event_tied_at_the_threshold_alerts() -> None:
    record = _run(RollingPolicy(budget=1, window_days=1), [[1, 1, 1], [1, 1, 1, 1]])
    assert record["alerts_per_day"] == [0, 4]


def test_the_adaptive_quota_moves_by_gamma_times_the_shortfall() -> None:
    low = [x - 5 for x in range(10)]
    days = [list(range(10)), list(range(10)), low, list(range(10)), list(range(10))]
    fixed = _run(RollingPolicy(budget=2, window_days=1), days)
    adaptive = _run(RollingPolicy(budget=2, window_days=1, gamma=0.5), days)
    # Day 0 has no threshold and moves nothing. Day 1: threshold 8, 2 alerts, quota stays 2.
    # Day 2 (scores -5..4): threshold 8, no alert, quota 3. Day 3: 3rd largest of day 2 is 2,
    # so 8 alerts and quota 3 + 0.5 x (2 - 8) = 0, clipped to 1. Day 4: threshold 9, 1 alert.
    assert fixed["alerts_per_day"] == [0, 2, 0, 7, 2]
    assert adaptive["alerts_per_day"] == [0, 2, 0, 8, 1]


def test_a_day_without_a_threshold_does_not_move_the_adaptive_quota() -> None:
    days = [list(range(10))] * 3
    fixed = _run(RollingPolicy(budget=2, window_days=1), days)
    adaptive = _run(RollingPolicy(budget=2, window_days=1, gamma=0.5), days)
    # Day 0 alerts nobody because nothing precedes it: not a shortfall, so the rules agree.
    assert adaptive["alerts_per_day"] == fixed["alerts_per_day"] == [0, 2, 2]


def test_the_adaptive_quota_is_clipped() -> None:
    policy = RollingPolicy(budget=1, window_days=1, gamma=100.0)
    low = list(range(-100, -50))
    record = _run(policy, [list(range(50)), low, low])
    # Day 1 is below yesterday's maximum: no alert, quota 1 + 100 = 101, clipped to ADAPTIVE_CAP,
    # so day 2 (the same scores) alerts on exactly the top ADAPTIVE_CAP of them.
    assert record["alerts_per_day"] == [0, 0, ADAPTIVE_CAP]


def test_warm_up_days_feed_the_window_but_are_not_reported() -> None:
    tracker = RollingAlerts([RollingPolicy(budget=1, window_days=1)], POSITIVES)
    frame, s = _day([5, 4, 3], 0)
    tracker.add_day(0, frame, s, counted=False)
    frame, s = _day([4.5, 6, 1], 1000)
    tracker.add_day(1, frame, s, counted=True)
    record = tracker.finish()[0]
    assert record["days"] == [1]
    assert record["alerts_per_day"] == [1]
    assert record["complete_window"] == [True]


def test_days_must_come_in_order() -> None:
    tracker = RollingAlerts([RollingPolicy(budget=1, window_days=1)], POSITIVES)
    frame, s = _day([1.0], 0)
    tracker.add_day(3, frame, s, counted=True)
    with pytest.raises(ValueError, match="causal"):
        tracker.add_day(3, frame, s, counted=True)


def test_a_campaign_is_detected_when_one_of_its_events_meets_its_days_threshold() -> None:
    tracker = RollingAlerts([RollingPolicy(budget=1, window_days=1)], POSITIVES)
    frame, s = _day([5, 4, 3], 0)
    tracker.add_day(0, frame, s, counted=True)
    # Threshold 5: event 101 (score 6) alerts, event 102 (score 2) does not.
    frame, s = _day([6, 2, 1], 1000, malicious={0: 101, 1: 102})
    tracker.add_day(1, frame, s, counted=True)
    record = tracker.finish()[0]
    assert (record["n_campaigns"], record["n_campaigns_detected"]) == (2, 1)
    assert record["campaign_recall"] == 0.5
    assert (record["campaigns"], record["campaigns_detected"]) == ([1, 2], [1])


def test_campaign_recall_counts_full_window_days_and_every_day_separately() -> None:
    tracker = RollingAlerts([RollingPolicy(budget=1, window_days=2)], POSITIVES)
    frame, s = _day([5, 4, 3], 0)
    tracker.add_day(0, frame, s, counted=True)
    # Day 1, window of one day out of two: event 101 (score 9) alerts.
    frame, s = _day([9, 1, 1], 1000, malicious={0: 101})
    tracker.add_day(1, frame, s, counted=True)
    # Day 2, full window: threshold 5 (2nd largest of days 0 and 1); event 102 (score 2) does not.
    frame, s = _day([2, 1, 1], 2000, malicious={0: 102})
    tracker.add_day(2, frame, s, counted=True)
    record = tracker.finish()[0]
    assert record["complete_window"] == [False, False, True]
    # The plan's estimand sees campaign 2 only, on the full-window day, and it is missed.
    assert (record["campaigns"], record["campaigns_detected"]) == ([2], [])
    assert record["campaign_recall"] == 0.0
    # Every reported day: campaign 1 was caught on day 1.
    assert (record["n_campaigns_all_days"], record["n_campaigns_detected_all_days"]) == (2, 1)
    assert record["campaign_recall_all_days"] == 0.5
    assert record["campaigns_detected_all_days"] == [1]


def test_no_full_window_day_leaves_the_planned_recall_undefined() -> None:
    record = _run(RollingPolicy(budget=1, window_days=7), [[1.0, 2.0]] * 3)
    assert record["n_complete_days"] == 0
    assert record["campaign_recall"] is None
    assert record["median_alerts_over_budget"] is None


def test_a_long_day_keeps_enough_top_scores_for_an_exact_threshold() -> None:
    rng = np.random.default_rng(0)
    days = [rng.random(5000).tolist() for _ in range(4)]
    policy = RollingPolicy(budget=7, window_days=3)
    record = _run(policy, days)
    pooled = np.concatenate([days[0], days[1], days[2]])
    threshold = np.sort(pooled)[::-1][7 * 3 - 1]
    assert record["alerts_per_day"][3] == int(np.count_nonzero(np.array(days[3]) >= threshold))


def test_score_split_warms_up_then_matches_a_direct_computation_in_one_or_two_processes() -> None:
    from tests.unit.test_row_locality import _featurized

    from authbench.pipeline.train_eval import build_model_catalog, score_split

    frame = _featurized(n_days=6, per_day=40)
    test = frame.filter(pl.col("day") >= 2)
    models = [
        m
        for m in build_model_catalog(fit_sample_size=None)
        if m.name in ("M2b_pca_reconstruction", "M3a_iforest")
    ]
    for model in models:
        model.fit(frame.filter(pl.col("day") < 2).lazy())
    policies = [RollingPolicy(budget=5, window_days=2), RollingPolicy(5, 1, gamma=0.5)]
    common = {"budgets": [5], "top_k": 5, "rolling": policies, "warmup": frame.lazy()}
    one, _ = score_split(models, test.lazy(), **common)
    two, _ = score_split(models, test.lazy(), n_jobs=2, **common)
    positives = test.filter(pl.col("is_malicious")).select("event_id", "campaign_id")
    for model in models:
        direct = RollingAlerts(policies, positives)
        for day in range(6):
            day_frame = frame.filter(pl.col("day") == day)
            scores = model.score(day_frame.lazy()).to_numpy()
            direct.add_day(day, day_frame, scores, counted=day >= 2)
        expected = direct.finish()
        assert one[model.name].rolling_alerts == expected, model.name
        assert two[model.name].rolling_alerts == expected, model.name
        assert expected[0]["days"] == [2, 3, 4, 5]
        assert expected[0]["complete_window"] == [True] * 4
