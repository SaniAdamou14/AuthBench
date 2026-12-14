"""Causal rolling alert thresholds: each day's threshold comes from earlier days' scores only.

An operator without labels sets today's threshold so that the last W days would have given k alerts
a day. The adaptive variant moves that daily quota by `gamma` times yesterday's shortfall (after
Gibbs and Candès, 2021); a day with no earlier score has no threshold and moves nothing. Ties at the
threshold all alert, as a threshold would. Campaign recall is reported on full-window days, as the
analysis plan defines it, and on every reported day.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import polars as pl

#: The adaptive quota stays within [1, ADAPTIVE_CAP x budget] alerts a day.
ADAPTIVE_CAP = 10


@dataclass(frozen=True)
class RollingPolicy:
    budget: int
    window_days: int
    #: 0: a fixed quota of `budget`; > 0: the adaptive quota.
    gamma: float = 0.0

    @property
    def kept_per_day(self) -> int:
        """Top scores a day must keep so any quota's threshold is exact."""
        cap = ADAPTIVE_CAP if self.gamma > 0 else 1
        return self.budget * cap * self.window_days


class _State:
    def __init__(self, policy: RollingPolicy, n_positives: int) -> None:
        self.policy = policy
        self.window: deque[np.ndarray] = deque(maxlen=policy.window_days)
        self.quota = float(policy.budget)
        self.days: list[int] = []
        self.alerts: list[int] = []
        self.complete: list[bool] = []
        self.detected = np.zeros(n_positives, dtype=bool)
        # Positives on reported days whose window is full, and those of them that alerted.
        self.on_complete_day = np.zeros(n_positives, dtype=bool)
        self.detected_on_complete_day = np.zeros(n_positives, dtype=bool)

    def threshold(self) -> float:
        """The score of rank `quota x days` in the window; +inf before any day (no alert)."""
        if not self.window:
            return float(np.inf)
        pooled = np.concatenate(self.window)
        rank = max(1, round(self.quota * len(self.window)))
        if rank > pooled.size:
            return float(-np.inf)
        return float(np.partition(pooled, pooled.size - rank)[pooled.size - rank])


class RollingAlerts:
    """Alerts per day and detected positives of one model under each policy, days in order."""

    def __init__(self, policies: list[RollingPolicy], positives: pl.DataFrame) -> None:
        """`positives`: the split's malicious events with `event_id` and `campaign_id`."""
        self._row = {int(e): i for i, e in enumerate(positives["event_id"].to_list())}
        self._campaign = positives["campaign_id"].to_numpy()
        self._states = [_State(p, positives.height) for p in policies]
        self._keep = max((p.kept_per_day for p in policies), default=0)
        self._last_day: int | None = None

    def add_day(self, day: int, frame: pl.DataFrame, scores: np.ndarray, *, counted: bool) -> None:
        """One day's scores in `frame` row order; `counted` False for warm-up days before the split."""
        if self._last_day is not None and day <= self._last_day:
            raise ValueError(
                f"Day {day} after day {self._last_day}: a rolling threshold is causal."
            )
        self._last_day = day
        s = np.asarray(scores, dtype=np.float64)
        top = s if s.size <= self._keep else np.partition(s, s.size - self._keep)[-self._keep :]
        top = np.sort(top)[::-1]
        if counted:
            rows = np.flatnonzero(frame["is_malicious"].to_numpy())
            index = np.array([self._row[int(e)] for e in frame["event_id"].to_numpy()[rows]])
        for state in self._states:
            policy = state.policy
            threshold = state.threshold()
            n_alerts = int(np.count_nonzero(s >= threshold))
            if counted:
                complete = len(state.window) == policy.window_days
                state.days.append(day)
                state.alerts.append(n_alerts)
                state.complete.append(complete)
                if rows.size:
                    hit = s[rows] >= threshold
                    state.detected[index] |= hit
                    if complete:
                        state.on_complete_day[index] = True
                        state.detected_on_complete_day[index] |= hit
            # Without an earlier day there is no threshold, so no shortfall to correct.
            if policy.gamma > 0 and state.window:
                state.quota = float(
                    np.clip(
                        state.quota + policy.gamma * (policy.budget - n_alerts),
                        1,
                        ADAPTIVE_CAP * policy.budget,
                    )
                )
            state.window.append(top[: policy.kept_per_day])

    def finish(self) -> list[dict[str, object]]:
        records = []
        campaigns = np.unique(self._campaign)
        for state in self._states:
            policy = state.policy
            alerts = np.array(state.alerts, dtype=np.int64)
            complete = np.array(state.complete, dtype=bool)
            steady = alerts[complete]
            detected = np.unique(self._campaign[state.detected])
            eligible = np.unique(self._campaign[state.on_complete_day])
            detected_complete = np.unique(self._campaign[state.detected_on_complete_day])
            records.append(
                {
                    "budget": policy.budget,
                    "window_days": policy.window_days,
                    "gamma": policy.gamma,
                    "days": state.days,
                    "alerts_per_day": alerts.tolist(),
                    "complete_window": complete.tolist(),
                    "n_complete_days": int(complete.sum()),
                    "mean_alerts_over_budget": (
                        float(steady.mean() / policy.budget) if steady.size else None
                    ),
                    "median_alerts_over_budget": (
                        float(np.median(steady) / policy.budget) if steady.size else None
                    ),
                    "max_alerts_over_budget": (
                        float(steady.max() / policy.budget) if steady.size else None
                    ),
                    "share_of_days_over_twice_budget": (
                        float(np.mean(steady > 2 * policy.budget)) if steady.size else None
                    ),
                    # The plan's estimand: campaigns with an event on a full-window day, detected
                    # when one of those events meets its day's threshold.
                    "n_campaigns": int(eligible.size),
                    "n_campaigns_detected": int(detected_complete.size),
                    "campaign_recall": (
                        float(detected_complete.size / eligible.size) if eligible.size else None
                    ),
                    "campaigns": eligible.tolist(),
                    "campaigns_detected": detected_complete.tolist(),
                    # Every campaign of the split, detected on any reported day.
                    "n_campaigns_all_days": int(campaigns.size),
                    "n_campaigns_detected_all_days": int(detected.size),
                    "campaign_recall_all_days": (
                        float(detected.size / campaigns.size) if campaigns.size else None
                    ),
                    "campaigns_detected_all_days": detected.tolist(),
                }
            )
        return records
