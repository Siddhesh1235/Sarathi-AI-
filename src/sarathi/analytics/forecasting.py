"""Lightweight time-series forecasting for predictive insights (no heavy ML dependency).

Holt's linear exponential smoothing with an optional weekly seasonal index - adequate for
daily complaint volumes per category/ward; parameters chosen by grid search on SSE.
"""

from __future__ import annotations

import itertools

import numpy as np


def holt_forecast(series: list[float], horizon: int = 7, season: int = 7) -> dict:
    y = np.asarray(series, dtype=float)
    if len(y) < 3:
        level = float(y.mean()) if len(y) else 0.0
        return {"forecast": [round(level, 2)] * horizon, "alpha": None, "beta": None, "seasonal": False}

    seasonal_idx = np.ones(season)
    # Sparse series (e.g. a quiet ward with mostly zero days) carry no reliable weekly pattern.
    use_season = len(y) >= 2 * season and y.mean() >= 1.0 and np.count_nonzero(y) >= len(y) * 0.6
    if use_season:
        # Classical decomposition: ratio of each value to its centred moving average removes
        # the trend before estimating the weekly pattern.
        half = season // 2
        ratios: list[list[float]] = [[] for _ in range(season)]
        for t in range(half, len(y) - half):
            ma = y[t - half : t + half + 1].mean()
            if ma > 0:
                ratios[t % season].append(y[t] / ma)
        raw = np.clip(np.array([np.mean(r) if r else 1.0 for r in ratios]), 0.25, 4.0)
        seasonal_idx = raw / raw.mean()
        # Ignore weak seasonality (noise) - keeps forecasts stable on sparse wards.
        if np.max(np.abs(seasonal_idx - 1.0)) < 0.1:
            seasonal_idx, use_season = np.ones(season), False
    deseason = y / np.array([seasonal_idx[i % season] for i in range(len(y))])

    best = (np.inf, 0.3, 0.1)
    for alpha, beta in itertools.product((0.1, 0.2, 0.3, 0.5, 0.7, 0.9), (0.01, 0.05, 0.1, 0.2, 0.3)):
        level, trend, sse = deseason[0], deseason[1] - deseason[0], 0.0
        for t in range(1, len(deseason)):
            pred = level + trend
            sse += (deseason[t] - pred) ** 2
            new_level = alpha * deseason[t] + (1 - alpha) * (level + trend)
            trend = beta * (new_level - level) + (1 - beta) * trend
            level = new_level
        if sse < best[0]:
            best = (sse, alpha, beta)

    _, alpha, beta = best
    level, trend = deseason[0], deseason[1] - deseason[0]
    for t in range(1, len(deseason)):
        new_level = alpha * deseason[t] + (1 - alpha) * (level + trend)
        trend = beta * (new_level - level) + (1 - beta) * trend
        level = new_level
    n = len(y)
    forecast = [max(0.0, float((level + (h + 1) * trend) * seasonal_idx[(n + h) % season])) for h in range(horizon)]
    forecast = [v if np.isfinite(v) else 0.0 for v in forecast]
    residual_std = float(np.sqrt(best[0] / max(n - 2, 1)))
    return {"forecast": [round(v, 2) for v in forecast], "alpha": alpha, "beta": beta, "seasonal": bool(use_season),
            "residual_std": round(residual_std, 2) if np.isfinite(residual_std) else None}
