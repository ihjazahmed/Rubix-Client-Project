"""
baselines.py - simple benchmark models. A complex model is only useful if it beats these.
"""

import numpy as np
import pandas as pd


def naive_and_moving_average(predict_table):
    """Both come straight from the (already shifted) feature table:
    Naive = last week's lines (lag_1); Moving average = mean of the last 4 weeks (rolling_mean_4)."""
    return {
        "Naive": predict_table["lag_1"].values,
        "Moving average (4 weeks)": predict_table["rolling_mean_4"].values,
    }


def sba_forecast(history, alpha=0.1):
    """Croston's method with the Syntetos-Boylan bias correction (for intermittent demand).

    Demand SIZE and the INTERVAL between demands are smoothed separately;
    forecast per week = (1 - alpha/2) * size / interval.
    """
    values = np.asarray(history, dtype=float)
    non_zero = np.flatnonzero(values > 0)
    if len(non_zero) == 0:
        return 0.0
    size = values[non_zero[0]]
    interval = non_zero[0] + 1.0
    periods_since = 0
    for value in values[non_zero[0] + 1:]:
        periods_since += 1
        if value > 0:
            size = alpha * value + (1 - alpha) * size
            interval = alpha * periods_since + (1 - alpha) * interval
            periods_since = 0
    return (1 - alpha / 2) * size / interval


def walk_forward_sba(series, forecast_weeks, alpha=0.1):
    """One-week-ahead SBA forecast for each week, using only the weeks before it."""
    return [sba_forecast(series.loc[series.index < week].values, alpha) for week in forecast_weeks]


def sba_fold_predictions(demand, parts, forecast_weeks, alpha=0.1):
    """SBA predictions for several parts in one fold, as a long table."""
    return pd.concat([
        pd.DataFrame({"week": forecast_weeks, "part_name": part,
                      "SBA": walk_forward_sba(demand[part], forecast_weeks, alpha)})
        for part in parts
    ])
