"""
forecasting.py - STEP 8: multi-week forecasts and the final forecast file.

`multi_step_forecast` is ONE function used both for the backtest of the 12-week
forecast and for the real production forecast, so what is tested is exactly what is delivered.

For the ML models the forecast is RECURSIVE: week 1's forecast becomes the lag for
week 2, and the future workshop signals are held at their last 4-week average
(they are not known yet). The recursive backtest measures the cost of this assumption.
"""

import numpy as np
import pandas as pd

from src.features import build_features, make_signal_features, validate_feature_schema
from src.inventory import error_sigma, is_critical
from src.models import ML_MODELS
from src.models import baselines, deep_learning, statistical


def multi_step_forecast(method, history, horizon, config, raw_signals=None, ml_model=None,
                        part_level=None, part_codes=None, features=None, lstm_bundle=None):
    """Forecast `horizon` weeks after the last week in `history` (weeks x parts)."""
    parts = list(history.columns)
    future = pd.date_range(history.index[-1] + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")

    def flat(level):                                   # same value for every future week
        return pd.DataFrame(np.tile(np.asarray(level, dtype=float), (horizon, 1)), index=future, columns=parts)

    if method == "Naive":
        return flat(history.iloc[-1].values)
    if method == "Moving average (4 weeks)":
        return flat(history.tail(4).mean().values)
    if method == "Moving average (13 weeks)":
        return flat(history.tail(13).mean().values)
    if method == "SBA":
        return flat([baselines.sba_forecast(history[p].values, config["models"]["sba_alpha"]) for p in parts])
    if method == "SARIMA":
        return pd.DataFrame(statistical.sarima_forecast_ahead(history, horizon, config), index=future).clip(lower=0)
    if method == "Prophet":
        return pd.DataFrame(statistical.prophet_forecast_ahead(history, future, config), index=future).clip(lower=0)
    if method == "LSTM":
        return deep_learning.lstm_forecast_ahead(lstm_bundle, history, future, config)
    if method in ML_MODELS:
        demand = history.astype(float).copy()
        signals = raw_signals.loc[:history.index[-1]].copy()
        held = signals.tail(config["features"]["signal_window"]).mean()   # ASSUMPTION: signals stay at recent level
        for week in future:
            demand.loc[week] = np.nan
            signals.loc[week] = held.values
            table = build_features(demand.fillna(0), make_signal_features(signals, config), part_level, part_codes, config)
            rows = table[table["week"] == week]
            X = validate_feature_schema(rows[features].reset_index(drop=True), features, f"recursive {method} {week.date()}")
            demand.loc[week, rows["part_name"].values] = np.clip(ml_model.predict(X), 0, None)
        return demand.loc[future]
    raise ValueError(f"Unknown method {method}")


def recursive_backtest(methods, demand, folds, fold_predictions, extras, raw_signals, part_codes, features, config):
    """Run the 12-week forecast from two past origins (start of Backtest 2 and of Test)
    and compare its error with the normal one-week-ahead error for the same weeks."""
    horizon = config["forecast"]["horizon_weeks"]
    origins = [name for name in folds][-2:]
    recursive_rows, one_step_rows = [], []
    for origin in origins:
        fold = folds[origin]
        history = demand.loc[fold["train_weeks"]]
        actual = demand.loc[fold["predict_weeks"][:horizon]]
        step_of_week = {week: step for step, week in enumerate(fold["predict_weeks"], start=1)}
        for method in methods:
            forecast = multi_step_forecast(
                method, history, horizon, config, raw_signals=raw_signals,
                ml_model=extras["fold_models"].get((method, origin)), part_level=history.mean(),
                part_codes=part_codes, features=features, lstm_bundle=extras["lstm_bundles"].get(origin))
            for step, value in enumerate(np.abs(forecast.values - actual.values).mean(axis=1), start=1):
                recursive_rows.append({"origin": origin, "method": method, "weeks ahead": step, "MAE": value})
            frame = fold_predictions[origin]
            errors = (frame[method].clip(lower=0) - frame["demand_lines"]).abs().groupby(frame["week"].map(step_of_week)).mean()
            for step, value in errors.items():
                if step <= horizon:
                    one_step_rows.append({"origin": origin, "method": method, "weeks ahead": step, "MAE": value})

    recursive = pd.DataFrame(recursive_rows).groupby(["method", "weeks ahead"])["MAE"].mean().unstack(0)
    one_step = pd.DataFrame(one_step_rows).groupby(["method", "weeks ahead"])["MAE"].mean().unstack(0)
    summary = pd.DataFrame({
        "weeks 1-4: one-week-ahead MAE": one_step.loc[1:4].mean(),
        "weeks 1-4: recursive MAE": recursive.loc[1:4].mean(),
        "weeks 5-12: one-week-ahead MAE": one_step.loc[5:horizon].mean(),
        "weeks 5-12: recursive MAE": recursive.loc[5:horizon].mean(),
    })
    summary["extra error from recursion, weeks 5-12 %"] = (
        summary["weeks 5-12: recursive MAE"] / summary["weeks 5-12: one-week-ahead MAE"] - 1) * 100
    return recursive, summary


FORECAST_COLUMNS = ["part_name", "service_centre", "week", "predicted_demand", "demand_unit", "segment", "method",
                    "criticality", "cycle_service_level", "z", "safety_stock", "recommended_stock",
                    "structural_change_flag", "demand_pattern", "model_trained_until"]


def build_forecast_file(weekly_all, segments, first_sale, champion, final, tail_method, tail_predictions,
                        raw_signals, features, patterns, level_shift, config):
    """12-week forecast for EVERY spare part: part_name x service_centre x week -> predicted_demand,
    plus safety stock and the recommended (order-up-to) stock level."""
    inv, horizon = config["inventory"], config["forecast"]["horizon_weeks"]
    protection = inv["lead_time_weeks"] + inv["review_period_weeks"] - 1
    last_week = weekly_all.index[-1]
    future = pd.date_range(last_week + pd.Timedelta(weeks=1), periods=horizon, freq="W-MON")
    blocks = []

    # A-class: the selected (champion) model
    a_parts = final["package"]["a_parts"]
    a_forecast = multi_step_forecast(champion, weekly_all[a_parts].astype(float), horizon, config,
                                     raw_signals=raw_signals, ml_model=final["trained"].get(champion),
                                     part_level=final["part_level"], part_codes=final["part_codes"],
                                     features=features, lstm_bundle=final["lstm_bundle"])
    blocks.append(("A", champion, a_forecast, final["sigma"]))

    # B-class: method chosen by the same rule
    b_parts = segments[segments == "B"].index.tolist()
    if b_parts:
        b_forecast = multi_step_forecast(tail_method, weekly_all[b_parts].astype(float), horizon, config)
        recent = list(tail_predictions)[-2:]
        b_sigma = error_sigma(tail_predictions, tail_method, recent).reindex(b_parts)
        b_sigma = b_sigma.fillna(np.sqrt(b_forecast.iloc[0].clip(lower=0.25)))
        blocks.append(("B", tail_method, b_forecast, b_sigma))

    # New parts: average since the first sale (Poisson sigma), marked for manual review
    new_parts = segments[segments == "New"].index.tolist()
    if new_parts:
        level = pd.Series({p: weekly_all.loc[first_sale[p]:, p].mean() for p in new_parts}, dtype=float)
        new_forecast = pd.DataFrame(np.tile(level.values, (horizon, 1)), index=future, columns=new_parts)
        blocks.append(("New", "Average since first sale (manual review)", new_forecast, np.sqrt(level.clip(lower=0.25))))

    # C-class: SBA level shown for information; stock follows the min-max rule below
    c_parts = segments[segments == "C"].index.tolist()
    if c_parts:
        c_forecast = multi_step_forecast("SBA", weekly_all[c_parts].astype(float), horizon, config)
        blocks.append(("C", f"Min-max: 1 unit if sold in last {inv['c_class_review_weeks']} weeks", c_forecast,
                       pd.Series(0.0, index=c_parts)))

    # Discontinued: forecast 0, do not stock
    disc_parts = segments[segments == "Discontinued"].index.tolist()
    if disc_parts:
        blocks.append(("Discontinued", "Do not stock", pd.DataFrame(0.0, index=future, columns=disc_parts),
                       pd.Series(0.0, index=disc_parts)))

    rows = []
    for segment, method, forecast, sigma in blocks:
        long = forecast.stack().rename("predicted_demand").reset_index()
        long.columns = ["week", "part_name", "predicted_demand"]
        long["segment"], long["method"] = segment, method
        long["sigma"] = long["part_name"].map(sigma).astype(float)
        rows.append(long)
    out = pd.concat(rows, ignore_index=True)

    out["service_centre"] = config["project"]["service_centre"]
    out["demand_unit"] = "invoice lines"
    out["predicted_demand"] = out["predicted_demand"].clip(lower=0)
    critical = out["part_name"].apply(lambda p: is_critical(p, config))
    out["criticality"] = np.where(critical, "Critical", "Standard")
    out["z"] = np.where(critical, inv["z_critical"], inv["z_standard"])
    out["cycle_service_level"] = np.where(critical, "95%", "90%")
    safety = out["z"] * np.sqrt(protection * out["sigma"] ** 2 + out["predicted_demand"] ** 2 * inv["lead_time_std_weeks"] ** 2)
    out["safety_stock"] = np.ceil(safety).astype(int)
    out["recommended_stock"] = (np.ceil(protection * out["predicted_demand"]) + out["safety_stock"]).astype(int)

    c_mask = out["segment"] == "C"
    sold_recently = weekly_all.tail(inv["c_class_review_weeks"]).sum()
    out.loc[c_mask, ["z", "safety_stock"]] = 0
    out.loc[c_mask, "cycle_service_level"] = "min-max"
    out.loc[c_mask, "recommended_stock"] = (out.loc[c_mask, "part_name"].map(sold_recently) > 0).astype(int)
    d_mask = out["segment"] == "Discontinued"
    out.loc[d_mask, ["z", "safety_stock", "recommended_stock"]] = 0
    out.loc[d_mask, "cycle_service_level"] = "not stocked"

    out["structural_change_flag"] = out["part_name"].map(level_shift["break flag"]).fillna(False).astype(int)
    out["demand_pattern"] = out["part_name"].map(patterns["pattern"])
    out["model_trained_until"] = str(last_week.date())
    out["predicted_demand"] = out["predicted_demand"].round(2)
    out["week"] = pd.to_datetime(out["week"]).dt.date
    return out[FORECAST_COLUMNS].sort_values(["segment", "part_name", "week"]).reset_index(drop=True), a_forecast
