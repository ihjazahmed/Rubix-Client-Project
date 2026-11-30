"""
features.py - STEP 5: feature engineering for the machine-learning models.

Every row of the modelling table is ONE part in ONE week. Every feature only uses
information known BEFORE that week starts (shift(1)), so there is no data leakage.

| Group            | Features                                              |
|------------------|-------------------------------------------------------|
| Lags             | lines 1, 2, 3, 4 and 8 weeks ago                      |
| Rolling          | mean of the last 4, 8, 12 weeks; std of last 4 weeks  |
| KM-interval mix  | share of last 4 weeks' job cards in each KM bin       |
| Workshop load    | job cards and periodic services, last 4 weeks         |
| Calendar/season  | month, week of year, quarter, season, festival, sin/cos|
| Part identity    | part code; part's average lines in the training weeks |
| Trend            | week index                                            |
"""

import numpy as np
import pandas as pd

TARGET = "demand_lines"
KEY_COLUMNS = ["week", "part_name", TARGET]
SCHEMA_CHECKS = {"passed": 0}     # counts how many times the schema check succeeded


def weekly_workshop_signals(prepared, config):
    """Weekly job cards, periodic services and the KM mix of incoming vehicles (raw, not shifted)."""
    job_cards = prepared["df_weeks"].drop_duplicates("job_card_id")
    labels = config["data"]["km_bin_labels"]
    signals = pd.DataFrame(index=prepared["all_weeks"])
    signals["job_cards"] = job_cards.groupby("week").size()
    signals["periodic_services"] = job_cards[job_cards["service_type"] == "Periodic service"].groupby("week").size()

    km_counts = pd.crosstab(job_cards["week"], job_cards["km_bin"]).reindex(columns=labels, fill_value=0)
    km_share = km_counts.div(km_counts.sum(axis=1), axis=0)          # the Unknown bin is left out
    km_share.columns = ["km_share_" + label.replace("-", "_").replace("+", "_plus") for label in labels]
    return signals.join(km_share).fillna(0)


def make_signal_features(raw_signals, config):
    """Average of the last 4 weeks, shifted by one week (only past information)."""
    window = config["features"]["signal_window"]
    features = raw_signals.rolling(window, min_periods=1).mean().shift(1)
    features.columns = [f"{column}_last{window}w" for column in raw_signals.columns]
    return features


def calendar_features(week_starts, config):
    festivals = pd.DatetimeIndex(pd.to_datetime(list(config["calendar"]["festivals"].values())))
    season_code = {season: code for code, season in enumerate(config["calendar"]["season_order"])}

    calendar = pd.DataFrame(index=pd.DatetimeIndex(week_starts, name="week"))
    calendar["month"] = calendar.index.month
    calendar["week_of_year"] = calendar.index.isocalendar().week.astype(int).values
    calendar["quarter"] = calendar.index.quarter
    calendar["season_code"] = calendar["month"].map(config["calendar"]["season_map"]).map(season_code)
    # 1 if a festival falls in this week or the next week
    calendar["festival_week"] = [int(((festivals >= start) & (festivals <= start + pd.Timedelta(days=13))).any())
                                 for start in calendar.index]
    calendar["month_sin"] = np.sin(2 * np.pi * calendar["month"] / 12)
    calendar["month_cos"] = np.cos(2 * np.pi * calendar["month"] / 12)
    return calendar


def build_features(demand_wide, signal_features, part_level, part_codes, config):
    """Long modelling table. demand_wide = weeks x parts; part_level = each part's training mean."""
    long = demand_wide.stack().rename(TARGET).reset_index()
    long.columns = KEY_COLUMNS
    long = long.sort_values(["part_name", "week"]).reset_index(drop=True)

    by_part = long.groupby("part_name")[TARGET]
    for lag in config["features"]["lags"]:
        long[f"lag_{lag}"] = by_part.shift(lag)
    past = by_part.shift(1)                              # rolling windows end LAST week
    for window in config["features"]["rolling_windows"]:
        long[f"rolling_mean_{window}"] = past.groupby(long["part_name"]).transform(
            lambda values: values.rolling(window, min_periods=1).mean())
    long["rolling_std_4"] = past.groupby(long["part_name"]).transform(
        lambda values: values.rolling(4, min_periods=2).std())

    long = long.merge(calendar_features(demand_wide.index, config), left_on="week", right_index=True, how="left")
    long = long.merge(signal_features, left_on="week", right_index=True, how="left")
    long["part_code"] = long["part_name"].map(part_codes).astype(int)
    long["part_mean_demand"] = long["part_name"].map(part_level).astype(float)
    long["week_index"] = (long["week"] - pd.Timestamp(config["data"]["first_full_week"])).dt.days // 7
    return long


def feature_columns(table):
    """All columns except the keys and the target."""
    return [column for column in table.columns if column not in KEY_COLUMNS]


def validate_feature_schema(frame, features, context):
    """Stop with an error if a feature table does not match the training schema EXACTLY
    (same columns, same order, numeric, no missing values). Used for training, every fold
    and the future forecast, so production features always equal training features."""
    assert list(frame.columns) == list(features), f"[{context}] feature columns differ from the training schema"
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(frame[c])]
    assert not non_numeric, f"[{context}] non-numeric features: {non_numeric}"
    missing = frame.columns[frame.isna().any()].tolist()
    assert not missing, f"[{context}] missing values in {missing}"
    SCHEMA_CHECKS["passed"] += 1
    return frame


def build_fold_tables(demand, signal_features, folds, part_codes, features, config):
    """One feature table per fold. The part-level feature uses ONLY that fold's training weeks.
    The first `warmup_weeks` are not training rows because their lag-8 value does not exist."""
    first_usable_week = demand.index[config["evaluation"]["warmup_weeks"]]
    tables = {}
    for name, fold in folds.items():
        part_level = demand.loc[fold["train_weeks"]].mean()
        table = build_features(demand, signal_features, part_level, part_codes, config)
        train = table[table["week"].isin(fold["train_weeks"]) & (table["week"] >= first_usable_week)]
        predict = table[table["week"].isin(fold["predict_weeks"])]
        validate_feature_schema(train[features], features, f"{name} train")
        validate_feature_schema(predict[features], features, f"{name} predict")
        tables[name] = {"train": train.reset_index(drop=True), "predict": predict.reset_index(drop=True)}
    return tables
