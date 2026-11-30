"""
evaluation.py - how models are compared and how ONE model is chosen.

Rolling-origin design: the last 39 weeks are split into three 13-week folds.
    Backtest 1, Backtest 2 -> used for tuning and model selection
    Test (last quarter)    -> confirmation only, never used to choose anything

SELECTION RULE (fixed before looking at any result):
    Champion = lowest average MAE over the two backtest folds. If the runner-up is
    within 2% of that MAE, the one with the lower average RMSE is chosen.
"""

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- folds
def make_folds(all_weeks, config):
    n_folds, fold_weeks = config["evaluation"]["n_folds"], config["evaluation"]["fold_weeks"]
    n_weeks = len(all_weeks)
    folds = {}
    for number in range(n_folds):
        start = n_weeks - (n_folds - number) * fold_weeks
        name = "Test" if number == n_folds - 1 else f"Backtest {number + 1}"
        folds[name] = {"train_weeks": all_weeks[:start], "predict_weeks": all_weeks[start:start + fold_weeks]}
    return folds


def backtest_fold_names(folds):
    return [name for name in folds if name != "Test"]


def fold_table(folds):
    """Readable overview of the training and forecast weeks of every fold."""
    return pd.DataFrame({
        name: {
            "training weeks": f"{f['train_weeks'].min().date()} to {f['train_weeks'].max().date()} ({len(f['train_weeks'])})",
            "forecast weeks": f"{f['predict_weeks'].min().date()} to {f['predict_weeks'].max().date()} ({len(f['predict_weeks'])})",
        } for name, f in folds.items()
    }).T


# ----------------------------------------------------------------------------- metrics
def regression_metrics(actual, predicted, naive_scale):
    """Point-forecast accuracy (layer 1). naive_scale = in-sample naive MAE of each row's part (for MASE).

    MAPE is shown for completeness only: it explodes for parts that sell 1-2 lines a week.
    """
    actual = np.asarray(actual, dtype=float)
    predicted = np.clip(np.asarray(predicted, dtype=float), 0, None)
    error = predicted - actual
    non_zero = actual > 0
    return {
        "MAE": np.mean(np.abs(error)),
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "Bias": np.mean(error),                                    # negative = under-forecasting
        "WAPE %": np.abs(error).sum() / actual.sum() * 100,
        "MASE": np.mean(np.abs(error) / np.asarray(naive_scale, dtype=float)),
        "MAPE % (unreliable)": np.mean(np.abs(error[non_zero]) / actual[non_zero]) * 100,
    }


def naive_scale(demand, parts, train_weeks):
    """In-sample MAE of the one-week naive forecast for each part (the MASE denominator)."""
    history = demand.loc[train_weeks, parts]
    scale = history.diff().abs().mean()
    return scale.replace(0, np.nan).fillna(history.mean().clip(lower=0.1)).clip(lower=0.1)


def metrics_by_fold(fold_predictions, model_names, demand, parts, folds):
    """Every metric for every model on every fold (long table)."""
    rows = []
    for name, predictions in fold_predictions.items():
        scale = predictions["part_name"].map(naive_scale(demand, parts, folds[name]["train_weeks"]))
        for model_name in model_names:
            rows.append({"Fold": name, "Model": model_name,
                         **regression_metrics(predictions["demand_lines"], predictions[model_name], scale)})
    return pd.DataFrame(rows)


def mae_table(fold_metrics, folds):
    table = fold_metrics.pivot(index="Model", columns="Fold", values="MAE")[list(folds)]
    backtests = backtest_fold_names(folds)
    table["Backtest mean"] = table[backtests].mean(axis=1)
    table["All-fold mean"] = table[list(folds)].mean(axis=1)
    table["All-fold std"] = table[list(folds)].std(axis=1)
    return table.sort_values("Backtest mean")


# ----------------------------------------------------------------------------- selection rule
def select_champion(fold_metrics, folds, tolerance, name_column="Model"):
    """Apply the selection rule. Returns (champion, reason, backtest summary table)."""
    summary = (fold_metrics[fold_metrics["Fold"].isin(backtest_fold_names(folds))]
               .groupby(name_column)[["MAE", "RMSE", "Bias", "WAPE %", "MASE"]].mean()
               .sort_values("MAE"))
    leader, runner_up = summary.index[0], summary.index[1]
    gap = summary.loc[runner_up, "MAE"] / summary.loc[leader, "MAE"] - 1
    if gap < tolerance:
        champion = summary.loc[[leader, runner_up], "RMSE"].idxmin()
        reason = (f"{leader} and {runner_up} are within {tolerance:.0%} on backtest MAE "
                  f"(gap {gap:.1%}), so the lower RMSE decides")
    else:
        champion = leader
        reason = f"lowest average backtest MAE; the runner-up ({runner_up}) is {gap:.1%} worse"
    return champion, reason, summary


# ----------------------------------------------------------------------------- uncertainty
def bootstrap_test_mae(test_predictions, model_names, champion, n_parts, n_samples, random_state):
    """Resample the 13 test WEEKS (all parts of a week stay together) to get 95% intervals
    for each model's MAE and for its difference to the champion. If the interval of a
    difference contains 0, the two models cannot be separated on this data."""
    abs_errors = pd.DataFrame({m: (test_predictions["demand_lines"] - test_predictions[m].clip(lower=0)).abs()
                               for m in model_names})
    weekly_sum = abs_errors.groupby(test_predictions["week"].values).sum()
    rng = np.random.default_rng(random_state)
    index = rng.integers(0, len(weekly_sum), size=(n_samples, len(weekly_sum)))
    boot = {m: weekly_sum[m].values[index].sum(axis=1) / (n_parts * index.shape[1]) for m in model_names}

    table = pd.DataFrame({
        "test MAE": [abs_errors[m].mean() for m in model_names],
        "95% CI low": [np.percentile(boot[m], 2.5) for m in model_names],
        "95% CI high": [np.percentile(boot[m], 97.5) for m in model_names],
        "diff vs champion: low": [np.percentile(boot[m] - boot[champion], 2.5) for m in model_names],
        "diff vs champion: high": [np.percentile(boot[m] - boot[champion], 97.5) for m in model_names],
    }, index=model_names)
    table["clearly different from champion"] = (table["diff vs champion: low"] > 0) | (table["diff vs champion: high"] < 0)
    table.loc[champion, "clearly different from champion"] = False
    return table.sort_values("test MAE"), abs_errors


def wilcoxon_holm(abs_errors, champion):
    """Paired Wilcoxon test of the champion vs every other model on the same part-weeks.
    - ties (equal errors) are kept and split evenly (zero_method='zsplit') and counted;
    - p-values are corrected for multiple comparisons with the Holm method."""
    rows = []
    for model_name in [m for m in abs_errors.columns if m != champion]:
        differences = abs_errors[champion] - abs_errors[model_name]
        _, p_value = stats.wilcoxon(abs_errors[champion], abs_errors[model_name], zero_method="zsplit")
        rows.append({"compared with": model_name, "MAE gap (champion - other)": differences.mean(),
                     "tied pairs": int((differences == 0).sum()), "raw p-value": p_value})
    table = pd.DataFrame(rows).set_index("compared with").sort_values("raw p-value")

    m = len(table)                                          # Holm step-down correction
    table["Holm-adjusted p"] = np.minimum(1, np.maximum.accumulate(table["raw p-value"].values * (m - np.arange(m))))
    table["verdict (5% level)"] = np.where(
        table["Holm-adjusted p"] >= 0.05, "no clear difference",
        np.where(table["MAE gap (champion - other)"] < 0, "champion better", "other model better"))
    return table


# ----------------------------------------------------------------------------- per part / pattern
def per_part_errors(test_predictions, model_names, patterns, level_shift):
    """MAE of every model for every part on the test fold, plus which model wins each part."""
    actual = test_predictions["demand_lines"]
    table = pd.DataFrame({m: (test_predictions[m].clip(lower=0) - actual).abs().groupby(test_predictions["part_name"]).mean()
                          for m in model_names})
    table["average weekly lines"] = actual.groupby(test_predictions["part_name"]).mean()
    table["best model"] = table[model_names].idxmin(axis=1)
    table["pattern"] = table.index.map(patterns["pattern"])
    table["break flag"] = table.index.map(level_shift["break flag"])
    return table.sort_values("average weekly lines", ascending=False)


def wape_by_pattern(test_predictions, model_names, patterns):
    frame = test_predictions.assign(pattern=test_predictions["part_name"].map(patterns["pattern"]))
    rows = {}
    for pattern, group in frame.groupby("pattern"):
        rows[pattern] = {m: (group["demand_lines"] - group[m].clip(lower=0)).abs().sum() / group["demand_lines"].sum() * 100
                         for m in model_names}
    return pd.DataFrame(rows).T
