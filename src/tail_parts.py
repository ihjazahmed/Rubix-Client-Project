"""
tail_parts.py - strategy for the parts OUTSIDE the A-class (evaluator feedback:
"the analysis focuses on only 20 parts").

    B-class: four light methods compared on the same folds, chosen with the SAME rule.
    C-class: min-max rule - keep 1 unit if the part sold in the last 13 weeks.
"""

import pandas as pd

from src.evaluation import naive_scale, regression_metrics, select_champion, backtest_fold_names
from src.inventory import error_sigma, order_up_to_levels, simulate_policy, to_wide, z_values
from src.models.baselines import walk_forward_sba


def tail_fold_predictions(demand, parts, folds, config):
    """Naive, 4- and 13-week moving average and SBA for every B-class part and fold."""
    alpha = config["models"]["sba_alpha"]
    shifted = demand[parts].shift(1)                    # only past weeks
    predictions = {}
    for name, fold in folds.items():
        weeks = fold["predict_weeks"]
        frame = demand.loc[weeks, parts].stack().rename("demand_lines").reset_index()
        frame.columns = ["week", "part_name", "demand_lines"]
        frame["Naive"] = shifted.loc[weeks].stack().values
        frame["Moving average (4 weeks)"] = shifted.rolling(4, min_periods=1).mean().loc[weeks].stack().values
        frame["Moving average (13 weeks)"] = shifted.rolling(13, min_periods=1).mean().loc[weeks].stack().values
        sba = {part: dict(zip(weeks, walk_forward_sba(demand[part], weeks, alpha))) for part in parts}
        frame["SBA"] = [sba[part][week] for week, part in zip(frame["week"], frame["part_name"])]
        predictions[name] = frame
    return predictions


def evaluate_b_class(demand, b_parts, folds, config):
    """Pick the B-class method with the same rule as the A-class."""
    methods = config["models"]["tail_methods"]
    predictions = tail_fold_predictions(demand, b_parts, folds, config)
    rows = []
    for name, frame in predictions.items():
        scale = frame["part_name"].map(naive_scale(demand, b_parts, folds[name]["train_weeks"]))
        for method in methods:
            rows.append({"Fold": name, "Model": method, **regression_metrics(frame["demand_lines"], frame[method], scale)})
    metrics = pd.DataFrame(rows)
    method, reason, summary = select_champion(metrics, folds, config["evaluation"]["selection_tolerance"])
    test_metrics = metrics[metrics["Fold"] == "Test"].set_index("Model").drop(columns="Fold")
    return {"method": method, "reason": reason, "backtest": summary, "test": test_metrics, "predictions": predictions}


def simulate_tail(demand, b_parts, c_parts, b_result, folds, config):
    """Fill rate and stock of the B-class method and the C-class min-max rule on the test fold."""
    test_weeks = folds["Test"]["predict_weeks"]
    method = b_result["method"]
    b_test = b_result["predictions"]["Test"]
    b_sigma = error_sigma(b_result["predictions"], method, backtest_fold_names(folds)).reindex(b_parts).fillna(0)
    inv = config["inventory"]
    b_levels = order_up_to_levels(to_wide(b_test, method, b_parts), b_sigma, z_values(b_parts, config),
                                  inv["lead_time_weeks"], inv["lead_time_std_weeks"])
    b_sim = simulate_policy(to_wide(b_test, "demand_lines", b_parts), b_levels, config)

    review = inv["c_class_review_weeks"]
    c_demand = demand[c_parts]
    c_levels = (c_demand.shift(1).rolling(review, min_periods=1).sum().loc[test_weeks] > 0).astype(float).values
    c_sim = simulate_policy(c_demand.loc[test_weeks].values, c_levels, config)

    columns = ["Fill rate %", "Stockout weeks %", "Overstock weeks %", "Avg stock on hand (units per part)", "Lost units"]
    return pd.DataFrame({
        f"B-class ({len(b_parts)} parts, {method} + safety stock)": b_sim,
        f"C-class ({len(c_parts)} parts, keep 1 unit if sold in last {review} weeks)": c_sim,
    }).T[columns]
