"""
ml.py - XGBoost and LightGBM.

ONE global model is trained on all A-class parts together, so it learns shared
patterns and gets many more training rows. Both a squared-error and a Poisson
(count) objective are in the tuning grid.

Tuning uses ONLY Backtest 1 and Backtest 2. The Test fold is never used to choose anything.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import ParameterGrid

INTEGER_PARAMS = ("n_estimators", "max_depth", "num_leaves", "min_child_samples")


def clean_params(params):
    """Turn numpy numbers back into plain Python numbers (so they print and save cleanly)."""
    cleaned = {}
    for key, value in params.items():
        if isinstance(value, (np.integer, np.floating)):
            value = int(value) if key in INTEGER_PARAMS else float(value)
        cleaned[key] = value
    return cleaned


def make_model(model_name, params, random_state):
    """Create an (untrained) XGBoost or LightGBM regressor with the given settings."""
    params = clean_params(params)
    if model_name == "XGBoost":
        import xgboost as xgb
        return xgb.XGBRegressor(**params, subsample=0.8, colsample_bytree=0.8,
                                random_state=random_state, n_jobs=-1, verbosity=0)
    if model_name == "LightGBM":
        import lightgbm as lgb
        return lgb.LGBMRegressor(**params, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 random_state=random_state, n_jobs=-1, verbose=-1)
    raise ValueError(f"Unknown ML model: {model_name}")


def predict_non_negative(model, X):
    """Demand cannot be negative."""
    return np.clip(model.predict(X), 0, None)


def tune_on_backtests(model_name, fold_tables, backtest_folds, features, config):
    """Try every grid setting on the backtest folds; the lowest average MAE wins."""
    grid_key = "xgboost_grid" if model_name == "XGBoost" else "lightgbm_grid"
    random_state = config["project"]["random_state"]
    rows = []
    for params in ParameterGrid(config["models"][grid_key]):
        fold_mae = []
        for name in backtest_folds:
            train, predict = fold_tables[name]["train"], fold_tables[name]["predict"]
            model = make_model(model_name, params, random_state).fit(train[features], train["demand_lines"])
            fold_mae.append(mean_absolute_error(predict["demand_lines"], predict_non_negative(model, predict[features])))
        rows.append({**params, "backtest_MAE": np.mean(fold_mae)})
    table = pd.DataFrame(rows).sort_values("backtest_MAE").reset_index(drop=True)
    best = clean_params({k: v for k, v in table.iloc[0].items() if k != "backtest_MAE"})
    return table, best


def fit_and_predict_folds(model_name, best_params, fold_tables, features, config):
    """Train the tuned model on each fold's training weeks and predict that fold."""
    models, predictions = {}, {}
    for name, tables in fold_tables.items():
        model = make_model(model_name, best_params, config["project"]["random_state"])
        model.fit(tables["train"][features], tables["train"]["demand_lines"])
        models[name] = model
        predictions[name] = predict_non_negative(model, tables["predict"][features])
    return models, predictions


def permutation_importance(model, X, y, random_state, repeats=10):
    """Increase in MAE when one feature's values are shuffled (written by hand: works for any model)."""
    rng = np.random.default_rng(random_state)
    base_mae = np.mean(np.abs(predict_non_negative(model, X) - y))
    importance = {}
    for feature in X.columns:
        increases = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[feature] = rng.permutation(shuffled[feature].values)
            increases.append(np.mean(np.abs(predict_non_negative(model, shuffled) - y)) - base_mae)
        importance[feature] = np.mean(increases)
    return pd.Series(importance).sort_values(ascending=False)
