"""
train.py - STEP 6: train every model on every fold, and later the final model package.
"""

import time

import joblib
import numpy as np
import pandas as pd

from src.evaluation import backtest_fold_names
from src.features import build_features, validate_feature_schema
from src.inventory import error_sigma, z_values
from src.models import ML_MODELS, REQUIRED_LIBRARY
from src.models import baselines, deep_learning, ml, statistical
from src.utils import is_installed

ALWAYS_RUN = ["Naive", "Moving average (4 weeks)"]   # needed for the target check and as fallback


def available_models(config):
    """Enabled models whose library is installed. Missing libraries are reported, not hidden."""
    enabled = list(dict.fromkeys(ALWAYS_RUN + config["models"]["enabled"]))
    available, skipped = [], {}
    for model_name in enabled:
        library = REQUIRED_LIBRARY.get(model_name)
        if library and not is_installed(library):
            skipped[model_name] = library
        else:
            available.append(model_name)
    return available, skipped


def run_fold_models(demand, parts, folds, fold_tables, features, model_names, config):
    """Walk-forward one-week-ahead predictions of every model on every fold.

    Returns fold_predictions (one table per fold, one column per model) and the extra
    objects needed later (tuned settings, trained fold models, LSTM bundles ...).
    """
    fold_predictions = {name: tables["predict"][["week", "part_name", "demand_lines"]].copy()
                        for name, tables in fold_tables.items()}
    extras = {"best_params": {}, "tuning_tables": {}, "fold_models": {}, "lstm_bundles": {},
              "lstm_history": {}, "sarima_orders": {}, "seconds": {}}

    def add(name, frame):
        fold_predictions[name] = fold_predictions[name].merge(frame, on=["week", "part_name"], how="left")

    for model_name in model_names:
        start = time.time()
        if model_name in ["Naive", "Moving average (4 weeks)"]:
            for name, tables in fold_tables.items():
                fold_predictions[name][model_name] = baselines.naive_and_moving_average(tables["predict"])[model_name]

        elif model_name == "SBA":
            for name, fold in folds.items():
                add(name, baselines.sba_fold_predictions(demand, parts, fold["predict_weeks"], config["models"]["sba_alpha"]))

        elif model_name == "SARIMA":
            for name, fold in folds.items():
                frame, orders = statistical.sarima_fold_predictions(demand, parts, fold, config)
                extras["sarima_orders"][name] = orders
                add(name, frame)

        elif model_name == "Prophet":
            for name, fold in folds.items():
                add(name, statistical.prophet_fold_predictions(demand, parts, fold, config))

        elif model_name in ML_MODELS:
            table, best = ml.tune_on_backtests(model_name, fold_tables, backtest_fold_names(folds), features, config)
            extras["tuning_tables"][model_name], extras["best_params"][model_name] = table, best
            models, predictions = ml.fit_and_predict_folds(model_name, best, fold_tables, features, config)
            for name in folds:
                extras["fold_models"][(model_name, name)] = models[name]
                fold_predictions[name][model_name] = predictions[name]

        elif model_name == "LSTM":
            for name, fold in folds.items():
                frame, bundle, history = deep_learning.lstm_fold_predictions(demand, parts, fold, config)
                extras["lstm_bundles"][name], extras["lstm_history"][name] = bundle, history
                add(name, frame)
        extras["seconds"][model_name] = round(time.time() - start, 1)
        print(f"  {model_name:<26} done in {extras['seconds'][model_name]:>6.1f} s")

    # Every model must have a prediction for every part-week of every fold
    for name, predictions in fold_predictions.items():
        assert predictions[model_names].notna().all().all(), f"missing predictions in {name}"
    return fold_predictions, extras


def train_final_package(weekly_all, prod_a_parts, signal_features, features, champion, challenger,
                        selection_reason, fold_predictions, extras, tail_method, config, paths, run_info):
    """Retrain on ALL weeks and save everything needed to produce the next forecast in one .joblib file.

    The best boosting model is always saved as the CHALLENGER for the monthly champion-challenger review.
    """
    prod_codes = {part: code for code, part in enumerate(prod_a_parts)}
    prod_demand = weekly_all[prod_a_parts].astype(float)
    part_level = prod_demand.mean()
    full = build_features(prod_demand, signal_features, part_level, prod_codes, config)
    full = full[full["week"] >= weekly_all.index[config["evaluation"]["warmup_weeks"]]].reset_index(drop=True)
    validate_feature_schema(full[features], features, "final training")

    random_state = config["project"]["random_state"]
    trained = {}
    for model_name in {m for m in [champion, challenger] if m in ML_MODELS}:
        trained[model_name] = ml.make_model(model_name, extras["best_params"][model_name], random_state) \
            .fit(full[features], full["demand_lines"])

    lstm_bundle, lstm_path = None, None
    if champion == "LSTM":
        model, scale, _ = deep_learning.train_lstm(prod_demand, prod_a_parts, weekly_all.index, config)
        lstm_path = paths["models_dir"] / "lstm_champion.keras"
        model.save(lstm_path)
        lstm_bundle = (model, scale)

    # Safety-stock sigma: champion's out-of-sample errors in the latest 26 weeks (Backtest 2 + Test).
    # Parts without such errors (new A-class parts) get a Poisson approximation sqrt(mean).
    recent_sigma = error_sigma(fold_predictions, champion, list(fold_predictions)[-2:])
    sigma = pd.Series({part: recent_sigma.get(part, np.nan) for part in prod_a_parts}, dtype=float)
    missing = sigma.isna()
    sigma[missing] = np.sqrt(prod_demand.tail(13).mean()[missing].clip(lower=0.5))

    package = {
        "model_name": champion,
        "selection_rule": "lowest mean MAE over Backtest 1 and 2; within 2% -> lower RMSE",
        "selection_reason": selection_reason,
        "model": trained.get(champion),               # None for rule-based or refit-at-forecast methods
        "model_params": extras["best_params"].get(champion),
        "lstm_path": str(lstm_path.relative_to(paths["project_dir"])) if lstm_path else None,
        "challenger_name": challenger,
        "challenger_model": trained.get(challenger),
        "challenger_params": extras["best_params"].get(challenger),
        "features": features,
        "a_parts": prod_a_parts,
        "part_codes": prod_codes,
        "part_level": part_level.to_dict(),
        "safety_stock_sigma": sigma.to_dict(),
        "z_by_part": dict(zip(prod_a_parts, z_values(prod_a_parts, config).tolist())),
        "tail_method": tail_method,
        "config": config,
        "trained_until_week": str(weekly_all.index[-1].date()),
        "service_centre": config["project"]["service_centre"],
        "demand_unit": "invoice lines per week (proxy for units; no quantity column in the data)",
        **run_info,
    }
    model_path = paths["models_dir"] / "inventory_forecast_model.joblib"
    joblib.dump(package, model_path)

    # Reload and confirm the saved model predicts exactly like the one in memory
    loaded = joblib.load(model_path)
    check_X = full[features].tail(len(prod_a_parts))
    reload_ok = all(np.allclose(loaded[key].predict(check_X), trained[name].predict(check_X))
                    for key, name in [("model", champion), ("challenger_model", challenger)] if name in trained)
    return {"package": loaded, "path": model_path, "trained": trained, "lstm_bundle": lstm_bundle,
            "sigma": sigma, "part_level": part_level, "part_codes": prod_codes, "reload_ok": bool(reload_ok)}
