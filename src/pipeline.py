"""
pipeline.py - the whole project as numbered steps.

Each step takes the `state` dictionary, adds its results to it and returns it.
`main.py` runs all steps in one go; the submission notebook runs the SAME steps
one by one and displays the results in between. So the notebook and the script
can never disagree.

    step_01_setup             config, paths, environment
    step_02_load_data         raw data (kept unchanged) + checksum
    step_03_data_quality      checks before cleaning
    step_04_prepare_data      cleaning + weekly demand table + decision log
    step_05_eda               exploratory analysis
    step_06_design            A/B/C segments, folds, features
    step_07_models            train + evaluate all models, apply the selection rule
    step_08_inventory         stock simulation + 20% target check + sensitivity
    step_09_tail_parts        B- and C-class strategy
    step_10_recursive         validate the 12-week (recursive) forecast
    step_11_final_forecast    final model package + forecast file
    step_12_save_and_check    summary files + consistency checks (assert)
    step_13_report            PDF project report
"""

import numpy as np
import pandas as pd

from src import (data_loader, data_quality, eda, evaluation, features, forecasting, inventory,
                 plots, preprocessing, segmentation, tail_parts, train)
from src.config import get_paths, load_config
from src.models import ML_MODELS
from src.models.ml import permutation_importance
from src.utils import environment_info, print_header, save_json, table_to_records

SELECTED_LABEL = "Moving average (4 weeks)"


# ============================================================================= 1
def step_01_setup(config=None, show_figures=True):
    config = config or load_config()
    paths = get_paths(config)
    np.random.seed(config["project"]["random_state"])
    environment = environment_info()
    save_json(environment, paths["outputs_dir"] / "environment.json")
    save_json(config, paths["outputs_dir"] / "config_used.json")
    print(f"Project folder: {paths['project_dir']}")
    print(f"Python {environment['python']} | {environment['platform']}")
    return {"config": config, "paths": paths, "environment": environment, "show": show_figures}


# ============================================================================= 2
def step_02_load_data(state):
    raw_df, md5 = data_loader.load_raw_data(state["paths"]["raw_data"])
    state.update(raw_df=raw_df, data_md5=md5, raw_fingerprint=data_loader.raw_fingerprint(raw_df),
                 db_check=data_loader.database_cross_check(raw_df, state["config"]))
    print(f"Loaded {raw_df.shape[0]:,} rows x {raw_df.shape[1]} columns | MD5 {md5}")
    print(state["db_check"])
    return state


# ============================================================================= 3
def step_03_data_quality(state):
    raw_df, config = state["raw_df"], state["config"]
    figure_dir, show = state["paths"]["figures_dir"], state["show"]
    state["quality"] = {
        "overview": data_quality.overview(raw_df),
        "dates": data_quality.check_dates(raw_df, config, figure_dir, show),
        "km": data_quality.check_km_readings(raw_df, config, figure_dir, show),
        "duplicates": data_quality.check_duplicates(raw_df),
        "service_centre": data_quality.check_service_centre(raw_df, config),
    }
    return state


# ============================================================================= 4
def step_04_prepare_data(state):
    prepared = preprocessing.prepare_data(state["raw_df"], state["config"])
    paths = state["paths"]
    prepared["classification"]["review"].to_csv(paths["outputs_dir"] / "classification_review.csv", index=False)
    prepared["weekly_all"].to_csv(paths["processed_dir"] / "weekly_demand_by_part.csv")
    log = preprocessing.decision_log(prepared, state["quality"], state["config"], state["data_md5"], len(state["raw_df"]))
    log.to_csv(paths["outputs_dir"] / "data_quality_decision_log.csv", index=False)
    state.update(prepared=prepared, decision_log=log)
    info = prepared["info"]
    print(f"{info['n_weeks']} full weeks | {info['n_parts']} spare parts | {info['spare_part_lines']:,} spare-part lines")
    return state


# ============================================================================= 5
def step_05_eda(state):
    state["eda"] = eda.run_eda(state["prepared"], state["config"], state["paths"]["figures_dir"], state["show"])
    for number, finding in enumerate(state["eda"]["findings"], start=1):
        print(f"{number:>2}. {finding}")
    return state


# ============================================================================= 6
def step_06_design(state):
    """Segments (from PRE-TEST weeks only, no look-ahead), folds and the feature tables."""
    config, prepared = state["config"], state["prepared"]
    weekly_all, all_weeks = prepared["weekly_all"], prepared["all_weeks"]
    folds = evaluation.make_folds(all_weeks, config)
    pre_test = folds["Test"]["train_weeks"]

    segment = segmentation.segment_parts(weekly_all.loc[pre_test], config)
    a_parts = segment[segment == "A"].index.tolist()
    b_parts = segment[segment == "B"].index.tolist()
    c_parts = segment[segment == "C"].index.tolist()

    demand = weekly_all[a_parts].astype(float)
    part_codes = {part: code for code, part in enumerate(a_parts)}
    raw_signals = features.weekly_workshop_signals(prepared, config)
    signal_features = features.make_signal_features(raw_signals, config)
    example = features.build_features(demand, signal_features, demand.mean(), part_codes, config)
    feature_list = features.feature_columns(example)
    fold_tables = features.build_fold_tables(demand, signal_features, folds, part_codes, feature_list, config)

    state["design"] = {
        "folds": folds, "fold_table": evaluation.fold_table(folds), "segment": segment,
        "segment_summary": segmentation.segment_summary(segment, weekly_all.loc[pre_test]),
        "a_parts": a_parts, "b_parts": b_parts, "c_parts": c_parts,
        "new_in_test": [p for p in weekly_all.columns if p not in segment.index],
        "demand": demand, "part_codes": part_codes, "raw_signals": raw_signals, "signal_features": signal_features,
        "features": feature_list, "fold_tables": fold_tables,
    }
    print(f"A-class parts: {len(a_parts)} | B: {len(b_parts)} | C: {len(c_parts)} | features: {len(feature_list)}")
    return state


# ============================================================================= 7
def step_07_models(state):
    config, design = state["config"], state["design"]
    folds, parts, demand = design["folds"], design["a_parts"], design["demand"]
    figure_dir, show = state["paths"]["figures_dir"], state["show"]

    model_names, skipped = train.available_models(config)
    for model_name, library in skipped.items():
        print(f"  WARNING: {model_name} skipped - library '{library}' is not installed (see requirements.txt)")
    fold_predictions, extras = train.run_fold_models(demand, parts, folds, design["fold_tables"],
                                                     design["features"], model_names, config)

    # --- metrics and the selection rule (backtest folds only)
    fold_metrics = evaluation.metrics_by_fold(fold_predictions, model_names, demand, parts, folds)
    mae_by_fold = evaluation.mae_table(fold_metrics, folds)
    champion, reason, backtest_summary = evaluation.select_champion(
        fold_metrics, folds, config["evaluation"]["selection_tolerance"])
    ml_available = [m for m in ML_MODELS if m in model_names]
    challenger = backtest_summary.loc[ml_available, "MAE"].idxmin() if ml_available else None

    # --- confirmation on the untouched test fold
    test_metrics = fold_metrics[fold_metrics["Fold"] == "Test"].set_index("Model").drop(columns="Fold")
    test_metrics = test_metrics.loc[backtest_summary.index]
    test_predictions = fold_predictions["Test"]
    bootstrap, abs_errors = evaluation.bootstrap_test_mae(
        test_predictions, model_names, champion, len(parts), config["evaluation"]["bootstrap_samples"],
        config["project"]["random_state"])
    wilcoxon = evaluation.wilcoxon_holm(abs_errors, champion)
    per_part = evaluation.per_part_errors(test_predictions, model_names, state["eda"]["patterns"], state["eda"]["level_shift"])
    pattern_wape = evaluation.wape_by_pattern(test_predictions, model_names, state["eda"]["patterns"])

    # --- charts
    plots.model_comparison(mae_by_fold, test_metrics, folds, figure_dir, show)
    other = challenger if champion != challenger else SELECTED_LABEL
    plots.actual_vs_forecast(demand, test_predictions, parts, champion, other,
                             folds["Test"]["predict_weeks"][0], figure_dir, show)
    importance, importance_model = None, None
    if challenger:
        importance_model = champion if champion in ML_MODELS else challenger
        last_backtest = evaluation.backtest_fold_names(folds)[-1]
        table = design["fold_tables"][last_backtest]["predict"]
        importance = permutation_importance(extras["fold_models"][(importance_model, last_backtest)],
                                            table[design["features"]], table["demand_lines"].values,
                                            config["project"]["random_state"])
        plots.feature_importance(importance, importance_model, figure_dir, show)
    if "Test" in extras["lstm_history"]:
        plots.lstm_learning_curve(extras["lstm_history"]["Test"], figure_dir, show)

    state["models"] = {
        "model_names": model_names, "skipped": skipped, "fold_predictions": fold_predictions, "extras": extras,
        "fold_metrics": fold_metrics, "mae_by_fold": mae_by_fold, "backtest_summary": backtest_summary,
        "champion": champion, "selection_reason": reason, "challenger": challenger,
        "test_metrics": test_metrics, "bootstrap": bootstrap, "wilcoxon": wilcoxon, "per_part": per_part,
        "pattern_wape": pattern_wape, "importance": importance, "importance_model": importance_model,
    }
    print(f"\nSELECTED MODEL (champion) = {champion}  ->  {reason}.")
    print(f"Challenger kept for monthly review: {challenger}")
    return state


# ============================================================================= 8
def step_08_inventory(state):
    config, design, models = state["config"], state["design"], state["models"]
    figure_dir, show = state["paths"]["figures_dir"], state["show"]
    champion = models["champion"]
    simulation, sigmas = inventory.run_simulation(
        models["fold_predictions"], models["model_names"], design["a_parts"],
        evaluation.backtest_fold_names(design["folds"]), design["fold_tables"], champion, config)
    target_table, target_met = inventory.target_check(simulation, champion, config)
    compare = list(dict.fromkeys([champion, SELECTED_LABEL, "Naive"] + ([models["challenger"]] if models["challenger"] else [])))
    sensitivity = inventory.sensitivity(models["fold_predictions"], compare, design["a_parts"], sigmas, config)
    tradeoff = inventory.tradeoff_curve(models["fold_predictions"], list(dict.fromkeys([champion, "Naive"])),
                                        design["a_parts"], sigmas, config)

    plots.inventory_tradeoff(simulation, champion, figure_dir, show)
    plots.target_chart(target_table, tradeoff, champion, config["evaluation"]["target_reduction_pct"], figure_dir, show)
    state["inventory"] = {"simulation": simulation, "sigmas": sigmas, "target_table": target_table,
                          "target_met": target_met, "sensitivity": sensitivity, "tradeoff": tradeoff}
    print(f"20% target (both events vs 'Naive + safety stock') met: {target_met}")
    return state


# ============================================================================= 9
def step_09_tail_parts(state):
    config, design = state["config"], state["design"]
    weekly_all = state["prepared"]["weekly_all"].astype(float)
    b_result = tail_parts.evaluate_b_class(weekly_all, design["b_parts"], design["folds"], config)
    tail_table = tail_parts.simulate_tail(weekly_all, design["b_parts"], design["c_parts"], b_result, design["folds"], config)
    test_weeks = design["folds"]["Test"]["predict_weeks"]
    new_lines = weekly_all.loc[test_weeks, design["new_in_test"]].sum().sum()
    state["tail"] = {"b_result": b_result, "tail_table": tail_table,
                     "new_parts_share": float(new_lines / weekly_all.loc[test_weeks].sum().sum())}
    print(f"B-class method: {b_result['method']} ({b_result['reason']})")
    return state


# ============================================================================= 10
def step_10_recursive(state):
    design, models = state["design"], state["models"]
    methods = list(dict.fromkeys([models["champion"], SELECTED_LABEL]
                                 + [m for m in ML_MODELS if m in models["model_names"]]))
    recursive_mae, summary = forecasting.recursive_backtest(
        methods, design["demand"], design["folds"], models["fold_predictions"], models["extras"],
        design["raw_signals"], design["part_codes"], design["features"], state["config"])
    plots.recursive_error(recursive_mae, models["champion"], state["paths"]["figures_dir"], state["show"])
    state["recursive"] = {"mae_by_horizon": recursive_mae, "summary": summary}
    return state


# ============================================================================= 11
def step_11_final_forecast(state):
    config, paths, models = state["config"], state["paths"], state["models"]
    weekly_all = state["prepared"]["weekly_all"]
    segments, prod_a_parts, first_sale = segmentation.final_segments(weekly_all, config)
    run_info = {"data_md5": state["data_md5"], "library_versions": state["environment"]["libraries"]}

    final = train.train_final_package(
        weekly_all, prod_a_parts, state["design"]["signal_features"], state["design"]["features"],
        models["champion"], models["challenger"], models["selection_reason"], models["fold_predictions"],
        models["extras"], state["tail"]["b_result"]["method"], config, paths, run_info)

    forecast_file, a_forecast = forecasting.build_forecast_file(
        weekly_all, segments, first_sale, models["champion"], final, state["tail"]["b_result"]["method"],
        state["tail"]["b_result"]["predictions"], state["design"]["raw_signals"], state["design"]["features"],
        state["eda"]["patterns"], state["eda"]["level_shift"], config)
    forecast_path = paths["outputs_dir"] / "forecast_part_servicecentre_week.csv"
    forecast_file.to_csv(forecast_path, index=False)
    plots.forecast_heatmap(forecast_file, models["champion"], config["project"]["service_centre"],
                           paths["figures_dir"], state["show"])

    # Worked example of the Monday order (stock-on-hand numbers are ILLUSTRATIVE - not in the data)
    example = forecast_file[forecast_file["segment"] == "A"].groupby("part_name").first().head(5)
    example = example[["predicted_demand", "safety_stock", "recommended_stock"]].copy()
    example["stock on hand (EXAMPLE)"] = [10, 3, 25, 0, 6][:len(example)]
    for moq in [1, 5]:
        example[f"order this Monday (MOQ {moq})"] = [inventory.order_quantity(r, s, moq=moq) for r, s in
                                                     zip(example["recommended_stock"], example["stock on hand (EXAMPLE)"])]

    state["final"] = {
        "segments": segments, "segment_counts": segments.value_counts().to_frame("parts"), "final": final,
        "forecast_file": forecast_file, "forecast_path": forecast_path, "a_forecast": a_forecast,
        "order_example": example,
        "safety_scenarios": inventory.safety_stock_scenarios(a_forecast, final["sigma"], prod_a_parts, config),
    }
    print(f"Saved model: {final['path'].relative_to(paths['project_dir'])}")
    print(f"Saved forecast: {forecast_path.relative_to(paths['project_dir'])} ({len(forecast_file):,} rows, "
          f"{forecast_file['part_name'].nunique()} parts)")
    return state


# ============================================================================= 12
def _decision_text(state):
    models, sim = state["models"], state["inventory"]["simulation"]
    champion = models["champion"]
    bt, te, boot = models["backtest_summary"].loc[champion], models["test_metrics"].loc[champion], models["bootstrap"]
    ties = boot.index[~boot["clearly different from champion"] & (boot.index != champion)].tolist()
    selected, naive, rule = sim.loc[f"{champion} + safety stock"], sim.loc["Naive + safety stock"], sim.loc["Rule of thumb: max of last 4 weeks"]
    target_pct = state["config"]["evaluation"]["target_reduction_pct"]
    target_rows = state["inventory"]["target_table"]
    main = target_rows[target_rows["baseline"] == "Naive + safety stock"].set_index("event")["change %"]

    def sim_line(label, row):
        return (f"  {label}: fill rate {row['Fill rate %']:.1f}%, stockout events {int(row['Stockout events'])}, "
                f"overstock events {int(row['Overstock events'])}, avg stock {row['Avg stock on hand (units per part)']:.1f}, "
                f"total cost {row['Total cost']:.0f}")

    return "\n".join([
        f"SELECTED MODEL FOR THE A-CLASS PARTS: {champion}",
        f"Rule: lowest mean MAE over Backtest 1 and 2 (tie within 2% -> lower RMSE). Reason: {models['selection_reason']}.",
        "",
        f"Backtest (selection data): MAE {bt['MAE']:.2f}, RMSE {bt['RMSE']:.2f}, bias {bt['Bias']:+.2f}, MASE {bt['MASE']:.2f}.",
        f"Test fold (confirmation):  MAE {te['MAE']:.2f} (95% CI {boot.loc[champion, '95% CI low']:.2f}-"
        f"{boot.loc[champion, '95% CI high']:.2f}), rank {int(models['test_metrics']['MAE'].rank().loc[champion])} "
        f"of {len(models['test_metrics'])} on test MAE.",
        f"Models the bootstrap cannot separate from it on test MAE: {', '.join(ties) if ties else 'none'}.",
        "",
        "Inventory simulation on the test fold (same policy for every forecast):",
        sim_line(champion, selected), sim_line("Naive", naive), sim_line("Rule of thumb", rule),
        "",
        f"Project target (-{target_pct}% stockout AND overstock events vs Naive + safety stock): "
        f"stockouts {main.get('Stockout events', float('nan')):+.1f}%, overstock {main.get('Overstock events', float('nan')):+.1f}% "
        f"-> {'MET' if state['inventory']['target_met'] else 'NOT MET'}.",
        "",
        f"Challenger kept in the package for monthly comparison: {models['challenger']}.",
        f"B-class method: {state['tail']['b_result']['method']}. C-class: min-max (1 unit if sold recently).",
        f"Models skipped (library missing): {', '.join(models['skipped']) if models['skipped'] else 'none'}.",
    ])


def step_12_save_and_check(state):
    paths, models, inv, final = state["paths"], state["models"], state["inventory"], state["final"]
    out = paths["outputs_dir"]
    champion = models["champion"]

    sim_short = inv["simulation"].rename(index=lambda p: p.replace(" + safety stock", ""))
    report = (models["backtest_summary"].add_prefix("Backtest ")
              .join(models["test_metrics"][["MAE", "RMSE", "Bias", "WAPE %", "MASE"]].add_prefix("Test "))
              .join(models["bootstrap"][["95% CI low", "95% CI high"]].add_prefix("Test MAE "))
              .join(sim_short[["Fill rate %", "Stockout events", "Overstock events",
                               "Avg stock on hand (units per part)", "Total cost"]].add_prefix("Sim ")))
    report["Selected"] = report.index == champion
    report.to_csv(out / "model_comparison_report.csv")
    models["fold_metrics"].to_csv(out / "fold_metrics.csv", index=False)
    inv["simulation"].to_csv(out / "inventory_simulation_test.csv")
    inv["target_table"].to_csv(out / "target_check.csv", index=False)
    inv["sensitivity"].to_csv(out / "inventory_sensitivity.csv", index=False)
    inv["tradeoff"].to_csv(out / "service_level_tradeoff.csv", index=False)
    pd.concat([f.assign(fold=n) for n, f in models["fold_predictions"].items()]).to_csv(out / "all_fold_predictions.csv", index=False)

    decision = _decision_text(state)
    (out / "final_decision.txt").write_text(decision, encoding="utf-8")

    eda_res = state["eda"]
    summary = {
        "champion": champion, "selection_reason": models["selection_reason"], "challenger": models["challenger"],
        "models_compared": models["model_names"], "models_skipped": models["skipped"],
        "best_params": models["extras"]["best_params"], "tail_method": state["tail"]["b_result"]["method"],
        "a_parts_evaluation": state["design"]["a_parts"], "a_parts_production": final["final"]["package"]["a_parts"],
        "segments_evaluation": table_to_records(state["design"]["segment_summary"]),
        "segments_forecast_file": final["segment_counts"]["parts"].to_dict(),
        "folds": {n: [str(f["predict_weeks"].min().date()), str(f["predict_weeks"].max().date())]
                  for n, f in state["design"]["folds"].items()},
        "backtest_summary": table_to_records(models["backtest_summary"]),
        "test_metrics": table_to_records(models["test_metrics"]),
        "mae_by_fold": table_to_records(models["mae_by_fold"]),
        "bootstrap": table_to_records(models["bootstrap"]),
        "wilcoxon": table_to_records(models["wilcoxon"], 5),
        "simulation": table_to_records(inv["simulation"], 3),
        "target_check": inv["target_table"].to_dict(orient="records"), "target_met": inv["target_met"],
        "service_level_tradeoff": inv["tradeoff"].round(2).to_dict(orient="records"),
        "recursive_summary": table_to_records(state["recursive"]["summary"]),
        "tail_backtest": table_to_records(state["tail"]["b_result"]["backtest"]),
        "tail_strategy": table_to_records(state["tail"]["tail_table"], 3),
        "feature_importance": (models["importance"].head(15).round(4).to_dict() if models["importance"] is not None else {}),
        "eda_findings": eda_res["findings"],
        "festival_effect": table_to_records(eda_res["festivals"]["festival_table"], 2),
        "decision_log": state["decision_log"].to_dict(orient="records"),
        "data_info": state["prepared"]["info"],
        "forecast_rows": len(final["forecast_file"]), "data_md5": state["data_md5"],
        "environment": state["environment"], "decision_text": decision,
    }
    save_json(summary, out / "results_summary.json")

    # ---------- consistency checks: code, saved model, forecast file and report must agree
    saved_forecast = pd.read_csv(final["forecast_path"])
    package = final["final"]["package"]
    checks = {
        "Raw data unchanged since loading": data_loader.raw_fingerprint(state["raw_df"]) == state["raw_fingerprint"],
        "Selected model = model in saved package": package["model_name"] == champion,
        "A-class rows in forecast file use the selected model": set(saved_forecast.loc[saved_forecast["segment"] == "A", "method"]) == {champion},
        "Comparison report marks exactly the selected model": report.index[report["Selected"]].tolist() == [champion],
        "Forecast file has the required columns": {"part_name", "service_centre", "week", "predicted_demand"} <= set(saved_forecast.columns),
        "Every spare part with sales is in the forecast file": saved_forecast["part_name"].nunique() == state["prepared"]["weekly_all"].shape[1],
        "No missing or negative forecasts": bool(saved_forecast["predicted_demand"].notna().all() and (saved_forecast["predicted_demand"] >= 0).all()),
        "Reloaded model predicts identically": final["final"]["reload_ok"],
        f"Feature-schema checks passed ({features.SCHEMA_CHECKS['passed']})": features.SCHEMA_CHECKS["passed"] > 0,
    }
    for check, passed in checks.items():
        assert passed, f"Consistency check failed: {check}"
    state["checks"] = pd.DataFrame({"check passed": pd.Series(checks)})
    state["decision_text"] = decision
    print(decision)
    return state


# ============================================================================= 13
def step_13_report(state):
    from src.report import build_pdf_report
    path = build_pdf_report(state["paths"])
    print(f"Saved report: {path.relative_to(state['paths']['project_dir'])}")
    return state


ALL_STEPS = [step_02_load_data, step_03_data_quality, step_04_prepare_data, step_05_eda, step_06_design,
             step_07_models, step_08_inventory, step_09_tail_parts, step_10_recursive, step_11_final_forecast,
             step_12_save_and_check, step_13_report]


def run_pipeline(config=None, show_figures=False):
    """Run every step from raw data to report. Used by main.py."""
    state = step_01_setup(config, show_figures)
    for step in ALL_STEPS:
        print_header(step.__name__.replace("_", " ").upper())
        state = step(state)
    return state
