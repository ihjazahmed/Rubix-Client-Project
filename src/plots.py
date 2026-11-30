"""
plots.py - charts of the modelling results (EDA charts are in eda.py).
"""

import matplotlib.pyplot as plt
import seaborn as sns

from src.utils import save_figure


def model_comparison(mae_by_fold, test_metrics, folds, figure_dir, show=True):
    order = mae_by_fold.index[::-1]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
    mae_by_fold[list(folds)].loc[order].plot(kind="barh", ax=axes[0])
    axes[0].set_title("MAE per fold - lower is better")
    axes[0].set_ylabel("")
    test_metrics["Bias"].loc[order].plot(kind="barh", ax=axes[1], color="tab:purple")
    axes[1].axvline(0, color="black")
    axes[1].set_title("Bias on the test fold (negative = under-forecast)")
    axes[1].set_ylabel("")
    test_metrics["MASE"].loc[order].plot(kind="barh", ax=axes[2], color="tab:green")
    axes[2].axvline(1, color="red", linestyle="--")
    axes[2].set_title("MASE on the test fold (below 1 = beats naive)")
    axes[2].set_ylabel("")
    save_figure(figure_dir, "12_model_comparison.png", show)


def actual_vs_forecast(demand, test_predictions, parts, champion, other, test_start, figure_dir, show=True):
    fig, axes = plt.subplots(3, 2, figsize=(16, 11))
    for axis, part in zip(axes.flatten(), parts[:6]):
        part_test = test_predictions[test_predictions["part_name"] == part].set_index("week")
        axis.plot(demand.index, demand[part], color="black", label="Actual")
        axis.plot(part_test.index, part_test[champion], color="tab:red", marker="o", label=f"{champion} (selected)")
        if other and other in part_test:
            axis.plot(part_test.index, part_test[other], color="tab:blue", linestyle="--", label=other)
        axis.axvline(test_start, color="grey", linestyle=":")
        axis.set_title(part)
        axis.legend(fontsize=8)
    plt.suptitle("Actual weekly lines and test-fold forecasts", y=1.0)
    save_figure(figure_dir, "13_actual_vs_forecast.png", show)


def feature_importance(importance, model_name, figure_dir, show=True):
    plt.figure(figsize=(9, 6))
    importance.head(15).sort_values().plot(kind="barh", color="tab:green")
    plt.title(f"{model_name}: permutation importance (increase in MAE when shuffled)")
    plt.xlabel("Increase in MAE (lines)")
    save_figure(figure_dir, "10_feature_importance.png", show)


def lstm_learning_curve(history, figure_dir, show=True):
    plt.figure(figsize=(9, 3.5))
    plt.plot(history["loss"], label="Training loss")
    plt.plot(history["val_loss"], label="Early-stopping loss")
    plt.title("LSTM learning curve (Test fold)")
    plt.xlabel("Epoch")
    plt.legend()
    save_figure(figure_dir, "11_lstm_learning_curve.png", show)


def inventory_tradeoff(simulation, champion, figure_dir, show=True):
    fig, axis = plt.subplots(figsize=(10, 5.5))
    for policy, row in simulation.iterrows():
        selected = policy == f"{champion} + safety stock"
        axis.scatter(row["Avg stock on hand (units per part)"], row["Fill rate %"], s=140 if selected else 60,
                     color="tab:red" if selected else "tab:blue", alpha=0.8)
        axis.annotate(policy.replace(" + safety stock", ""), (row["Avg stock on hand (units per part)"], row["Fill rate %"]),
                      textcoords="offset points", xytext=(5, 4), fontsize=8)
    axis.set_xlabel("Average stock on hand per part (units) - lower is better")
    axis.set_ylabel("Fill rate % - higher is better")
    axis.set_title("JIT trade-off on the test fold: availability vs stock held")
    save_figure(figure_dir, "15_inventory_tradeoff.png", show)


def target_chart(target_table, tradeoff, champion, target_pct, figure_dir, show=True):
    """Left: change in events vs the naive baselines (target line at -20%).
    Right: stockout vs overstock events for a range of service levels (diagnostic)."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    pivot = target_table.pivot(index="event", columns="baseline", values="change %")
    pivot.plot(kind="bar", ax=axes[0], color=["tab:blue", "tab:grey"])
    axes[0].axhline(-target_pct, color="red", linestyle="--", label=f"target: -{target_pct}%")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title(f"{champion}: change in events vs naive (below the red line = target met)")
    axes[0].set_ylabel("Change in events %")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(fontsize=8)
    for model_name, group in tradeoff.groupby("model", sort=False):
        axes[1].plot(group["Stockout events"], group["Overstock events"], marker="o",
                     linewidth=3 if model_name == champion else 1.5, label=model_name)
        for _, row in group.iterrows():
            axes[1].annotate(f"z={row['z']}", (row["Stockout events"], row["Overstock events"]), fontsize=7,
                             textcoords="offset points", xytext=(3, 3))
    axes[1].set_xlabel("Stockout events (part-weeks)")
    axes[1].set_ylabel("Overstock events (part-weeks)")
    axes[1].set_title("Trade-off across service levels z (test fold, diagnostic only)")
    axes[1].legend(fontsize=8)
    save_figure(figure_dir, "15b_target_check.png", show)


def recursive_error(recursive_mae, champion, figure_dir, show=True):
    plt.figure(figsize=(10, 4.5))
    for method in recursive_mae.columns:
        plt.plot(recursive_mae.index, recursive_mae[method], marker="o", label=method,
                 linewidth=3 if method == champion else 1.5)
    plt.xlabel("Weeks ahead")
    plt.ylabel("MAE (lines per part-week)")
    plt.title("Recursive multi-week forecast: error by horizon (average of 2 origins)")
    plt.legend()
    save_figure(figure_dir, "16_recursive_backtest.png", show)


def forecast_heatmap(forecast_file, champion, service_centre, figure_dir, show=True):
    pivot = forecast_file[forecast_file["segment"] == "A"].pivot(index="part_name", columns="week", values="predicted_demand")
    plt.figure(figsize=(16, 7.5))
    sns.heatmap(pivot, cmap="Blues", annot=True, fmt=".0f", cbar_kws={"label": "Invoice lines"})
    plt.title(f"A-class forecast for the next weeks ({champion}, service centre {service_centre})")
    plt.xlabel("Week starting")
    plt.ylabel("")
    save_figure(figure_dir, "14_future_forecast_heatmap.png", show)
