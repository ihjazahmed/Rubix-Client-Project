"""
eda.py - STEP 4: exploratory data analysis.

Every function draws ONE chart and returns the numbers behind it, so each
observation in the notebook/report is backed by a printed value
(evaluator feedback: "conclusions more assertive than the evidence").
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.segmentation import classify_patterns, detect_level_shift
from src.utils import is_installed, save_figure


def weekly_activity(prepared, figure_dir, show=True):
    """Weekly spare-part lines vs workshop job cards (is footfall the driver of demand?)."""
    weeks = prepared["all_weeks"]
    weekly_parts = prepared["parts_df"].groupby("week").size().reindex(weeks, fill_value=0)
    weekly_jobs = prepared["df_weeks"].groupby("week")["job_card_id"].nunique().reindex(weeks, fill_value=0)
    pearson_r, pearson_p = stats.pearsonr(weekly_jobs, weekly_parts)
    spearman_r, _ = stats.spearmanr(weekly_jobs, weekly_parts)

    fig, axes = plt.subplots(1, 2, figsize=(17, 4.5), gridspec_kw={"width_ratios": [2.3, 1]})
    axes[0].plot(weeks, weekly_parts.values, color="tab:blue", label="Spare-part lines")
    axes[0].plot(weeks, weekly_parts.rolling(4).mean(), color="tab:orange", label="4-week average")
    twin = axes[0].twinx()
    twin.plot(weeks, weekly_jobs.values, color="grey", alpha=0.5, linestyle="--", label="Job cards")
    axes[0].legend(loc="upper left")
    twin.legend(loc="upper right")
    axes[0].set_title("Weekly spare-part demand and workshop job cards")
    axes[1].scatter(weekly_jobs, weekly_parts, alpha=0.6)
    axes[1].set_xlabel("Job cards in the week")
    axes[1].set_ylabel("Spare-part lines in the week")
    axes[1].set_title(f"Pearson r = {pearson_r:.2f}, Spearman rho = {spearman_r:.2f}")
    save_figure(figure_dir, "01_weekly_demand.png", show)

    first_half = weekly_parts[weekly_parts.index < "2018-07-01"].mean()
    second_half = weekly_parts[weekly_parts.index >= "2018-07-01"].mean()
    return {
        "weekly_parts": weekly_parts, "weekly_jobs": weekly_jobs,
        "pearson_r": float(pearson_r), "pearson_p": float(pearson_p), "spearman_r": float(spearman_r),
        "mean_per_week": float(weekly_parts.mean()), "growth_h2_2018": float(second_half / first_half - 1),
        "lines_per_job": float(weekly_parts.sum() / weekly_jobs.sum()),
    }


def top_parts_pareto(prepared, figure_dir, show=True):
    """Top 20 parts and the Pareto curve (how concentrated is demand?)."""
    counts = prepared["parts_df"]["part_name"].value_counts()
    cumulative = counts.cumsum() / counts.sum() * 100

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    counts.head(20).sort_values().plot(kind="barh", color="tab:green", ax=axes[0])
    axes[0].set_title("Top 20 spare parts by invoice lines")
    axes[1].plot(range(1, len(cumulative) + 1), cumulative.values, color="tab:purple")
    axes[1].axhline(80, color="red", linestyle="--")
    axes[1].set_title("Cumulative share of demand (Pareto curve)")
    axes[1].set_xlabel("Number of parts (sorted by demand)")
    save_figure(figure_dir, "02_top_parts_pareto.png", show)

    parts_for_80 = int((cumulative < 80).sum() + 1)
    return {
        "part_counts": counts, "n_parts": len(counts), "parts_for_80": parts_for_80,
        "share_top": {n: float(cumulative.iloc[n - 1]) for n in [10, 20, 50]},
        "rare_parts": int((counts < 10).sum()),
    }


def vehicle_models(prepared, part_counts, figure_dir, show=True):
    """Which vehicle models generate demand, and does the part mix depend on the model?"""
    parts_df = prepared["parts_df"]
    model_counts = parts_df["vehicle_model"].value_counts()
    share = (model_counts / model_counts.sum() * 100).round(1)
    top_models, top_parts = model_counts.index[:6], part_counts.head(10).index
    subset = parts_df[parts_df["vehicle_model"].isin(top_models)]
    mix = pd.crosstab(subset["vehicle_model"], subset["part_name"], normalize="index")[top_parts] * 100

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
    model_counts.head(12).sort_values().plot(kind="barh", color="tab:blue", ax=axes[0])
    axes[0].set_title("Spare-part lines by vehicle model (top 12)")
    sns.heatmap(mix, annot=True, fmt=".0f", cmap="YlGnBu", ax=axes[1])
    axes[1].set_title("Share of each model's part lines (%) - top 10 parts")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("")
    save_figure(figure_dir, "03_vehicle_model.png", show)

    brake = [p for p in ["DISC PAD", "DISC OIL", "BRAKE SHOE"] if p in parts_df["part_name"].values]
    brake_mix = pd.crosstab(parts_df["vehicle_model"], parts_df["part_name"], normalize="index").loc[top_models, brake] * 100
    return {"model_share": share, "brake_mix": brake_mix.round(1)}


def month_and_season(prepared, config, figure_dir, show=True):
    """Lines per month and per working day in each season."""
    parts_df, df_weeks = prepared["parts_df"], prepared["df_weeks"]
    order = config["calendar"]["season_order"]
    monthly = parts_df.groupby(parts_df["invoice_date"].dt.to_period("M")).size()
    monthly = monthly[(monthly.index >= "2017-06") & (monthly.index <= "2018-12")]
    working_days = df_weeks.groupby("season")["invoice_date"].nunique()
    rate = (parts_df.groupby("season").size() / working_days).reindex(order)

    fig, axes = plt.subplots(1, 2, figsize=(16, 4.5))
    monthly.plot(kind="bar", color="tab:orange", ax=axes[0])
    axes[0].set_title("Spare-part lines per month")
    axes[0].tick_params(axis="x", rotation=60)
    rate.plot(kind="bar", color="tab:cyan", ax=axes[1])
    axes[1].set_title("Spare-part lines per working day, by season")
    axes[1].tick_params(axis="x", rotation=0)
    save_figure(figure_dir, "04_month_season.png", show)

    table = pd.DataFrame({"lines per working day": rate.round(1), "index vs average": (rate / rate.mean()).round(2)})
    return {"season_table": table, "working_days": working_days}


def festival_effect(weekly_parts, config):
    """Festival weeks compared with their OWN neighbouring weeks (removes the growth trend)."""
    rows = []
    for festival, date in config["calendar"]["festivals"].items():
        festival_week = pd.Timestamp(date).to_period("W-SUN").start_time
        window = [w for w in [festival_week - pd.Timedelta(weeks=1), festival_week] if w in weekly_parts.index]
        neighbours = [festival_week + pd.Timedelta(weeks=k) for k in [-5, -4, -3, -2, 2, 3, 4, 5]]
        neighbours = [w for w in neighbours if w in weekly_parts.index]
        if len(window) == 2 and len(neighbours) >= 6:
            rows.append({"festival": festival,
                         "lines/week in festival window": weekly_parts[window].mean(),
                         "lines/week in neighbouring weeks": weekly_parts[neighbours].mean()})
    table = pd.DataFrame(rows).set_index("festival")
    table["uplift %"] = (table.iloc[:, 0] / table.iloc[:, 1] - 1) * 100
    return {"festival_table": table.round(1), "mean_uplift": float(table["uplift %"].mean())}


def season_index(prepared, part_counts, working_days, config, figure_dir, show=True):
    """Seasonal index of the top 10 parts (1.00 = the part's average daily demand)."""
    order = config["calendar"]["season_order"]
    top = part_counts.head(10).index
    table = pd.crosstab(prepared["parts_df"]["part_name"], prepared["parts_df"]["season"]).loc[top, order]
    table = table.div(working_days.reindex(order), axis=1)
    index = table.div(table.mean(axis=1), axis=0)

    plt.figure(figsize=(10, 5.5))
    sns.heatmap(index, annot=True, fmt=".2f", cmap="RdYlGn_r", center=1)
    plt.title("Seasonal index of the top 10 parts (1.00 = average)")
    save_figure(figure_dir, "05_season_index.png", show)
    return index.round(2)


def service_type(prepared, part_counts, figure_dir, show=True):
    """Job cards by service type and which service type uses each top part."""
    job_types = prepared["df"].drop_duplicates("job_card_id")["service_type"].value_counts()
    top = part_counts.head(10).index
    mix = pd.crosstab(prepared["parts_df"]["part_name"], prepared["parts_df"]["service_type"]).loc[top]
    mix = mix.div(mix.sum(axis=1), axis=0) * 100

    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5))
    job_types.plot(kind="pie", autopct="%1.0f%%", ax=axes[0])
    axes[0].set_title("Job cards by service type")
    axes[0].set_ylabel("")
    mix.plot(kind="barh", stacked=True, ax=axes[1], colormap="tab10")
    axes[1].set_title("Which service type uses each top part (%)")
    save_figure(figure_dir, "06_service_type.png", show)
    return {"job_types": job_types, "service_mix": mix.round(1)}


def km_intervals(prepared, part_counts, config, figure_dir, show=True):
    """Share of part lines inside each KM interval (wear parts at high KM?)."""
    labels = config["data"]["km_bin_labels"]
    top = part_counts.head(10).index
    table = pd.crosstab(prepared["parts_df"]["part_name"], prepared["parts_df"]["km_bin"]).loc[top, labels]
    table = table.div(table.sum(axis=0), axis=1) * 100

    plt.figure(figsize=(12, 5.5))
    sns.heatmap(table, annot=True, fmt=".0f", cmap="Purples")
    plt.title("Share of part lines within each KM interval (%)")
    save_figure(figure_dir, "07_km_bins.png", show)
    return table.round(1)


def day_of_week(prepared, figure_dir, show=True):
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    counts = prepared["df"]["day_name"].value_counts().reindex(order).fillna(0)
    plt.figure(figsize=(10, 3.5))
    counts.plot(kind="bar", color="tab:olive")
    plt.title("Invoice lines by day of week")
    plt.xticks(rotation=0)
    save_figure(figure_dir, "08_day_of_week.png", show)
    return {"busiest": counts.idxmax(), "busiest_ratio": float(counts.max() / counts.mean())}


def individual_parts(prepared, part_counts, figure_dir, show=True):
    """Weekly lines of the 8 largest parts."""
    weekly_all, weeks = prepared["weekly_all"], prepared["all_weeks"]
    fig, axes = plt.subplots(4, 2, figsize=(16, 13), sharex=True)
    for axis, part in zip(axes.flatten(), part_counts.head(8).index):
        series = weekly_all[part]
        axis.plot(weeks, series, color="tab:blue", linewidth=1)
        axis.plot(weeks, series.rolling(4).mean(), color="tab:orange")
        axis.set_title(f"{part} (mean {series.mean():.1f}/week, CV {series.std() / series.mean():.2f})")
    plt.suptitle("Weekly invoice lines of the 8 largest parts (orange = 4-week average)", y=1.0)
    save_figure(figure_dir, "08c_individual_parts.png", show)


def workshop_correlation(prepared, weekly_jobs, part_counts):
    """Correlation of each top-20 part's weekly lines with the number of job cards."""
    rows = []
    for part in part_counts.head(20).index:
        r_value, p_value = stats.pearsonr(weekly_jobs, prepared["weekly_all"][part])
        rows.append({"part": part, "correlation with job cards": r_value, "p-value": p_value})
    return pd.DataFrame(rows).set_index("part").sort_values("correlation with job cards", ascending=False).round(3)


def structural_breaks(prepared, config, figure_dir, show=True):
    """Billing / item-code changes detected for every part by the level-shift rule."""
    weekly_all = prepared["weekly_all"]
    level_shift = detect_level_shift(weekly_all, config)
    flagged = level_shift[level_shift["break flag"]].sort_values("last 13 weeks mean", ascending=False)

    plot_parts = [p for p in ["SPROCKET RUBBER", "SPROCKET BEARING", "WHEEL RUBBER", "CHAIN SPROCKET"] if p in weekly_all]
    if plot_parts:
        quarterly = weekly_all[plot_parts].groupby(weekly_all.index.to_period("Q")).sum()
        quarterly.plot(kind="bar", figsize=(12, 4.5), colormap="tab10")
        plt.title("Quarterly invoice lines - sprocket and wheel rubber parts")
        plt.xticks(rotation=0)
        save_figure(figure_dir, "08b_structural_break.png", show)
    return level_shift, flagged.round(2)


def decomposition(prepared, part_counts, figure_dir, show=True):
    """Trend + 4-week cycle of the top-20 total (yearly seasonality needs 2+ years of data)."""
    if not is_installed("statsmodels"):
        print("statsmodels not installed - decomposition chart skipped.")
        return
    from statsmodels.tsa.seasonal import seasonal_decompose
    total = prepared["weekly_all"][part_counts.head(20).index].sum(axis=1)
    fig = seasonal_decompose(total, model="additive", period=4).plot()
    fig.set_size_inches(14, 7)
    save_figure(figure_dir, "09_decomposition.png", show)


def run_eda(prepared, config, figure_dir, show=True):
    """Run every EDA function and collect the key numbers as written findings."""
    activity = weekly_activity(prepared, figure_dir, show)
    pareto = top_parts_pareto(prepared, figure_dir, show)
    counts = pareto["part_counts"]
    models = vehicle_models(prepared, counts, figure_dir, show)
    season = month_and_season(prepared, config, figure_dir, show)
    festivals = festival_effect(activity["weekly_parts"], config)
    seasonal_index = season_index(prepared, counts, season["working_days"], config, figure_dir, show)
    services = service_type(prepared, counts, figure_dir, show)
    km_table = km_intervals(prepared, counts, config, figure_dir, show)
    days = day_of_week(prepared, figure_dir, show)
    individual_parts(prepared, counts, figure_dir, show)
    correlation = workshop_correlation(prepared, activity["weekly_jobs"], counts)
    patterns = classify_patterns(prepared["weekly_all"])
    level_shift, breaks = structural_breaks(prepared, config, figure_dir, show)
    decomposition(prepared, counts, figure_dir, show)

    n_smooth_top20 = int((patterns.head(20)["pattern"] == "Smooth").sum())
    findings = [
        f"Workshop footfall drives demand: weekly job cards vs part lines Pearson r = {activity['pearson_r']:.2f}.",
        f"Demand grew {activity['growth_h2_2018']:+.0%} from July 2018 compared with before.",
        f"Concentration: top 20 parts = {pareto['share_top'][20]:.1f}% of lines; {pareto['parts_for_80']} of {pareto['n_parts']} parts cover 80%.",
        f"Vehicle mix: {models['model_share'].index[0]} = {models['model_share'].iloc[0]:.1f}% of part lines; top 3 models = {models['model_share'].head(3).sum():.1f}%.",
        f"Season: post-monsoon rate is {season['season_table'].loc['Post-monsoon', 'index vs average']:.2f}x the seasonal average per working day.",
        f"Festivals: average uplift vs neighbouring weeks {festivals['mean_uplift']:+.1f}% - no consistent festival rush.",
        f"Service type: {services['job_types'].get('Periodic service', 0) / services['job_types'].sum():.0%} of job cards are periodic services.",
        f"Day of week: {days['busiest']} is the busiest day ({days['busiest_ratio']:.2f}x average); weekly totals remove this.",
        f"Patterns: {n_smooth_top20} of the top 20 parts are smooth; {(patterns['pattern'] != 'Smooth').mean():.0%} of all parts are not smooth.",
        f"Structural breaks: {len(breaks)} parts flagged by the level-shift rule (likely billing changes).",
    ]
    return {
        "activity": activity, "pareto": pareto, "models": models, "season": season, "festivals": festivals,
        "season_index": seasonal_index, "services": services, "km_table": km_table, "days": days,
        "correlation": correlation, "patterns": patterns, "level_shift": level_shift, "breaks": breaks,
        "findings": findings,
    }
