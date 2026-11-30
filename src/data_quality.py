"""
data_quality.py - STEP 2: check the raw data BEFORE cleaning it.

Every check returns numbers (and sometimes a chart) so that each cleaning
decision in preprocessing.py is backed by evidence (evaluator feedback:
"validate date anomalies, KM outliers, duplicates, single-centre assumption").
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.utils import save_figure


def overview(df):
    """Type, missing values and number of unique values of every column."""
    return pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isnull().sum(),
        "missing %": (df.isnull().mean() * 100).round(2),
        "unique values": df.nunique(),
    })


def check_dates(df, config, figure_dir, show=True):
    """Parse both dates and look for parse errors, future dates, negative turnaround and missing weeks."""
    date_format = config["data"]["date_format"]
    invoice = pd.to_datetime(df["invoice_date"], format=date_format, errors="coerce")
    job_card = pd.to_datetime(df["job_card_date"], format=date_format, errors="coerce")
    turnaround = (invoice - job_card).dt.days       # days the vehicle stayed in the workshop

    weekly_lines = invoice.dt.to_period("W-SUN").value_counts().sort_index()
    all_weeks = pd.period_range(weekly_lines.index.min(), weekly_lines.index.max(), freq="W-SUN")
    all_days = pd.date_range(invoice.min(), invoice.max(), freq="D")

    checks = pd.Series({
        "Invoice dates that failed to parse": int(invoice.isna().sum()),
        "Job card dates that failed to parse": int(job_card.isna().sum()),
        "First invoice date": invoice.min().date(),
        "Last invoice date": invoice.max().date(),
        "Invoice dates in the future": int((invoice > pd.Timestamp(config["data"]["latest_valid_date"])).sum()),
        "Invoice BEFORE job card (negative turnaround)": int((turnaround < 0).sum()),
        "Turnaround of 0 days": int((turnaround == 0).sum()),
        "Turnaround above 7 days": int((turnaround > 7).sum()),
        "Calendar days with no invoice": len(all_days.difference(pd.DatetimeIndex(invoice.unique()))),
        "Weeks with no invoice": len(all_weeks) - len(weekly_lines),
        "Lines dated on a Sunday": int((invoice.dt.dayofweek == 6).sum()),
    }, name="value")

    # Chart: turnaround distribution and lines per week (to spot gaps)
    fig, axes = plt.subplots(1, 2, figsize=(15, 4))
    turnaround.value_counts().sort_index().plot(kind="bar", ax=axes[0], color="tab:blue")
    axes[0].set_yscale("log")
    axes[0].set_title("Turnaround days (invoice date - job card date), log scale")
    axes[0].set_xlabel("Days")
    weekly_lines.index = weekly_lines.index.start_time
    weekly_lines.plot(ax=axes[1], color="tab:grey")
    axes[1].set_title("All invoice lines per week (checking for gaps)")
    save_figure(figure_dir, "00_dates_turnaround.png", show)

    negative_rows = df.loc[turnaround < 0, ["invoice_date", "job_card_date", "vehicle_model", "invoice_line_text"]]
    return {"checks": checks.to_frame(), "negative_turnaround_rows": negative_rows,
            "same_day_share": float((turnaround == 0).mean()), "max_turnaround": int(turnaround.max())}


def check_km_readings(df, config, figure_dir, show=True):
    """Distribution of odometer readings and evidence for the outlier threshold."""
    km = df["current_km_reading"]
    threshold = config["data"]["km_outlier_threshold"]

    q1, q3 = km.quantile(0.25), km.quantile(0.75)
    iqr_fence = q3 + 1.5 * (q3 - q1)
    highest_below = km[km <= threshold].max()
    lowest_above = km[km > threshold].min()

    numbers = pd.Series({
        "IQR upper fence (km)": round(iqr_fence),
        "Lines above the IQR fence": int((km > iqr_fence).sum()),
        "Lines with exactly 0 km": int((km == 0).sum()),
        "Lines above the threshold": int((km > threshold).sum()),
        "Highest reading at or below threshold": highest_below,
        "Lowest reading above threshold": lowest_above,
        "Empty gap around the threshold (km)": lowest_above - highest_below,
        "Distinct values above threshold": km[km > threshold].nunique(),
    }, name="value")
    percentiles = km.quantile([0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.995, 0.999]).round(0).to_frame("km")

    fig, axes = plt.subplots(1, 3, figsize=(17, 4))
    axes[0].hist(km, bins=80, color="tab:purple")
    axes[0].set_title("Odometer reading - all lines")
    axes[1].hist(km[km <= threshold], bins=60, color="tab:purple")
    axes[1].set_title(f"Odometer reading - up to {threshold:,} km")
    sns.boxplot(x=km, ax=axes[2], color="tab:purple")
    axes[2].set_xscale("symlog")
    axes[2].set_title("Box plot (symmetric log scale)")
    save_figure(figure_dir, "00_km_distribution.png", show)

    return {"numbers": numbers.to_frame(), "percentiles": percentiles}


def check_duplicates(df):
    """How many rows are exact copies, and for which items (quantity or double entry?)."""
    duplicate_mask = df.duplicated(keep="first")
    copies = df.groupby(list(df.columns), dropna=False).size()

    item = df["invoice_line_text"].str.upper().str.strip()
    duplicates_by_item = item[duplicate_mask].value_counts()
    table = pd.DataFrame({
        "extra copies": duplicates_by_item,
        "all lines": item.value_counts().reindex(duplicates_by_item.index),
    })
    table["% of the item's lines"] = (table["extra copies"] / table["all lines"] * 100).round(1)
    return {
        "n_duplicates": int(duplicate_mask.sum()),
        "copies_distribution": copies[copies > 1].value_counts().rename_axis("copies of the same line").to_frame("groups"),
        "by_item": table,
    }


def check_service_centre(df, config):
    """Is the data from one service centre? Uses the RTO code (first 4 characters of the number plate)."""
    rto = df["vehicle_no"].str[:4]
    vehicles = df.drop_duplicates(["vehicle_no", "vehicle_model", "business_partner_name"])
    table = pd.DataFrame({
        "% of invoice lines": (rto.value_counts(normalize=True) * 100).round(1),
        "distinct vehicles": vehicles["vehicle_no"].str[:4].value_counts(),
    }).sort_values("% of invoice lines", ascending=False)

    return {
        "rto_table": table.head(10),
        "karnataka_share": float(rto.str.startswith("KA").mean()),
        "bengaluru_share": float(rto.isin(config["data"]["bengaluru_rto_codes"]).mean()),
        # last 4 characters are masked, so one masked number can belong to several vehicles
        "plates_with_many_models": int((df.groupby("vehicle_no")["vehicle_model"].nunique() > 1).sum()),
    }
