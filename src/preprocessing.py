"""
preprocessing.py - STEP 3: clean the data and build the weekly demand table.

Order of the steps (each one is a small function):
    1. convert_dates_and_drop_missing  - parse dates, drop lines without a part name
    2. clean_part_names                - upper-case, trim, fix spelling word by word
    3. classify_lines                  - Spare part / Service-Labour / Fee-Admin (with validation)
    4. add_job_cards                   - one id per workshop visit + service type
    5. add_km_bins                     - KM outliers -> "Unknown", then KM-interval bins
    6. add_calendar_columns            - month, season, week (weeks start on Monday)
    7. build_weekly_demand             - weeks x parts table of invoice lines (the forecast target)

IMPORTANT - the data has no quantity column. Demand is measured as the NUMBER OF
INVOICE LINES of a part per week ("demand_lines"), used as a proxy for units.
"""

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- 1. dates
def convert_dates_and_drop_missing(raw_df, config):
    """Work on a COPY of the raw data. Parse dates and remove lines without a part name."""
    df = raw_df.copy()                                  # raw_df is never modified
    date_format = config["data"]["date_format"]
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], format=date_format)
    df["job_card_date"] = pd.to_datetime(df["job_card_date"], format=date_format)
    df["turnaround_days"] = (df["invoice_date"] - df["job_card_date"]).dt.days

    rows_before = len(df)
    df = df.dropna(subset=["invoice_line_text"]).copy()  # no part name -> cannot count as demand
    info = {
        "rows_missing_name": rows_before - len(df),
        "negative_turnaround": int((df["turnaround_days"] < 0).sum()),   # kept: invoice date = demand date
    }
    return df, info


# ----------------------------------------------------------------------------- 2. part names
def clean_part_names(df, config):
    """Upper-case, strip spaces and fix known misspellings WORD BY WORD (transparent and safe).

    Fuzzy matching was avoided on purpose: it can wrongly merge different parts
    such as DISC PAD and DISC PLATE.
    """
    fixes = config["cleaning"]["spelling_fixes"]

    def clean(text):
        return " ".join(fixes.get(word, word) for word in str(text).upper().strip().split())

    df["part_name"] = df["invoice_line_text"].apply(clean)

    # Show every case where two or more raw spellings were merged into one clean name
    merge_table = df.groupby("part_name")["invoice_line_text"].agg(
        raw_spellings=lambda names: sorted(set(names)), lines="size")
    merge_table = merge_table[merge_table["raw_spellings"].str.len() > 1].sort_values("lines", ascending=False)
    return df, merge_table


# ----------------------------------------------------------------------------- 3. classification
def classify_name(part_name, config):
    """Return (line_type, rule that decided it). Rules are applied in this order:
    explicit override -> admin keyword -> service keyword -> default 'Spare part'."""
    rules = config["cleaning"]
    if part_name in rules["class_overrides"]:
        return rules["class_overrides"][part_name], "override"
    words = set(part_name.split())
    admin_hits = words & set(rules["admin_keywords"])
    if admin_hits:
        return "Fee/Admin", "admin keyword: " + ", ".join(sorted(admin_hits))
    service_hits = words & set(rules["service_keywords"])
    if service_hits:
        return "Service/Labour", "service keyword: " + ", ".join(sorted(service_hits))
    return "Spare part", "default (no keyword)"


def classify_lines(df, config):
    """Add `line_type` and `class_rule` to every line, then validate the classification."""
    results = [classify_name(name, config) for name in df["part_name"]]
    df[["line_type", "class_rule"]] = pd.DataFrame(results, index=df.index)

    counts = pd.DataFrame({
        "lines": df["line_type"].value_counts(),
        "distinct names": df.groupby("line_type")["part_name"].nunique(),
    })
    rule_counts = df["class_rule"].str.split(":").str[0].value_counts().to_frame("lines")

    # Ambiguity check: a service line whose other words are themselves a spare-part name
    # (e.g. AIR FILTER CHECKUP). Kept as service: a replaced filter has its own line.
    keywords = set(config["cleaning"]["service_keywords"]) | set(config["cleaning"]["admin_keywords"]) | {"AND", "WITH"}
    spare_names = set(df.loc[df["line_type"] == "Spare part", "part_name"])
    ambiguous = []
    for name in df.loc[df["line_type"] != "Spare part", "part_name"].unique():
        remainder = " ".join(word for word in name.split() if word not in keywords)
        if remainder in spare_names:
            ambiguous.append((name, remainder, int((df["part_name"] == name).sum())))
    ambiguous = pd.DataFrame(ambiguous, columns=["service line", "contains the part name", "lines"]) \
        .sort_values("lines", ascending=False)

    # Random spot check of names classified as spare parts
    spot_check = (df[df["line_type"] == "Spare part"].drop_duplicates("part_name")
                  .sample(15, random_state=config["project"]["random_state"])[["part_name", "class_rule"]])

    # Review file for the client: every name, its class and the rule that decided it
    review = (df.groupby(["part_name", "line_type", "class_rule"]).size().rename("lines").reset_index()
              .sort_values(["line_type", "lines"], ascending=[True, False]))
    return df, {"counts": counts, "rule_counts": rule_counts, "ambiguous": ambiguous,
                "spot_check": spot_check, "review": review}


# ----------------------------------------------------------------------------- 4. job cards
def add_job_cards(df, config):
    """One visit = one job card. Number plates are masked, so the key also uses customer, model, date and KM.

    Service type of a job card:
        Periodic service   - has a GENERAL SERVICE line
        Repair with labour - no general service, but other service/labour lines
        Parts only         - only spare parts billed
    """
    df["job_card_id"] = df.groupby(config["data"]["job_card_keys"], sort=False).ngroup()
    jobs = df.groupby("job_card_id").agg(
        has_general_service=("part_name", lambda names: (names == "GENERAL SERVICE").any()),
        has_labour=("line_type", lambda types: (types == "Service/Labour").any()),
        lines=("part_name", "size"),
    )
    jobs["service_type"] = np.select([jobs["has_general_service"], jobs["has_labour"]],
                                     ["Periodic service", "Repair with labour"], default="Parts only")
    df = df.merge(jobs[["service_type"]], left_on="job_card_id", right_index=True, how="left")
    return df, jobs


# ----------------------------------------------------------------------------- 5. KM bins
def add_km_bins(df, config):
    """Readings above the threshold are typing errors -> KM set to missing ('Unknown' bin).
    The row itself is kept because the part on it was really used."""
    threshold = config["data"]["km_outlier_threshold"]
    labels = config["data"]["km_bin_labels"]
    outlier = df["current_km_reading"] > threshold

    df["km_clean"] = df["current_km_reading"].where(~outlier)
    df["km_bin"] = pd.cut(df["km_clean"], bins=config["data"]["km_bin_edges"] + [threshold], labels=labels)
    df["km_bin"] = df["km_bin"].cat.add_categories("Unknown").fillna("Unknown")

    info = {
        "km_outlier_lines": int(outlier.sum()),
        "unknown_job_cards": int(df.loc[df["km_bin"] == "Unknown", "job_card_id"].nunique()),
        "zero_km_lines": int((df["current_km_reading"] == 0).sum()),
    }
    job_cards_per_bin = df.drop_duplicates("job_card_id")["km_bin"].value_counts().reindex(labels + ["Unknown"])
    return df, info, job_cards_per_bin.to_frame("job cards")


# ----------------------------------------------------------------------------- 6. calendar
def add_calendar_columns(df, config):
    df["month"] = df["invoice_date"].dt.month
    df["season"] = df["month"].map(config["calendar"]["season_map"])
    df["day_name"] = df["invoice_date"].dt.day_name()
    df["week"] = df["invoice_date"].dt.to_period("W-SUN").dt.start_time    # Monday of the week
    return df


# ----------------------------------------------------------------------------- 7. weekly demand
def build_weekly_demand(df, config):
    """Keep only full weeks and spare-part lines, then count lines per part per week."""
    first_full_week = pd.Timestamp(config["data"]["first_full_week"])
    df_weeks = df[df["week"] >= first_full_week].copy()
    parts_df = df_weeks[df_weeks["line_type"] == "Spare part"].copy()
    all_weeks = pd.date_range(first_full_week, df_weeks["week"].max(), freq="W-MON")

    weekly_all = (parts_df.groupby(["week", "part_name"]).size().unstack(fill_value=0)
                  .reindex(index=all_weeks, fill_value=0))
    weekly_all.index.name = "week"
    return df_weeks, parts_df, all_weeks, weekly_all


def duplicate_sensitivity(raw_df, df_weeks, parts_df, all_weeks, top_n=20):
    """How much would demand change if duplicate rows were double entries instead of quantity?"""
    dedup = df_weeks[~df_weeks.duplicated(subset=list(raw_df.columns), keep="first")
                     & (df_weeks["line_type"] == "Spare part")]
    top = parts_df["part_name"].value_counts().head(top_n).index
    kept = parts_df["part_name"].value_counts().reindex(top)
    removed = dedup["part_name"].value_counts().reindex(top).fillna(0)

    def weekly(frame):
        return frame.groupby(["week", "part_name"]).size().unstack(fill_value=0) \
            .reindex(index=all_weeks, columns=top, fill_value=0)

    kept_weekly, removed_weekly = weekly(parts_df), weekly(dedup)
    table = pd.DataFrame({"lines (duplicates kept)": kept, "lines (duplicates removed)": removed.astype(int)})
    table["change %"] = ((table.iloc[:, 1] / table.iloc[:, 0] - 1) * 100).round(1)
    table["weekly correlation"] = [round(np.corrcoef(kept_weekly[p], removed_weekly[p])[0, 1], 3) for p in top]
    total_change = float((removed.sum() / kept.sum() - 1) * 100)
    return table.sort_values("change %"), total_change


# ----------------------------------------------------------------------------- run all steps
def prepare_data(raw_df, config):
    """Run steps 1-7 and return everything the later steps need in one dictionary."""
    df, info = convert_dates_and_drop_missing(raw_df, config)
    raw_name_count = df["invoice_line_text"].nunique()
    df, merge_table = clean_part_names(df, config)
    df, classification = classify_lines(df, config)
    df, jobs = add_job_cards(df, config)
    df, km_info, km_bins_table = add_km_bins(df, config)
    df = add_calendar_columns(df, config)
    df_weeks, parts_df, all_weeks, weekly_all = build_weekly_demand(df, config)
    dup_table, dup_change = duplicate_sensitivity(raw_df, df_weeks, parts_df, all_weeks)

    info.update(km_info)
    info.update({
        "raw_names": raw_name_count,
        "clean_names": df["part_name"].nunique(),
        "job_cards": df["job_card_id"].nunique(),
        "avg_lines_per_job": float(jobs["lines"].mean()),
        "spare_part_lines": int((df["line_type"] == "Spare part").sum()),
        "duplicate_total_change_pct": dup_change,
        "n_weeks": len(all_weeks),
        "n_parts": weekly_all.shape[1],
    })
    return {
        "df": df, "df_weeks": df_weeks, "parts_df": parts_df, "all_weeks": all_weeks, "weekly_all": weekly_all,
        "info": info, "merge_table": merge_table, "classification": classification,
        "service_types": jobs["service_type"].value_counts().to_frame("job cards"),
        "km_bins_table": km_bins_table, "duplicate_sensitivity": dup_table,
    }


def decision_log(prepared, quality, config, data_md5, n_raw_rows):
    """Every data decision with its evidence and effect, in one table (saved for the evaluators)."""
    info = prepared["info"]
    threshold = config["data"]["km_outlier_threshold"]
    rows = [
        ("CSV format", "Rows wrapped in quotes, ';' separator", "Line-level text cleaning before read_csv", f"{n_raw_rows} rows parsed, 0 lost"),
        ("Raw data", "Need an untouched copy", "raw_df never changed; MD5 recorded; checked at the end", data_md5),
        ("Missing part name", f"{info['rows_missing_name']} rows", "Removed - the target is unknown", f"{info['rows_missing_name']} rows removed"),
        ("Invoice before job card", f"{info['negative_turnaround']} lines, 1 day early", "Kept; invoice date is the demand date", "No effect beyond 1 day"),
        ("Duplicate rows", f"{quality['duplicates']['n_duplicates']} extra copies", "Kept as quantity; sensitivity tested", f"Top-20 demand {info['duplicate_total_change_pct']:.1f}% if removed"),
        ("Spelling variants", f"{info['raw_names']} raw names", "Word-level dictionary in config.yaml", f"{info['clean_names']} clean names"),
        ("Line classification", "Invoices mix parts, services and fees", "Overrides + admin + service keywords; review file", f"{info['spare_part_lines']} spare-part lines"),
        ("KM outliers", f"{info['km_outlier_lines']} lines above {threshold:,} km", "KM set to Unknown (gap in the data)", f"{info['unknown_job_cards']} job cards Unknown"),
        ("Zero KM readings", f"{info['zero_km_lines']} lines", "Kept in 0-1k bin", "Limitation noted"),
        ("Masked vehicle numbers", f"{quality['service_centre']['plates_with_many_models']} numbers used by >1 model", "Job-card key includes customer, model, KM", f"{info['job_cards']} job cards"),
        ("Service centre", "No centre column", f"Single centre {config['project']['service_centre']} (assumption)", "To confirm with client"),
        ("Partial first week", "Week of 29 May 2017 has 2 days", "Dropped", f"{info['n_weeks']} full weeks"),
        ("No quantity column", "Demand unit unknown", "1 invoice line = 1 unit (proxy)", "Stated in the forecast file"),
    ]
    return pd.DataFrame(rows, columns=["Item", "Evidence", "Decision", "Effect"])
