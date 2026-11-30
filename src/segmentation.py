"""
segmentation.py - describe and group the spare parts.

    demand_pattern       - Smooth / Erratic / Intermittent / Lumpy (Syntetos-Boylan)
    detect_level_shift   - flags possible billing / item-code changes
    segment_parts        - A / B / C classes by volume
    final_segments       - adds New and Discontinued parts for the forecast file
"""

import numpy as np
import pandas as pd


def demand_pattern(series):
    """ADI = average weeks between non-zero demands; CV2 = squared variation of non-zero sizes.
    ADI > 1.32 means many zero weeks; CV2 > 0.49 means sizes vary a lot."""
    non_zero = series[series > 0]
    adi = len(series) / max(len(non_zero), 1)
    cv2 = (non_zero.std() / non_zero.mean()) ** 2 if len(non_zero) > 1 else 0.0
    if adi <= 1.32 and cv2 <= 0.49:
        pattern = "Smooth"
    elif adi <= 1.32:
        pattern = "Erratic"
    elif cv2 <= 0.49:
        pattern = "Intermittent"
    else:
        pattern = "Lumpy"
    return pd.Series({"mean_weekly_lines": series.mean(), "ADI": adi, "CV2": cv2, "pattern": pattern})


def classify_patterns(weekly_all):
    """Demand pattern of every part, sorted by volume."""
    patterns = weekly_all.apply(demand_pattern).T
    patterns[["mean_weekly_lines", "ADI", "CV2"]] = patterns[["mean_weekly_lines", "ADI", "CV2"]].astype(float)
    return patterns.sort_values("mean_weekly_lines", ascending=False)


def detect_level_shift(weekly_all, config):
    """Compare the last 13 weeks with all earlier weeks. A ratio of 3 or more (or 1/3 or less)
    with at least 1 line per week on the higher side = possible structural break."""
    settings = config["segmentation"]["level_shift"]
    recent = weekly_all.tail(settings["recent_weeks"]).mean()
    earlier = weekly_all.iloc[:-settings["recent_weeks"]].mean()
    ratio = (recent + 0.1) / (earlier + 0.1)
    flagged = ((ratio >= settings["ratio"]) | (ratio <= 1 / settings["ratio"])) \
        & (np.maximum(recent, earlier) >= settings["min_level"])
    return pd.DataFrame({"earlier mean": earlier, "last 13 weeks mean": recent, "ratio": ratio, "break flag": flagged})


def segment_parts(demand_wide, config):
    """A = top N parts by lines; B = next parts until the cumulative share is reached; C = the rest."""
    n_a = config["segmentation"]["n_a_class_parts"]
    b_share = config["segmentation"]["b_class_cum_share"]
    totals = demand_wide.sum().sort_values(ascending=False)
    totals = totals[totals > 0]
    cumulative_share = totals.cumsum() / totals.sum() * 100

    segment = pd.Series("C", index=totals.index)
    segment.iloc[:n_a] = "A"
    segment[(cumulative_share <= b_share) & (segment != "A")] = "B"
    return segment


def segment_summary(segment, demand_wide):
    totals = demand_wide.sum()
    return pd.DataFrame({
        "parts": segment.value_counts(),
        "% of lines": (totals.groupby(segment).sum() / totals.sum() * 100).round(1),
    }).reindex(["A", "B", "C"])


def final_segments(weekly_all, config):
    """Segments used in the forecast file: A/B/C on all weeks, plus New and Discontinued parts.
    A-class parts always stay A (they use the selected model)."""
    segment = segment_parts(weekly_all, config)
    a_parts = segment[segment == "A"].index.tolist()
    last_week = weekly_all.index[-1]
    sold = weekly_all.gt(0)
    weeks_since_first = (last_week - sold.idxmax()).dt.days // 7
    weeks_since_last = (last_week - sold[::-1].idxmax()).dt.days // 7

    segment = segment.reindex(weekly_all.columns).fillna("C")
    segment[weeks_since_first < config["segmentation"]["new_part_weeks"]] = "New"
    segment[weeks_since_last >= config["segmentation"]["discontinued_weeks"]] = "Discontinued"
    segment[a_parts] = "A"
    return segment, a_parts, sold.idxmax()
