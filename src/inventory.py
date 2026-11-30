"""
inventory.py - turn forecasts into STOCK DECISIONS and test them (the JIT test).

Policy (periodic review, order-up-to level), the SAME for every model:
    - stock is reviewed every Monday; an order arrives after the lead time L
    - protection period P = L + review period - 1
    - order-up-to level S = P x forecast + safety stock
    - safety stock = z x sqrt(P x sigma_e^2 + forecast^2 x sigma_L^2)
        sigma_e = std of the model's one-week errors on the BACKTEST folds
        sigma_L = std of the lead time;  z = 1.65 critical parts / 1.28 others
    - order = S - (on hand + on order), rounded up to the minimum order quantity
    - demand that cannot be served is lost

Events counted per part-week (used for the project target):
    STOCKOUT event  - some demand could not be served from the shelf.
    OVERSTOCK event - the stock left at the end of the week is MORE than the whole demand
                      of the next week, i.e. the shelf already held more than a week's need
                      and the next delivery was not needed (JIT waste).
"""

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- policy helpers
def is_critical(part, config):
    """Critical = a part whose absence stops a repair (keywords in config)."""
    return any(keyword in part for keyword in config["inventory"]["critical_keywords"])


def z_values(parts, config):
    inv = config["inventory"]
    return np.array([inv["z_critical"] if is_critical(p, config) else inv["z_standard"] for p in parts])


def error_sigma(fold_predictions, model_name, fold_names):
    """Std of one-week forecast errors per part, pooled over the given folds."""
    pooled = pd.concat([fold_predictions[name] for name in fold_names])
    errors = pooled["demand_lines"] - pooled[model_name].clip(lower=0)
    return errors.groupby(pooled["part_name"]).std()


def order_up_to_levels(forecast_wide, sigma, z, lead_time, lead_time_std=0.0, review=1):
    """Order-up-to level for every week and part (rounded up to whole units)."""
    protection = lead_time + review - 1
    forecast = forecast_wide.clip(lower=0).values
    safety = z * np.sqrt(protection * np.asarray(sigma, dtype=float) ** 2 + forecast ** 2 * lead_time_std ** 2)
    return np.ceil(protection * forecast + safety)


def to_wide(long_table, column, parts):
    """Long (week, part_name, value) table -> weeks x parts."""
    return long_table.pivot(index="week", columns="part_name", values=column)[parts]


# ----------------------------------------------------------------------------- simulation
def simulate_policy(actual, order_up_to, config, lead_time=None, moq=None):
    """Week-by-week simulation with lost sales. actual and order_up_to: arrays (weeks x parts)."""
    inv = config["inventory"]
    lead_time = inv["lead_time_weeks"] if lead_time is None else lead_time
    moq = inv["moq_units"] if moq is None else moq
    actual = np.asarray(actual, dtype=float)
    order_up_to = np.asarray(order_up_to, dtype=float)
    weeks, n_parts = actual.shape

    on_hand = order_up_to[0].copy()                         # beginning stock = first target level
    pipeline = np.zeros((weeks + lead_time + 1, n_parts))   # orders on the way, by arrival week
    served, lost, ending = np.zeros_like(actual), np.zeros_like(actual), np.zeros_like(actual)
    for t in range(weeks):
        on_hand += pipeline[t]                              # delivery arrives Monday morning
        served[t] = np.minimum(on_hand, actual[t])
        lost[t] = actual[t] - served[t]
        on_hand -= served[t]
        ending[t] = on_hand
        if t + 1 < weeks:                                   # Monday review: order up to the target
            position = on_hand + pipeline[t + 1:].sum(axis=0)
            order = np.clip(order_up_to[t + 1] - position, 0, None)
            pipeline[t + lead_time] += np.ceil(order / moq) * moq

    # Overstock: stock left after week t already covers ALL of week t+1's demand
    excess = np.clip(ending[:-1] - actual[1:], 0, None)
    holding = ending.sum()
    shortage = lost.sum() * inv["shortage_to_holding_cost_ratio"]
    return {
        "Fill rate %": served.sum() / actual.sum() * 100,
        "Stockout events": int((lost > 0).sum()),
        "Stockout weeks %": np.mean(lost > 0) * 100,
        "Overstock events": int((ending[:-1] > actual[1:]).sum()),
        "Overstock weeks %": np.mean(ending[:-1] > actual[1:]) * 100,
        "Excess units": excess.sum(),
        "Avg stock on hand (units per part)": ending.mean(),
        "Weeks of cover": ending.mean() / actual.mean(),
        "Lost units": lost.sum(),
        "Holding cost": holding,
        "Shortage cost": shortage,
        "Total cost": holding + shortage,
    }


def run_simulation(fold_predictions, model_names, parts, backtest_folds, fold_tables, champion, config):
    """Simulate every model's forecast in the SAME policy on the test fold, plus three reference policies."""
    inv = config["inventory"]
    test = fold_predictions["Test"]
    actual = to_wide(test, "demand_lines", parts)
    z = z_values(parts, config)
    sigmas = {m: error_sigma(fold_predictions, m, backtest_folds).reindex(parts) for m in model_names}

    def levels(model_name, z_used):
        return order_up_to_levels(to_wide(test, model_name, parts), sigmas[model_name], z_used,
                                  inv["lead_time_weeks"], inv["lead_time_std_weeks"], inv["review_period_weeks"])

    rows = [{"Policy": f"{m} + safety stock", **simulate_policy(actual, levels(m, z), config)} for m in model_names]
    rows.append({"Policy": f"{champion} forecast only (z = 0)", **simulate_policy(actual, levels(champion, 0 * z), config)})
    rows.append({"Policy": "Naive forecast only (z = 0)", **simulate_policy(actual, levels("Naive", 0 * z), config)})
    lag_columns = [to_wide(fold_tables["Test"]["predict"], f"lag_{lag}", parts).values for lag in [1, 2, 3, 4]]
    rows.append({"Policy": "Rule of thumb: max of last 4 weeks",
                 **simulate_policy(actual, np.maximum.reduce(lag_columns), config)})
    return pd.DataFrame(rows).set_index("Policy"), sigmas


# ----------------------------------------------------------------------------- project target
def target_check(simulation, champion, config):
    """PROJECT GOAL: reduce BOTH overstock and stockout events by at least 20% vs a naive baseline.

    Two naive baselines are reported (decided before looking at the results):
      1. 'Naive + safety stock'  - same policy, only the forecast differs (main, like-for-like test)
      2. 'Naive forecast only'   - order exactly last week's sales, no safety stock
    """
    target = config["evaluation"]["target_reduction_pct"]
    selected = simulation.loc[f"{champion} + safety stock"]
    rows = []
    for baseline in ["Naive + safety stock", "Naive forecast only (z = 0)"]:
        base = simulation.loc[baseline]
        for event in ["Stockout events", "Overstock events"]:
            change = (selected[event] / base[event] - 1) * 100 if base[event] > 0 else np.nan
            rows.append({"baseline": baseline, "event": event, "baseline events": int(base[event]),
                         "selected model events": int(selected[event]),
                         "change %": round(change, 1),                       # negative = fewer events = better
                         f"meets -{target}% target": bool(change <= -target)})
    table = pd.DataFrame(rows)
    main = table[table["baseline"] == "Naive + safety stock"]
    return table, bool(main[f"meets -{target}% target"].all())


def tradeoff_curve(fold_predictions, models_to_compare, parts, sigmas, config, fold="Test",
                   z_grid=(0, 0.5, 1.0, 1.28, 1.65, 2.0, 2.5)):
    """DIAGNOSTIC ONLY (never used to choose anything): stockout and overstock events of each
    forecast for a range of service levels z. Shows whether any setting of the selected model
    reduces BOTH event types against the naive forecast, or whether they simply trade off."""
    frame = fold_predictions[fold]
    actual = to_wide(frame, "demand_lines", parts)
    rows = []
    for model_name in models_to_compare:
        for z in z_grid:
            levels = order_up_to_levels(to_wide(frame, model_name, parts), sigmas[model_name],
                                        np.full(len(parts), z), config["inventory"]["lead_time_weeks"])
            result = simulate_policy(actual, levels, config)
            rows.append({"model": model_name, "z": z, **{k: result[k] for k in
                         ["Stockout events", "Overstock events", "Avg stock on hand (units per part)", "Fill rate %"]}})
    return pd.DataFrame(rows)


def sensitivity(fold_predictions, models_to_compare, parts, sigmas, config):
    """How fill rate, stock and events change with lead time, MOQ and lead-time variability."""
    grid = config["inventory"]["sensitivity"]
    test = fold_predictions["Test"]
    actual = to_wide(test, "demand_lines", parts)
    z = z_values(parts, config)
    rows = []
    for lead_time in grid["lead_times"]:
        for moq in grid["moqs"]:
            for lead_std in grid["lead_time_stds"]:
                for model_name in models_to_compare:
                    levels = order_up_to_levels(to_wide(test, model_name, parts), sigmas[model_name], z, lead_time, lead_std)
                    result = simulate_policy(actual, levels, config, lead_time, moq)
                    rows.append({"lead time (weeks)": lead_time, "MOQ": moq, "lead-time std": lead_std, "model": model_name,
                                 **{k: result[k] for k in ["Fill rate %", "Stockout events", "Overstock events",
                                                           "Avg stock on hand (units per part)", "Total cost"]}})
    return pd.DataFrame(rows)


def safety_stock_scenarios(a_forecast, sigma, parts, config):
    """Safety stock of the critical A-class parts under different lead times, lead-time
    variability and service levels - including the cost-based (newsvendor) service level."""
    from scipy import stats

    critical = [p for p in parts if is_critical(p, config)]
    first_week = a_forecast.iloc[0][critical]
    ratio = config["inventory"]["shortage_to_holding_cost_ratio"]
    newsvendor_z = stats.norm.ppf(ratio / (ratio + 1))       # optimal service level = cost ratio / (ratio + 1)
    z_crit = config["inventory"]["z_critical"]
    scenarios = {
        f"L=1, sigma_L=0, z={z_crit} (base)": (1, 0.0, z_crit),
        f"L=2, sigma_L=0, z={z_crit}": (2, 0.0, z_crit),
        f"L=2, sigma_L=0.5, z={z_crit}": (2, 0.5, z_crit),
        f"L=1, newsvendor z={newsvendor_z:.2f}": (1, 0.0, newsvendor_z),
    }
    table = pd.DataFrame({label: np.ceil(z * np.sqrt(lead * sigma[critical] ** 2 + first_week ** 2 * lead_std ** 2))
                          for label, (lead, lead_std, z) in scenarios.items()})
    table.insert(0, "forecast week 1", first_week.round(1))
    return table.astype(float).round(1)


def order_quantity(recommended_stock, stock_on_hand, stock_on_order=0, moq=1):
    """Units to order this Monday (pull system), rounded up to the minimum order quantity."""
    shortfall = max(recommended_stock - stock_on_hand - stock_on_order, 0)
    return int(np.ceil(shortfall / moq) * moq)
