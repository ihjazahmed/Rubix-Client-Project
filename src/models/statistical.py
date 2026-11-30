"""
statistical.py - SARIMA and Prophet (one model per part).

The libraries are imported INSIDE the functions, so the rest of the project
still works on a computer where statsmodels or prophet is not installed.
"""

import logging
import warnings
from itertools import product

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- SARIMA
def fit_best_sarima(values, config):
    """Try every (p,d,q) x seasonal order in the config grid and keep the lowest AIC
    (AIC balances goodness of fit and simplicity). Returns (fitted model, orders) or (None, None)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    grid = config["models"]["sarima"]
    best_aic, best_result, best_orders = np.inf, None, None
    for order in product(grid["p"], grid["d"], grid["q"]):
        for seasonal in grid["seasonal_orders"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = SARIMAX(values, order=order, seasonal_order=tuple(seasonal),
                                     trend="c" if order[1] == 0 else "n",
                                     enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                if fitted.aic < best_aic:
                    best_aic, best_result, best_orders = fitted.aic, fitted, (order, tuple(seasonal))
            except Exception:          # some orders do not converge - simply try the next one
                continue
    return best_result, best_orders


def walk_forward_sarima(fitted, future_actuals):
    """Forecast one week, then add the real value and forecast the next (no re-estimation)."""
    predictions, current = [], fitted
    for value in future_actuals:
        predictions.append(float(np.asarray(current.forecast(1))[0]))
        current = current.append(np.array([value]), refit=False)
    return predictions


def sarima_fold_predictions(demand, parts, fold, config):
    rows, orders = [], {}
    for part in parts:
        series = demand[part]
        fitted, orders[part] = fit_best_sarima(series.loc[fold["train_weeks"]].values, config)
        if fitted is None:          # every order failed -> fall back to the 4-week moving average
            forecast = series.shift(1).rolling(4, min_periods=1).mean().loc[fold["predict_weeks"]].values
        else:
            forecast = walk_forward_sarima(fitted, series.loc[fold["predict_weeks"]].values)
        rows.append(pd.DataFrame({"week": fold["predict_weeks"], "part_name": part, "SARIMA": forecast}))
    return pd.concat(rows), orders


def sarima_forecast_ahead(history, horizon, config):
    """Multi-week SARIMA forecast for every part (used by the recursive backtest and production)."""
    output = {}
    for part in history.columns:
        fitted, _ = fit_best_sarima(history[part].values, config)
        output[part] = (np.asarray(fitted.forecast(horizon)) if fitted is not None
                        else np.repeat(history[part].tail(4).mean(), horizon))
    return output


# ----------------------------------------------------------------------------- Prophet
def _quiet_prophet():
    """Prophet/cmdstanpy print two log lines per fit - silence them so the notebook stays readable."""
    for name in ["prophet", "cmdstanpy"]:
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL)
        logger.propagate = False


def make_prophet(config):
    from prophet import Prophet

    _quiet_prophet()
    settings = config["models"]["prophet"]
    holidays = pd.DataFrame({
        "holiday": "festival",
        "ds": pd.to_datetime(list(config["calendar"]["festivals"].values())),
        "lower_window": settings["holiday_lower_window"],
        "upper_window": settings["holiday_upper_window"],
    })
    # yearly seasonality is OFF: less than two years of data
    model = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                    holidays=holidays, changepoint_prior_scale=settings["changepoint_prior_scale"])
    model.add_seasonality(name="monthly", period=30.5, fourier_order=settings["monthly_fourier_order"])
    return model


def prophet_forecast(series, future_weeks, config):
    """Fit Prophet on a weekly series and predict the given future weeks."""
    history = series.reset_index()
    history.columns = ["ds", "y"]
    model = make_prophet(config).fit(history)
    return model.predict(pd.DataFrame({"ds": future_weeks}))["yhat"].values


def prophet_fold_predictions(demand, parts, fold, config):
    """Prophet cannot be updated with one new point, so it is re-fitted every week of the fold."""
    rows = []
    for part in parts:
        series = demand[part]
        forecast = [float(prophet_forecast(series.loc[series.index < week], [week], config)[0])
                    for week in fold["predict_weeks"]]
        rows.append(pd.DataFrame({"week": fold["predict_weeks"], "part_name": part, "Prophet": forecast}))
    return pd.concat(rows)


def prophet_forecast_ahead(history, future_weeks, config):
    return {part: prophet_forecast(history[part], future_weeks, config) for part in history.columns}
