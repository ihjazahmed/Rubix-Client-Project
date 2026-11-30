"""
models - the eight forecasting models compared in this project.

| Model                    | File              | Type                                         |
|--------------------------|-------------------|----------------------------------------------|
| Naive                    | baselines.py      | next week = this week                        |
| Moving average (4 weeks) | baselines.py      | next week = mean of the last 4 weeks         |
| SBA (Croston)            | baselines.py      | made for intermittent demand                 |
| SARIMA                   | statistical.py    | one model per part, order chosen by AIC      |
| Prophet                  | statistical.py    | trend + seasonality + festival holidays      |
| XGBoost                  | ml.py             | one global gradient-boosting model           |
| LightGBM                 | ml.py             | one global gradient-boosting model           |
| LSTM                     | deep_learning.py  | small recurrent neural network               |
"""

# Library needed by each model (models whose library is missing are skipped with a message)
REQUIRED_LIBRARY = {
    "SARIMA": "statsmodels",
    "Prophet": "prophet",
    "XGBoost": "xgboost",
    "LightGBM": "lightgbm",
    "LSTM": "tensorflow",
}
ML_MODELS = ["XGBoost", "LightGBM"]
