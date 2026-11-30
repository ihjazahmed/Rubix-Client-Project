# Spare Parts Inventory Forecasting for JIT Service Centres

**Client project PRCL-0027 · Client: NewX Services · Author: Ihjaz Ahmed**

An end-to-end machine-learning pipeline that forecasts **weekly spare-part demand per service centre** and turns the forecast into **Monday order quantities**. The aim is to help a two-wheeler workshop move to **Just-In-Time (JIT)** inventory: hold fewer parts that just sit on the shelf, and run out less often.

---

## 1. Business problem

Service centres face two opposite problems:

| Problem | Effect |
|---|---|
| **Overstock** | cash and warehouse space blocked; parts age or become obsolete |
| **Stockout** | vehicle waits for a part; repair delayed; customer unhappy |

**Goals from the brief:**
1. Forecast demand at **part × service centre × week** level.
2. Reduce **both** overstock and stockout events by **≥ 20 %** compared with a naive baseline.
3. Give operations managers an interpretable report they can act on.

## 2. Data

There are 28,482 invoice lines (May 2017 to January 2019) from the client's `service_data` table, with these columns: invoice date, job-card date, customer, vehicle number, vehicle model, KM reading and invoice line text.

> **No quantity column.** Demand is measured as the **number of invoice lines of a part per week** (`demand_lines`), which stands in for units. **No service-centre column either.** The data is treated as one centre (`NEWX_SC_01`), which is an assumption to confirm with the client.

## 3. Approach

```
raw CSV ─► data-quality checks ─► cleaning & part/service classification ─► weekly demand table
        ─► EDA ─► A/B/C segments + features ─► 8 models on 3 rolling folds ─► one selection rule
        ─► inventory simulation + 20 % target check ─► final model + 12-week forecast ─► PDF report / dashboard
```

- **Data quality.** Checks cover date anomalies, the KM-outlier threshold (placed in an empty gap of the data), duplicates (quantity or double entry?), the single-centre evidence and masked number plates. Every decision is logged in `outputs/data_quality_decision_log.csv`.
- **Classification.** Each line is sorted into spare part, service/labour or fee/admin. The rules and a spelling dictionary live in `config/config.yaml`, and a review file is saved for the client.
- **Segments.** Parts are grouped by volume:
  - **A** (top 20 parts, about 76 % of lines): use the selected model.
  - **B**: a light method chosen by the same rule.
  - **C**: a min-max rule.
  - **New**: the average since the part's first sale.
  - **Discontinued**: not stocked.
- **Features.** Lags, rolling means and volatility, workshop job cards, the KM mix of incoming vehicles, Indian seasons, festival weeks, part level and trend. Every feature uses past weeks only, and a schema check keeps training and production features identical.
- **Models.** Eight models compete: Naive, Moving average (4 weeks), SBA (Croston), SARIMA, Prophet, XGBoost, LightGBM and LSTM.
- **Evaluation.** Three 13-week rolling-origin folds are used:
  - Backtest 1 and 2 select the model.
  - The test quarter only confirms the choice.
  - Supporting checks: MAE, RMSE, bias, WAPE, MASE (MAPE is shown but not used), bootstrap confidence intervals, and a Wilcoxon test with Holm correction.
- **Selection rule (fixed in advance).** The model with the lowest average backtest MAE wins. If the runner-up is within 2 %, the one with the lower RMSE wins. The saved model, forecast file and report are checked with `assert` so they always name the same model.
- **Inventory layer.** Each forecast drives the same weekly order-up-to policy, with lead time, minimum order quantity, criticality-based service levels and lost sales. Two events are counted:
  - **Stockout event:** a part-week with demand that could not be served.
  - **Overstock event:** a part-week where the leftover stock already covers all of next week's demand.

## 4. Results

Run `python main.py` to regenerate every number. The full tables are in `outputs/`, and the generated decision is in `outputs/final_decision.txt`.

| | Moving average (4 weeks) — **selected** | Naive |
|---|---|---|
| Backtest MAE (selection data) | **2.61** | 3.26 |
| Test-quarter MAE (confirmation) | **3.70** | 4.56 |
| Simulated fill rate (test quarter) | 96.7 % | 97.8 % |
| Stockout events / overstock events | 21 / 98 | 12 / 122 |
| Average stock per part | 6.4 | 8.2 |

All eight models are compared in `outputs/model_comparison_report.csv`.

- **Why a moving average?** With only 83 weeks of history, the recent demand level is the strongest signal. The more complex models did not beat it on the selection data, and the best of them are statistically tied with it on the test quarter. The best boosting model is kept as a **challenger** for the monthly review.
- **The 20 % target is NOT met, and the project says so openly.** Against the naive forecast under the same policy:
  - Overstock events fall by about 20 % and average stock by 22 %.
  - Stockout events rise.
  
  A service-level sweep (`outputs/figures/15b_target_check.png`) shows the two forecasts trade the two event types along almost the same curve. So no forecast choice alone cuts **both** by 20 %. Closing the gap needs better data: quantity per line, stock on hand, real supplier lead times and part-specific service levels. See the report for details.

## 5. Project structure

```
Rubix-Client-Project/
├── README.md
├── requirements.txt              # libraries to install
├── main.py                       # runs the whole pipeline: python main.py
├── config/
│   └── config.yaml               # EVERY setting and assumption (nothing hard-coded in the code)
├── data/
│   ├── raw/                      # inventory_forecasting.csv (never modified)
│   └── processed/                # weekly demand table (created by the pipeline)
├── src/                          # the pipeline, one small module per step
│   ├── config.py                 # loads config.yaml, builds relative paths
│   ├── data_loader.py            # step 2  - load raw data (+ optional DB cross-check)
│   ├── data_quality.py           # step 3  - checks before cleaning
│   ├── preprocessing.py          # step 4  - cleaning, classification, weekly demand
│   ├── eda.py                    # step 5  - exploratory analysis
│   ├── segmentation.py           # A/B/C, demand patterns, billing-change detector
│   ├── features.py               # step 6  - feature engineering + schema check
│   ├── models/                   # baselines, SARIMA/Prophet, XGBoost/LightGBM, LSTM
│   ├── train.py                  # step 7/11 - train on folds, final model package
│   ├── evaluation.py             # folds, metrics, selection rule, bootstrap, Wilcoxon
│   ├── inventory.py              # step 8  - stock simulation + 20 % target check
│   ├── tail_parts.py             # step 9  - B- and C-class strategy
│   ├── forecasting.py            # step 10/11 - recursive forecast + forecast file
│   ├── plots.py                  # result charts
│   ├── report.py                 # step 13 - PDF report
│   ├── pipeline.py               # the 13 steps in order
│   └── utils.py                  # small helpers
├── submission/
│   └── Inventory_Forecasting_Ihjaz.ipynb   # the notebook for evaluation (runs the same steps)
├── models/                       # inventory_forecast_model.joblib
├── outputs/                      # forecast CSV, comparison tables, logs, figures/
├── reports/                      # Project_Report.pdf
└── app/
    └── streamlit_app.py          # 4-week forecast dashboard
```

## 6. How to run

```bash
# 1. install (Python 3.10+ recommended; a virtual environment is a good idea)
pip install -r requirements.txt

# 2. run everything: data checks → models → forecast → PDF report  (can take a while: SARIMA and Prophet are fitted many times)
python main.py

#    quick check with the baseline models only (about a minute)
python main.py --quick

# 3. open the notebook for evaluation
jupyter notebook submission/Inventory_Forecasting_Ihjaz.ipynb

# 4. dashboard
streamlit run app/streamlit_app.py
```

**Optional database cross-check.** Set `NEWX_DB_HOST`, `NEWX_DB_USER` and `NEWX_DB_PASSWORD` as environment variables. Never write the password in a file that gets committed.

## 7. Deliverables

| Deliverable (from the brief) | File |
|---|---|
| Notebook with EDA, feature engineering, model training | `submission/Inventory_Forecasting_Ihjaz.ipynb` |
| Trained model (.joblib) | `models/inventory_forecast_model.joblib` |
| Forecast CSV: part_name × service_centre × week → predicted_demand | `outputs/forecast_part_servicecentre_week.csv` |
| Project report (PDF) | `reports/Project_Report.pdf` |
| Streamlit dashboard (optional) | `app/streamlit_app.py` |

The forecast file also contains the following for every part and week: segment, method, criticality, service level, safety stock, **recommended_stock** and a **structural_change_flag**.

**Each Monday, order = recommended_stock − stock on hand − stock on order**, rounded up to the pack size.

## 8. Assumptions to confirm with the client

These all live in `config/config.yaml`:
- supplier lead time of 1 week, with no variability
- minimum order quantity of 1
- a stockout costs 4 × the weekly holding cost
- service level of 95 % for critical parts and 90 % for the others
- one service centre
- one invoice line = one unit

The sensitivity tables in `outputs/` show how much each assumption matters.

## 9. Limitations

- Invoice lines are only a proxy for units.
- 83 weeks of history is not enough to learn yearly seasonality.
- The inventory results depend on the assumptions above.
- Billing-name changes are flagged but cannot be predicted.

---

*Built as part of the DataMites™ project mentoring programme (Ref. PM-PR-0027).*
