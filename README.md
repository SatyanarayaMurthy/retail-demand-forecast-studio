# Retail Demand Forecast Studio

A CPU-only forecasting and anomaly investigation workspace: compare seasonal naïve demand with gradient boosted trees, evaluate on chronological windows, quantify empirical uncertainty, and review suspicious demand movements.

## Quick start
Python 3.12 recommended.
```bash
python -m pip install -r requirements.txt
python pipeline.py
python -m unittest discover -v
streamlit run app.py
```
Default runs are deterministic synthetic demonstrations; the app falls back to the committed historical snapshot when no output exists.

## Real data and adapters
- [UCI Online Retail](https://doi.org/10.24432/C5BW33), Daqing Chen (2015), CC BY 4.0. Download Online Retail.xlsx, then:
```bash
python pipeline.py --kind retail --input "/path/to/Online Retail.xlsx" --horizon 30
```
- [Corporación Favorita Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting): download authorized train.csv and choose a store/family:
```bash
python pipeline.py --kind favorita --input train.csv --store 1 --family GROCERY_I
```
- Generic daily CSV uses date,sales and optional promotion,holiday fields. An optional future CSV (--future calendar.csv) provides known dates and features for the exact horizon.

The historical snapshot is generated from **real UCI Online Retail**; Favorita competition data was not available locally and its adapter is not validated on that original dataset. Raw data is not redistributed. Sales for UCI are positive units from non-cancelled invoices, not revenue or latent demand; absent calendar dates represent zero recorded sales.

## Analytical design
Daily aggregation → past-only lags and rolling features → chronological training/validation/holdout → recursive multi-step predictions → validation-only model selection → independent holdout → refit on observed history → future forecast and empirical intervals. Seasonal naïve repeats the sales value seven days earlier. Gradient boosting uses lags, calendar features and known optional promotion/holiday inputs. Isolation Forest detects historical weekly-residual outliers; feature importance and anomalies suggest investigation, not causality.

## Actual 30-day backtest
| Metric | Seasonal naive | Gradient boosting |
|---|---:|---:|
| Validation MAE (units) | 7294.17 | 6301.51 |
| Holdout MAE (units) | 6297.93 | 6971.77 |
| Holdout WAPE | 24.26% | 26.86% |
| Holdout MAPE (nonzero days) | 28.44% | 23.64% |

Validation selected gradient boosting, but its final holdout MAE was 10.70% worse than naïve. The empirical interval covered 90% of holdout dates (not a guarantee). Preserve this negative result instead of reselecting on holdout; before operational adoption, run rolling-origin evaluation across more seasons, collect closure/promotion calendars, and select on fresh validation evidence. Forecasts are historical demonstrations dated after December 2011, not forecasts for today.

## Verification
Five Python tests cover input validation, future leakage, metric/interval reconciliation, SQLite output and dashboard interactions. CLI and actual historical XLSX runs passed locally. GitHub Actions runs the demo and tests. Output CSVs, SQLite, JSON and chart views support reproducible review.
