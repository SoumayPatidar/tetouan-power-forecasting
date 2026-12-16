# Forecasting Hourly Electricity Demand in Tetouan City (Zone 1)

**DATS 6313: Time Series Analysis & Modeling** · The George Washington University · Fall 2026
Final Term Project by **Soumay Patidar** · Instructor: Professor Reza Jafari

This project forecasts the hourly power consumption of Zone 1 of Tetouan City, Morocco (year 2017). It goes through the full time series workflow, from data cleaning and stationarity tests to SARIMA models estimated with my own Levenberg-Marquardt (LM) algorithm. The results are shown in an interactive dashboard built with Python Dash & Flask and deployed on Google Cloud Run.

**Live dashboard:** https://tetouan-dashboard-212057804727.us-east4.run.app

---

## Dataset

- **Source:** [Power Consumption of Tetouan City](https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city), UCI Machine Learning Repository (Salam & El Hibaoui, 2018), license CC BY 4.0
- The original data has one reading every 10 minutes (52,416 rows). I down sampled it to **8,736 hourly samples**.
- **Dependent variable:** Zone 1 power consumption (kW)
- **Independent variables:** Temperature, Humidity, Wind Speed, General Diffuse Flows, Diffuse Flows
- **Train/test split (80/20, in time order):** 6,988 training hours and 1,748 test hours

![Zone 1 power, first two weeks](figures/6d_power_two_weeks.png)

## What the project covers

1. Pre-processing, down sampling, correlation matrix, ACF/PACF
2. Stationarity (ADF, KPSS, rolling mean and variance) and seasonal differencing (lag 24)
3. STL decomposition (strength of trend and seasonality), additive versus multiplicative
4. Holt-Winters method
5. Feature selection: SVD, condition number, PCA, VIF, backward stepwise regression
6. Base models: average, naive, drift, simple exponential smoothing
7. Multiple linear regression with F-test, t-test and time series cross validation
8. ARMA, ARIMA and SARIMA order selection with the GPAC table
9. Parameter estimation with my own LM algorithm (confidence intervals, covariance matrix)
10. Box-Jenkins model with Temperature as the input (G-GPAC and H-GPAC)
11. Residual diagnostics: Q test (chi-square whiteness), bias, variance, zero-pole cancellation
12. Forecast function and h-step ahead prediction

## Results

**Final model:** SARIMA(1,0,1)×(0,1,1)<sub>24</sub>, i.e. (1 − 0.8713 q⁻¹)(1 − q⁻²⁴) y(t) = (1 + 0.2465 q⁻¹)(1 − 0.6436 q⁻²⁴) e(t)

| Model | h-step RMSE on the whole test set (kW) |
|---|---|
| Average (best base model) | 7,088.57 |
| Holt-Winters | 3,004.06 |
| **SARIMA(1,0,1)×(0,1,1)<sub>24</sub>** | **4,871.07** |

- **One-step ahead test RMSE:** 539.80 kW
- **h-step RMSE in the first week of the test set:** 1,718.85 kW
- The SARIMA model is **31.28% better** than the best base model over the whole test set.
- Over the whole test set Holt-Winters has a lower error, mainly because demand dropped in late October, right after the end of the training data. The full discussion is in the report.

![h-step prediction, first week of the test set](figures/19_h_step_week1.png)

## Repository structure

```
├── Soumay_Patidar_FTP.py            # main program: steps 6 to 19 (all results and figures)
├── ts_functions.py                  # my functions: ACF, GPAC, LM algorithm, Q/S tests, forecast
├── Soumay_Patidar_downsampling.py   # 10-minute UCI data -> hourly dataset
├── app.py                           # dashboard (Python Dash & Flask)
├── assets/style.css                 # dashboard style sheet
├── tetouan_hourly_dataset.csv       # hourly dataset (8,736 rows)
├── requirements.txt
├── figures/                         # all plots (created by Soumay_Patidar_FTP.py)
├── results/                         # main tables (created by Soumay_Patidar_FTP.py)
└── Soumay_Patidar_FTP_Report.pdf    # full final report
```

## How to run

```bash
pip install -r requirements.txt

# main analysis (about 1 minute): prints all results, saves plots in figures/ and tables in results/
python Soumay_Patidar_FTP.py

# dashboard, then open http://127.0.0.1:8050
python app.py
```

Optional: to rebuild the hourly file, download `Tetuan City power consumption.csv` from UCI, put it in this folder and run `python Soumay_Patidar_downsampling.py`.

Note: Holt-Winters is fitted with a numerical optimizer, so its numbers can change slightly with a different statsmodels version. All other results (including my own LM algorithm) are the same on every computer.

## Tools

Python, NumPy, pandas, SciPy, statsmodels, scikit-learn, Matplotlib, seaborn, Plotly Dash, Flask, Docker, Google Cloud Run

## Reference

Salam, A., & El Hibaoui, A. (2018). *Power consumption of Tetouan city* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5B034
