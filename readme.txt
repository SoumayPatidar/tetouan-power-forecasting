DATS 6313 - Final Term Project
Soumay Patidar
Forecasting hourly electricity demand in Tetouan City (Zone 1)

FILES

Soumay_Patidar_FTP.py         Main program: steps 6 to 19 of the project
                              (dataset, stationarity, decomposition, Holt-Winters,
                              feature selection, base models, regression,
                              ARMA/ARIMA/SARIMA with GPAC and LM, Box-Jenkins,
                              residual diagnostics, forecast function, final model,
                              h-step prediction)
ts_functions.py               My helper functions from the homework (ADF/KPSS,
                              rolling mean/variance, ACF, GPAC, LM algorithm,
                              Q and S tests, forecast function). Used by the main
                              program and by the dashboard.
Soumay_Patidar_downsampling.py
                              Step 6c (down sampling): reads the original 10-minute
                              UCI file and saves tetouan_hourly_dataset.csv
tetouan_hourly_dataset.csv    Hourly dataset (8,736 rows) used by all programs
app.py                        Dashboard (Python Dash & Flask), deployed on GCP
assets/style.css              Style sheet of the dashboard (Dash loads it automatically)
requirements.txt              Python packages
Soumay_Patidar_FTP_Handwritten_Equations.pdf
                              Hand-written model equations and forecast function

HOW TO RUN (PyCharm)

1. Put all files in the same folder.
2. Install the packages:
       pip install -r requirements.txt
   (with uv:  uv pip install -r requirements.txt)
3. Run Soumay_Patidar_FTP.py.
   - It takes about 1 minute.
   - The results are printed in the Run window.
   - All figures are saved in the folder "figures" and the main tables in "results".
   - Line 48: SHOW_PLOTS = True  -> all plots open together at the end
                SHOW_PLOTS = False -> no windows, plots are only saved

(Optional) To recreate the hourly file from the original data, put
"Tetuan City power consumption.csv" (original UCI file, 52,416 rows) in the
same folder and run Soumay_Patidar_downsampling.py first.

DASHBOARD (Python Dash & Flask)

Online (Google Cloud Run, GCP):  <paste your Cloud Run link here>
Run locally:   run app.py in PyCharm (or: python app.py)
               The first start takes about 10-30 seconds (all models are fitted once).
The dashboard repeats the analysis of Soumay_Patidar_FTP.py with the same data,
functions and model orders, so it shows the same numbers.

NOTE

Holt-Winters is fitted with a numerical optimizer, so its numbers can change
slightly with a different statsmodels version. All other results (including my
own LM algorithm) give the same numbers on every computer.

Data source: Power Consumption of Tetouan City [Dataset]. UCI Machine Learning
Repository. https://archive.ics.uci.edu/dataset/849/power+consumption+of+tetouan+city
