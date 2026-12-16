# DATS 6313: Time Series Analysis & Modeling
# Final Term Project: Steps 6 to 19
# Soumay Patidar
# Dataset: Power Consumption of Tetouan City (UCI), resampled to hourly

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, pacf
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit
from scipy import signal
from scipy.linalg import toeplitz
from scipy.stats import chi2
from matplotlib.patches import Rectangle
# my own functions from the homework (GPAC, LM algorithm, Q-test, forecast)
from ts_functions import (acf_values, autocovariance, cross_correlation, differencing,
                          gpac, gpac_from_g, make_polys, param_names, calc_error,
                          lm_algorithm, confidence_intervals, q_value, chi_square_test,
                          s_value, h_step_forecast)
import warnings
warnings.filterwarnings("ignore")

np.random.seed(6313)

# print numbers with 2 decimals (no scientific notation), like the homework
np.set_printoptions(precision=2, suppress=True, linewidth=150)

# show full tables when printing
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

font1 = {'family': 'serif', 'color': 'blue', 'size': 18}
font2 = {'family': 'serif', 'color': 'darkred', 'size': 14}

# all figures are also saved here (for the report and the presentation)
os.makedirs('figures', exist_ok=True)

# True  = all plots open together at the end of the program
# False = no windows open, the plots are only saved in the figures folder
SHOW_PLOTS = True


def show_plot():
    # plots are not shown one by one; they all open together at the end
    if not SHOW_PLOTS:
        plt.close()


#%% Functions

def ADF_Cal(x):
    result = adfuller(x)
    print("ADF Statistic: %f" % result[0])
    print('p-value: %f' % result[1])
    print('Critical Values:')
    for key, value in result[4].items():
        print('\t%s: %.3f' % (key, value))


def kpss_test(timeseries):
    print('Results of KPSS Test:')
    kpsstest = kpss(timeseries, regression='c', nlags="auto")
    kpss_output = pd.Series(kpsstest[0:3],
                            index=['Test Statistic', 'p-value', 'Lags Used'])
    for key, value in kpsstest[3].items():
        kpss_output['Critical Value (%s)' % key] = value
    print(kpss_output)


def cal_rolling_mean_var(y):
    # rolling mean and variance computed manually (same as HW1)
    y = np.array(y)
    rolling_mean = np.zeros(len(y))
    rolling_var = np.zeros(len(y))
    for i in range(len(y)):
        subset = y[:i+1]
        rolling_mean[i] = np.sum(subset) / len(subset)
        if i == 0:
            rolling_var[i] = 0
        else:
            rolling_var[i] = np.sum((subset - rolling_mean[i])**2) / (len(subset) - 1)
    return rolling_mean, rolling_var


def plot_rolling_mean_var(y, name, filename):
    rolling_mean, rolling_var = cal_rolling_mean_var(y)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    ax1.plot(range(len(y)), rolling_mean, label='Rolling mean')
    ax1.set_title('Rolling Mean - ' + name, fontdict=font1)
    ax1.set_xlabel('Samples (hours)', fontdict=font2)
    ax1.set_ylabel('Magnitude', fontdict=font2)
    ax1.legend(fontsize=12)
    ax1.grid(True)

    ax2.plot(range(len(y)), rolling_var, label='Rolling variance')
    ax2.set_title('Rolling Variance - ' + name, fontdict=font1)
    ax2.set_xlabel('Samples (hours)', fontdict=font2)
    ax2.set_ylabel('Magnitude', fontdict=font2)
    ax2.legend(fontsize=12)
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig('figures/' + filename, dpi=150)
    show_plot()


def acf_func(y, num_lags, title, filename):
    # ACF computed manually (same as HW2), plotted two-sided
    y = np.array(y)
    T = len(y)
    y_bar = np.mean(y)

    denom = 0
    for t in range(T):
        denom += (y[t] - y_bar) ** 2

    acf_vals = []
    for tau in range(num_lags + 1):
        num = 0
        for t in range(tau, T):
            num += (y[t] - y_bar) * (y[t - tau] - y_bar)
        acf_vals.append(num / denom)

    acf_full = acf_vals[::-1] + acf_vals[1:]
    lags = list(range(-num_lags, num_lags + 1))
    m = 1.96 / np.sqrt(T)

    plt.figure(figsize=(12, 5))
    (markers, stemlines, baseline) = plt.stem(lags, acf_full, markerfmt='ro')
    plt.setp(stemlines, color='blue')
    plt.setp(baseline, color='black')
    plt.axhspan(-m, m, color='lightblue', alpha=0.3, label='Insignificant region')
    plt.title(title, fontdict=font1)
    plt.xlabel('Lags', fontdict=font2)
    plt.ylabel('Magnitude', fontdict=font2)
    plt.legend()
    plt.tight_layout()
    plt.savefig('figures/' + filename, dpi=150)
    show_plot()
    return acf_vals


def ACF_PACF_Plot(y, lags, title, filename):
    fig = plt.figure(figsize=(12, 7))
    plt.subplot(211)
    plot_acf(y, ax=plt.gca(), lags=lags)
    plt.title('ACF - ' + title, fontdict=font1)
    plt.xlabel('Lags', fontdict=font2)
    plt.ylabel('Magnitude', fontdict=font2)
    plt.subplot(212)
    plot_pacf(y, ax=plt.gca(), lags=lags, method='ywm')
    plt.title('PACF - ' + title, fontdict=font1)
    plt.xlabel('Lags', fontdict=font2)
    plt.ylabel('Magnitude', fontdict=font2)
    fig.tight_layout(pad=2)
    plt.savefig('figures/' + filename, dpi=150)
    show_plot()


def errors(y_true, y_pred):
    # returns MSE, RMSE, mean and variance of the forecast errors
    e = np.array(y_true) - np.array(y_pred)
    mse = np.mean(e ** 2)
    return mse, np.sqrt(mse), np.mean(e), np.var(e)


def plot_forecast(train, test, forecast, title, filename):
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train.values, label='Train')
    plt.plot(test.index, test.values, label='Test')
    plt.plot(test.index, forecast, label='Forecast', alpha=0.6)
    plt.title(title, fontdict=font1)
    plt.xlabel('Time', fontdict=font2)
    plt.ylabel('Power (kW)', fontdict=font2)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('figures/' + filename, dpi=150)
    show_plot()


#%% Step 6: Description of the dataset

df = pd.read_csv('tetouan_hourly_dataset.csv', parse_dates=['DateTime'], index_col='DateTime')
df = df.asfreq('h')

target = 'Zone1_Power'
features = ['Temperature', 'Humidity', 'Wind_Speed', 'General_Diffuse_Flows', 'Diffuse_Flows']
y = df[target]

print("Dataset shape:", df.shape)
print("Date range:", df.index.min(), "to", df.index.max())
print(df.head())
print("\nSummary statistics:")
print(df.describe().round(2))

#%% 6a: Missing observations

print("\nMissing values in each column:")
print(df.isna().sum())
# no missing values, so no cleaning is needed

#%% 6b: Categorical features
# all features are numerical, so one-hot-encoding is not needed

#%% 6c: Down sampling
# the original data was recorded every 10 minutes (52,416 samples)
# it was down sampled to hourly averages in Soumay_Patidar_downsampling.py -> 8,736 samples

#%% 6d: Dependent variable versus time

print("\n>>> Step 6d: plotting the dependent variable")

plt.figure(figsize=(12, 5))
plt.plot(y.index, y.values, label='Zone 1 Power')
plt.title('Zone 1 Power Consumption versus Time', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/6d_power_vs_time.png', dpi=150)
show_plot()

# zoom in on the first two weeks to see the daily cycle
plt.figure(figsize=(12, 5))
plt.plot(y.index[:336], y.values[:336], marker='.', label='Zone 1 Power')
plt.title('Zone 1 Power Consumption - First Two Weeks', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/6d_power_two_weeks.png', dpi=150)
show_plot()

#%% 6e: ACF and PACF of the dependent variable

print("\n>>> Step 6e: ACF and PACF")

acf_raw = acf_func(y, 100, 'ACF of Zone 1 Power (100 lags)', '6e_acf_raw.png')
print("\nACF at lag 24: %.2f" % acf_raw[24])
print("ACF at lag 48: %.2f" % acf_raw[48])
print("ACF at lag 12: %.2f" % acf_raw[12])

ACF_PACF_Plot(y, 100, 'Zone 1 Power', '6e_acf_pacf_raw.png')

#%% 6f: Correlation matrix

print("\n>>> Step 6f: correlation matrix")

corr = df.corr(method='pearson')
print("\nPearson correlation matrix:")
print(corr.round(2))

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Pearson Correlation Matrix', fontdict=font1)
plt.xlabel('Features', fontdict=font2)
plt.ylabel('Features', fontdict=font2)
plt.tight_layout()
plt.savefig('figures/6f_correlation_matrix.png', dpi=150)
show_plot()

#%% 6g: Train/test split (80% / 20%), no shuffling for time series

split = int(len(df) * 0.8)
train = df.iloc[:split]
test = df.iloc[split:]
y_train = train[target]
y_test = test[target]

print("\nTrain set:", len(train), "samples,", train.index.min(), "to", train.index.max())
print("Test set:", len(test), "samples,", test.index.min(), "to", test.index.max())


#%% Step 7: Stationarity

print("\n>>> Step 7: stationarity")

# raw data
print("\nStationarity: raw data ")
ADF_Cal(y)
kpss_test(y)
plot_rolling_mean_var(y, 'Raw Zone 1 Power', '7_rolling_raw.png')

# transformation: seasonal differencing with period 24 (one day)
# y'(t) = y(t) - y(t-24)
y_diff24 = y.diff(24).dropna()

print("\nStationarity: seasonal differencing (lag 24) ")
ADF_Cal(y_diff24)
kpss_test(y_diff24)
plot_rolling_mean_var(y_diff24, 'Seasonally Differenced (lag 24)', '7_rolling_diff24.png')

plt.figure(figsize=(12, 5))
plt.plot(y_diff24.index, y_diff24.values, label='Seasonally differenced')
plt.title('Zone 1 Power after Seasonal Differencing (lag 24)', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power difference (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/7_diff24_vs_time.png', dpi=150)
show_plot()

ACF_PACF_Plot(y_diff24, 100, 'Seasonally Differenced Zone 1 Power', '7_acf_pacf_diff24.png')


#%% Step 8: Time series decomposition (STL)

print("\n>>> Step 8: STL decomposition")

stl = STL(y, period=24, robust=True)
res = stl.fit()
T = res.trend
S = res.seasonal
R = res.resid

# plot original series and the three components
fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
parts = [(y, 'Original'), (T, 'Trend'), (S, 'Seasonal'), (R, 'Residual')]
for i in range(4):
    axes[i].plot(parts[i][0].index, parts[i][0].values, label=parts[i][1])
    axes[i].set_ylabel('Power (kW)', fontdict=font2)
    axes[i].legend(loc='upper right')
    axes[i].grid(True)
axes[0].set_title('STL Decomposition of Zone 1 Power (period = 24)', fontdict=font1)
axes[3].set_xlabel('Time', fontdict=font2)
plt.tight_layout()
plt.savefig('figures/8_stl_components.png', dpi=150)
show_plot()

# strength of trend and seasonality
F_T = max(0, 1 - np.var(R) / np.var(T + R))
F_S = max(0, 1 - np.var(R) / np.var(S + R))
print("\nStrength of trend: %.3f" % F_T)
print("Strength of seasonality: %.3f" % F_S)

# detrended and seasonally adjusted data
detrended = y - T
seasonally_adjusted = y - S

plt.figure(figsize=(12, 5))
plt.plot(y.index, y.values, label='Original')
plt.plot(detrended.index, detrended.values, label='Detrended')
plt.title('Original versus Detrended Data', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/8_detrended.png', dpi=150)
show_plot()

plt.figure(figsize=(12, 5))
plt.plot(y.index, y.values, label='Original')
plt.plot(seasonally_adjusted.index, seasonally_adjusted.values, label='Seasonally adjusted')
plt.title('Original versus Seasonally Adjusted Data', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/8_seasonally_adjusted.png', dpi=150)
show_plot()

#%% 8: Additive versus multiplicative decomposition
# STL only does additive, so classical decomposition (seasonal_decompose) is used here

add = seasonal_decompose(y, model='additive', period=24)
mul = seasonal_decompose(y, model='multiplicative', period=24)

# put both residuals in kW so they can be compared
# additive:       y = T + S + R      -> residual = R
# multiplicative: y = T * S * R      -> residual = y - T * S
resid_add = add.resid.dropna()
resid_mul = (y - mul.trend * mul.seasonal).dropna()

var_add = np.var(resid_add)
var_mul = np.var(resid_mul)
print("\nResidual variance (additive):       %.2f" % var_add)
print("Residual variance (multiplicative): %.2f" % var_mul)
if var_add < var_mul:
    print("Additive decomposition is more accurate (smaller residual variance)")
else:
    print("Multiplicative decomposition is more accurate (smaller residual variance)")

plt.figure(figsize=(12, 5))
plt.plot(resid_add.index, resid_add.values, label='Additive residual', alpha=0.8)
plt.plot(resid_mul.index, resid_mul.values, label='Multiplicative residual', alpha=0.8)
plt.title('Residuals: Additive versus Multiplicative', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Residual (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/8_add_vs_mul.png', dpi=150)
show_plot()


#%% Step 9: Holt-Winters method

print("\n>>> Step 9: Holt-Winters (this step takes the longest)")

# try a few combinations and keep the one with the lowest AIC on the train set
options = [
    ('None', 'add', None, 'add'),
    ('None', 'mul', None, 'mul'),
    ('add (damped)', 'add', 'add', 'add'),
    ('add (damped)', 'mul', 'add', 'mul'),
]

hw_results = []
for trend_name, seas_name, trend, seasonal in options:
    model = ExponentialSmoothing(y_train, trend=trend, seasonal=seasonal,
                                 seasonal_periods=24, damped_trend=(trend is not None)).fit()
    forecast = model.forecast(len(y_test))
    mse, rmse, _, _ = errors(y_test, forecast)
    hw_results.append([trend_name, seas_name, model.aic, mse, rmse])

hw_table = pd.DataFrame(hw_results, columns=['Trend', 'Seasonal', 'AIC (train)', 'Test MSE', 'Test RMSE'])
print("\nHolt-Winters models:")
print(hw_table.round(2))

best = hw_table['AIC (train)'].idxmin()
best_trend, best_seas = options[best][2], options[best][3]
print("\nBest Holt-Winters model (lowest AIC): trend =", options[best][0], ", seasonal =", options[best][1])

hw_model = ExponentialSmoothing(y_train, trend=best_trend, seasonal=best_seas,
                                seasonal_periods=24, damped_trend=(best_trend is not None)).fit()
hw_forecast = hw_model.forecast(len(y_test))

plot_forecast(y_train, y_test, hw_forecast.values,
              'Holt-Winters: Train, Test and Forecast', '9_holt_winters.png')

# zoom: first week of the test set
plt.figure(figsize=(12, 5))
plt.plot(y_test.index[:168], y_test.values[:168], label='Test')
plt.plot(y_test.index[:168], hw_forecast.values[:168], label='Holt-Winters forecast')
plt.title('Holt-Winters Forecast - First Week of Test Set', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/9_holt_winters_zoom.png', dpi=150)
show_plot()


#%% Step 10: Feature selection / dimensionality reduction

print("\n>>> Step 10: feature selection")

X_train = train[features]

# standardize the features
scaler = StandardScaler()
X_std = scaler.fit_transform(X_train)

#%% 10a: SVD and condition number

H = X_std.T @ X_std
U, d, V = np.linalg.svd(H)
print("\nSingular values of X^T X:", np.round(d, 2))
print("Condition number of X: %.2f" % np.linalg.cond(X_std))
print("Largest / smallest singular value of X^T X: %.2f" % (d[0] / d[-1]))
# the condition number of X is the square root of the second value
# both are far below 100, so collinearity is weak

#%% 10b: PCA

pca = PCA()
pca.fit(X_std)
explained = pca.explained_variance_ratio_
cumulative = np.cumsum(explained)
for i in range(len(explained)):
    print("PC%d: explained variance = %.3f, cumulative = %.3f" % (i+1, explained[i], cumulative[i]))

plt.figure(figsize=(10, 5))
plt.plot(range(1, len(cumulative) + 1), cumulative, marker='o', label='Cumulative explained variance')
plt.axhline(0.95, color='red', linestyle='--', label='95% threshold')
plt.title('PCA - Cumulative Explained Variance', fontdict=font1)
plt.xlabel('Number of components', fontdict=font2)
plt.ylabel('Explained variance', fontdict=font2)
plt.xticks(range(1, len(cumulative) + 1))
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/10_pca.png', dpi=150)
show_plot()

#%% 10c: VIF

X_vif = sm.add_constant(pd.DataFrame(X_std, columns=features))
vif = pd.DataFrame()
vif['Feature'] = features
vif['VIF'] = [variance_inflation_factor(X_vif.values, i + 1) for i in range(len(features))]
print("\nVIF:")
print(vif.round(2))
# VIF > 5 would mean strong collinearity

#%% 10d: Backward stepwise regression

remaining = features.copy()
step_rows = []

while True:
    model = sm.OLS(y_train, sm.add_constant(X_train[remaining])).fit()
    pvalues = model.pvalues.drop('const')
    worst = pvalues.idxmax()
    step_rows.append([', '.join(remaining), model.aic, model.bic, model.rsquared_adj,
                      worst, pvalues[worst]])
    if pvalues[worst] > 0.05 and len(remaining) > 1:
        remaining.remove(worst)
    else:
        break

step_table = pd.DataFrame(step_rows, columns=['Features', 'AIC', 'BIC', 'Adj R2',
                                              'Highest p-value feature', 'p-value'])
print("\nBackward stepwise regression:")
print(step_table.round(4))
print("\nFinal selected features:", remaining)

final_ols = sm.OLS(y_train, sm.add_constant(X_train[remaining])).fit()
print(final_ols.summary())
# note: the summary warns about a large condition number because the features are not
# standardized here (different units). On the standardized features the condition
# number is only 2.71, so there is no real collinearity problem.


#%% Step 11: Base models (h-step prediction on the test set)

print("\n>>> Step 11: base models")

h = len(y_test)
train_values = y_train.values

# average method
avg_forecast = np.full(h, np.mean(train_values))

# naive method
naive_forecast = np.full(h, train_values[-1])

# drift method
slope = (train_values[-1] - train_values[0]) / (len(train_values) - 1)
drift_forecast = np.array([train_values[-1] + (i + 1) * slope for i in range(h)])

# simple exponential smoothing (alpha found by fitting on the train set)
ses_model = SimpleExpSmoothing(y_train, initialization_method='estimated').fit()
alpha = ses_model.params['smoothing_level']
ses_forecast = ses_model.forecast(h).values
print("\nSES alpha: %.3f" % alpha)
# alpha = 1 (or very close to 1) means SES gives (almost) all the weight to the last value,
# so it is the same as the naive method

base_forecasts = {
    'Average': avg_forecast,
    'Naive': naive_forecast,
    'Drift': drift_forecast,
    'SES': ses_forecast,
    'Holt-Winters': hw_forecast.values,
}

rows = []
for name, fc in base_forecasts.items():
    mse, rmse, mean_e, var_e = errors(y_test, fc)
    rows.append([name, mse, rmse, mean_e, var_e])

base_table = pd.DataFrame(rows, columns=['Model', 'MSE', 'RMSE', 'Mean of error', 'Variance of error'])
print("\nBase models versus Holt-Winters (h-step forecast on test set):")
print(base_table.round(2))

# plot the four base models
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
names = ['Average', 'Naive', 'Drift', 'SES']
for i, name in enumerate(names):
    ax = axes[i // 2, i % 2]
    ax.plot(y_train.index, y_train.values, label='Train')
    ax.plot(y_test.index, y_test.values, label='Test')
    ax.plot(y_test.index, base_forecasts[name], label=name + ' forecast', color='red')
    ax.set_title(name + ' Method', fontdict=font1)
    ax.set_xlabel('Time', fontdict=font2)
    ax.set_ylabel('Power (kW)', fontdict=font2)
    ax.legend(fontsize=9)
    ax.grid(True)
plt.tight_layout()
plt.savefig('figures/11_base_models.png', dpi=150)
show_plot()

# bar chart of RMSE
plt.figure(figsize=(10, 5))
plt.bar(base_table['Model'], base_table['RMSE'], color='steelblue', label='RMSE')
plt.title('Test RMSE: Base Models versus Holt-Winters', fontdict=font1)
plt.xlabel('Model', fontdict=font2)
plt.ylabel('RMSE (kW)', fontdict=font2)
plt.legend()
plt.grid(True, axis='y')
plt.tight_layout()
plt.savefig('figures/11_rmse_comparison.png', dpi=150)
show_plot()

# SARIMA is compared with these base models in step 18


#%% Step 12: Multiple linear regression

print("\n>>> Step 12: multiple linear regression")

selected = remaining     # the 4 features kept by backward stepwise regression (step 10)
X_train_ols = sm.add_constant(train[selected])
X_test_ols = sm.add_constant(test[selected])

ols_model = sm.OLS(y_train, X_train_ols).fit()
print(ols_model.summary())

#%% 12a: one-step ahead prediction on the test set
# (each test hour is predicted from the features of that hour)

ols_pred_train = ols_model.predict(X_train_ols)
ols_pred_test = ols_model.predict(X_test_ols)
ols_mse, ols_rmse, ols_mean_e, ols_var_e = errors(y_test, ols_pred_test)

#%% 12b: hypothesis tests (F-test and t-test)

print("\nF-test: F = %.2f, p-value = %.4f" % (ols_model.fvalue, ols_model.f_pvalue))
if ols_model.f_pvalue < 0.05:
    print("The F-test rejects H0: at least one feature is useful (the model is significant)")

ttest_table = pd.DataFrame({'Coefficient': ols_model.params,
                            't-value': ols_model.tvalues,
                            'p-value': ols_model.pvalues})
print("\nt-test for each coefficient:")
print(ttest_table.round(4))
print("All p-values < 0.05 -> every coefficient is significant" if (ols_model.pvalues < 0.05).all()
      else "Some coefficients are not significant")

#%% 12c: cross validation for time series (expanding window, train set only)

tscv = TimeSeriesSplit(n_splits=5)
cv_rows = []
fold = 1
for train_idx, val_idx in tscv.split(X_train_ols):
    cv_model = sm.OLS(y_train.iloc[train_idx], X_train_ols.iloc[train_idx]).fit()
    cv_pred = cv_model.predict(X_train_ols.iloc[val_idx])
    cv_mse, cv_rmse, _, _ = errors(y_train.iloc[val_idx], cv_pred)
    cv_rows.append([fold, len(train_idx), len(val_idx), cv_rmse])
    fold = fold + 1
cv_table = pd.DataFrame(cv_rows, columns=['Fold', 'Train size', 'Validation size', 'RMSE'])
print("\nTime series cross validation (5 folds):")
print(cv_table.round(2))
print("Average CV RMSE: %.2f" % cv_table['RMSE'].mean())

#%% 12d: performance metrics

ols_metrics = pd.DataFrame({
    'Metric': ['MSE (test)', 'RMSE (test)', 'AIC', 'BIC', 'R-squared', 'Adjusted R-squared'],
    'Value': [ols_mse, ols_rmse, ols_model.aic, ols_model.bic,
              ols_model.rsquared, ols_model.rsquared_adj]})
print("\nRegression performance:")
print(ols_metrics.round(4))

#%% 12e-g: residual analysis (ACF, Q-value, mean and variance)

ols_resid = (y_train - ols_pred_train).values
acf_func(ols_resid, 50, 'ACF of the Regression Residuals', '12_acf_ols_residuals.png')
Q_ols = q_value(ols_resid, 48)
print("\nRegression residuals:")
print("Q-value (48 lags): %.2f" % Q_ols)
print("Mean of residuals: %.2f" % np.mean(ols_resid))
print("Variance of residuals: %.2f" % np.var(ols_resid))
# the ACF of the residuals still has the 24-hour pattern, so the residuals are NOT white

#%% 12h: train, test and predicted values in one plot

plt.figure(figsize=(12, 5))
plt.plot(y_train.index, y_train.values, label='Train')
plt.plot(y_test.index, y_test.values, label='Test')
plt.plot(y_test.index, ols_pred_test.values, label='Predicted (regression)', alpha=0.8)
plt.title('Multiple Linear Regression: Train, Test and Predicted', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/12_regression.png', dpi=150)
show_plot()


#%% Step 13: ARMA, ARIMA and SARIMA - order determination

print("\n>>> Step 13: ARMA / ARIMA / SARIMA order determination")

s = 24                                         # season = 24 hours
y_tr = y_train.values
y_te = y_test.values
y_tr_d = differencing(y_tr, s)                 # y'(t) = y(t) - y(t-24), train only
y_all_d = differencing(y.values, s)            # train + test (used for one-step test errors)
n_tr_d = len(y_tr_d)

#%% 13a/b: GPAC table of the stationary series y'(t)

ry = acf_values(y_tr_d, 60)
gpac_table = gpac(ry, 8, 8)
print("\nGPAC table of the seasonally differenced series:")
print(np.round(gpac_table, 2))


def plot_gpac(table, title, na, nb, filename, show_column=True):
    # GPAC heatmap with the pattern highlighted (same as HW8)
    # green box = constant column at k = na, black box = row of zeros at j = nb
    j_max = table.shape[0]
    k_max = table.shape[1]
    plt.figure(figsize=(10, 7))
    ax = sns.heatmap(table, annot=True, fmt='.2f', cmap='coolwarm', vmin=-0.1, vmax=0.1,
                     linewidths=0.5, xticklabels=list(range(1, k_max + 1)))
    if na > 0 and show_column:
        ax.add_patch(Rectangle((na - 1, nb), 1, j_max - nb, fill=False, edgecolor='lime', lw=4))
    ax.add_patch(Rectangle((na, nb), k_max - na, 1, fill=False, edgecolor='black', lw=4))
    plt.title('GPAC Table - ' + title, fontdict=font1)
    plt.xlabel('k', fontdict=font2)
    plt.ylabel('j', fontdict=font2)
    plt.tight_layout()
    plt.savefig('figures/' + filename, dpi=150)
    show_plot()


# order 1: ARMA(1,1) -> constant column at k = 1 (about 0.87) and a row of zeros at j = 1
plot_gpac(gpac_table, 'ARMA(1,1) pattern', 1, 1, '13_gpac_arma11.png')
# order 2: ARMA(2,0) -> row of zeros at j = 0 from k = 3. The column k = 2 is not constant,
# so this pattern is weaker; the PACF supports it (cuts off after lag 2, apart from the seasonal spikes)
plot_gpac(gpac_table, 'ARMA(2,0) pattern', 2, 0, '13_gpac_arma20.png', show_column=False)

#%% 13: seasonal order from the ACF/PACF at the seasonal lags (24, 48, 72, ...)

acf_long = acf_values(y_tr_d, 24 * 10)
seasonal_lags = [24 * k for k in range(1, 11)]
seasonal_acf = [acf_long[lag] for lag in seasonal_lags]
pacf_long = pacf(y_tr_d, nlags=24 * 5, method='ywm')
print("\nACF at the seasonal lags 24, 48, ..., 240:", np.round(seasonal_acf, 2))
print("PACF at lags 25, 49, 73, 97:", np.round([pacf_long[25], pacf_long[49], pacf_long[73], pacf_long[97]], 2))
# ACF: -0.39 at lag 24, then much smaller at 48, 72, 96, 120 (0.03, -0.09, -0.06, 0.05) -> cuts off -> seasonal MA(1)
# PACF: spikes at 25, 49, 73, 97 that get smaller (0.36, 0.23, 0.14, 0.12) -> decays -> seasonal MA(1)
# note: ACF at lag 144 = -0.17 and at lag 168 (one week) = 0.36 -> there is also a weekly pattern (not in the model)

band = 1.96 / np.sqrt(n_tr_d)
plt.figure(figsize=(10, 5))
plt.stem(seasonal_lags, seasonal_acf, label='ACF at seasonal lags')
plt.axhspan(-band, band, color='lightblue', alpha=0.4, label='Insignificant region')
plt.title('ACF of y\'(t) at the Seasonal Lags (24, 48, ..., 240)', fontdict=font1)
plt.xlabel('Lag (hours)', fontdict=font2)
plt.ylabel('Magnitude', fontdict=font2)
plt.xticks(seasonal_lags)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/13_seasonal_acf.png', dpi=150)
show_plot()


#%% Step 14: parameter estimation with the LM algorithm

print("\n>>> Step 14: LM parameter estimation")

# order = (na, nb, Na, Nb, s) - all models are fitted on y'(t) = (1 - q^-24) y(t)
models = {
    'ARMA(1,1)': (1, 1, 0, 0, s),
    'ARMA(2,0)': (2, 0, 0, 0, s),
    'ARIMA(0,1,1)_24': (0, 0, 0, 1, s),
    'SARIMA(1,0,1)x(0,1,1)_24': (1, 1, 0, 1, s),
    'SARIMA(2,0,0)x(0,1,1)_24': (2, 0, 0, 1, s),
}

season_diff = np.zeros(s + 1)      # (1 - q^-24)
season_diff[0] = 1
season_diff[s] = -1

results = {}
for name, order in models.items():
    n_params = order[0] + order[1] + order[2] + order[3]
    theta, cov, var_e, sse_list = lm_algorithm(y_tr_d, order, n_params)
    names = param_names(order)
    ci_table = confidence_intervals(theta, cov, names)

    ar, ma = make_polys(theta, order)
    ar_full = np.convolve(ar, season_diff)     # AR part x (1 - q^-24) -> model for y(t)

    # residuals = one-step prediction errors on the train set
    e_train = calc_error(theta, y_tr_d, order)
    # one-step prediction on the test set (same parameters, real past values)
    e_all = calc_error(theta, y_all_d, order)
    e_test = e_all[n_tr_d:]

    # h-step prediction for the whole test set (forecast origin = last train sample)
    e_history = np.concatenate([np.zeros(s), e_train])     # e(t) is 0 for the first 24 hours
    forecast = h_step_forecast(y_tr, e_history, ar_full, ma, len(y_te))

    results[name] = {'order': order, 'theta': theta, 'cov': cov, 'var_e': var_e,
                     'sse_list': sse_list, 'ci': ci_table, 'ar': ar, 'ma': ma,
                     'ar_full': ar_full, 'e_train': e_train, 'e_test': e_test,
                     'forecast': forecast, 'n_params': n_params}

    print(f"\n {name} ")
    print(ci_table.round(4).to_string(index=False))
    print("Estimated variance of error: %.2f" % var_e)
    print("Estimated covariance matrix of the parameters:")
    for row in cov:
        print(" ".join("%10.3e" % v for v in row))
    print("Number of LM iterations:", len(sse_list) - 1)

# SSE vs number of iterations for all models
plt.figure(figsize=(10, 5))
for name in results:
    plt.plot(results[name]['sse_list'], marker='o', label=name)
plt.yscale('log')
plt.title('LM Algorithm: SSE versus Iterations', fontdict=font1)
plt.xlabel('Number of iterations', fontdict=font2)
plt.ylabel('SSE (log scale)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/14_lm_sse.png', dpi=150)
show_plot()


#%% Step 15: Box-Jenkins model with Temperature as the input

print("\n>>> Step 15: Box-Jenkins model (input = Temperature)")

# y'(t) = B(q)/F(q) u'(t) + C(q)/D(q) e(t)
# both the output and the input are seasonally differenced (lag 24) so they are stationary
u_tr_d = differencing(train['Temperature'].values, s)
u_all_d = differencing(df['Temperature'].values, s)

print("Correlation between u'(t) and y'(t): %.3f" % np.corrcoef(u_tr_d, y_tr_d)[0, 1])

#%% 15a: impulse response g(k) with the correlation method  R_u * g = R_uy

K = 40
Ru = autocovariance(u_tr_d, K)
Ruy = cross_correlation(u_tr_d, y_tr_d, K)
g_hat = np.linalg.solve(toeplitz(Ru), Ruy)
print("First 10 impulse response values g(k):", np.round(g_hat[:10], 2))

#%% 15b: G-GPAC (from g) and H-GPAC (from the noise v(t) = y'(t) - g(q)u'(t))

g_gpac = gpac_from_g(g_hat, 7, 7)
v_hat = y_tr_d - signal.lfilter(g_hat, [1], u_tr_d)
h_gpac = gpac(acf_values(v_hat, 30), 7, 7)
print("\nG-GPAC:")
print(np.round(g_gpac, 2))
print("\nH-GPAC:")
print(np.round(h_gpac, 2))

# G-GPAC: the impulse response is small and noisy (only g(0) and g(1) stand out), so there is
#         no clear pattern. Row j = 1 is the closest to 0 -> nb = 1, nf = 0
#         ->  B(q) = b0 + b1 q^-1, F(q) = 1
# H-GPAC: same pattern as step 13 -> ARMA(1,1) -> nc = 1, nd = 1
#         plus the seasonal MA(1) at lag 24 found in step 13
plot_gpac(g_gpac, 'G-GPAC (input part)', 0, 1, '15_g_gpac.png')
plot_gpac(h_gpac, 'H-GPAC (noise part)', 1, 1, '15_h_gpac.png')

#%% 15c: LM parameter estimation for the Box-Jenkins model

bj_names = ['b0', 'b1', 'c1', 'C1 (lag 24)', 'd1']


def bj_polys(theta):
    B = np.array([theta[0], theta[1]])                       # b0 + b1 q^-1
    F = np.array([1.0])                                      # F(q) = 1
    C_seasonal = np.zeros(s + 1)
    C_seasonal[0] = 1
    C_seasonal[s] = theta[3]
    C = np.convolve([1, theta[2]], C_seasonal)               # (1 + c1 q^-1)(1 + C1 q^-24)
    D = np.array([1.0, theta[4]])                            # 1 + d1 q^-1
    return B, F, C, D


def bj_error(theta, data, order):
    # e(t) = D(q)/C(q) [ y'(t) - B(q)/F(q) u'(t) ]
    y_d, u_d = data
    B, F, C, D = bj_polys(theta)
    v = y_d - signal.lfilter(B, F, u_d)
    e = signal.lfilter(D, C, v)
    return e


bj_theta, bj_cov, bj_var_e, bj_sse = lm_algorithm((y_tr_d, u_tr_d), None, 5, err_func=bj_error)
bj_ci = confidence_intervals(bj_theta, bj_cov, bj_names)
print("\nBox-Jenkins parameter estimates:")
print(bj_ci.round(4).to_string(index=False))
print("Estimated variance of error: %.2f" % bj_var_e)
print("Estimated covariance matrix of the parameters:")
for row in bj_cov:
    print(" ".join("%10.3e" % v for v in row))

B_hat, F_hat, C_hat, D_hat = bj_polys(bj_theta)
bj_e_train = bj_error(bj_theta, (y_tr_d, u_tr_d), None)
bj_e_test = bj_error(bj_theta, (y_all_d, u_all_d), None)[n_tr_d:]

#%% 15d: S and Q statistics

lags_test = 48
alpha_test = 0.01      # 1% significance level

# pre-whiten the input with an AR(2) model (order from the GPAC of u'(t))
u_theta, _, _, _ = lm_algorithm(u_tr_d, (2, 0, 0, 0, s), 2)
u_ar, _ = make_polys(u_theta, (2, 0, 0, 0, s))
alpha_u = signal.lfilter(u_ar, [1], u_tr_d)                  # pre-whitened input

S_bj = s_value(alpha_u, bj_e_train, lags_test, len(bj_e_train))
S_dof = lags_test - 1 - 0                                   # K - nb - nf
S_crit = chi2.ppf(1 - alpha_test, S_dof)
Q_bj, Q_dof, Q_crit, Q_white = chi_square_test(bj_e_train, lags_test, 3, alpha_test)   # nc + nd + seasonal

print("\nS = %.2f, DOF = %d, critical value = %.2f" % (S_bj, S_dof, S_crit))
if S_bj < S_crit:
    print("S < S-critical: the residuals and the input are uncorrelated")
else:
    print("S >= S-critical: the residuals and the input are correlated")
print("Q = %.2f, DOF = %d, critical value = %.2f" % (Q_bj, Q_dof, Q_crit))
print("Residuals are white" if Q_white else "Residuals are NOT white (Q is above the critical value)")

#%% 15e: h-step prediction for the test set (the future temperature is known)

w_all = signal.lfilter(B_hat, F_hat, u_all_d)                # input part for train + test
v_train = y_tr_d - w_all[:n_tr_d]                            # noise part on the train set
e_v = signal.lfilter(D_hat, C_hat, v_train)
v_forecast = h_step_forecast(v_train, e_v, D_hat, C_hat, len(y_te))
y_d_forecast = w_all[n_tr_d:] + v_forecast                   # forecast of y'(t)

# undo the seasonal differencing: y(t) = y(t-24) + y'(t)
y_values = list(y_tr)
bj_forecast = []
for i in range(len(y_te)):
    y_new = y_values[-s] + y_d_forecast[i]
    y_values.append(y_new)
    bj_forecast.append(y_new)
bj_forecast = np.array(bj_forecast)

results['Box-Jenkins'] = {'theta': bj_theta, 'cov': bj_cov, 'var_e': bj_var_e, 'ci': bj_ci,
                          'e_train': bj_e_train, 'e_test': bj_e_test,
                          'forecast': bj_forecast, 'n_params': 5,
                          'ar': np.convolve(F_hat, D_hat), 'ma': C_hat}


#%% Step 16: residual analysis and diagnostic tests

print("\n>>> Step 16: residual analysis")

diag_rows = []
for name in results:
    r = results[name]
    e_tr = r['e_train']
    if name == 'Box-Jenkins':
        n_noise = 3
    else:
        n_noise = r['n_params']
    Q, dof, crit, white = chi_square_test(e_tr, lags_test, n_noise)
    forecast_error = y_te - r['forecast']

    # zero/pole cancellation: compare the roots of the estimated AR and MA parts
    zeros = np.roots(r['ma'])
    poles = np.roots(r['ar'])
    if len(zeros) == 0 or len(poles) == 0:
        min_dist = '-'                    # no zeros or no poles -> nothing can cancel
        cancel = 'No'
    else:
        dist = np.inf
        for z in zeros:
            for p in poles:
                dist = min(dist, abs(z - p))
        min_dist = round(dist, 2)
        cancel = 'Yes' if dist < 0.1 else 'No'

    diag_rows.append([name, Q, crit, 'Yes' if white else 'No', np.mean(e_tr),
                      np.var(e_tr), np.var(forecast_error), min_dist, cancel])

diag_table = pd.DataFrame(diag_rows, columns=['Model', 'Q', 'Q critical', 'White',
                                              'Mean of residuals', 'Var of residuals',
                                              'Var of forecast errors', 'Closest zero-pole',
                                              'Zero/pole cancel'])
print("\nChi-square whiteness test (48 lags, alpha = 0.01) and residual checks:")
print(diag_table.round(2).to_string(index=False))
# mean of the residuals is close to 0 (compared with their std of ~720 kW) -> unbiased
# variance of forecast errors >> variance of residuals: errors grow with the horizon
# no zero is closer than 0.1 to a pole -> no zero/pole cancellation, so no simplification

# largest residual autocorrelations of the SARIMA(1,0,1)x(0,1,1)_24 model
r_sarima = np.array(acf_values(results['SARIMA(1,0,1)x(0,1,1)_24']['e_train'], 200))
print("\nSARIMA(1,0,1)x(0,1,1)_24 residual ACF: largest |r| in lags 1-48 = %.3f, "
      "1%% band = %.3f, r(168) = %.3f"
      % (np.max(np.abs(r_sarima[1:49])), 2.576 / np.sqrt(n_tr_d), r_sarima[168]))

# final coefficient confidence intervals (no cancellation, so the same as step 14)
print("\nFinal coefficient confidence intervals (SARIMA(1,0,1)x(0,1,1)_24):")
print(results['SARIMA(1,0,1)x(0,1,1)_24']['ci'].round(4).to_string(index=False))

# ACF of the residuals for the SARIMA models (look for any spike left)
fig, axes = plt.subplots(2, 1, figsize=(12, 8))
for ax, name in zip(axes, ['SARIMA(1,0,1)x(0,1,1)_24', 'SARIMA(2,0,0)x(0,1,1)_24']):
    r_e = acf_values(results[name]['e_train'], 60)
    ax.stem(range(len(r_e)), r_e, label='ACF of residuals')
    b = 2.576 / np.sqrt(len(results[name]['e_train']))
    ax.axhspan(-b, b, color='lightblue', alpha=0.4, label='Insignificant region (1%)')
    ax.set_title('ACF of the Residuals - ' + name, fontdict=font1)
    ax.set_xlabel('Lags', fontdict=font2)
    ax.set_ylabel('Magnitude', fontdict=font2)
    ax.set_ylim(-0.2, 1.05)
    ax.legend()
    ax.grid(True)
plt.tight_layout()
plt.savefig('figures/16_residual_acf.png', dpi=150)
show_plot()


#%% Step 17: compare the models and develop the forecast function

print("\n>>> Step 17: model comparison and forecast function")

compare_rows = []
for name in results:
    r = results[name]
    _, rmse_1, _, _ = errors(np.zeros(len(r['e_test'])), r['e_test'])          # one-step test RMSE
    _, rmse_h, _, _ = errors(y_te, r['forecast'])                              # h-step test RMSE
    _, rmse_week, _, _ = errors(y_te[:168], r['forecast'][:168])               # first week
    compare_rows.append([name, r['var_e'], rmse_1, rmse_week, rmse_h])
compare_table = pd.DataFrame(compare_rows, columns=['Model', 'Residual variance (train)',
                                                    '1-step RMSE (test)', 'h-step RMSE week 1',
                                                    'h-step RMSE (test)'])
print(compare_table.round(2).to_string(index=False))

#%% 17: forecast function of the final model, SARIMA(1,0,1)x(0,1,1)_24
#  (1 + a1 q^-1)(1 - q^-24) y(t) = (1 + b1 q^-1)(1 + B1 q^-24) e(t)
#  y(t) = -a1 y(t-1) + y(t-24) + a1 y(t-25) + e(t) + b1 e(t-1) + B1 e(t-24) + b1 B1 e(t-25)

final_name = 'SARIMA(1,0,1)x(0,1,1)_24'
a1, b1, B1 = results[final_name]['theta']


def term(v):
    # writes a coefficient with its sign, e.g. -0.8713 -> "- 0.8713"
    if v >= 0:
        return "+ %.4f" % v
    return "- %.4f" % abs(v)


print("\nFinal model: (1 " + term(a1) + "q^-1)(1 - q^-24) y(t) = (1 " + term(b1) + "q^-1)(1 "
      + term(B1) + "q^-24) e(t)")


def final_forecast(y_hist, e_hist, h_max):
    # forecast function written out from the equation above (see the hand-written pages)
    # known y and e come from the history; future y = forecast, future e = 0
    y_v = list(y_hist)
    e_v = list(e_hist)
    out = []
    for h in range(1, h_max + 1):
        y_new = (-a1 * y_v[-1] + y_v[-24] + a1 * y_v[-25]
                 + b1 * e_v[-1] + B1 * e_v[-24] + b1 * B1 * e_v[-25])
        y_v.append(y_new)
        e_v.append(0)
        out.append(y_new)
    return np.array(out)


final_e_hist = np.concatenate([np.zeros(s), results[final_name]['e_train']])
final_fc = final_forecast(y_tr, final_e_hist, len(y_te))
print("Largest difference from the general forecast code: %.6f"
      % np.max(np.abs(final_fc - results[final_name]['forecast'])))

# values used in the hand-written number check (forecast origin t = last train hour)
print("\nNumbers for the hand-written check (t = %s):" % y_train.index[-1])
for lag in [0, 22, 23, 24]:
    print(f"  y(t-{lag}) = {y_tr[-1 - lag]:.2f}" if lag > 0 else f"  y(t) = {y_tr[-1]:.2f}")
for lag in [0, 22, 23, 24]:
    print(f"  e(t-{lag}) = {final_e_hist[-1 - lag]:.2f}" if lag > 0 else f"  e(t) = {final_e_hist[-1]:.2f}")
print("  y_hat(1) = %.2f,  y_hat(2) = %.2f" % (final_fc[0], final_fc[1]))


#%% Step 18: final model selection

print("\n>>> Step 18: final model selection")

all_rows = []
for i in range(len(base_table)):
    all_rows.append([base_table['Model'][i], base_table['RMSE'][i]])
all_rows.append(['Regression', ols_rmse])
for name in results:
    _, rmse_h, _, _ = errors(y_te, results[name]['forecast'])
    all_rows.append([name, rmse_h])
final_table = pd.DataFrame(all_rows, columns=['Model', 'h-step RMSE (test)'])

best_base = base_table.iloc[:4]['RMSE'].min()                   # best of average, naive, drift, SES
best_base_name = base_table.iloc[:4].loc[base_table.iloc[:4]['RMSE'].idxmin(), 'Model']
final_table['Improvement vs ' + best_base_name + ' (%)'] = (best_base - final_table['h-step RMSE (test)']) / best_base * 100
print(final_table.round(2).to_string(index=False))

_, final_rmse, _, _ = errors(y_te, final_fc)
print("\nFinal model %s: %.1f%% lower h-step RMSE than the best base model (%s)"
      % (final_name, (best_base - final_rmse) / best_base * 100, best_base_name))


#%% Step 19: h-step ahead prediction for the whole test set

print("\n>>> Step 19: h-step prediction")

plt.figure(figsize=(12, 5))
plt.plot(y_test.index, y_te, label='Test (true values)')
plt.plot(y_test.index, final_fc, label='h-step prediction (' + final_name + ')', alpha=0.8)
plt.title('h-step Prediction versus Test Set', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/19_h_step_full.png', dpi=150)
show_plot()

plt.figure(figsize=(12, 5))
plt.plot(y_test.index[:168], y_te[:168], label='Test (true values)')
plt.plot(y_test.index[:168], final_fc[:168], label='h-step prediction', alpha=0.9)
plt.title('h-step Prediction - First Week of the Test Set', fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/19_h_step_week1.png', dpi=150)
show_plot()

# one-step prediction on the train set (first two weeks) for the final model
one_step_train = y_tr[s:] - results[final_name]['e_train']
plt.figure(figsize=(12, 5))
plt.plot(y_train.index[s:s + 336], y_tr[s:s + 336], label='Train (true values)')
plt.plot(y_train.index[s:s + 336], one_step_train[:336], '--', label='One-step prediction')
plt.title('One-step Prediction on the Train Set - ' + final_name, fontdict=font1)
plt.xlabel('Time', fontdict=font2)
plt.ylabel('Power (kW)', fontdict=font2)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/19_one_step_train.png', dpi=150)
show_plot()

# h-step RMSE grows with the horizon: RMSE of each week of the test set
weeks = len(y_te) // 168
week_rmse = []
for w in range(weeks):
    _, r_w, _, _ = errors(y_te[w * 168:(w + 1) * 168], final_fc[w * 168:(w + 1) * 168])
    week_rmse.append(r_w)
print("h-step RMSE for each week of the test set:", np.round(week_rmse, 0))


#%% Save the main tables (used in the report)

os.makedirs('results', exist_ok=True)
compare_table.to_csv('results/model_comparison.csv', index=False)
final_table.to_csv('results/final_model_selection.csv', index=False)
diag_table.to_csv('results/residual_diagnostics.csv', index=False)
file_names = {'ARMA(1,1)': 'ARMA_1_1', 'ARMA(2,0)': 'ARMA_2_0', 'ARIMA(0,1,1)_24': 'ARIMA_0_1_1_24',
              'SARIMA(1,0,1)x(0,1,1)_24': 'SARIMA_101_011_24', 'SARIMA(2,0,0)x(0,1,1)_24': 'SARIMA_200_011_24',
              'Box-Jenkins': 'Box_Jenkins'}
for name in results:
    results[name]['ci'].to_csv('results/params_' + file_names[name] + '.csv', index=False)
print("Tables saved in the results folder")


#%% Show all plots together

print("\nAll steps finished. All figures are saved in the figures folder.")
if SHOW_PLOTS:
    print("Opening all plots together (close them to end the program)...")
    plt.show()
