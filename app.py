# DATS 6313: Time Series Analysis & Modeling
# Final Term Project: Dashboard (Python Dash & Flask)
# Soumay Patidar
#
# Run locally:   python app.py
# Online:        deployed on Google Cloud Run (GCP), see readme.txt
#
# The app repeats the analysis of Soumay_Patidar_FTP.py (same data, same functions,
# same model orders) and shows the results with interactive plots.
# Dash is built on top of Flask: app.server is the Flask server.

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit
from scipy import signal
from scipy.linalg import toeplitz
from scipy.stats import chi2
from dash import Dash, html, dcc, Input, Output
from flask import send_file
import warnings

from ts_functions import (cal_rolling_mean_var, acf_values, autocovariance, cross_correlation,
                          differencing, gpac, gpac_from_g, make_polys, param_names, calc_error,
                          lm_algorithm, confidence_intervals, q_value, chi_square_test, s_value,
                          h_step_forecast, errors)

warnings.filterwarnings("ignore")

DATA_FILE = "tetouan_hourly_dataset.csv"
EQ_PDF = "Soumay_Patidar_FTP_Handwritten_Equations.pdf"
FEATURES = ['Temperature', 'Humidity', 'Wind_Speed', 'General_Diffuse_Flows', 'Diffuse_Flows']
S = 24
COLORS = {'train': '#1f77b4', 'test': '#ff7f0e', 'pred': '#2ca02c'}


#%% Load the data

def load_data():
    df = pd.read_csv(DATA_FILE, parse_dates=['DateTime'], index_col='DateTime')
    df = df.asfreq('h')
    return df


#%% Run the whole analysis once (when the app starts)

def run_all():
    df = load_data()
    y = df['Zone1_Power']
    split = int(len(df) * 0.8)
    train, test = df.iloc[:split], df.iloc[split:]
    y_train, y_test = train['Zone1_Power'], test['Zone1_Power']
    R = {'df': df, 'train': train, 'test': test, 'split': split}

    # Step 7: stationarity
    y_d = y.diff(S).dropna()
    R['adf_raw'] = adfuller(y)
    R['kpss_raw'] = kpss(y, regression='c', nlags='auto')
    R['adf_d'] = adfuller(y_d)
    R['kpss_d'] = kpss(y_d, regression='c', nlags='auto')
    R['roll_raw'] = cal_rolling_mean_var(y.values)
    R['roll_d'] = cal_rolling_mean_var(y_d.values)
    R['y_d'] = y_d

    # Step 8: decomposition
    res = STL(y, period=S, robust=True).fit()
    T, Sea, Rr = res.trend, res.seasonal, res.resid
    R['stl'] = (T, Sea, Rr)
    R['F_T'] = max(0, 1 - np.var(Rr) / np.var(T + Rr))
    R['F_S'] = max(0, 1 - np.var(Rr) / np.var(Sea + Rr))
    add = seasonal_decompose(y, model='additive', period=S)
    mul = seasonal_decompose(y, model='multiplicative', period=S)
    R['var_add'] = np.var(add.resid.dropna())
    R['var_mul'] = np.var((y - mul.trend * mul.seasonal).dropna())

    # Step 9: Holt-Winters (lowest AIC on the train set)
    options = [('None', 'add', None, 'add'), ('None', 'mul', None, 'mul'),
               ('add (damped)', 'add', 'add', 'add'), ('add (damped)', 'mul', 'add', 'mul')]
    hw_rows, hw_fcs = [], []
    for tn, sn, t, sea in options:
        m = ExponentialSmoothing(y_train, trend=t, seasonal=sea, seasonal_periods=S,
                                 damped_trend=(t is not None)).fit()
        fc = m.forecast(len(y_test)).values
        hw_rows.append([tn, sn, m.aic, errors(y_test, fc)[1]])
        hw_fcs.append(fc)
    R['hw_table'] = pd.DataFrame(hw_rows, columns=['Trend', 'Seasonal', 'AIC (train)', 'Test RMSE'])
    best = int(R['hw_table']['AIC (train)'].idxmin())
    R['hw_best'] = best
    R['hw_forecast'] = hw_fcs[best]

    # Step 10: feature selection
    X_std = StandardScaler().fit_transform(train[FEATURES])
    R['cond'] = np.linalg.cond(X_std)
    X_vif = sm.add_constant(pd.DataFrame(X_std, columns=FEATURES))
    R['vif'] = pd.DataFrame({'Feature': FEATURES,
                             'VIF': [variance_inflation_factor(X_vif.values, i + 1) for i in range(5)]})
    R['pca_cum'] = np.cumsum(PCA().fit(X_std).explained_variance_ratio_)
    remaining = FEATURES.copy()
    step_rows = []
    while True:
        m = sm.OLS(y_train, sm.add_constant(train[remaining])).fit()
        p = m.pvalues.drop('const')
        worst = p.idxmax()
        step_rows.append([', '.join(remaining), m.aic, m.bic, m.rsquared_adj, worst, p[worst]])
        if p[worst] > 0.05 and len(remaining) > 1:
            remaining.remove(worst)
        else:
            break
    R['stepwise'] = pd.DataFrame(step_rows, columns=['Features', 'AIC', 'BIC', 'Adj R2',
                                                     'Highest p-value feature', 'p-value'])
    R['selected'] = remaining

    # Step 11: base models
    tv = y_train.values
    h = len(y_test)
    slope = (tv[-1] - tv[0]) / (len(tv) - 1)
    ses = SimpleExpSmoothing(y_train, initialization_method='estimated').fit()
    R['base'] = {'Average': np.full(h, tv.mean()), 'Naive': np.full(h, tv[-1]),
                 'Drift': np.array([tv[-1] + (i + 1) * slope for i in range(h)]),
                 'SES': ses.forecast(h).values}
    R['ses_alpha'] = ses.params['smoothing_level']

    # Step 12: regression
    Xtr = sm.add_constant(train[remaining])
    Xte = sm.add_constant(test[remaining])
    ols = sm.OLS(y_train, Xtr).fit()
    R['ols'] = ols
    R['ols_pred'] = ols.predict(Xte).values
    R['ols_resid'] = (y_train - ols.predict(Xtr)).values
    cv = []
    for k, (a, b) in enumerate(TimeSeriesSplit(n_splits=5).split(Xtr), 1):
        cm = sm.OLS(y_train.iloc[a], Xtr.iloc[a]).fit()
        cv.append([k, len(a), len(b), errors(y_train.iloc[b], cm.predict(Xtr.iloc[b]))[1]])
    R['cv'] = pd.DataFrame(cv, columns=['Fold', 'Train size', 'Validation size', 'RMSE'])

    # Step 13-14: ARMA / ARIMA / SARIMA
    y_tr, y_te = y_train.values, y_test.values
    y_tr_d = differencing(y_tr, S)
    y_all_d = differencing(y.values, S)
    n_d = len(y_tr_d)
    R['y_tr_d'] = y_tr_d
    R['gpac'] = gpac(acf_values(y_tr_d, 60), 8, 8)
    acf_long = acf_values(y_tr_d, 240)
    R['seasonal_acf'] = [acf_long[24 * k] for k in range(1, 11)]
    sdiff = np.zeros(S + 1)
    sdiff[0], sdiff[S] = 1, -1
    models = {'ARMA(1,1)': (1, 1, 0, 0, S), 'ARMA(2,0)': (2, 0, 0, 0, S),
              'ARIMA(0,1,1)_24': (0, 0, 0, 1, S), 'SARIMA(1,0,1)x(0,1,1)_24': (1, 1, 0, 1, S),
              'SARIMA(2,0,0)x(0,1,1)_24': (2, 0, 0, 1, S)}
    res_m = {}
    for name, order in models.items():
        n = sum(order[:4])
        th, cov, ve, sl = lm_algorithm(y_tr_d, order, n)
        ar, ma = make_polys(th, order)
        e_tr = calc_error(th, y_tr_d, order)
        e_te = calc_error(th, y_all_d, order)[n_d:]
        fc = h_step_forecast(y_tr, np.concatenate([np.zeros(S), e_tr]),
                             np.convolve(ar, sdiff), ma, len(y_te))
        res_m[name] = {'theta': th, 'cov': cov, 'var_e': ve, 'sse': sl,
                       'ci': confidence_intervals(th, cov, param_names(order)),
                       'ar': ar, 'ma': ma, 'e_train': e_tr, 'e_test': e_te,
                       'forecast': fc, 'n_params': n}

    # Step 15: Box-Jenkins with Temperature
    u_tr_d = differencing(train['Temperature'].values, S)
    u_all_d = differencing(df['Temperature'].values, S)
    Ru = autocovariance(u_tr_d, 40)
    g_hat = np.linalg.solve(toeplitz(Ru), cross_correlation(u_tr_d, y_tr_d, 40))
    R['g_hat'] = g_hat
    R['g_gpac'] = gpac_from_g(g_hat, 7, 7)
    R['h_gpac'] = gpac(acf_values(y_tr_d - signal.lfilter(g_hat, [1], u_tr_d), 30), 7, 7)
    R['corr_ud_yd'] = np.corrcoef(u_tr_d, y_tr_d)[0, 1]

    def bj_polys(theta):
        Cs = np.zeros(S + 1)
        Cs[0], Cs[S] = 1, theta[3]
        return (np.array([theta[0], theta[1]]), np.array([1.0]),
                np.convolve([1, theta[2]], Cs), np.array([1.0, theta[4]]))

    def bj_error(theta, data, order):
        yd, ud = data
        B, F, C, D = bj_polys(theta)
        return signal.lfilter(D, C, yd - signal.lfilter(B, F, ud))

    bth, bcov, bve, bsse = lm_algorithm((y_tr_d, u_tr_d), None, 5, err_func=bj_error)
    B, F, C, D = bj_polys(bth)
    be_tr = bj_error(bth, (y_tr_d, u_tr_d), None)
    be_te = bj_error(bth, (y_all_d, u_all_d), None)[n_d:]
    w_all = signal.lfilter(B, F, u_all_d)
    v_tr = y_tr_d - w_all[:n_d]
    v_fc = h_step_forecast(v_tr, signal.lfilter(D, C, v_tr), D, C, len(y_te))
    yd_fc = w_all[n_d:] + v_fc
    vals = list(y_tr)
    for i in range(len(y_te)):
        vals.append(vals[-S] + yd_fc[i])
    u_th, _, _, _ = lm_algorithm(u_tr_d, (2, 0, 0, 0, S), 2)
    u_ar, _ = make_polys(u_th, (2, 0, 0, 0, S))
    S_bj = s_value(signal.lfilter(u_ar, [1], u_tr_d), be_tr, 48, len(be_tr))
    res_m['Box-Jenkins'] = {'theta': bth, 'cov': bcov, 'var_e': bve, 'sse': bsse,
                            'ci': confidence_intervals(bth, bcov, ['b0', 'b1', 'c1', 'C1 (lag 24)', 'd1']),
                            'ar': np.convolve(F, D), 'ma': C, 'e_train': be_tr, 'e_test': be_te,
                            'forecast': np.array(vals[len(y_tr):]), 'n_params': 5}
    R['S_bj'] = (S_bj, 47, chi2.ppf(0.99, 47))      # DOF = K - nb - nf = 48 - 1 - 0
    R['models'] = res_m
    R['y_tr'], R['y_te'] = y_tr, y_te
    return R


#%% Small helpers for plots, tables and cards

def line_fig(title, xlabel, ylabel):
    fig = go.Figure()
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title=ylabel, height=430,
                      template='plotly_white',
                      legend=dict(orientation='h', y=1.02, x=1, xanchor='right', yanchor='bottom'),
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


def stem_fig(lags, values, title, band=None, xlabel='Lags'):
    fig = go.Figure()
    for x, v in zip(lags, values):
        fig.add_trace(go.Scatter(x=[x, x], y=[0, v], mode='lines', line=dict(color='#1f77b4'),
                                 showlegend=False, hoverinfo='skip'))
    fig.add_trace(go.Scatter(x=list(lags), y=list(values), mode='markers', name='ACF',
                             marker=dict(color='red', size=6)))
    if band is not None:
        fig.add_hrect(y0=-band, y1=band, fillcolor='lightblue', opacity=0.4, line_width=0)
    fig.update_layout(title=title, xaxis_title=xlabel, yaxis_title='Magnitude', height=380,
                      template='plotly_white', margin=dict(l=10, r=10, t=60, b=10))
    return fig


def gpac_fig(table, title):
    k = table.shape[1]
    fig = px.imshow(np.clip(table, -1.5, 1.5), color_continuous_scale='RdBu_r',
                    zmin=-0.1, zmax=0.1, aspect='auto',
                    x=[str(i) for i in range(1, k + 1)], y=[str(i) for i in range(table.shape[0])])
    fig.update_traces(text=np.round(table, 2), texttemplate='%{text}')
    fig.update_layout(title=title, xaxis_title='k', yaxis_title='j', height=430,
                      margin=dict(l=10, r=10, t=60, b=10))
    return fig


def graph(fig):
    return dcc.Graph(figure=fig, config={'displaylogo': False})


def make_table(df, digits=2, index=False, sci=False):
    # turns a pandas DataFrame into a simple HTML table
    if index:
        df = df.reset_index()
    header = html.Tr([html.Th(str(c)) for c in df.columns])
    rows = []
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                v = f"{v:.3e}" if sci else f"{v:,.{digits}f}"
            cells.append(html.Td(str(v)))
        rows.append(html.Tr(cells))
    return html.Div(html.Table([html.Thead(header), html.Tbody(rows)], className='table'),
                    className='table-wrap')


def metric(label, value, note=None):
    children = [html.Div(label, className='metric-label'), html.Div(value, className='metric-value')]
    if note:
        children.append(html.Div(note, className='metric-note'))
    return html.Div(children, className='metric')


def row(*children):
    return html.Div(list(children), className='row')


def text(md):
    return dcc.Markdown(md, mathjax=True, className='text')


#%% Run the analysis once and create the app

R = run_all()
df, train, test = R['df'], R['train'], R['test']
y_tr, y_te = R['y_tr'], R['y_te']
M = R['models']
FINAL = 'SARIMA(1,0,1)x(0,1,1)_24'

app = Dash(__name__, title="Tetouan Power Forecasting", suppress_callback_exceptions=True)
server = app.server          # the Flask server (used by gunicorn on Google Cloud Run)


# Flask routes (plain Flask, next to the Dash pages)
@server.route('/health')
def health():
    return {'status': 'ok', 'samples': int(len(df))}


@server.route('/equations-pdf')
def equations_pdf():
    if os.path.exists(EQ_PDF):
        return send_file(EQ_PDF, as_attachment=True)
    return "The hand-written equations are submitted as a separate PDF.", 404


def comparison_table():
    rows = []
    for name, f in R['base'].items():
        rows.append([name, errors(y_te, f)[1]])
    rows.append(['Holt-Winters', errors(y_te, R['hw_forecast'])[1]])
    rows.append(['Regression', errors(y_te, R['ols_pred'])[1]])
    for name, r in M.items():
        rows.append([name, errors(y_te, r['forecast'])[1]])
    t = pd.DataFrame(rows, columns=['Model', 'h-step RMSE (test)'])
    best_base = t.iloc[:4]['h-step RMSE (test)'].min()
    t['Improvement vs best base model (%)'] = (best_base - t['h-step RMSE (test)']) / best_base * 100
    return t


#%% Pages

def page_overview():
    final_rmse = errors(y_te, M[FINAL]['forecast'])[1]
    ct = comparison_table()
    best_base = ct.iloc[:4]['h-step RMSE (test)'].min()
    fig = line_fig("Zone 1 Power Consumption (hourly, 2017)", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=train.index, y=y_tr, name='Train', line=dict(color=COLORS['train'])))
    fig.add_trace(go.Scatter(x=test.index, y=y_te, name='Test', line=dict(color=COLORS['test'])))
    return [html.H1("Forecasting Hourly Electricity Demand in Tetouan City"),
            text("This dashboard shows every step of my DATS 6313 term project: forecasting the hourly "
                 "power consumption of **Zone 1** in Tetouan, Morocco (2017)."),
            row(metric("Hourly samples", f"{len(df):,}"),
                metric("Strength of seasonality", f"{R['F_S']:.3f}"),
                metric("Final model", "SARIMA"),
                metric("Better than best base model", f"{(best_base - final_rmse) / best_base * 100:.1f}%")),
            graph(fig),
            html.Div("Tip: drag on any plot to zoom in, double-click to zoom out. Use the menu on the "
                     "left to go through the steps.", className='info')]


def page_dataset():
    fig = line_fig("Zone 1 Power - first two weeks", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=df.index[:336], y=df['Zone1_Power'][:336], name='Zone 1 Power',
                             mode='lines+markers', marker=dict(size=3)))
    corr = df.corr()
    fig_c = px.imshow(corr, text_auto='.2f', color_continuous_scale='RdBu_r', zmin=-1, zmax=1,
                      title="Pearson Correlation Matrix")
    fig_c.update_layout(height=500, xaxis_title='Features', yaxis_title='Features')
    return [html.H2("Step 6: Description of the dataset"),
            row(metric("Samples", f"{len(df):,}"),
                metric("Missing values", str(int(df.isna().sum().sum()))),
                metric("Train / Test", f"{len(train):,} / {len(test):,}")),
            text("Dependent variable: **Zone 1 Power Consumption (kW)**. Independent variables: "
                 + ", ".join(FEATURES) + ". All are numerical (no one-hot encoding needed). "
                 "The original 10-minute data was averaged to hourly values."),
            make_table(df.describe(), index=True),
            graph(fig),
            html.Label("Number of ACF lags"),
            dcc.Slider(24, 200, 24, value=96, id='acf-lags'),
            dcc.Graph(id='acf-graph'),
            text("The ACF repeats every 24 lags (peaks of about 0.96) and the peaks barely decay: "
                 "a strong daily cycle and a non-stationary series."),
            graph(fig_c)]


@app.callback(Output('acf-graph', 'figure'), Input('acf-lags', 'value'))
def update_acf(lags):
    r = acf_values(df['Zone1_Power'].values, lags)
    return stem_fig(range(lags + 1), r, "ACF of Zone 1 Power", 1.96 / np.sqrt(len(df)))


def page_stationarity():
    t = pd.DataFrame({'Test': ['ADF statistic', 'ADF p-value', 'KPSS statistic', 'KPSS p-value'],
                      'Raw data': [R['adf_raw'][0], R['adf_raw'][1], R['kpss_raw'][0], R['kpss_raw'][1]],
                      'Seasonal difference (lag 24)': [R['adf_d'][0], R['adf_d'][1],
                                                       R['kpss_d'][0], R['kpss_d'][1]]})
    r = acf_values(R['y_d'].values, 100)
    return [html.H2("Step 7: Stationarity"),
            make_table(t, 4),
            text("Raw data: ADF rejects a unit root but KPSS rejects stationarity (ADF does not test for "
                 "seasonality). After the seasonal difference **y'(t) = y(t) − y(t−24)** both tests agree "
                 "the series is stationary. (KPSS p-values are limited to the 0.01–0.10 range by statsmodels.)"),
            html.Label("Rolling mean and variance of"),
            dcc.RadioItems(["Raw data", "Seasonally differenced data"], "Raw data", id='roll-which',
                           inline=True, className='radio'),
            row(html.Div(dcc.Graph(id='roll-mean'), className='half'),
                html.Div(dcc.Graph(id='roll-var'), className='half')),
            graph(stem_fig(range(101), r, "ACF of the seasonally differenced series",
                           1.96 / np.sqrt(len(R['y_d']))))]


@app.callback(Output('roll-mean', 'figure'), Output('roll-var', 'figure'), Input('roll-which', 'value'))
def update_rolling(which):
    rm, rv = R['roll_raw'] if which == "Raw data" else R['roll_d']
    f1 = line_fig("Rolling mean - " + which, "Samples (hours)", "Magnitude")
    f1.add_trace(go.Scatter(y=rm, name='Rolling mean'))
    f2 = line_fig("Rolling variance - " + which, "Samples (hours)", "Magnitude")
    f2.add_trace(go.Scatter(y=rv, name='Rolling variance'))
    return f1, f2


def page_decomposition():
    return [html.H2("Step 8: Time series decomposition (STL, period = 24)"),
            row(metric("Strength of trend", f"{R['F_T']:.3f}"),
                metric("Strength of seasonality", f"{R['F_S']:.3f}")),
            html.Label("Component"),
            dcc.Dropdown(["Trend", "Seasonal", "Residual", "Detrended", "Seasonally adjusted"], "Trend",
                         id='stl-part', clearable=False),
            dcc.Graph(id='stl-graph'),
            text(f"Residual variance, additive: **{R['var_add']:,.0f}**, multiplicative: "
                 f"**{R['var_mul']:,.0f}**. Additive is slightly better (about "
                 f"{(R['var_mul'] - R['var_add']) / R['var_add'] * 100:.0f}% lower).")]


@app.callback(Output('stl-graph', 'figure'), Input('stl-part', 'value'))
def update_stl(part):
    T, Sea, Rr = R['stl']
    series = {'Trend': T, 'Seasonal': Sea, 'Residual': Rr,
              'Detrended': df['Zone1_Power'] - T, 'Seasonally adjusted': df['Zone1_Power'] - Sea}[part]
    fig = line_fig("STL - " + part, "Time", "Power (kW)")
    if part in ("Detrended", "Seasonally adjusted"):
        fig.add_trace(go.Scatter(x=df.index, y=df['Zone1_Power'], name='Original', opacity=0.5))
    fig.add_trace(go.Scatter(x=df.index, y=series, name=part))
    return fig


def page_holt_winters():
    b = R['hw_table'].iloc[R['hw_best']]
    return [html.H2("Step 9: Holt-Winters"),
            make_table(R['hw_table']),
            text(f"Best model on the train set (lowest AIC): trend = **{b['Trend']}**, seasonal = "
                 f"**{b['Seasonal']}**. Holt-Winters is fitted with a numerical optimizer, so the numbers "
                 "can change slightly between package versions."),
            html.Label("Days of the test set to show"),
            dcc.Slider(3, 73, 1, value=14, id='hw-days', marks={d: str(d) for d in [3, 14, 28, 42, 56, 73]}),
            dcc.Graph(id='hw-graph')]


@app.callback(Output('hw-graph', 'figure'), Input('hw-days', 'value'))
def update_hw(days):
    n = days * 24
    fig = line_fig("Holt-Winters forecast vs test set", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=test.index[:n], y=y_te[:n], name='Test', line=dict(color=COLORS['test'])))
    fig.add_trace(go.Scatter(x=test.index[:n], y=R['hw_forecast'][:n], name='Holt-Winters',
                             line=dict(color=COLORS['pred'])))
    return fig


def page_features():
    fig = line_fig("PCA - cumulative explained variance", "Number of components", "Explained variance")
    fig.add_trace(go.Scatter(x=list(range(1, 6)), y=R['pca_cum'], mode='lines+markers', name='Cumulative'))
    fig.add_hline(y=0.95, line_dash='dash', line_color='red', annotation_text='95%')
    return [html.H2("Step 10: Feature selection and collinearity"),
            row(metric("Condition number", f"{R['cond']:.2f}"),
                metric("Highest VIF", f"{R['vif']['VIF'].max():.2f}"),
                metric("PCA: variance from 4 PCs", f"{R['pca_cum'][3] * 100:.1f}%")),
            make_table(R['vif']),
            html.H3("Backward stepwise regression"),
            make_table(R['stepwise'], 4),
            text("Selected features: **" + ", ".join(R['selected']) + "**. Diffuse_Flows is removed "
                 "(p = 0.95); AIC and BIC both go down."),
            graph(fig)]


def page_base():
    rows = [[k, *errors(y_te, f)] for k, f in R['base'].items()]
    if R['ses_alpha'] > 0.999:
        ses_text = f"SES alpha = {R['ses_alpha']:.3f}, so SES gives the same forecast as the naive method."
    else:
        ses_text = f"SES alpha = {R['ses_alpha']:.3f} (close to 1), so SES is almost the same as the naive method."
    fig = line_fig("Base model forecasts vs test set", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=test.index, y=y_te, name='Test', line=dict(color=COLORS['test'])))
    for k, f in R['base'].items():
        fig.add_trace(go.Scatter(x=test.index, y=f, name=k))
    return [html.H2("Step 11: Base models (h-step prediction on the test set)"),
            make_table(pd.DataFrame(rows, columns=['Model', 'MSE', 'RMSE', 'Mean of error',
                                                   'Variance of error'])),
            text(ses_text),
            graph(fig)]


def page_regression():
    ols = R['ols']
    mse, rmse, _, _ = errors(y_te, R['ols_pred'])
    e = R['ols_resid']
    fig = line_fig("Train, test and predicted values", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=train.index, y=y_tr, name='Train', line=dict(color=COLORS['train'])))
    fig.add_trace(go.Scatter(x=test.index, y=y_te, name='Test', line=dict(color=COLORS['test'])))
    fig.add_trace(go.Scatter(x=test.index, y=R['ols_pred'], name='Predicted', line=dict(color=COLORS['pred'])))
    coef = pd.DataFrame({'Coefficient': ols.params, 't-value': ols.tvalues, 'p-value': ols.pvalues})
    return [html.H2("Step 12: Multiple linear regression"),
            row(metric("R-squared", f"{ols.rsquared:.4f}"),
                metric("Adjusted R-squared", f"{ols.rsquared_adj:.4f}"),
                metric("Test RMSE", f"{rmse:,.0f}"),
                metric("F-test p-value", f"{ols.f_pvalue:.4f}")),
            make_table(coef, 4, index=True),
            text(f"AIC = {ols.aic:,.2f}, BIC = {ols.bic:,.2f}, MSE (test) = {mse:,.0f}."),
            html.H3("Time series cross validation"),
            make_table(R['cv']),
            text(f"Residuals: mean = {np.mean(e):.2f}, variance = {np.var(e):,.0f}, "
                 f"Q (48 lags) = {q_value(e, 48):,.0f} → not white (the daily cycle is left in the residuals)."),
            graph(stem_fig(range(51), acf_values(e, 50), "ACF of the regression residuals",
                           1.96 / np.sqrt(len(e)))),
            graph(fig)]


def page_arma():
    names = list(M.keys())[:5]
    return [html.H2("Steps 13-14: Order determination (GPAC) and LM estimation"),
            text("All models are fitted on the stationary series y'(t) = y(t) − y(t−24)."),
            row(html.Div(graph(gpac_fig(R['gpac'], "GPAC of y'(t)")), className='half'),
                html.Div(graph(stem_fig([24 * k for k in range(1, 11)], R['seasonal_acf'],
                                        "ACF of y'(t) at the seasonal lags", 1.96 / np.sqrt(len(R['y_tr_d'])),
                                        xlabel='Lag (hours)')), className='half')),
            text("GPAC: constant column at k = 1 (about 0.87) and a row of zeros at j = 1 → **ARMA(1,1)**; "
                 "row of zeros at j = 0 from k = 3 → **ARMA(2,0)** (weaker: column k = 2 is not constant, but the "
                 "PACF cuts off after lag 2). Seasonal ACF: −0.39 at lag 24, then much smaller at 48–120 → "
                 "**seasonal MA(1)**. The spikes at lag 144 (−0.17) and lag 168 (0.36) are a weekly pattern "
                 "that is not modelled."),
            html.Label("Model"),
            dcc.Dropdown(names, names[3], id='arma-model', clearable=False),
            html.Div(id='arma-details')]


@app.callback(Output('arma-details', 'children'), Input('arma-model', 'value'))
def update_arma(name):
    r = M[name]
    fig = line_fig("LM: SSE versus iterations - " + name, "Iteration", "SSE")
    fig.add_trace(go.Scatter(y=r['sse'], mode='lines+markers', name='SSE'))
    return [make_table(r['ci'], 4),
            text(f"Estimated variance of error: **{r['var_e']:,.2f}**"),
            text("Estimated covariance matrix of the parameters:"),
            make_table(pd.DataFrame(r['cov'], index=r['ci']['Parameter'], columns=r['ci']['Parameter']),
                       index=True, sci=True),
            graph(fig)]


def page_box_jenkins():
    Sv, dof, crit = R['S_bj']
    Q, qd, qc, white = chi_square_test(M['Box-Jenkins']['e_train'], 48, 3)
    return [html.H2("Step 15: Box-Jenkins model (input = Temperature)"),
            text(r"$$y'(t) = \frac{b_0 + b_1 q^{-1}}{1}\,u'(t) + "
                 r"\frac{(1 + c_1 q^{-1})(1 + C_1 q^{-24})}{1 + d_1 q^{-1}}\,e(t)$$"),
            text(f"Correlation between the differenced temperature and power: **{R['corr_ud_yd']:.3f}**, "
                 "after seasonal differencing the temperature carries very little information. The G-GPAC has "
                 "no clear pattern (the impulse response is small and noisy); row j = 1 is the closest to zero, "
                 "so B(q) = b0 + b1 q⁻¹ and F(q) = 1. The H-GPAC shows ARMA(1,1), plus the seasonal MA(1) "
                 "from step 13."),
            row(html.Div(graph(gpac_fig(R['g_gpac'], "G-GPAC (input part)")), className='half'),
                html.Div(graph(gpac_fig(R['h_gpac'], "H-GPAC (noise part)")), className='half')),
            make_table(M['Box-Jenkins']['ci'], 4),
            row(metric("S statistic (critical)", f"{Sv:.2f} ({crit:.2f})",
                       "input and residuals uncorrelated" if Sv < crit else "correlated"),
                metric("Q statistic (critical)", f"{Q:.2f} ({qc:.2f})",
                       "white" if white else "not white"))]


def page_diagnostics():
    rows = []
    for name, r in M.items():
        n_noise = 3 if name == 'Box-Jenkins' else r['n_params']
        Q, dof, crit, white = chi_square_test(r['e_train'], 48, n_noise)
        rows.append([name, Q, crit, 'Yes' if white else 'No', np.mean(r['e_train']),
                     np.var(r['e_train']), np.var(y_te - r['forecast'])])
    names = list(M.keys())
    return [html.H2("Step 16: Residual analysis and diagnostic tests"),
            make_table(pd.DataFrame(rows, columns=['Model', 'Q', 'Q critical', 'White', 'Mean of residuals',
                                                   'Var of residuals', 'Var of forecast errors'])),
            text("Means are close to 0 → unbiased. No model passes the strict chi-square test with 6,964 "
                 "samples, but the SARIMA residual autocorrelations are all small (largest |r| ≈ 0.04 in "
                 "the first 48 lags). Forecast errors are much larger than residuals because they grow "
                 "with the horizon."),
            html.Label("Residual ACF of"),
            dcc.Dropdown(names, names[3], id='diag-model', clearable=False),
            html.Label("Lags"),
            dcc.Slider(48, 200, 1, value=60, id='diag-lags', marks={v: str(v) for v in [48, 100, 150, 200]}),
            dcc.Graph(id='diag-graph')]


@app.callback(Output('diag-graph', 'figure'), Input('diag-model', 'value'), Input('diag-lags', 'value'))
def update_diag(name, lags):
    e = M[name]['e_train']
    return stem_fig(range(lags + 1), acf_values(e, lags), "ACF of residuals - " + name,
                    2.576 / np.sqrt(len(e)))


def page_final():
    rows = []
    for name, r in M.items():
        rows.append([name, r['var_e'], np.sqrt(np.mean(r['e_test'] ** 2)),
                     errors(y_te[:168], r['forecast'][:168])[1], errors(y_te, r['forecast'])[1]])
    fig = line_fig("h-step prediction of the final model vs test set", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=test.index, y=y_te, name='Test', line=dict(color=COLORS['test'])))
    fig.add_trace(go.Scatter(x=test.index, y=M[FINAL]['forecast'], name=FINAL,
                             line=dict(color=COLORS['pred'])))
    return [html.H2("Steps 17-19: Model comparison, final model and h-step prediction"),
            make_table(pd.DataFrame(rows, columns=['Model', 'Residual variance (train)', '1-step RMSE (test)',
                                                   'h-step RMSE week 1', 'h-step RMSE (test)'])),
            html.H3("Compared with the base models"),
            make_table(comparison_table()),
            text("**Final model: SARIMA(1,0,1)×(0,1,1)₂₄**, lowest one-step error, smallest residual "
                 "autocorrelation, all parameters significant, no zero/pole cancellation, and the best "
                 "first-week forecast. Box-Jenkins is almost the same but needs the future temperature and "
                 "2 more parameters. Over the whole 73-day test set Holt-Winters has a lower RMSE: demand "
                 "dropped in late October, after the training data ended, and no model with fixed parameters "
                 "can foresee that."),
            graph(fig)]


FC_ALL = {'Holt-Winters': R['hw_forecast'], 'Regression': R['ols_pred'],
          'Average': R['base']['Average'], 'Naive': R['base']['Naive']}
FC_ALL.update({k: v['forecast'] for k, v in M.items()})


def page_explorer():
    return [html.H2("Forecast explorer"),
            text("Pick the models and the horizon. All forecasts start at the last training hour "
                 f"({train.index[-1]})."),
            html.Label("Models"),
            dcc.Dropdown(list(FC_ALL.keys()), [FINAL, 'Holt-Winters'], id='fx-models', multi=True),
            html.Label("Horizon (days)"),
            dcc.Slider(1, 72, 1, value=7, id='fx-days', marks={d: str(d) for d in [1, 7, 14, 28, 42, 56, 72]}),
            html.Div(id='fx-out')]


@app.callback(Output('fx-out', 'children'), Input('fx-models', 'value'), Input('fx-days', 'value'))
def update_explorer(picked, days):
    n = days * 24
    fig = line_fig(f"{days}-day forecast", "Time", "Power (kW)")
    fig.add_trace(go.Scatter(x=test.index[:n], y=y_te[:n], name='Test (true)',
                             line=dict(color='black', width=2)))
    rows = []
    for k in picked or []:
        fig.add_trace(go.Scatter(x=test.index[:n], y=FC_ALL[k][:n], name=k))
        rows.append([k, errors(y_te[:n], FC_ALL[k][:n])[1]])
    out = [graph(fig)]
    if rows:
        col = f'RMSE over {days} days'
        out.append(make_table(pd.DataFrame(rows, columns=['Model', col]).sort_values(col)))
    return out


def page_equations():
    a1, b1, B1 = M[FINAL]['theta']
    eq = (r"$$(1 + a_1 q^{-1})(1 - q^{-24})\,y(t) = (1 + b_1 q^{-1})(1 + B_1 q^{-24})\,e(t)$$" "\n\n"
          rf"$$a_1 = {a1:.4f},\quad b_1 = {b1:.4f},\quad B_1 = {B1:.4f}$$" "\n\n"
          r"$$y(t) = -a_1 y(t-1) + y(t-24) + a_1 y(t-25) + e(t) + b_1 e(t-1) + B_1 e(t-24) + b_1 B_1 e(t-25)$$")
    fc = (r"$$\hat y_t(1) = -a_1 y(t) + y(t-23) + a_1 y(t-24) + b_1 e(t) + B_1 e(t-23) + b_1 B_1 e(t-24)$$" "\n\n"
          r"$$\hat y_t(h) = -a_1 \hat y_t(h-1) + y(t+h-24) + a_1 y(t+h-25) + B_1 e(t+h-24) + "
          r"b_1 B_1 e(t+h-25),\quad h = 2,\dots,24$$" "\n\n"
          r"$$\hat y_t(25) = -a_1 \hat y_t(24) + \hat y_t(1) + a_1 y(t) + b_1 B_1 e(t)$$" "\n\n"
          r"$$\hat y_t(h) = -a_1 \hat y_t(h-1) + \hat y_t(h-24) + a_1 \hat y_t(h-25),\quad h \ge 26$$")
    if os.path.exists(EQ_PDF):
        pdf = html.A("Download the hand-written equations (PDF)", href='/equations-pdf', className='button')
    else:
        pdf = html.Div("The hand-written derivation is submitted as a separate PDF.", className='caption')
    return [html.H2("Final model and forecast function"),
            text(eq),
            html.H3("Forecast function (origin t)"),
            text(fc),
            pdf]


PAGES = [('/', "Overview", page_overview),
         ('/dataset', "6. Dataset", page_dataset),
         ('/stationarity', "7. Stationarity", page_stationarity),
         ('/decomposition', "8. Decomposition", page_decomposition),
         ('/holt-winters', "9. Holt-Winters", page_holt_winters),
         ('/features', "10. Feature selection", page_features),
         ('/base-models', "11. Base models", page_base),
         ('/regression', "12. Regression", page_regression),
         ('/arma', "13-14. ARMA / ARIMA / SARIMA", page_arma),
         ('/box-jenkins', "15. Box-Jenkins", page_box_jenkins),
         ('/diagnostics', "16. Residual diagnostics", page_diagnostics),
         ('/final', "17-19. Final model & forecast", page_final),
         ('/explorer', "Forecast explorer", page_explorer),
         ('/equations', "Equations", page_equations)]


#%% Layout: menu on the left, page on the right

sidebar = html.Div([html.H3("⚡ Tetouan Power Forecasting"),
                    html.Div("DATS 6313 Final Term Project · Soumay Patidar", className='caption'),
                    html.Hr(),
                    html.Div(id='menu'),
                    html.Hr(),
                    html.Div("Data: Power Consumption of Tetouan City, UCI Machine Learning Repository "
                             "(CC BY 4.0), resampled to hourly.", className='caption')],
                   className='sidebar')

app.layout = html.Div([dcc.Location(id='url'),
                       sidebar,
                       dcc.Loading(html.Div(id='page', className='content'), type='circle')])


@app.callback(Output('page', 'children'), Output('menu', 'children'), Input('url', 'pathname'))
def show_page(pathname):
    menu = [dcc.Link(label, href=path, className='link active' if path == pathname else 'link')
            for path, label, _ in PAGES]
    for path, label, func in PAGES:
        if path == pathname:
            return func(), menu
    return [html.H2("Page not found"), dcc.Link("Go to the overview", href='/')], menu


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=int(os.environ.get('PORT', 8050)))
