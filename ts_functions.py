# DATS 6313: Time Series Analysis & Modeling
# Final Term Project: helper functions
# Soumay Patidar
#
# These functions come from my homework (HW1, HW2, HW6, HW7, HW8).
# They are used by Soumay_Patidar_FTP.py and by the dashboard (app.py).
#
# Coefficients are written like the class notes:
# y(t) + a1*y(t-1) + ... = e(t) + b1*e(t-1) + ...

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import chi2


#%% Rolling mean and variance (HW1)

def cal_rolling_mean_var(y):
    # rolling mean and variance computed manually (same as HW1)
    y = np.array(y)
    rolling_mean = np.zeros(len(y))
    rolling_var = np.zeros(len(y))
    for i in range(len(y)):
        subset = y[:i + 1]
        rolling_mean[i] = np.sum(subset) / len(subset)
        if i == 0:
            rolling_var[i] = 0
        else:
            rolling_var[i] = np.sum((subset - rolling_mean[i]) ** 2) / (len(subset) - 1)
    return rolling_mean, rolling_var


#%% ACF (HW2 / HW8)

def acf_values(y, lags):
    # ACF values (same formula as HW2)
    # (vectorized with np.dot so it is fast for 8,000 samples; same result as the for loop)
    y = np.array(y, dtype=float)
    T = len(y)
    d = y - np.mean(y)
    denom = np.dot(d, d)
    acf_vals = []
    for tau in range(lags + 1):
        num = np.dot(d[tau:], d[:T - tau])
        acf_vals.append(num / denom)
    return acf_vals


def cross_correlation(u, y, lags):
    # estimated cross-correlation R_uy(tau) = E[u(t) y(t+tau)], tau = 0 ... lags
    u = np.array(u, dtype=float) - np.mean(u)
    y = np.array(y, dtype=float) - np.mean(y)
    T = len(y)
    ruy = []
    for tau in range(lags + 1):
        ruy.append(np.dot(u[:T - tau], y[tau:]) / T)
    return np.array(ruy)


def autocovariance(y, lags):
    # estimated autocovariance Ry(tau), tau = 0 ... lags (HW6)
    y = np.array(y, dtype=float) - np.mean(y)
    T = len(y)
    ry = []
    for tau in range(lags + 1):
        ry.append(np.dot(y[tau:], y[:T - tau]) / T)
    return np.array(ry)


#%% Differencing (HW8)

def differencing(y, interval):
    # seasonal (interval = s) or non-seasonal (interval = 1) differencing
    diff = []
    for i in range(interval, len(y)):
        diff.append(y[i] - y[i - interval])
    return np.array(diff)


#%% GPAC (HW6 / HW8)

def gpac(ry, j_max=7, k_max=7):
    # GPAC table using the determinant (Cramer) formula
    table = np.zeros((j_max, k_max))
    for j in range(j_max):
        for k in range(1, k_max + 1):
            # denominator matrix
            den = np.zeros((k, k))
            for row in range(k):
                for col in range(k):
                    den[row][col] = ry[abs(j + row - col)]
            # numerator = denominator with last column changed
            num = den.copy()
            for row in range(k):
                num[row][k - 1] = ry[j + row + 1]

            d = np.linalg.det(den)
            if abs(d) < 1e-15:
                table[j][k - 1] = np.nan     # not defined (0 in denominator)
            else:
                table[j][k - 1] = np.linalg.det(num) / d
    return table


def gpac_from_g(g, j_max=7, k_max=7):
    # G-GPAC for the Box-Jenkins model: the same Cramer formula, but the
    # impulse response g(k) is used instead of the ACF. g(k) is not symmetric,
    # so g(negative lag) = 0 (the system is causal).
    def gk(i):
        if i < 0:
            return 0.0
        return g[i]

    table = np.zeros((j_max, k_max))
    for j in range(j_max):
        for k in range(1, k_max + 1):
            den = np.zeros((k, k))
            for row in range(k):
                for col in range(k):
                    den[row][col] = gk(j + row - col)
            num = den.copy()
            for row in range(k):
                num[row][k - 1] = gk(j + row + 1)
            d = np.linalg.det(den)
            if abs(d) < 1e-15:
                table[j][k - 1] = np.nan
            else:
                table[j][k - 1] = np.linalg.det(num) / d
    return table


#%% Model polynomials
# order = (na, nb, Na, Nb, s)
#   na, nb = non-seasonal AR and MA orders
#   Na, Nb = seasonal AR and MA orders, s = season length (24 hours)
# theta = [a1..a_na, b1..b_nb, A1..A_Na, B1..B_Nb]

def make_polys(theta, order):
    na, nb, Na, Nb, s = order
    a = list(theta[:na])
    b = list(theta[na:na + nb])
    A = list(theta[na + nb:na + nb + Na])
    B = list(theta[na + nb + Na:na + nb + Na + Nb])

    ar = np.array([1.0] + a)
    ma = np.array([1.0] + b)

    # seasonal AR: 1 + A1 q^-s + A2 q^-2s ...
    if Na > 0:
        sar = np.zeros(Na * s + 1)
        sar[0] = 1
        for i in range(Na):
            sar[(i + 1) * s] = A[i]
        ar = np.convolve(ar, sar)    # multiply the two polynomials

    # seasonal MA: 1 + B1 q^-s + B2 q^-2s ...
    if Nb > 0:
        sma = np.zeros(Nb * s + 1)
        sma[0] = 1
        for i in range(Nb):
            sma[(i + 1) * s] = B[i]
        ma = np.convolve(ma, sma)

    return ar, ma


def param_names(order):
    na, nb, Na, Nb, s = order
    names = []
    for i in range(na):
        names.append(f"a{i + 1}")
    for i in range(nb):
        names.append(f"b{i + 1}")
    for i in range(Na):
        names.append(f"A{i + 1} (lag {(i + 1) * s})")
    for i in range(Nb):
        names.append(f"B{i + 1} (lag {(i + 1) * s})")
    return names


#%% LM algorithm (HW7)

def calc_error(theta, y, order):
    # e(t) = (AR / MA) y(t)  -> numerator = AR part, denominator = MA part
    # (signal.lfilter gives the same result as signal.dlsim from HW7, but much faster)
    ar, ma = make_polys(theta, order)
    n = max(len(ar), len(ma))
    ar = np.concatenate([ar, np.zeros(n - len(ar))])
    ma = np.concatenate([ma, np.zeros(n - len(ma))])
    with np.errstate(all='ignore'):      # a bad LM trial step can overflow; LM then rejects it
        e = signal.lfilter(ar, ma, y)
    return e


def lm_step1(theta, y, order, err_func):
    # LM step 1: error, SSE, X, A and g
    delta = 0.000001
    n = len(theta)
    e = err_func(theta, y, order)
    SSE = np.dot(e, e)
    X = np.zeros((len(e), n))
    for i in range(n):
        theta_new = theta.copy()
        theta_new[i] = theta_new[i] + delta
        e_new = err_func(theta_new, y, order)
        X[:, i] = (e - e_new) / delta
    A = X.T @ X
    g = X.T @ e
    return A, g, SSE


def lm_step2(theta, A, g, mu, y, order, err_func):
    # LM step 2: change in theta, new theta and new SSE
    n = len(theta)
    delta_theta = np.linalg.inv(A + mu * np.identity(n)) @ g
    theta_new = theta + delta_theta
    e_new = err_func(theta_new, y, order)
    with np.errstate(all='ignore'):
        SSE_new = np.dot(e_new, e_new)
    return delta_theta, theta_new, SSE_new


def lm_algorithm(y, order, n_params, err_func=calc_error, theta0=None):
    # LM algorithm (step 3 = update loop), same as HW7
    # err_func lets the same LM code be used for ARMA/SARIMA and for Box-Jenkins
    N = len(y) if np.ndim(y) == 1 else len(y[0])
    mu = 0.01
    mu_max = 10 ** 10
    max_iter = 100
    epsilon = 0.001

    if theta0 is None:
        theta = np.zeros(n_params)
    else:
        theta = np.array(theta0, dtype=float)
    A, g, SSE = lm_step1(theta, y, order, err_func)
    delta_theta, theta_new, SSE_new = lm_step2(theta, A, g, mu, y, order, err_func)
    sse_list = [SSE]
    stop = False
    converged = False

    for iteration in range(max_iter):
        # the change in theta is already very small -> converged
        # (keep the new theta only if it lowers the SSE)
        if np.linalg.norm(delta_theta) < epsilon:
            if SSE_new < SSE:
                theta = theta_new
                sse_list.append(SSE_new)
            converged = True
            break
        if SSE_new < SSE:
            theta = theta_new
            mu = mu / 10
        else:
            # SSE did not go down (or is nan), so make mu bigger and try again
            # ("not SSE_new < SSE" is also True when SSE_new is nan)
            while not SSE_new < SSE:
                mu = mu * 10
                if mu > mu_max:
                    print("mu is too large, the algorithm did not converge")
                    stop = True
                    break
                delta_theta, theta_new, SSE_new = lm_step2(theta, A, g, mu, y, order, err_func)
            if stop:
                break
            theta = theta_new

        A, g, SSE = lm_step1(theta, y, order, err_func)
        sse_list.append(SSE)
        delta_theta, theta_new, SSE_new = lm_step2(theta, A, g, mu, y, order, err_func)

    if not converged and not stop:
        print("Maximum number of iterations reached, the algorithm did not converge")

    # final values
    A, g, SSE = lm_step1(theta, y, order, err_func)
    var_e = SSE / (N - n_params)
    cov = var_e * np.linalg.inv(A)
    return theta, cov, var_e, sse_list


def confidence_intervals(theta, cov, names):
    # theta +/- 2 * std (HW7)
    rows = []
    for i in range(len(theta)):
        std = np.sqrt(cov[i][i])
        low = theta[i] - 2 * std
        high = theta[i] + 2 * std
        if low < 0 < high:
            result = "not significant"
        else:
            result = "significant"
        rows.append([names[i], theta[i], std, low, high, result])
    return pd.DataFrame(rows, columns=['Parameter', 'Estimate', 'Std', 'CI low', 'CI high', 'Result'])


#%% Residual tests (HW8)

def q_value(residual, lags):
    # Q = T * sum of r(k)^2, k = 1 ... lags
    r = acf_values(residual, lags)
    T = len(residual)
    Q = 0
    for k in range(1, lags + 1):
        Q = Q + r[k] ** 2
    return T * Q


def chi_square_test(residual, lags, n_params, alpha=0.01):
    Q = q_value(residual, lags)
    DOF = lags - n_params
    chi_critical = chi2.ppf(1 - alpha, DOF)
    white = Q < chi_critical
    return Q, DOF, chi_critical, white


def s_value(u_whitened, e, lags, T):
    # S statistic for the Box-Jenkins model: S = T * sum of r_alpha_e(k)^2
    # (cross-correlation between the pre-whitened input and the residuals)
    u0 = np.array(u_whitened) - np.mean(u_whitened)
    e0 = np.array(e) - np.mean(e)
    denom = np.sqrt(np.dot(u0, u0) * np.dot(e0, e0))
    S = 0
    for k in range(lags + 1):
        r = np.dot(u0[:len(u0) - k], e0[k:]) / denom
        S = S + r ** 2
    return T * S


#%% Forecast (HW8)

def h_step_forecast(y_history, e_history, ar_full, ma_full, h_max):
    # General forecast function from the time-difference equation:
    # y(t) = - ar1*y(t-1) - ar2*y(t-2) - ... + e(t) + ma1*e(t-1) + ...
    # Known values come from the history; future y values are replaced by their
    # forecasts and future e values are 0 (their expected value).
    y_values = list(y_history)
    e_values = list(e_history)
    forecast = []
    for h in range(1, h_max + 1):
        y_new = 0
        for i in range(1, len(ar_full)):
            y_new = y_new - ar_full[i] * y_values[-i]
        for j in range(1, len(ma_full)):
            y_new = y_new + ma_full[j] * e_values[-j]
        y_values.append(y_new)
        e_values.append(0)
        forecast.append(y_new)
    return np.array(forecast)


def errors(y_true, y_pred):
    # returns MSE, RMSE, mean and variance of the errors
    e = np.array(y_true) - np.array(y_pred)
    mse = np.mean(e ** 2)
    return mse, np.sqrt(mse), np.mean(e), np.var(e)
