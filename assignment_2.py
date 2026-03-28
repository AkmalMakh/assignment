"""
Econometrics Assignment 2: ARDL, cointegration, ECM, CRADF, and F-test.

Uses real daily oil prices from FRED (WTI vs Brent), a standard cointegration
example; swap symbols in `fetch_cointegrated_pair` for other series.

Run:  python assignment_2.py
"""

from __future__ import annotations

import warnings
from typing import Sequence, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.tsa.stattools import adfuller, coint

warnings.filterwarnings("ignore", category=FutureWarning)


def ardl(
    x: Sequence[float],
    y: Sequence[float],
    p: int,
    q: int,
) -> sm.regression.linear_model.RegressionResultsWrapper:
    """
    Estimate ARDL(p, q) in general form:

        y_t = c + sum_{i=1}^{p} φ_i y_{t-i} + sum_{j=0}^{q} β_j x_{t-j} + ε_t

    Parameters
    ----------
    x, y : array-like
        Same-length 1D series (levels).
    p : int
        Number of lags of y (AR order), p >= 0.
    q : int
        Maximum lag of x (distributed lag order); x enters as x_t, ..., x_{t-q}.
        q >= 0.

    Returns
    -------
    statsmodels OLS results on the valid post-lag sample.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must have the same length.")
    if p < 0 or q < 0:
        raise ValueError("p and q must be non-negative.")
    n = len(y)
    start = max(p, q)
    if n <= start:
        raise ValueError("Not enough observations for the chosen p and q.")

    # Endogenous y_t and regressors with aligned rows
    y_endog = y[start:]
    cols = []
    names = []

    for i in range(1, p + 1):
        cols.append(y[start - i : n - i])
        names.append(f"y_lag{i}")

    for j in range(0, q + 1):
        cols.append(x[start - j : n - j])
        names.append(f"x_lag{j}")

    X = pd.DataFrame(np.column_stack(cols), columns=names)
    X = sm.add_constant(X, has_constant="add")

    model = OLS(y_endog, X)
    return model.fit()


def fetch_cointegrated_pair() -> Tuple[pd.Series, pd.Series, str, str]:
    """
    Load two real oil spot prices from FRED (daily): WTI vs Brent. They are a
    textbook cointegrated pair (same global factor). Change `series_pair` to try
    e.g. ("DGS10", "DGS2") or ("M1SL", "M2SL") for other exercises.
    """
    try:
        import pandas_datareader.data as web

        start = "2010-01-01"
        series_pair = ("DCOILWTICO", "DCOILBRENTEU")
        s1 = web.DataReader(series_pair[0], "fred", start=start)
        s2 = web.DataReader(series_pair[1], "fred", start=start)
        df = s1.join(s2, how="inner").dropna()
        df.columns = list(series_pair)
        return df.iloc[:, 0], df.iloc[:, 1], series_pair[0], series_pair[1]
    except Exception as e:
        raise RuntimeError(
            "Could not download FRED data (install pandas-datareader and check network). "
            f"Original error: {e}"
        ) from e


def engle_granger_cointegration_test(
    y: np.ndarray, x: np.ndarray
) -> Tuple[float, float, float]:
    """
    Engle–Granger cointegration test (statsmodels); returns statistic, p-value, crit 5%.
    """
    stat, pvalue, crit = coint(y, x)
    # statsmodels returns crit as array-like: 1%, 5%, 10% (MacKinnon)
    crit = np.asarray(crit, dtype=float).ravel()
    crit_5 = float(crit[1]) if crit.size > 1 else float("nan")
    return float(stat), float(pvalue), crit_5


def cradf_on_residuals(
    y: np.ndarray, x: np.ndarray, maxlag: int | None = None
) -> Tuple[float, float, dict]:
    """
    CRADF-style step: OLS y ~ const + x, then ADF on residuals (no constant in ADF).

    Note: p-values for this ADF are not the same as for a standard unit-root test;
    Engle–Granger / Phillips–Ouliaris critical values apply. We report the ADF stat
    and statsmodels's p-value as a reference only.
    """
    X = sm.add_constant(x)
    res_ols = OLS(y, X).fit()
    u = res_ols.resid
    adf_out = adfuller(u, maxlag=maxlag, autolag="AIC", regression="n")
    adf_stat = float(adf_out[0])
    adf_p = float(adf_out[1])
    return adf_stat, adf_p, {
        "usedlag": adf_out[2],
        "nobs": adf_out[3],
        "critical_values": adf_out[4],
        "ols_resid": u,
        "ols_results": res_ols,
    }


def f_test_cointegrating_regression(y: np.ndarray, x: np.ndarray) -> Tuple[float, float]:
    """
    F-test from the levels regression y ~ const + x: H0: slope on x is 0.
    Rejection supports a linear relationship in levels (necessary for cointegration
    in this simple bivariate setup).
    """
    X = sm.add_constant(x)
    res = OLS(y, X).fit()
    r_matrix = np.array([[0.0, 1.0]])  # beta_x = 0
    f_test = res.f_test(r_matrix)
    return float(f_test.fvalue), float(f_test.pvalue)


def fit_ecm(
    y: np.ndarray,
    x: np.ndarray,
    ecm_lags: int = 2,
) -> Tuple[sm.regression.linear_model.RegressionResultsWrapper, np.ndarray]:
    """
    Two-step Engle–Granger ECM:

    1) Long run: y_t = beta0 + beta1 * x_t + u_t
    2) Short run: Δy_t = gamma * u_{t-1} + lagged Δy + lagged Δx + e_t

    Returns ECM results and the lagged error correction term series (u_{t-1}) used.
    """
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = len(y)
    X_lr = sm.add_constant(x)
    lr = OLS(y, X_lr).fit()
    u = lr.resid

    dy = np.diff(y)
    dx = np.diff(x)
    # Align: u[t-1] corresponds to period before dy[t] (same index as dy)
    u_lag = u[:-1]

    max_l = ecm_lags
    if len(dy) <= max_l + 1:
        raise ValueError("Not enough observations for ECM lags.")

    # Build from index max_l onward so all lags exist
    T = len(dy)
    start = max_l
    y_dep = dy[start:]
    ec_term = u_lag[start:]

    cols = [ec_term]
    names = ["ecm_lag1"]

    for k in range(1, max_l + 1):
        cols.append(dy[start - k : T - k])
        names.append(f"dy_lag{k}")
    for k in range(0, max_l + 1):
        # Align Δx with Δy: dy[t] pairs with dx[t]; lag k uses dx[t-k]
        cols.append(dx[start - k : T - k])
        names.append(f"dx_lag{k}")

    X_ecm = pd.DataFrame(np.column_stack(cols), columns=names)
    X_ecm = sm.add_constant(X_ecm, has_constant="add")

    ecm_res = OLS(y_dep, X_ecm).fit()
    return ecm_res, ec_term


def main() -> None:
    print("=" * 72)
    print("1. ARDL(p, q) — general form (illustration on WTI vs Brent)")
    print("=" * 72)

    y_ser, x_ser, name_y, name_x = fetch_cointegrated_pair()
    y = y_ser.values.astype(float)
    x = x_ser.values.astype(float)

    p, q = 2, 2
    ardl_res = ardl(x, y, p=p, q=q)
    print(f"\nARDL({p},{q}): {name_y}_t on lags of {name_y} and lags of {name_x}")
    print(ardl_res.summary())

    print("\n" + "=" * 72)
    print("2. Cointegration — Engle–Granger (real series: FRED)")
    print("=" * 72)
    eg_stat, eg_p, eg_crit5 = engle_granger_cointegration_test(y, x)
    print(f"\nSeries: {name_y} (y) and {name_x} (x), n = {len(y)}")
    print(f"Engle–Granger test statistic: {eg_stat:.4f}")
    print(f"Approximate p-value:          {eg_p:.4f}")
    print(f"Critical value (5%):         {eg_crit5:.4f}")
    if eg_p < 0.05:
        print("Conclusion: reject no-cointegration at 5% → evidence of cointegration.")
    else:
        print("Conclusion: do not reject at 5% using this test (check level I(1) assumption).")

    print("\n" + "=" * 72)
    print("3. Error correction model (ECM) — interpretation")
    print("=" * 72)
    ecm_res, _ = fit_ecm(y, x, ecm_lags=2)
    print(ecm_res.summary())
    gamma = float(ecm_res.params["ecm_lag1"])
    print("\n--- Interpretation (typical reading) ---")
    print(
        "The coefficient on the lagged residual from the long-run regression (ecm_lag1) "
        "is the error-correction speed. If negative and significant, deviations from the "
        "long-run price relationship correct over time (mean reversion of the WTI–Brent gap)."
    )
    print(f"Estimated error-correction coefficient (ecm_lag1): {float(gamma):.6f}")

    print("\n" + "=" * 72)
    print("4a. CRADF: ADF on cointegrating regression residuals")
    print("=" * 72)
    adf_stat, adf_p, cradf_info = cradf_on_residuals(y, x)
    print(f"ADF statistic on OLS residuals: {adf_stat:.4f}")
    print(f"ADF p-value (standard DF — not EG critical values): {adf_p:.4f}")
    print("Critical values (standard ADF null: unit root in residuals):", cradf_info["critical_values"])

    print("\n" + "=" * 72)
    print("4b. F-test — slope in levels regression y ~ const + x")
    print("=" * 72)
    f_stat, f_p = f_test_cointegrating_regression(y, x)
    print(f"F-statistic (H0: slope on x = 0): {f_stat:.4f}")
    print(f"p-value:                          {f_p:.4e}")
    print(
        "Interpretation: a large F with small p-value indicates x explains y in levels; "
        "together with stationarity of residuals (cointegration tests), this supports "
        "a stable long-run linear relationship."
    )


if __name__ == "__main__":
    main()
