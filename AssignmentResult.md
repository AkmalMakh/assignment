# Assignment 2 — Short Report

**Student implementation:** `assignment_2.py` (Python, `statsmodels`, `pandas`, FRED via `pandas-datareader`).  
**Date:** March 2026  

---

## 1. ARDL in general form

A function **`ardl(x, y, p, q)`** estimates

\[
y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \sum_{j=0}^{q} \beta_j x_{t-j} + \varepsilon_t
\]

on the overlapping sample after lags. Any valid lengths work as long as \(n > \max(p,q)\).  

**Illustration:** WTI (`DCOILWTICO`) as \(y\), Brent (`DCOILBRENTEU`) as \(x\), with \(p=2\), \(q=2\). The fit is very tight in levels (high \(R^2\)), which is expected for two crude benchmarks driven by the same global factor. Coefficients should be read together with the usual caveats (multicollinearity across lags, possible structural breaks).

---

## 2. Real data and cointegration

**Series:** Daily spot oil prices from **FRED** — **WTI** (`DCOILWTICO`) and **Brent** (`DCOILBRENTEU`), from **2010-01-01** (after alignment, about **4,028** observations in a typical run).  

**Engle–Granger (augmented) test** (null: *no* cointegration), as implemented in `statsmodels.tsa.stattools.coint`:

| Quantity (typical run) | Value |
|------------------------|--------|
| Test statistic | ≈ **−4.66** |
| Approx. p-value | ≈ **0.0007** |
| MacKinnon 5% critical value | ≈ **−3.34** |

**Conclusion:** The statistic is more negative than the 5% critical value and the p-value is below 0.05, so we **reject** the null of no cointegration. There is **evidence of a long-run linear relationship** between WTI and Brent (consistent with a stable long-run price spread subject to short-run shocks).

*Prerequisite:* Cointegration is usually discussed when both series are **I(1)** in levels; for a formal report, ADF/KPSS on each series can be added (not repeated here).

---

## 3. Error correction model (ECM)

A **two-step Engle–Granger ECM** is estimated: first \(y_t = \beta_0 + \beta_1 x_t + u_t\); then \(\Delta y_t\) on **lagged \(u_{t-1}\)** plus lags of \(\Delta y\) and \(\Delta x\) (see code for exact lag structure).

**Typical result:** The coefficient on **`ecm_lag1`** is **negative** and **statistically significant** (e.g. ≈ **−0.032**, \(p \ll 0.05\)).

**Interpretation:** A **negative** error-correction term means that when WTI is **above** the long-run level implied by Brent (positive disequilibrium in the cointegrating residual), **subsequent changes in WTI** tend to **offset** part of that gap. The magnitude indicates **how quickly** the short-run dynamics push the system back toward the long-run WTI–Brent relationship.

---

## 4. CRADF and F-test

### 4a. CRADF (residual-based unit-root test)

After **OLS** \(y_t = \alpha + \beta x_t + u_t\), an **ADF** is applied to **\(u_t\)** with **no intercept** in the ADF regression (standard residual ADF setup). The **ADF statistic** coincides with the **Engle–Granger** test statistic in this pipeline (same object).  

**Important:** The **p-values and critical values printed by a plain `adfuller`** on residuals use the **univariate DF** distribution, **not** the Engle–Granger / MacKinnon distribution. For **formal inference on cointegration**, use the **Engle–Granger p-value and MacKinnon critical values** (Section 2 above), not the generic ADF critical values for residuals.

### 4b. F-test

An **F-test** tests **\(H_0\): slope on \(x\) is zero** in the **levels** regression \(y \sim 1 + x\). In the sample, **F is very large** with **p-value ≈ 0**, so **Brent strongly explains WTI in levels**. Together with **stationary cointegrating residuals** (Section 2), this supports a **meaningful long-run linear link**; the F-test alone does not prove cointegration without the residual-based tests.

---

## 5. How to reproduce

```bash
cd /path/to/maruf
.venv/bin/pip install -r requirements.txt
.venv/bin/python assignment_2.py
```

Exact numbers may shift slightly if FRED revises data or the sample end date changes; the **qualitative conclusions** above matched the last full run used for this report.

---

## 6. Limitations (brief)

- Residuals show **non-normality** (common for price data); inference may be sensitive to outliers and volatility clustering.  
- **Single** cointegrating vector assumed; **Johansen** could be used for robustness with more variables.  
- **Structural breaks** (e.g. oil shocks) are not modeled explicitly.
