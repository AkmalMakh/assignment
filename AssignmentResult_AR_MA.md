# AR(1) / MA(1) Assignment — Short Report

**Implementation:** `assignment_ar_ma.py` (Python, `numpy`, `pandas`, `matplotlib`, `scipy`, `statsmodels`, FRED via `pandas-datareader`).  
**Date:** March 2026  

**Note:** The brief asks for `np.seed(group number)`; NumPy uses **`np.random.seed(GROUP)`**. Set **`GROUP`** at the top of the script before running. Results for Question 2 depend on that seed.

---

## Question 1 — AR(1) for U.S. unemployment

### Data and plot

- **Series:** FRED **`UNRATE`**, seasonally adjusted, **1948-01-01** through **2019-12-31** (post-WWII monthly data as required).
- **Figure:** `figures/q1_unemployment.png` — full-sample time series (about **864** monthly observations after cleaning).

### Model

\[
u_t = c + \alpha u_{t-1} + \varepsilon_t, \qquad \varepsilon_t \sim \mathcal{N}(0,\sigma^2).
\]

**Conditional** Gaussian likelihood uses \(t = 1,\ldots,T-1\) with the first observation \(u_0\) taken as given (not modeled). For each \((c,\alpha)\) on the grid, \(\sigma^2\) is **profiled** as the average squared residual (Gaussian MLE given \(c,\alpha\)).

### Grid search

- **Coarse grid** on \(c \in [-2, 14]\) and \(\alpha \in (-0.35,\,0.995)\), then a **local refinement** on a neighborhood around the coarse optimum (finer mesh) to limit discretization error.
- **Typical refined optimum (illustrative):**  
  \(\hat c \approx 0.05\), \(\hat\alpha \approx 0.99\), \(\hat\sigma^2 \approx 0.043\).

### Grid boundaries and uniqueness (discussion)

- **\(c\):** The intercept can be **small** when \(\alpha\) is close to 1 (roughly \(c \approx (1-\alpha)\) times the unconditional mean), so the grid includes **small and mildly negative** values while the upper bound still covers historical unemployment levels.
- **\(\alpha\):** Restricted to **\(|\alpha| < 1\)** for a stationary AR(1). Unemployment is **persistent**, so the grid extends close to 1 from below; a slightly negative lower bound allows the likelihood to select milder dynamics if the data warrant it.
- **Uniqueness:** For a stationary Gaussian AR(1), the **exact** conditional log-likelihood is **unimodal** in \((c,\alpha,\sigma^2)\) under usual regularity, so the **continuous** MLE is **unique**. On a **finite grid**, the maximum is **approximate** and only “unique” up to ties between adjacent cells; **refining the grid** near the peak aligns the discrete optimum with the MLE.

### Conditional maximum likelihood (comparison)

**`statsmodels.tsa.ar_model.AutoReg`** with `lags=1`, `trend="c"` implements the **same regression form** as above and gives **conditional Gaussian MLE** (equivalent to OLS on the lagged regression for this model).

**Typical comparison (illustrative):**

| Parameter | Grid (refined) | AutoReg MLE |
|-----------|----------------|-------------|
| \(c\)     | ≈ 0.053        | ≈ 0.047     |
| \(\alpha\) | ≈ 0.991      | ≈ 0.992     |
| \(\sigma^2\) | ≈ 0.043    | ≈ 0.043     |

Small gaps reflect **discretization**; they shrink if the mesh is tightened further.

### Impulse response function (IRF)

- For a **one-off unit shock** to \(\varepsilon_t\) in the AR(1) above, the dynamic multiplier is **\(\alpha^h\)** at horizon \(h = 0,1,2,\ldots\)** (months).
- **Figure:** `figures/q1_irf.png` — stem plot for **36** months, using **\(\alpha\)** from the **AutoReg** estimate. To match a shock of size \(s\), **scale** the plotted IRF by \(s\).

---

## Question 2 — MA(1) simulation, steepest ascent, forecasts

### Simulation

- **DGP:** \(Y_t = \varepsilon_t + \beta \varepsilon_{t-1}\), \(\beta = 0.5\), \(\varepsilon_t \sim \mathcal{N}(0,1)\), **\(t = 1,\ldots,100\)**, with \(\varepsilon_0 = 0\).
- **Random seed:** `np.random.seed(GROUP)` with default **`GROUP = 1`** (change for your group).
- **Figure:** `figures/q2_simulated_ma1.png`.

### Estimation (steepest ascent)

- **Objective:** **concentrated** log-likelihood in **\(\beta\)** only: for each \(\beta\), innovations \(\varepsilon_t\) are recovered recursively with \(\varepsilon_0 = 0\), then \(\sigma^2\) is profiled as the mean squared innovation.
- **Method:** **Steepest ascent** with **central finite differences** for \(\partial \ell / \partial \beta\) and **backtracking line search** so steps stay in **\(|\beta| < 1\)** and do not stick to the boundary.
- **Check:** **L-BFGS-B** on the **same** objective is printed; in a representative run both optimizers agree at **\(\hat\beta \approx 0.44\)** (close to the true **0.5** given only **\(T=100\)** and sampling noise).

### Conditional forecasts

- Innovations are inferred to the end of the sample; the **optimal** (mean) forecast for a **Gaussian MA(1)** satisfies **\(\mathbb{E}[Y_{T+1}\mid \text{past}] = \beta \varepsilon_T\)** and **\(\mathbb{E}[Y_{T+h}\mid \text{past}] = 0\)** for **\(h \geq 2\)**, because future shocks have mean zero.
- **Figure:** `figures/q2_forecasts.png` — history plus **15**-step-ahead conditional expectations (only the first step is generally nonzero).

---

## Reproduction

```bash
cd /path/to/maruf
.venv/bin/pip install -r requirements.txt
.venv/bin/python assignment_ar_ma.py
```

Artifacts: **`figures/q1_unemployment.png`**, **`figures/q1_irf.png`**, **`figures/q2_simulated_ma1.png`**, **`figures/q2_forecasts.png`**.

---

## Brief limitations

- AR(1) on unemployment ignores **structural breaks**, **seasonality beyond SA adjustment**, and **heteroskedasticity**; diagnostic tests (residual autocorrelation, normality) could be added for a full empirical paper.
- MA(1) **conditional** likelihood with **\(\varepsilon_0 = 0\)** is an approximation; exact likelihood would treat the initial innovation differently.
- Question 2 point estimates **depend on `GROUP`** and the random draw; rerun after changing **`GROUP`** for your submission.
