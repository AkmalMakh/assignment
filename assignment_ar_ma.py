"""
Assignment: AR(1) on U.S. unemployment (FRED) and MA(1) simulation / estimation.

Instructions mention np.seed(group number); NumPy uses np.random.seed — set GROUP below.

Run:  python assignment_ar_ma.py
Outputs: printed results + PNG figures in ./figures/
"""

from __future__ import annotations

import os

# Writable matplotlib config (helps CI/sandboxes)
_mpl_cfg = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplconfig")
os.makedirs(_mpl_cfg, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _mpl_cfg)

import warnings
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import optimize
from statsmodels.tsa.ar_model import AutoReg

# --- set your group number for the assignment ---
GROUP = 1
np.random.seed(GROUP)
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels.tsa.ar_model")

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Question 1 — AR(1) unemployment
# ---------------------------------------------------------------------------


def load_unemployment_sa() -> pd.Series:
    """U.S. unemployment rate, seasonally adjusted; post-WWII through end-2019."""
    import pandas_datareader.data as web

    start = "1948-01-01"
    end = "2019-12-31"
    df = web.DataReader("UNRATE", "fred", start=start, end=end)
    s = df["UNRATE"].dropna().astype(float)
    s.name = "UNRATE_SA"
    return s


def ar1_conditional_loglik(
    u: np.ndarray, c: float, alpha: float, sigma2: float
) -> float:
    """
    Gaussian log-likelihood for u_t = c + alpha*u_{t-1} + eps_t, t = 1..T-1,
    conditioning on u_0 (first observation fixed, not modeled).
    """
    if sigma2 <= 0:
        return -np.inf
    lag = u[:-1]
    cur = u[1:]
    eps = cur - c - alpha * lag
    n = len(eps)
    return -0.5 * n * np.log(2 * np.pi * sigma2) - 0.5 * np.sum(eps**2) / sigma2


def ar1_profile_sigma2(u: np.ndarray, c: float, alpha: float) -> Tuple[float, float]:
    """MLE of sigma^2 given c, alpha (conditional sample)."""
    lag = u[:-1]
    cur = u[1:]
    eps = cur - c - alpha * lag
    n = len(eps)
    s2 = np.sum(eps**2) / n
    if s2 <= 1e-16:
        s2 = 1e-16
    ll = ar1_conditional_loglik(u, c, alpha, s2)
    return s2, ll


def ar1_grid_search(
    u: np.ndarray,
    c_grid: np.ndarray,
    alpha_grid: np.ndarray,
) -> Tuple[float, float, float, float]:
    """
    Grid over (c, alpha); sigma^2 profiled. Returns c_hat, alpha_hat, sigma2_hat, max_ll.
    Vectorized over the grid for speed.
    """
    lag = u[:-1]
    cur = u[1:]
    n = len(cur)
    C, A = np.meshgrid(c_grid, alpha_grid, indexing="ij")
    eps = cur[np.newaxis, np.newaxis, :] - C[..., np.newaxis] - A[..., np.newaxis] * lag
    s2 = np.sum(eps**2, axis=-1) / n
    s2 = np.maximum(s2, 1e-16)
    ll = -0.5 * n * np.log(2 * np.pi * s2) - 0.5 * np.sum(eps**2, axis=-1) / s2
    idx = np.unravel_index(np.argmax(ll), ll.shape)
    c_hat = float(C[idx])
    a_hat = float(A[idx])
    s2_hat = float(s2[idx])
    return c_hat, a_hat, s2_hat, float(ll[idx])


def plot_series(s: pd.Series, title: str, fname: str) -> None:
    plt.figure(figsize=(10, 4))
    s.plot(ax=plt.gca(), color="steelblue", linewidth=1.0)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(s.name)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close()


def plot_irf(irf: np.ndarray, fname: str, title: str) -> None:
    plt.figure(figsize=(8, 4))
    plt.stem(range(len(irf)), irf, basefmt=" ")
    plt.title(title)
    plt.xlabel("Horizon (months)")
    plt.ylabel("Response")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, fname), dpi=150)
    plt.close()


def question1() -> None:
    print("\n" + "=" * 72)
    print("QUESTION 1 — AR(1) for U.S. unemployment (UNRATE, SA)")
    print("=" * 72)

    u_series = load_unemployment_sa()
    u = u_series.values

    plot_series(
        u_series,
        "U.S. unemployment rate (seasonally adjusted), 1948–2019",
        "q1_unemployment.png",
    )
    print(f"\n[1] Plotted series: n = {len(u)} observations → figures/q1_unemployment.png")

    # Grid: intercept c can be small when alpha is near 1 (c ≈ (1-alpha)*mean);
    # alpha in (-1, 1) for stationarity. Bounds chosen wide then refined if needed.
    c_lo, c_hi = -2.0, 14.0
    a_lo, a_hi = -0.35, 0.995
    n_c, n_a = 121, 141
    c_grid = np.linspace(c_lo, c_hi, n_c)
    alpha_grid = np.linspace(a_lo, a_hi, n_a)

    c_g, a_g, s2_g, ll_g = ar1_grid_search(u, c_grid, alpha_grid)
    # Local refinement around the coarse maximum (reduces discretization error)
    dc = (c_hi - c_lo) / (n_c - 1)
    da = (a_hi - a_lo) / (n_a - 1)
    c_fine = np.linspace(max(c_lo, c_g - 3 * dc), min(c_hi, c_g + 3 * dc), 61)
    a_fine = np.linspace(max(a_lo, a_g - 3 * da), min(a_hi, a_g + 3 * da), 61)
    c_g, a_g, s2_g, ll_g = ar1_grid_search(u, c_fine, a_fine)

    print("\n[2] Grid search (coarse + local refinement; profiled sigma^2):")
    print(f"     c_hat = {c_g:.6f}, alpha_hat = {a_g:.6f}, sigma2_hat = {s2_g:.6f}")
    print(f"     max log-likelihood = {ll_g:.4f}")

    print(
        """
[3] Grid boundaries and uniqueness (discussion):
    • c was searched in a range including small and negative values (e.g. [-2, 14])
      because for a persistent AR(1) the intercept can be much smaller than the
      unconditional mean of u_t; the upper bound still exceeds typical rates.
    • alpha was searched in (-0.35, 0.995). Stationary AR(1) requires |alpha| < 1;
      UNRATE is highly persistent, so the upper bound is near 1. A slightly negative
      lower bound allows mild mean reversion if the likelihood demanded it.
    • The Gaussian AR(1) conditional likelihood is (strictly) concave in parameters
      in well-behaved samples, so the exact MLE is unique. On a discrete grid the
      maximizing pair is the cell closest to that MLE — not unique in the strict
      discrete sense if several adjacent cells tie numerically, but refining the grid
      near the maximum removes ambiguity.
"""
    )

    # Conditional Gaussian MLE matches OLS for AR(1); AutoReg uses u_t = c + α u_{t-1} + ε_t
    res_mle = AutoReg(u_series, lags=1, trend="c", old_names=False).fit()
    c_m = float(res_mle.params["const"])
    a_m = float(res_mle.params["UNRATE_SA.L1"])
    s2_m = float(res_mle.sigma2)

    print("[4] Conditional MLE (statsmodels AutoReg AR(1) with constant):")
    print(res_mle.summary().tables[1])
    print(f"\n     Comparison to grid search:")
    print(f"       c:   grid {c_g:.6f}  vs  MLE {c_m:.6f}  (diff {c_m - c_g:.6f})")
    print(f"       α:   grid {a_g:.6f}  vs  MLE {a_m:.6f}  (diff {a_m - a_g:.6f})")
    print(f"       σ²:  grid {s2_g:.6f}  vs  MLE {s2_m:.6f}  (diff {s2_m - s2_g:.6f})")

    steps = 36
    # IRF to a unit innovation: ∂u_{t+h}/∂ε_t = α^h (AR(1) with intercept fixed)
    h = np.arange(steps)
    irf = a_m**h
    plot_irf(
        irf,
        "q1_irf.png",
        r"IRF of $u_t$ to a one-off unit shock in $\varepsilon_t$ (coefficients = $\alpha^h$)",
    )
    print(
        f"\n[5] Impulse response (unit innovation shock), {steps} months → figures/q1_irf.png"
    )
    print("     (For a calibrated shock size s, scale the IRF by s.)")


# ---------------------------------------------------------------------------
# Question 2 — MA(1) simulation, steepest ascent, forecasts
# ---------------------------------------------------------------------------


def simulate_ma1(n: int, beta: float, sigma: float, eps0: float = 0.0) -> np.ndarray:
    """Y_t = eps_t + beta * eps_{t-1}, t = 1..n; eps_t iid N(0,sigma^2), eps_0 = eps0."""
    eps = np.zeros(n + 1)
    eps[0] = eps0
    eps[1:] = np.random.normal(0.0, sigma, size=n)
    y = np.zeros(n)
    for t in range(n):
        y[t] = eps[t + 1] + beta * eps[t]
    return y


def ma1_innovations(y: np.ndarray, beta: float, eps0: float = 0.0) -> np.ndarray:
    """Recover eps_1..eps_n from y given beta, with eps_0 = eps0."""
    n = len(y)
    eps = np.zeros(n + 1)
    eps[0] = eps0
    for t in range(n):
        eps[t + 1] = y[t] - beta * eps[t]
    return eps[1:]


def ma1_concentrated_loglik(y: np.ndarray, beta: float, eps0: float = 0.0) -> float:
    """Log-likelihood with sigma^2 profiled out (Gaussian), eps_0 fixed."""
    e = ma1_innovations(y, beta, eps0=eps0)
    n = len(e)
    s2 = np.sum(e**2) / n
    if s2 <= 1e-16:
        s2 = 1e-16
    return -0.5 * n * np.log(2 * np.pi) - 0.5 * n * np.log(s2) - 0.5 * n


def ma1_steepest_ascent(
    y: np.ndarray,
    beta0: float = 0.0,
    lr_init: float = 0.5,
    max_iter: int = 5000,
    tol: float = 1e-9,
    eps0: float = 0.0,
) -> Tuple[float, np.ndarray]:
    """
    Steepest ascent on concentrated log-likelihood in beta (|beta| < 1).
    Central-difference gradient + backtracking line search to avoid boundary traps.
    """
    beta = float(np.clip(beta0, -0.999, 0.999))
    history = [beta]
    h = 1e-5

    for _ in range(max_iter):
        g = (
            ma1_concentrated_loglik(y, beta + h, eps0)
            - ma1_concentrated_loglik(y, beta - h, eps0)
        ) / (2 * h)
        if abs(g) < tol:
            break
        ll0 = ma1_concentrated_loglik(y, beta, eps0)
        lr = lr_init
        accepted = False
        for _bt in range(40):
            beta_try = float(np.clip(beta + lr * g, -0.999, 0.999))
            ll_try = ma1_concentrated_loglik(y, beta_try, eps0)
            if ll_try >= ll0 + 1e-12:
                beta = beta_try
                history.append(beta)
                accepted = True
                break
            lr *= 0.5
        if not accepted:
            break
        if len(history) > 1 and abs(history[-1] - history[-2]) < tol:
            break

    return beta, np.array(history)


def ma1_sigma2_hat(y: np.ndarray, beta: float, eps0: float = 0.0) -> float:
    e = ma1_innovations(y, beta, eps0=eps0)
    return float(np.sum(e**2) / len(e))


def ma1_forecast_conditional(
    y: np.ndarray, beta: float, sigma2: float, horizon: int, eps0: float = 0.0
) -> np.ndarray:
    """
    Conditional expectation E[Y_{T+h} | y_1..y_T] with Gaussian shocks, eps_0 = eps0.
    For MA(1): E[Y_{T+1}] = beta * eps_T; E[Y_{T+h}] = 0 for h >= 2.
    """
    eps_full = ma1_innovations(y, beta, eps0=eps0)
    eps_T = eps_full[-1]
    fc = np.zeros(horizon)
    if horizon >= 1:
        fc[0] = beta * eps_T
    return fc


def question2() -> None:
    print("\n" + "=" * 72)
    print("QUESTION 2 — MA(1) simulation, steepest ascent, conditional forecasts")
    print("=" * 72)

    beta_true, sigma_true, n = 0.5, 1.0, 100
    y = simulate_ma1(n, beta_true, sigma_true, eps0=0.0)

    plt.figure(figsize=(10, 4))
    plt.plot(np.arange(1, n + 1), y, color="darkgreen", marker=".", markersize=4)
    plt.title(r"Simulated MA(1): $Y_t = \epsilon_t + \beta\epsilon_{t-1}$, "
              rf"$\beta={beta_true}$, $\sigma={sigma_true}$, $n={n}$")
    plt.xlabel("t")
    plt.ylabel(r"$Y_t$")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q2_simulated_ma1.png"), dpi=150)
    plt.close()
    print(f"\n[1] Simulated MA(1), plotted → figures/q2_simulated_ma1.png")

    beta_hat, path = ma1_steepest_ascent(y, beta0=0.0, lr_init=0.4, max_iter=8000)
    s2_hat = ma1_sigma2_hat(y, beta_hat, eps0=0.0)

    # Benchmark: scipy BFGS on same objective (negative ll for minimizer)
    def neg_ll(b):
        b = float(b[0])
        if abs(b) >= 1:
            return 1e50
        return -ma1_concentrated_loglik(y, b, eps0=0.0)

    sco = optimize.minimize(neg_ll, x0=[0.0], method="L-BFGS-B", bounds=[(-0.999, 0.999)])
    beta_bfgs = float(sco.x[0])

    print("\n[2] Steepest ascent (finite-difference gradient) on concentrated log-likelihood:")
    print(f"     beta_hat = {beta_hat:.6f}  (true {beta_true})")
    print(f"     sigma2_hat = {s2_hat:.6f}  (true {sigma_true**2})")
    print(f"     (L-BFGS-B same objective: beta = {beta_bfgs:.6f} — check for verification)")

    horizon = 15
    fc = ma1_forecast_conditional(y, beta_hat, s2_hat, horizon, eps0=0.0)
    t_hist = np.arange(1, n + 1)
    t_fc = np.arange(n + 1, n + horizon + 1)

    plt.figure(figsize=(10, 4))
    plt.plot(t_hist, y, "o-", markersize=3, label="Simulated series", color="darkgreen")
    plt.plot(t_fc, fc, "s-", markersize=6, label="Conditional forecasts", color="crimson")
    plt.axvline(n, color="gray", linestyle="--", linewidth=1)
    plt.title("MA(1): conditional forecasts (h>1 are zero for pure MA(1))")
    plt.xlabel("t")
    plt.ylabel(r"$Y_t$")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "q2_forecasts.png"), dpi=150)
    plt.close()
    print(
        f"\n[3] Conditional forecasts, horizon {horizon} → figures/q2_forecasts.png"
    )
    print(
        "     Note: for MA(1), optimal linear forecast E[Y_{T+h}|past] is 0 for h >= 2 "
        "when shocks after T are mean-zero."
    )


def main() -> None:
    print("Random seed: np.random.seed(%d)  (set GROUP in script if required)" % GROUP)
    question1()
    question2()
    print("\nDone. Figures saved under:", FIG_DIR)


if __name__ == "__main__":
    main()
