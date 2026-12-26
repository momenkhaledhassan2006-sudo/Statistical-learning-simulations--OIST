"""Neural population decoding with Poisson spiking and the Cramér-Rao lower bound.

Simulates an independent population of N Poisson-spiking neurons with Gaussian
tuning curves spanning [-3, 3], decodes a scalar stimulus via numerical maximum
likelihood estimation (MLE), and compares empirical estimator variance against
the analytical Fisher information lower bound I(s)^{-1} as well as the
translation-invariant center-of-mass approximation.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize_scalar


def tuning_curves(
    s: float, s_pref: np.ndarray, sigma: float = 1.0, r_max: float = 20.0
) -> np.ndarray:
    """Evaluate Gaussian tuning curve firing rates f_i(s)."""
    return r_max * np.exp(-0.5 * ((s - s_pref) / sigma) ** 2)


def log_tuning_curves(
    s: float, s_pref: np.ndarray, sigma: float = 1.0, r_max: float = 20.0
) -> np.ndarray:
    """Evaluate log f_i(s) analytically to avoid log(exp(...)) underflow."""
    return math.log(r_max) - 0.5 * ((s - s_pref) / sigma) ** 2


def fisher_information(
    s: float, s_pref: np.ndarray, sigma: float = 1.0, r_max: float = 20.0
) -> float:
    """Compute exact population Fisher information I(s) = sum_i f_i(s) * ((s - s_i)/sigma^2)^2."""
    rates = tuning_curves(s, s_pref, sigma=sigma, r_max=r_max)
    return float(np.sum(rates * ((s - s_pref) / (sigma**2)) ** 2))


def poisson_nll(
    s: float, k: np.ndarray, s_pref: np.ndarray, sigma: float = 1.0, r_max: float = 20.0
) -> float:
    """Negative Poisson log-likelihood up to the stimulus-independent sum log(k_i!)."""
    lam = tuning_curves(s, s_pref, sigma=sigma, r_max=r_max)
    log_lam = log_tuning_curves(s, s_pref, sigma=sigma, r_max=r_max)
    return float(np.sum(lam - k * log_lam))


def center_of_mass_estimate(k: np.ndarray, s_pref: np.ndarray) -> float:
    """Closed-form MLE in the translation-invariant limit sum_i f_i'(s) = 0."""
    total_spikes = float(np.sum(k))
    if total_spikes == 0.0:
        return 0.0
    return float(np.dot(k, s_pref) / total_spikes)


def run_simulation(
    n_neurons: int = 60,
    n_trials: int = 1000,
    s_true: float = 0.0,
    sigma: float = 1.0,
    r_max: float = 20.0,
    bounds: tuple[float, float] = (-3.0, 3.0),
    seed: int = 42,
) -> dict[str, float]:
    """Run Monte Carlo Poisson decoding and compare empirical variance to the CRLB."""
    if n_neurons < 2:
        raise ValueError("n_neurons must be >= 2.")
    if n_trials < 2:
        raise ValueError("n_trials must be >= 2.")
    if sigma <= 0.0 or r_max <= 0.0:
        raise ValueError("sigma and r_max must be positive.")

    rng = np.random.default_rng(seed)
    s_pref = np.linspace(bounds[0], bounds[1], n_neurons)
    rates = tuning_curves(s_true, s_pref, sigma=sigma, r_max=r_max)
    fi = fisher_information(s_true, s_pref, sigma=sigma, r_max=r_max)
    crlb = 1.0 / fi

    mle_estimates = np.empty(n_trials, dtype=float)
    com_estimates = np.empty(n_trials, dtype=float)
    for i in range(n_trials):
        k = rng.poisson(rates)
        res = minimize_scalar(
            poisson_nll,
            bounds=bounds,
            args=(k, s_pref, sigma, r_max),
            method="bounded",
        )
        if not res.success:
            raise RuntimeError(f"MLE optimization failed on trial {i}: {res.message}")
        mle_estimates[i] = float(res.x)
        com_estimates[i] = center_of_mass_estimate(k, s_pref)

    emp_var = float(np.var(mle_estimates, ddof=1))
    emp_bias = float(np.mean(mle_estimates) - s_true)
    emp_mse = float(np.mean((mle_estimates - s_true) ** 2))
    com_var = float(np.var(com_estimates, ddof=1))
    max_mle_com_diff = float(np.max(np.abs(mle_estimates - com_estimates)))

    return {
        "fisher_info": fi,
        "crlb": crlb,
        "empirical_variance": emp_var,
        "empirical_bias": emp_bias,
        "empirical_mse": emp_mse,
        "ratio_var_to_crlb": emp_var / crlb,
        "com_variance": com_var,
        "max_mle_com_diff": max_mle_com_diff,
        "expected_spikes_per_trial": float(np.sum(rates)),
    }


def main() -> None:
    stats = run_simulation()
    print(f"Expected Spikes/Trial : {stats['expected_spikes_per_trial']:.2f}")
    print(f"Fisher Information    : {stats['fisher_info']:.4f}")
    print(f"Empirical Bias        : {stats['empirical_bias']:+.6f}")
    print(f"Empirical Variance    : {stats['empirical_variance']:.6f} (ddof=1)")
    print(f"Empirical MSE         : {stats['empirical_mse']:.6f}")
    print(f"Cramer-Rao Bound      : {stats['crlb']:.6f}")
    print(f"Ratio (Var / CRLB)    : {stats['ratio_var_to_crlb']:.4f}")
    print(f"CoM Variance          : {stats['com_variance']:.6f} (max |MLE - CoM| = {stats['max_mle_com_diff']:.5f})")


if __name__ == "__main__":
    main()
