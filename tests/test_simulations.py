"""Automated verification tests for statistical learning and neural coding simulations."""

from __future__ import annotations

import math
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

import hsic_lasso_psi
import poisson_mle
import SGLD


def test_poisson_fisher_info_matches_finite_difference() -> None:
    s_pref = np.linspace(-3.0, 3.0, 60)
    s0 = 0.25
    eps = 1e-5
    # E[-d^2/ds^2 log P(k|s)] = d^2/ds^2 [sum_i (f_i(s) - f_i(s0) log f_i(s))] at s = s0
    expected_k = poisson_mle.tuning_curves(s0, s_pref)
    nll_m = poisson_mle.poisson_nll(s0 - eps, expected_k, s_pref)
    nll_0 = poisson_mle.poisson_nll(s0, expected_k, s_pref)
    nll_p = poisson_mle.poisson_nll(s0 + eps, expected_k, s_pref)
    fd_fi = (nll_p - 2.0 * nll_0 + nll_m) / (eps**2)
    analytic_fi = poisson_mle.fisher_information(s0, s_pref)
    assert math.isclose(fd_fi, analytic_fi, rel_tol=1e-5)


def test_poisson_nll_no_underflow_at_extreme_stimulus() -> None:
    s_pref = np.linspace(-3.0, 3.0, 60)
    k = np.zeros(60, dtype=float)
    k[0] = 1.0
    # Extreme stimulus far outside tuning width where exp(...) underflows to 0.0
    val = poisson_mle.poisson_nll(50.0, k, s_pref, sigma=0.5, r_max=20.0)
    assert math.isfinite(val)


def test_poisson_mle_asymptotic_efficiency() -> None:
    stats = poisson_mle.run_simulation(n_trials=500, seed=42)
    assert stats["crlb"] > 0.0
    assert 0.85 <= stats["ratio_var_to_crlb"] <= 1.20
    assert abs(stats["empirical_bias"]) < 0.01


def test_sgld_original_baseline_violates_naive_bound() -> None:
    base = SGLD.run_original_unbounded_baseline(seed=42)
    # Preserves original experiment verbatim, illustrating subgaussianity violation
    assert base["empirical_gap"] > base["naive_info_bound"]
    assert base["test_loss_std"] > 10.0
    assert base["weight_norm"] > 20.0


def test_sgld_bounded_loss_and_valid_bound() -> None:
    stats = SGLD.run_bounded_sgld_experiment(n_runs=10, base_seed=42, n_steps=100)
    assert 0.0 <= stats["mean_train_loss"] < 1.0
    assert 0.0 <= stats["mean_test_loss"] < 1.0
    assert stats["mean_log_mi"] <= stats["mean_linear_mi"] + 1e-12
    assert stats["bound_log"] <= stats["bound_linear"] + 1e-12
    # With bounded loss in [0, 1) (sigma_sub = 0.5), empirical expected gap must obey the bound
    assert stats["expected_gap"] <= stats["bound_log"]
    assert stats["expected_gap"] <= stats["bound_linear"]
    assert stats["mean_weight_norm"] < 10.0


def test_center_gram_matches_matrix_product() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((25, 1))
    K = rbf_kernel(x)
    H = np.eye(25) - np.ones((25, 25)) / 25.0
    expected = H @ K @ H
    actual = hsic_lasso_psi.center_gram(K)
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_fast_permutation_hsic_equals_naive_recomputation() -> None:
    rng = np.random.default_rng(11)
    x = rng.standard_normal(30)
    y = rng.standard_normal(30)
    gamma_x = hsic_lasso_psi._median_rbf_gamma(x)
    gamma_y = hsic_lasso_psi._median_rbf_gamma(y)
    K = hsic_lasso_psi.center_gram(rbf_kernel(x.reshape(-1, 1), gamma=gamma_x))
    L = hsic_lasso_psi.center_gram(rbf_kernel(y.reshape(-1, 1), gamma=gamma_y))

    idx = rng.permutation(len(y))
    fast_stat = float(np.sum(K * L[np.ix_(idx, idx)]))
    naive_L_perm = hsic_lasso_psi.center_gram(
        rbf_kernel(y[idx].reshape(-1, 1), gamma=gamma_y)
    )
    naive_stat = float(np.sum(K * naive_L_perm))
    assert math.isclose(fast_stat, naive_stat, rel_tol=1e-12, abs_tol=1e-12)


def test_hsic_psi_naive_inflated_vs_split_controlled() -> None:
    stats = hsic_lasso_psi.run_simulation(n_trials=60, seed=42)
    assert stats["n_selected_naive"] > 50
    assert stats["n_selected_split"] > 50
    assert stats["naive_fpr"] > stats["split_fpr"] + 0.05
    assert 0.01 <= stats["split_fpr"] <= 0.10
