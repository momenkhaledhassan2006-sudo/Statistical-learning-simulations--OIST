"""Post-selection inference with HSIC-Lasso via 50/50 data splitting.

Demonstrates selection bias ("double dipping") when selecting nonlinear features
with HSIC-Lasso (Yamada et al., 2014) and testing the selected features using
HSIC permutation tests on pure-noise data (global null H_0).

Compares:
  - Method A (Naive): select and test on the same n samples (inflated Type I error).
  - Method B (Data Splitting): select on D_1 (first n/2 samples) and test on the
    independent holdout D_2 (last n/2 samples), restoring valid finite-sample
    Type I error control at the cost of reduced sample size (power).

Note: Data splitting is a valid sample-splitting post-selection inference method
(Cox, 1975; Wasserman & Roeder, 2009), distinct from conditional polyhedral
selective inference without splitting (Lee et al., 2016; Yamada et al., 2018).
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import Lasso
from sklearn.metrics.pairwise import rbf_kernel


def center_gram(K: np.ndarray) -> np.ndarray:
    """Double-center a Gram matrix: H K H in O(n^2) time without dense H @ K @ H."""
    row_mean = K.mean(axis=1, keepdims=True)
    col_mean = K.mean(axis=0, keepdims=True)
    total_mean = K.mean()
    return K - row_mean - col_mean + total_mean


def _median_rbf_gamma(x: np.ndarray) -> float:
    """Median pairwise squared distance heuristic gamma = 1 / (2 * med_dist^2)."""
    diffs = x[:, None] - x[None, :]
    sq_dists = diffs * diffs
    tri = sq_dists[np.triu_indices(len(x), k=1)]
    positive = tri[tri > 0.0]
    if positive.size == 0:
        return 1.0
    med_sq = float(np.median(positive))
    return 1.0 / (2.0 * med_sq)


def get_hsic_matrices(
    X: np.ndarray,
    y: np.ndarray,
    normalize: bool = True,
    use_median_heuristic: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct vectorized centered Gram matrices for the HSIC-Lasso objective.

    When normalize=True (Yamada et al., 2014), each centered Gram matrix is
    Frobenius-normalized (K_bar / ||K_bar||_F) so HSIC entries lie in [0, 1]
    and the Lasso regularization alpha is scale-invariant across sample sizes.
    """
    _, p = X.shape
    gamma_y = _median_rbf_gamma(y) if use_median_heuristic else 1.0
    L = center_gram(rbf_kernel(y.reshape(-1, 1), gamma=gamma_y))
    if normalize:
        norm_L = float(np.linalg.norm(L, ord="fro"))
        if norm_L > 0.0:
            L = L / norm_L
    y_vec = L.ravel()

    X_vecs = []
    for j in range(p):
        xj = X[:, j]
        gamma_x = _median_rbf_gamma(xj) if use_median_heuristic else 1.0
        K_j = center_gram(rbf_kernel(xj.reshape(-1, 1), gamma=gamma_x))
        if normalize:
            norm_K = float(np.linalg.norm(K_j, ord="fro"))
            if norm_K > 0.0:
                K_j = K_j / norm_K
        X_vecs.append(K_j.ravel())

    X_mat = np.column_stack(X_vecs)
    return X_mat, y_vec


def compute_hsic_pvalue(
    X_feature: np.ndarray,
    y: np.ndarray,
    num_permutations: int = 199,
    rng: np.random.Generator | None = None,
    use_median_heuristic: bool = True,
) -> float:
    """Compute an exact finite-sample HSIC permutation p-value.

    Exploits the identity H (P L P^T) H = P (H L H) P^T so the centered target
    Gram matrix L is computed once and permuted by row/column indexing, giving
    mathematically identical statistics to recomputing rbf_kernel(y_perm) while
    avoiding O(n^3) work inside the permutation loop.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(y)
    gamma_x = _median_rbf_gamma(X_feature) if use_median_heuristic else 1.0
    gamma_y = _median_rbf_gamma(y) if use_median_heuristic else 1.0
    K = center_gram(rbf_kernel(X_feature.reshape(-1, 1), gamma=gamma_x))
    L = center_gram(rbf_kernel(y.reshape(-1, 1), gamma=gamma_y))

    # For symmetric centered Gram matrices, tr(K L) = sum_{i,j} K_{ij} L_{ij}
    actual_hsic = float(np.sum(K * L))

    exceedances = 0
    for _ in range(num_permutations):
        idx = rng.permutation(n)
        perm_hsic = float(np.sum(K * L[np.ix_(idx, idx)]))
        if perm_hsic >= actual_hsic:
            exceedances += 1

    # Phipson & Smyth (2010) valid permutation p-value: (1 + exceedances) / (B + 1)
    return (exceedances + 1) / (num_permutations + 1)


def run_simulation(
    n_trials: int = 100,
    n_samples: int = 60,
    p_features: int = 20,
    alpha_level: float = 0.05,
    lasso_alpha: float | None = None,
    num_permutations: int = 199,
    seed: int = 42,
) -> dict[str, float]:
    """Compare naive vs. 50/50 data-splitting Type I error under the global null H_0."""
    if n_samples < 4 or n_samples % 2 != 0:
        raise ValueError("n_samples must be an even integer >= 4.")
    if not (0.0 < alpha_level < 1.0):
        raise ValueError("alpha_level must be in (0, 1).")

    rng = np.random.default_rng(seed)
    naive_pvals: list[float] = []
    split_pvals: list[float] = []

    for _ in range(n_trials):
        X = rng.standard_normal((n_samples, p_features))
        y = rng.standard_normal(n_samples)

        # Method A: Naive post-selection inference (select and test on all n samples)
        X_mat, y_vec = get_hsic_matrices(X, y, normalize=True)
        # Scale-aware default alpha matching sklearn's 1/(2 n^2) objective normalization
        alpha_naive = (0.08 / (n_samples**2)) if lasso_alpha is None else lasso_alpha
        lasso_naive = Lasso(
            alpha=alpha_naive, positive=True, fit_intercept=False, max_iter=2000
        )
        lasso_naive.fit(X_mat, y_vec)
        selected_naive = np.where(lasso_naive.coef_ > 0)[0]

        for j in selected_naive:
            naive_pvals.append(
                compute_hsic_pvalue(
                    X[:, j], y, num_permutations=num_permutations, rng=rng
                )
            )

        # Method B: 50/50 data-splitting post-selection inference
        split_idx = n_samples // 2
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        X_mat_train, y_vec_train = get_hsic_matrices(X_train, y_train, normalize=True)
        alpha_split = (0.12 / (split_idx**2)) if lasso_alpha is None else lasso_alpha
        lasso_split = Lasso(
            alpha=alpha_split, positive=True, fit_intercept=False, max_iter=2000
        )
        lasso_split.fit(X_mat_train, y_vec_train)
        selected_split = np.where(lasso_split.coef_ > 0)[0]

        for j in selected_split:
            split_pvals.append(
                compute_hsic_pvalue(
                    X_test[:, j], y_test, num_permutations=num_permutations, rng=rng
                )
            )

    # Use <= alpha_level so B=199 yields exact nominal rejection probability 10/200 = 0.050
    naive_fpr = float(np.mean(np.array(naive_pvals) <= alpha_level)) if naive_pvals else 0.0
    split_fpr = float(np.mean(np.array(split_pvals) <= alpha_level)) if split_pvals else 0.0

    return {
        "alpha_level": alpha_level,
        "n_trials": float(n_trials),
        "n_selected_naive": float(len(naive_pvals)),
        "n_selected_split": float(len(split_pvals)),
        "naive_fpr": naive_fpr,
        "split_fpr": split_fpr,
    }


def main() -> None:
    print("Running HSIC-Lasso post-selection inference simulation under global H_0 (pure noise)...")
    stats = run_simulation()
    print(f"Trials                  : {int(stats['n_trials'])}")
    print(f"Target Alpha Level      : {stats['alpha_level']:.3f}")
    print(f"Naive Selected Features : {int(stats['n_selected_naive'])}")
    print(f"Split Selected Features : {int(stats['n_selected_split'])}")
    print(f"Naive Type I Error Rate : {stats['naive_fpr']:.3f} (inflated by double dipping)")
    print(f"Split Type I Error Rate : {stats['split_fpr']:.3f} (controlled via independent holdout)")


if __name__ == "__main__":
    main()
