"""Information-theoretic generalization bounds for noisy gradient dynamics (SGLD).

Compares two explicitly separated experiments:

1. ``run_original_unbounded_baseline()`` — Preserves the original repository
   experiment verbatim (full-batch unadjusted Langevin dynamics on pure Gaussian
   noise with unbounded MSE, no L2 prior, temperature=1.0, single run). Because
   unbounded MSE has sub-exponential tails and diffusing weights explode
   (||W||_2 ~ 26, test-loss std ~ 30), the 1-subgaussian hypothesis of Xu &
   Raginsky (2017) fails and the empirical gap (3.2890) exceeds the naive
   bound (2.1635).

2. ``run_bounded_sgld_experiment()`` — Revised optimization-oriented minibatch
   SGLD experiment (Raginsky et al., 2017; Pensia, Jog, & Loh, 2018) satisfying
   every theorem hypothesis explicitly:
     - Fixed data-generating distribution P across Monte Carlo draws S ~ P^n.
     - Smooth bounded Geman-McClure loss l(r) = r^2 / (1 + r^2) in [0, 1),
       which is provably sigma_sub = 0.5 subgaussian by Hoeffding's lemma.
     - L2 confining prior (weight_decay * W_t is deterministic given W_t, so it
       does not enter I(W_{t+1}; S | W_t)).
     - Per-step E[||g_t||_2^2] averaged across runs BEFORE applying concave
       log(1 + .) in Pensia et al. (2018) Theorem 1.

Distinction from Bayesian posterior sampling:
  This script studies optimization-oriented SGLD minimizing empirical risk
  (mean minibatch loss, Raginsky et al. 2017 / Pensia et al. 2018), which is
  distinct from Welling & Teh (2011) Bayesian SGLD (summed log-likelihood with
  N/n scaling and decaying Robbins-Monro step sizes epsilon_t).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn


def bounded_regression_loss(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Smooth bounded Geman-McClure regression loss in [0, 1): r^2 / (1 + r^2).

    Since values lie strictly in [0, 1), Hoeffding's lemma guarantees
    sigma_sub = (1 - 0) / 2 = 0.5 subgaussianity for every parameter vector W.
    """
    r2 = (preds - targets).pow(2)
    return torch.mean(r2 / (1.0 + r2))


def run_original_unbounded_baseline(seed: int = 42) -> dict[str, float]:
    """Preserve the original unbounded-MSE full-batch ULA experiment verbatim.

    Demonstrates how violating Xu & Raginsky's subgaussianity assumption
    (unbounded MSE + exploding weights + single trajectory) causes the empirical
    train/test gap to exceed the naive 1-subgaussian trajectory bound.
    """
    torch.manual_seed(seed)
    n_train, n_test, d_in, d_hidden, d_out = 100, 1000, 10, 20, 1
    X_train, y_train = torch.randn(n_train, d_in), torch.randn(n_train, d_out)
    X_test, y_test = torch.randn(n_test, d_in), torch.randn(n_test, d_out)

    model = nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))
    loss_fn = nn.MSELoss()

    lr, n_epochs, temperature = 0.01, 150, 1.0
    accumulated_sq_grad = 0.0
    for _ in range(n_epochs):
        model.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        with torch.no_grad():
            grad_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    grad_norm_sq += p.grad.norm().item() ** 2
                    p.sub_(p.grad, alpha=lr)
                    p.add_(torch.randn_like(p), alpha=math.sqrt(2.0 * lr * temperature))
            accumulated_sq_grad += grad_norm_sq

    with torch.no_grad():
        train_loss = float(loss_fn(model(X_train), y_train).item())
        test_preds = model(X_test)
        per_sample_test_loss = (test_preds - y_test).pow(2)
        test_loss = float(per_sample_test_loss.mean().item())
        test_loss_std = float(per_sample_test_loss.std(unbiased=True).item())
        empirical_gap = abs(test_loss - train_loss)
        weight_norm = math.sqrt(sum(float(p.pow(2).sum().item()) for p in model.parameters()))

    mi_bound = (1.0 / (4.0 * temperature)) * lr * accumulated_sq_grad
    naive_info_bound = math.sqrt((2.0 * mi_bound) / n_train)

    return {
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_loss_std": test_loss_std,
        "empirical_gap": empirical_gap,
        "naive_mi_bound": mi_bound,
        "naive_info_bound": naive_info_bound,
        "weight_norm": weight_norm,
    }


def run_single_sgld_trial(
    seed: int = 42,
    w_true: torch.Tensor | None = None,
    n_train: int = 100,
    n_test: int = 2000,
    batch_size: int = 20,
    d_in: int = 10,
    d_hidden: int = 20,
    d_out: int = 1,
    lr: float = 0.01,
    n_steps: int = 150,
    temperature: float = 0.01,
    weight_decay: float = 0.1,
) -> dict[str, object]:
    """Run one minibatch SGLD trajectory on S ~ P^n for a fixed distribution P."""
    if not (1 <= batch_size <= n_train):
        raise ValueError("batch_size must satisfy 1 <= batch_size <= n_train.")
    if lr <= 0.0 or temperature <= 0.0 or n_steps < 1:
        raise ValueError("lr, temperature must be positive and n_steps >= 1.")

    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    if w_true is None:
        dist_gen = torch.Generator().manual_seed(0)
        w_true = torch.randn(d_in, d_out, generator=dist_gen) / math.sqrt(d_in)

    X_train = torch.randn(n_train, d_in, generator=gen)
    y_train = X_train @ w_true + 0.3 * torch.randn(n_train, d_out, generator=gen)
    X_test = torch.randn(n_test, d_in, generator=gen)
    y_test = X_test @ w_true + 0.3 * torch.randn(n_test, d_out, generator=gen)

    model = nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.ReLU(),
        nn.Linear(d_hidden, d_out),
    )
    n_params = sum(p.numel() for p in model.parameters())
    noise_std = math.sqrt(2.0 * lr * temperature)
    sq_grad_per_step: list[float] = []

    for _ in range(n_steps):
        idx = torch.randint(0, n_train, (batch_size,), generator=gen)
        X_batch, y_batch = X_train[idx], y_train[idx]

        model.zero_grad()
        loss = bounded_regression_loss(model(X_batch), y_batch)
        loss.backward()

        with torch.no_grad():
            # Only data-dependent minibatch gradient g_t enters I(W_{t+1}; S | W_t);
            # L2 weight decay -(lr * weight_decay) * W_t is deterministic given W_t.
            data_grad_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    data_grad_norm_sq += float(p.grad.pow(2).sum().item())
                    total_grad = p.grad + weight_decay * p
                    noise = torch.randn(p.shape, generator=gen, dtype=p.dtype)
                    p.sub_(total_grad, alpha=lr)
                    p.add_(noise, alpha=noise_std)

            sq_grad_per_step.append(data_grad_norm_sq)

    with torch.no_grad():
        train_loss = float(bounded_regression_loss(model(X_train), y_train).item())
        test_loss = float(bounded_regression_loss(model(X_test), y_test).item())
        weight_norm = math.sqrt(
            sum(float(p.pow(2).sum().item()) for p in model.parameters())
        )

    return {
        "n_params": n_params,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "signed_gap": test_loss - train_loss,
        "sq_grad_per_step": sq_grad_per_step,
        "weight_norm": weight_norm,
    }


def run_bounded_sgld_experiment(
    n_runs: int = 20,
    base_seed: int = 42,
    n_train: int = 100,
    n_test: int = 2000,
    batch_size: int = 20,
    d_in: int = 10,
    d_hidden: int = 20,
    d_out: int = 1,
    lr: float = 0.01,
    n_steps: int = 150,
    temperature: float = 0.01,
    weight_decay: float = 0.1,
) -> dict[str, float]:
    """Estimate expected generalization gap and Pensia-Xu-Raginsky MI bounds under fixed P."""
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1.")

    sigma_sub = 0.5  # Exact Hoeffding subgaussian parameter for loss in [0, 1)
    # Fix the ground-truth distribution P across all Monte Carlo draws of S ~ P^n
    dist_gen = torch.Generator().manual_seed(base_seed)
    w_true = torch.randn(d_in, d_out, generator=dist_gen) / math.sqrt(d_in)

    runs = [
        run_single_sgld_trial(
            seed=base_seed + 1 + r,
            w_true=w_true,
            n_train=n_train,
            n_test=n_test,
            batch_size=batch_size,
            d_in=d_in,
            d_hidden=d_hidden,
            d_out=d_out,
            lr=lr,
            n_steps=n_steps,
            temperature=temperature,
            weight_decay=weight_decay,
        )
        for r in range(n_runs)
    ]

    n_params = int(runs[0]["n_params"])
    mean_train = sum(float(r["train_loss"]) for r in runs) / n_runs
    mean_test = sum(float(r["test_loss"]) for r in runs) / n_runs
    expected_gap = abs(sum(float(r["signed_gap"]) for r in runs) / n_runs)
    mean_weight_norm = sum(float(r["weight_norm"]) for r in runs) / n_runs

    # Estimate E[||g_t||_2^2] per step BEFORE applying concave log(1 + .),
    # matching Pensia, Jog, & Loh (2018) Theorem 1 exactly.
    mean_sq_grad_per_step = [
        sum(float(r["sq_grad_per_step"][t]) for r in runs) / n_runs
        for t in range(n_steps)
    ]
    log_mi = sum(
        0.5 * n_params * math.log1p((lr * g2) / (2.0 * n_params * temperature))
        for g2 in mean_sq_grad_per_step
    )
    linear_mi = (lr / (4.0 * temperature)) * sum(mean_sq_grad_per_step)

    # Xu & Raginsky (2017): |E[R(W) - R_hat_S(W)]| <= sqrt(2 * sigma_sub^2 * I(W; S) / n)
    bound_linear = math.sqrt((2.0 * (sigma_sub**2) * linear_mi) / n_train)
    bound_log = math.sqrt((2.0 * (sigma_sub**2) * log_mi) / n_train)

    return {
        "n_runs": float(n_runs),
        "sigma_sub": sigma_sub,
        "mean_train_loss": mean_train,
        "mean_test_loss": mean_test,
        "expected_gap": expected_gap,
        "mean_linear_mi": linear_mi,
        "mean_log_mi": log_mi,
        "bound_linear": bound_linear,
        "bound_log": bound_log,
        "mean_weight_norm": mean_weight_norm,
    }


# Backwards-compatible alias
run_simulation = run_bounded_sgld_experiment


def main() -> None:
    print("=== 1. Original Baseline (Unbounded MSE / Full-Batch ULA, Single Run) ===")
    base = run_original_unbounded_baseline()
    print(f"Train Loss               : {base['train_loss']:.4f}")
    print(f"Test Loss (std={base['test_loss_std']:.2f})  : {base['test_loss']:.4f}")
    print(f"Single-Run Gap           : {base['empirical_gap']:.4f}")
    print(f"Naive 1-Subg Bound       : {base['naive_info_bound']:.4f}  [VIOLATED: unbounded MSE is not 1-subgaussian]")
    print(f"Final ||W||_2            : {base['weight_norm']:.4f}")

    print("\n=== 2. Revised Experiment (Bounded Geman-McClure Minibatch SGLD, Fixed P) ===")
    stats = run_bounded_sgld_experiment()
    print(f"Runs Averaged            : {int(stats['n_runs'])} (fixed P)")
    print(f"Loss Subgaussianity      : sigma_sub = {stats['sigma_sub']:.2f} (loss in [0, 1))")
    print(f"Mean Train Loss          : {stats['mean_train_loss']:.4f}")
    print(f"Mean Test Loss           : {stats['mean_test_loss']:.4f}")
    print(f"Empirical Expected Gap   : {stats['expected_gap']:.4f}")
    print(f"MI Bound (log-form)      : {stats['mean_log_mi']:.4f} nats -> Gen Bound: {stats['bound_log']:.4f}")
    print(f"MI Bound (linear-form)   : {stats['mean_linear_mi']:.4f} nats -> Gen Bound: {stats['bound_linear']:.4f}")
    print(f"Mean Final ||W||_2       : {stats['mean_weight_norm']:.4f}")


if __name__ == "__main__":
    main()
