"""Information-theoretic generalization bounds for minibatch SGLD.

Trains a 2-layer ReLU MLP using minibatch Stochastic Gradient Langevin Dynamics
(SGLD) with an L2 confining prior and a smooth bounded regression loss
l(r) = r^2 / (1 + r^2) in [0, 1). Because l in [0, 1], Hoeffding's lemma
guarantees that the per-sample loss is strictly sigma_sub = 0.5 subgaussian
under any parameter vector W, satisfying the hypothesis of the Xu & Raginsky
(2017) and Pensia, Jog, & Loh (2018) mutual-information generalization bounds.

Averaging over multiple independent dataset/trajectory draws estimates both:
  - |E[R(W_T) - R_hat_S(W_T)]|  (expected generalization gap)
  - Pensia et al. (2018) trajectory mutual-information upper bound.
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


def run_single_sgld_trial(
    seed: int = 42,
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
    """Run one minibatch SGLD training trajectory and record loss and MI quantities."""
    if not (1 <= batch_size <= n_train):
        raise ValueError("batch_size must satisfy 1 <= batch_size <= n_train.")
    if lr <= 0.0 or temperature <= 0.0 or n_steps < 1:
        raise ValueError("lr, temperature must be positive and n_steps >= 1.")

    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    # Learnable noisy linear-plus-nonlinear regression target
    w_true = torch.randn(d_in, d_out, generator=gen) / math.sqrt(d_in)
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

    accumulated_sq_grad = 0.0
    log_mi_sum = 0.0

    for _ in range(n_steps):
        idx = torch.randint(0, n_train, (batch_size,), generator=gen)
        X_batch, y_batch = X_train[idx], y_train[idx]

        model.zero_grad()
        loss = bounded_regression_loss(model(X_batch), y_batch)
        loss.backward()

        with torch.no_grad():
            # Include data-dependent minibatch gradient norm for Pensia et al. bound;
            # L2 weight decay is a data-independent prior drift.
            data_grad_norm_sq = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    data_grad_norm_sq += float(p.grad.pow(2).sum().item())
                    total_grad = p.grad + weight_decay * p
                    noise = torch.randn(p.shape, generator=gen, dtype=p.dtype)
                    p.sub_(total_grad, alpha=lr)
                    p.add_(noise, alpha=noise_std)

            accumulated_sq_grad += data_grad_norm_sq
            # Pensia et al. (2018) Thm 1 per-step term: (d/2) * log(1 + eta * ||g_t||^2 / (2 * d * tau))
            log_mi_sum += 0.5 * n_params * math.log1p(
                (lr * data_grad_norm_sq) / (2.0 * n_params * temperature)
            )

    with torch.no_grad():
        train_loss = float(bounded_regression_loss(model(X_train), y_train).item())
        test_loss = float(bounded_regression_loss(model(X_test), y_test).item())
        weight_norm = math.sqrt(
            sum(float(p.pow(2).sum().item()) for p in model.parameters())
        )

    linear_mi = (lr / (4.0 * temperature)) * accumulated_sq_grad
    return {
        "train_loss": train_loss,
        "test_loss": test_loss,
        "signed_gap": test_loss - train_loss,
        "linear_mi": linear_mi,
        "log_mi": log_mi_sum,
        "weight_norm": weight_norm,
    }


def run_simulation(
    n_runs: int = 20,
    base_seed: int = 42,
    n_train: int = 100,
    n_test: int = 2000,
    batch_size: int = 20,
    lr: float = 0.01,
    n_steps: int = 150,
    temperature: float = 0.01,
    weight_decay: float = 0.1,
) -> dict[str, float]:
    """Estimate expected generalization gap and Pensia-Xu-Raginsky MI bounds over n_runs."""
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1.")

    sigma_sub = 0.5  # Exact Hoeffding subgaussian parameter for loss in [0, 1)
    runs = [
        run_single_sgld_trial(
            seed=base_seed + r,
            n_train=n_train,
            n_test=n_test,
            batch_size=batch_size,
            lr=lr,
            n_steps=n_steps,
            temperature=temperature,
            weight_decay=weight_decay,
        )
        for r in range(n_runs)
    ]

    mean_train = sum(r["train_loss"] for r in runs) / n_runs
    mean_test = sum(r["test_loss"] for r in runs) / n_runs
    expected_gap = abs(sum(r["signed_gap"] for r in runs) / n_runs)
    mean_linear_mi = sum(r["linear_mi"] for r in runs) / n_runs
    mean_log_mi = sum(r["log_mi"] for r in runs) / n_runs
    mean_weight_norm = sum(r["weight_norm"] for r in runs) / n_runs

    # Xu & Raginsky (2017): |E[R(W) - R_hat_S(W)]| <= sqrt(2 * sigma_sub^2 * I(W; S) / n)
    bound_linear = math.sqrt((2.0 * (sigma_sub**2) * mean_linear_mi) / n_train)
    bound_log = math.sqrt((2.0 * (sigma_sub**2) * mean_log_mi) / n_train)

    return {
        "n_runs": float(n_runs),
        "sigma_sub": sigma_sub,
        "mean_train_loss": mean_train,
        "mean_test_loss": mean_test,
        "expected_gap": expected_gap,
        "mean_linear_mi": mean_linear_mi,
        "mean_log_mi": mean_log_mi,
        "bound_linear": bound_linear,
        "bound_log": bound_log,
        "mean_weight_norm": mean_weight_norm,
    }


def main() -> None:
    stats = run_simulation()
    print(f"Runs Averaged            : {int(stats['n_runs'])}")
    print(f"Loss Subgaussianity      : sigma_sub = {stats['sigma_sub']:.2f} (loss in [0, 1))")
    print(f"Mean Train Loss          : {stats['mean_train_loss']:.4f}")
    print(f"Mean Test Loss           : {stats['mean_test_loss']:.4f}")
    print(f"Empirical Expected Gap   : {stats['expected_gap']:.4f}")
    print(f"MI Bound (log-form)      : {stats['mean_log_mi']:.4f} nats -> Gen Bound: {stats['bound_log']:.4f}")
    print(f"MI Bound (linear-form)   : {stats['mean_linear_mi']:.4f} nats -> Gen Bound: {stats['bound_linear']:.4f}")
    print(f"Mean Final ||W||_2       : {stats['mean_weight_norm']:.4f}")


if __name__ == "__main__":
    main()
