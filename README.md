# Statistical Learning & Neural Coding Simulations

Self-contained Python simulations examining three foundational theoretical limits in mathematical statistics, computational neuroscience, and statistical learning theory:

1. **Poisson neural population decoding and the Cramér–Rao lower bound (`poisson_mle.py`)**
2. **Post-selection inference with HSIC-Lasso via data splitting (`hsic_lasso_psi.py`)**
3. **Information-theoretic generalization bounds for minibatch SGLD (`SGLD.py`)**

These scripts are exploratory numerical experiments designed to connect finite-sample statistical theory directly to concrete implementations, explicitly verifying the hypotheses under which each bound or test holds.

---

## Installation & Usage

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
# Or editable install with dev tools:
pip install -e ".[dev]"
```

Run each simulation independently:

```bash
python poisson_mle.py
python hsic_lasso_psi.py
python SGLD.py
```

Run the automated verification test suite:

```bash
pytest -v
```

---

## 1. Neural Population Decoding & the Cramér–Rao Bound (`poisson_mle.py`)

### Problem & Mathematical Formulation
An independent population of $N = 60$ Poisson-spiking neurons with Gaussian tuning curves $f_i(s) = r_{\max}\exp\!\big(-\frac{(s - s_i^{\text{pref}})^2}{2\sigma^2}\big)$ spans preferred stimuli $s_i^{\text{pref}} \in [-3, 3]$ ($\sigma = 1.0$, $r_{\max} = 20.0$). Given spike counts $k_i \mid s \stackrel{\text{ind}}{\sim} \mathrm{Poisson}(f_i(s))$ at $s_{\text{true}} = 0.0$ ($\approx 491.85$ expected spikes/trial), the negative log-likelihood up to an additive constant is:

$$\mathrm{NLL}(s; \mathbf{k}) = \sum_{i=1}^N \left[ f_i(s) - k_i \log f_i(s) \right], \qquad \log f_i(s) = \log r_{\max} - \frac{(s - s_i^{\text{pref}})^2}{2\sigma^2}.$$

For independent Poisson neurons, the exact population Fisher information and Cramér–Rao lower bound (CRLB) for any unbiased estimator $\hat{s}$ are:

$$I(s) = \sum_{i=1}^N \frac{\big(f_i'(s)\big)^2}{f_i(s)} = \sum_{i=1}^N f_i(s)\left(\frac{s - s_i^{\text{pref}}}{\sigma^2}\right)^2, \qquad \mathrm{Var}(\hat{s}) \ge I(s)^{-1}.$$

Because $s_i^{\text{pref}}$ lies on a finite interval $[-3, 3]$, $\sum_i f_i'(s) \neq 0$ away from $0$, so the exact MLE is solved numerically via bounded 1D optimization (`scipy.optimize.minimize_scalar`) and compared against the translation-invariant center-of-mass approximation $\hat{s}_{\text{CoM}} = \sum_i k_i s_i^{\text{pref}} / \sum_i k_i$.

### Verified Results ($M = 1000$ trials, `seed = 42`)

| Quantity | Value |
|---|---|
| Expected spikes per trial | `491.85` |
| Analytical Fisher Information $I(0)$ | `480.4513` |
| Cramér–Rao Lower Bound $I(0)^{-1}$ | `0.002081` |
| Empirical MLE Variance (`ddof=1`) | `0.002059` |
| Empirical MLE Bias | `-0.000773` |
| Ratio $\widehat{\mathrm{Var}}(\hat{s}_{\text{MLE}}) / \mathrm{CRLB}$ | `0.9894` (sampling $\mathrm{SE} \approx \sqrt{2/M} = 0.045$) |
| Center-of-Mass Variance (`ddof=1`) | `0.001964` ($\max |\hat{s}_{\text{MLE}} - \hat{s}_{\text{CoM}}| = 0.00330$) |

### Limitations
- High spike count ($\sim 492$ spikes/trial) puts the decoder squarely in the asymptotic regime where MLE approaches the CRLB; at low firing rates, finite-sample non-Gaussianity and bias cause MLE variance to deviate from $I(s)^{-1}$.
- Independent Poisson firing ignores noise correlations, which can either limit or enhance population coding depending on correlation structure.

---

## 2. Post-Selection Inference with HSIC-Lasso (`hsic_lasso_psi.py`)

### Problem & Mathematical Formulation
When features are selected using a dataset and then tested for statistical significance on the **same** dataset ("double dipping"), conditioning on the selection event breaks the null distribution and inflates the Type I error rate.

Given features $X \in \mathbb{R}^{n \times p}$ and target $y \in \mathbb{R}^n$, we form median-bandwidth RBF Gram matrices $K^{(j)}$ and $L$, double-center them ($\bar{K}^{(j)} = H K^{(j)} H$ in $O(n^2)$ time), and Frobenius-normalize each centered Gram matrix (Yamada et al., 2014). HSIC-Lasso solves:

$$\min_{\beta \in \mathbb{R}_+^p} \frac{1}{2 n^2} \left\| \bar{L} - \sum_{j=1}^p \beta_j \bar{K}^{(j)} \right\|_F^2 + \alpha \|\beta\|_1.$$

We compare two inference regimes under the **global null** $H_0$ (pure independent standard normal noise, $n = 60$, $p = 20$, $100$ trials, $B = 199$ permutations, exact nominal level $\alpha = 0.050$ using $p \le \alpha$):
- **Method A (Naive):** Select with HSIC-Lasso on all $n$ samples, then run HSIC permutation tests on the same $n$ samples.
- **Method B (50/50 Data Splitting):** Select on the first $n/2 = 30$ samples ($D_1$) and test selected features on the independent holdout $n/2 = 30$ samples ($D_2$). Exploiting $H (P L P^\top) H = P (H L H) P^\top$, permutations index the pre-centered Gram matrix $\bar{L}$ directly in $O(n^2)$ time.

### Verified Results (`n_trials = 100`, `n_samples = 60`, `p_features = 20`, `seed = 42`)

| Method | Selected Features (across 100 trials) | Empirical Type I Error Rate ($\alpha = 0.050$) |
|---|---|---|
| Naive (select & test on same data) | `115` | `0.757` (severely inflated) |
| 50/50 Data Splitting (select on $D_1$, test on $D_2$) | `275` | `0.044` (controlled near `0.050`) |

### Methodological Scope & Limitations
- Method B implements **sample-splitting post-selection inference** (Cox, 1975; Wasserman & Roeder, 2009), which achieves exact finite-sample Type I error control at the cost of halving the sample size (and therefore reducing statistical power under $H_1$).
- It does **not** implement conditional polyhedral selective inference without splitting (Lee et al., 2016; Yamada et al., 2018), which retains full-sample power by conditioning analytically on the Lasso selection event.
- Reported rates measure marginal per-selected-feature selective Type I error rather than trial-level family-wise error rate (FWER).

---

## 3. Information-Theoretic Generalization Bounds for SGLD (`SGLD.py`)

### Original Baseline vs. Methodological Revision
`SGLD.py` explicitly preserves **both** experiments side by side rather than silently overwriting the original script:

1. **Original Baseline (`run_original_unbounded_baseline()`):** Runs the initial repository setup verbatim—full-batch Unadjusted Langevin Dynamics (no minibatching, no $L_2$ prior, unbounded MSE loss, $\tau = 1.0$, single run on pure Gaussian noise). Weights diffuse to $\|W_T\|_2 = 25.95$, test loss explodes to `16.6653` (per-sample std `30.12`), and the single-run gap (`3.2890`) **violates** the naive 1-subgaussian trajectory bound (`2.1635`) because unbounded squared errors on Gaussian data have sub-exponential tails rather than 1-subgaussian tails.
2. **Revised Experiment (`run_bounded_sgld_experiment()`):** Implements optimization-oriented minibatch SGLD (Raginsky et al., 2017; Pensia, Jog, & Loh, 2018) minimizing mean minibatch risk on a 2-layer ReLU MLP ($d = 241$ parameters, $n_{\text{train}} = 100$, $n_{\text{test}} = 2000$, batch size $20$, $\eta = 0.01$, $\tau = 0.01$, $L_2$ prior $\lambda = 0.1$):

$$W_{t+1} = W_t - \eta \big(\nabla_W \hat{R}_{B_t}(W_t) + \lambda W_t\big) + \sqrt{2\eta\tau}\,\xi_t, \qquad \xi_t \sim \mathcal{N}(0, I_d).$$

*Methodological distinction:* This optimization-oriented SGLD targets the empirical-risk Gibbs measure (Raginsky et al., 2017; Pensia et al., 2018) and is distinct from Welling & Teh (2011)'s Bayesian posterior-sampling SGLD (which sums minibatch log-likelihood gradients with $N/n$ scaling and uses decaying Robbins–Monro step sizes $\epsilon_t$).

To satisfy the hypotheses of Xu & Raginsky (2017) and Pensia et al. (2018) rigorously, the revised experiment uses the smooth bounded Geman–McClure loss $\ell(r) = \frac{r^2}{1 + r^2} \in [0, 1)$, which is **provably $\sigma_{\text{sub}} = \frac{1}{2}$-subgaussian** for every parameter vector $W$ by Hoeffding's lemma. Since $-\eta\lambda W_t$ is deterministic given $W_t$, only the data-dependent minibatch gradient $g_t = \nabla_W \hat{R}_{B_t}(W_t)$ enters $I(W_{t+1}; S \mid W_t)$:

$$\left|\mathbb{E}_{S, W_T}\!\left[R(W_T) - \hat{R}_S(W_T)\right]\right| \le \sqrt{\frac{2\sigma_{\text{sub}}^2}{n_{\text{train}}}\, I(W_T; S)},$$

$$I(W_T; S) \le \sum_{t=0}^{T-1} \frac{d}{2}\log\!\left(1 + \frac{\eta\,\mathbb{E}[\|g_t\|_2^2]}{2 d \tau}\right) \le \frac{\eta}{4\tau}\sum_{t=0}^{T-1} \mathbb{E}[\|g_t\|_2^2].$$

Because the theorem bounds the *expected* generalization error across draws of $(S, W_T) \sim P^n \otimes P_{W_T \mid S}$ for a **fixed** data-generating distribution $P$, `run_bounded_sgld_experiment()` fixes $P$ once, averages over `n_runs = 20` independent dataset/trajectory draws, and averages $\|g_t\|_2^2$ across runs *before* applying the concave $\log(1 + \cdot)$ in Pensia et al. (2018) Theorem 1.

### Verified Results (`base_seed = 42`)

| Experiment | Train Loss | Test Loss | Empirical Gap | Trajectory MI Bound | Gen. Upper Bound | Final $\|W_T\|_2$ | Theorem Valid? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Original Baseline (unbounded MSE, full-batch ULA, 1 run) | `13.3764` | `16.6653` (std `30.12`) | `3.2890` | `234.03` nats | `2.1635` (naive 1-subg) | `25.95` | **No (violated)** |
| Revised Minibatch SGLD (bounded loss $\in [0,1)$, $\sigma_{\text{sub}}=0.5$, fixed $P$, 20 runs) | `0.2844` | `0.3014` | `0.0169` | `5.3498` / `5.3506` nats | `0.1636` | `3.45` | **Yes (`9.7x` margin)** |

### Limitations
- As expected for trajectory-level mutual-information bounds that sum per-step gradient norms without conditioning on the data-dependent trajectory (unlike Negrea et al., 2019), the bound (`0.1636`) is loose relative to the empirical gap (`0.0169`) by roughly $9.7\times$.
- Replacing the bounded loss with unbounded MSE breaks the subgaussian hypothesis (squared subgaussian errors have sub-exponential tails), in which case naive 1-subgaussian bounds can be violated empirically.

---

## References

- **Cramér, H. (1946)** / **Rao, C. R. (1945).** Information and accuracy attainable in the estimation of statistical parameters. *Bulletin of the Calcutta Mathematical Society*, 37, 81–91.
- **Dayan, P., & Abbott, L. F. (2001).** *Theoretical Neuroscience: Computational and Mathematical Modeling of Neural Systems.* MIT Press.
- **Seung, H. S., & Sompolinsky, H. (1993).** Simple models for reading neuronal population codes. *PNAS*, 90(22), 10749–10753.
- **Gretton, A., Bousquet, O., Smola, A., & Schölkopf, B. (2005).** Measuring statistical dependence with Hilbert-Schmidt norms. *ALT 2005*, 63–77.
- **Yamada, M., Jitkrittum, W., Sigal, L., Xing, E. P., & Sugiyama, M. (2014).** High-dimensional feature selection by feature-wise kernelized Lasso. *Neural Computation*, 26(1), 185–207.
- **Phipson, B., & Smyth, G. K. (2010).** Permutation P-values should never be zero: calculating exact P-values when permutations are randomly drawn. *Statistical Applications in Genetics and Molecular Biology*, 9(1).
- **Wasserman, L., & Roeder, K. (2009).** High-dimensional variable selection. *Annals of Statistics*, 37(5A), 2178–2201.
- **Lee, J. D., Sun, D. L., Sun, Y., & Taylor, J. E. (2016).** Exact post-selection inference, with application to the lasso. *Annals of Statistics*, 44(3), 907–927.
- **Yamada, M., Umezu, Y., Fukumizu, K., & Takeuchi, I. (2018).** Post selection inference with kernels. *AISTATS 2018*, 152–160.
- **Welling, M., & Teh, Y. W. (2011).** Bayesian learning via stochastic gradient Langevin dynamics. *ICML 2011*, 681–688.
- **Xu, A., & Raginsky, M. (2017).** Information-theoretic analysis of generalization capability of learning algorithms. *NeurIPS 2017*.
- **Pensia, A., Jog, V., & Loh, P.-L. (2018).** Generalization error bounds for noisy, iterative algorithms. *ISIT 2018*, 546–550.
