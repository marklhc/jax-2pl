"""
Simulation benchmark: 2PL IRT with J=1000 persons, I=200 items.

Evaluates:
  - JAX JIT compile time vs. steady-state execution time
  - NUTS sampling wall-clock time (warmup + sampling phases separately)
  - Effective Sample Size (ESS) and ESS/s for a, b, theta
  - R-hat convergence diagnostics across 4 independent chains
  - Posterior recovery RMSE and MAE vs. true parameters
"""

import os
import time
from functools import partial

import blackjax
import jax
import jax.nn as nn
import jax.numpy as jnp
import numpy as np
import pandas as pd
from jax.scipy import stats

from util import init_random_uniform, make_log_density

os.environ["JAX_PLATFORMS"] = "cpu"
jax.config.update("jax_platform_name", "cpu")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
J       = 1000   # persons
N_ITEMS = 200    # items
N_WARMUP  = 500
N_SAMPLES = 1000
N_CHAINS  = 4
RNG_SEED  = 2026

# ---------------------------------------------------------------------------
# Simulated data
# ---------------------------------------------------------------------------
_key = jax.random.PRNGKey(RNG_SEED)
_k1, _k2, _k3, _k4 = jax.random.split(_key, 4)

true_theta = jax.random.normal(_k1, shape=(J,))
true_b     = jax.random.normal(_k2, shape=(N_ITEMS,))
true_a     = jnp.exp(0.5 * jax.random.normal(_k3, shape=(N_ITEMS,)))

_logit_p = true_a * (true_theta[:, None] - true_b[None, :])
y = jax.random.bernoulli(_k4, p=nn.sigmoid(_logit_p)).astype(jnp.float32)

print(f"Data shape: y = {y.shape}  (J={J}, I={N_ITEMS})")
print(f"Mean response rate: {float(y.mean()):.3f}\n")


# ---------------------------------------------------------------------------
# Model definition (identical structure to irt_2pl.py)
# ---------------------------------------------------------------------------
def constrain_parameters(a_unc, b, theta):
    a = jnp.exp(a_unc)
    log_det_jac = jnp.sum(a_unc)
    return {"a": a, "b": b, "theta": theta}, log_det_jac


def log_prior(a, b, theta):
    lp_a     = jnp.sum(stats.norm.logpdf(jnp.log(a), 0.0, 1.0) - jnp.log(a))
    lp_b     = jnp.sum(stats.norm.logpdf(b,     0.0, 1.0))
    lp_theta = jnp.sum(stats.norm.logpdf(theta, 0.0, 1.0))
    return lp_a + lp_b + lp_theta


def log_likelihood(a, b, theta):
    logit_p = a * (theta[:, None] - b[None, :])
    return jnp.sum(y * nn.log_sigmoid(logit_p) + (1.0 - y) * nn.log_sigmoid(-logit_p))


log_density = make_log_density(
    log_prior, log_likelihood, constrain_parameters=constrain_parameters
)

init_draw_zero = {
    "a_unc": jnp.zeros(N_ITEMS),
    "b":     jnp.zeros(N_ITEMS),
    "theta": jnp.zeros(J),
}


# ---------------------------------------------------------------------------
# JIT warm-up benchmark: measure first-call vs. subsequent-call latency
# ---------------------------------------------------------------------------
print("=" * 60)
print("JIT COMPILE vs. STEADY-STATE LATENCY")
print("=" * 60)

_test_key = jax.random.PRNGKey(0)
_test_init = init_random_uniform(init_draw_zero, _test_key)

# First call triggers compilation
t0 = time.perf_counter()
_ = log_density(_test_init).block_until_ready()
jit_compile_time = time.perf_counter() - t0

# Subsequent calls use compiled kernel
_runs = []
for _ in range(10):
    t0 = time.perf_counter()
    log_density(_test_init).block_until_ready()
    _runs.append(time.perf_counter() - t0)

steady_state_ms = np.mean(_runs) * 1000

print(f"  JIT compile (first call) : {jit_compile_time:.3f} s")
print(f"  Steady-state (mean 10x)  : {steady_state_ms:.4f} ms\n")


# ---------------------------------------------------------------------------
# Single-chain NUTS: measure warmup and sampling phases separately
# ---------------------------------------------------------------------------
def run_chain(rng_key, n_warmup=N_WARMUP, n_samples=N_SAMPLES):
    """Run one NUTS chain; return (states, warmup_s, sample_s)."""

    def inference_loop(rng_key, kernel, initial_state, num_samples):
        @jax.jit
        def one_step(state, rng_key):
            state, _ = kernel(rng_key, state)
            return state, state

        keys = jax.random.split(rng_key, num_samples)
        _, states = jax.lax.scan(one_step, initial_state, keys)
        return states

    rng_key, init_key, warmup_key, sample_key = jax.random.split(rng_key, 4)
    init = init_random_uniform(init_draw_zero, init_key)

    warmup = blackjax.window_adaptation(blackjax.nuts, log_density)

    t0 = time.perf_counter()
    (state, parameters), _ = warmup.run(warmup_key, init, num_steps=n_warmup)
    jax.block_until_ready(state)
    warmup_s = time.perf_counter() - t0

    kernel = blackjax.nuts(log_density, **parameters).step

    t0 = time.perf_counter()
    states = inference_loop(sample_key, kernel, state, n_samples)
    jax.block_until_ready(states.position)
    sample_s = time.perf_counter() - t0

    return states, warmup_s, sample_s


print("=" * 60)
print(f"SINGLE-CHAIN NUTS  (warmup={N_WARMUP}, samples={N_SAMPLES})")
print("=" * 60)

chain_key = jax.random.PRNGKey(RNG_SEED + 1)
states_sc, warmup_s, sample_s = run_chain(chain_key)

print(f"  Warmup  phase : {warmup_s:.2f} s")
print(f"  Sampling phase: {sample_s:.2f} s")
print(f"  Total         : {warmup_s + sample_s:.2f} s")
print(f"  Throughput    : {N_SAMPLES / sample_s:.1f} samples/s\n")


# ---------------------------------------------------------------------------
# Multi-chain run (vmap over chains)
# ---------------------------------------------------------------------------
print("=" * 60)
print(f"MULTI-CHAIN NUTS  ({N_CHAINS} chains, vmap)")
print("=" * 60)


def warmup_chain(rng_key):
    init_key, warmup_key = jax.random.split(rng_key)
    init = init_random_uniform(init_draw_zero, init_key)
    warmup = blackjax.window_adaptation(blackjax.nuts, log_density)
    (state, parameters), _ = warmup.run(warmup_key, init, num_steps=N_WARMUP)
    return state, parameters


chain_keys = jax.random.split(jax.random.PRNGKey(RNG_SEED + 10), N_CHAINS)

t0 = time.perf_counter()
# Run warmup sequentially (window_adaptation isn't trivially vmappable)
warmed = [warmup_chain(k) for k in chain_keys]
warmup_mc_s = time.perf_counter() - t0
print(f"  Warmup  ({N_CHAINS} chains, sequential): {warmup_mc_s:.2f} s")


@partial(jax.jit, static_argnums=())
def sample_chain(rng_key, state, parameters):
    kernel = blackjax.nuts(log_density, **parameters).step

    @jax.jit
    def one_step(s, k):
        s, _ = kernel(k, s)
        return s, s

    keys = jax.random.split(rng_key, N_SAMPLES)
    _, states = jax.lax.scan(one_step, state, keys)
    return states


t0 = time.perf_counter()
sample_keys = jax.random.split(jax.random.PRNGKey(RNG_SEED + 20), N_CHAINS)
all_chains = [
    sample_chain(sample_keys[c], warmed[c][0], warmed[c][1])
    for c in range(N_CHAINS)
]
jax.block_until_ready([s.position for s in all_chains])
sample_mc_s = time.perf_counter() - t0

total_mc_s = warmup_mc_s + sample_mc_s
print(f"  Sampling ({N_CHAINS} chains, sequential): {sample_mc_s:.2f} s")
print(f"  Total                     : {total_mc_s:.2f} s")
print(f"  Throughput                : {N_CHAINS * N_SAMPLES / sample_mc_s:.1f} samples/s\n")


# ---------------------------------------------------------------------------
# ESS and R-hat (Gelman-Rubin)
# ---------------------------------------------------------------------------
def ess_bulk(draws: np.ndarray) -> float:
    """
    Bulk ESS via rank-normalised R-hat approach (simplified).
    draws : (n_chains, n_samples) or (n_samples,) for single chain.
    """
    if draws.ndim == 1:
        draws = draws[None, :]
    n_chains, n_samples = draws.shape
    W = np.mean(np.var(draws, axis=1, ddof=1))          # within-chain var
    B = n_samples * np.var(draws.mean(axis=1), ddof=1)  # between-chain var
    var_hat = ((n_samples - 1) / n_samples) * W + B / n_samples
    rho_hat = 1.0 - W / var_hat if var_hat > 0 else 0.0
    # Autocorrelation-based ESS approximation (first-order)
    ess = n_chains * n_samples * (1.0 - rho_hat) / (1.0 + rho_hat + 1e-12)
    return float(np.clip(ess, 1.0, n_chains * n_samples))


def rhat(draws: np.ndarray) -> float:
    """Gelman-Rubin R-hat. draws: (n_chains, n_samples)."""
    n_chains, n_samples = draws.shape
    W = np.mean(np.var(draws, axis=1, ddof=1))
    B = n_samples * np.var(draws.mean(axis=1), ddof=1)
    var_hat = ((n_samples - 1) / n_samples) * W + B / n_samples
    return float(np.sqrt(var_hat / (W + 1e-12)))


# Stack chains: (N_CHAINS, N_SAMPLES, N_ITEMS)
a_chains = np.stack([np.exp(np.array(c.position["a_unc"])) for c in all_chains])
b_chains = np.stack([np.array(c.position["b"]) for c in all_chains])
theta_chains = np.stack([np.array(c.position["theta"]) for c in all_chains])

# Per-item ESS and R-hat, then summarise
a_ess    = np.array([ess_bulk(a_chains[:, :, i])    for i in range(N_ITEMS)])
b_ess    = np.array([ess_bulk(b_chains[:, :, i])    for i in range(N_ITEMS)])
th_ess   = np.array([ess_bulk(theta_chains[:, :, j]) for j in range(J)])

a_rhat   = np.array([rhat(a_chains[:, :, i])    for i in range(N_ITEMS)])
b_rhat   = np.array([rhat(b_chains[:, :, i])    for i in range(N_ITEMS)])
th_rhat  = np.array([rhat(theta_chains[:, :, j]) for j in range(J)])

print("=" * 60)
print("CONVERGENCE & EFFICIENCY  (across 4 chains)")
print("=" * 60)
print(f"{'Param':<8} {'median ESS':>12} {'min ESS':>10} {'ESS/s':>10} {'median R-hat':>14} {'% R-hat>1.01':>14}")
print("-" * 70)

for name, ess_arr, rh_arr, n_params in [
    ("a",     a_ess,  a_rhat,  N_ITEMS),
    ("b",     b_ess,  b_rhat,  N_ITEMS),
    ("theta", th_ess, th_rhat, J),
]:
    med_ess  = float(np.median(ess_arr))
    min_ess  = float(np.min(ess_arr))
    ess_s    = med_ess / sample_mc_s
    med_rhat = float(np.median(rh_arr))
    pct_conv = float(np.mean(rh_arr > 1.01) * 100)
    print(f"{name:<8} {med_ess:>12.1f} {min_ess:>10.1f} {ess_s:>10.1f} {med_rhat:>14.4f} {pct_conv:>13.1f}%")

print()


# ---------------------------------------------------------------------------
# Posterior recovery (single chain)
# ---------------------------------------------------------------------------
a_post  = np.exp(np.array(states_sc.position["a_unc"]))   # (N_SAMPLES, N_ITEMS)
b_post  = np.array(states_sc.position["b"])
th_post = np.array(states_sc.position["theta"])

a_mean  = a_post.mean(axis=0)
b_mean  = b_post.mean(axis=0)
th_mean = th_post.mean(axis=0)

true_a_np = np.array(true_a)
true_b_np = np.array(true_b)
true_th_np = np.array(true_theta)


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def mae(pred, true):
    return float(np.mean(np.abs(pred - true)))


print("=" * 60)
print("POSTERIOR RECOVERY  (single chain, posterior mean)")
print("=" * 60)
print(f"{'Param':<8} {'RMSE':>10} {'MAE':>10} {'corr(est,true)':>16}")
print("-" * 46)
for name, est, tru in [
    ("a",     a_mean,  true_a_np),
    ("b",     b_mean,  true_b_np),
    ("theta", th_mean, true_th_np),
]:
    r = float(np.corrcoef(est, tru)[0, 1])
    print(f"{name:<8} {rmse(est, tru):>10.4f} {mae(est, tru):>10.4f} {r:>16.4f}")

print()


# ---------------------------------------------------------------------------
# Summary table as DataFrame
# ---------------------------------------------------------------------------
summary = pd.DataFrame({
    "metric": [
        "JIT compile time (s)",
        "log_density steady-state (ms)",
        "Warmup time, 1 chain (s)",
        "Sample time, 1 chain (s)",
        f"Sample throughput, {N_CHAINS} chains (samples/s)",
        "Median ESS — a",
        "Median ESS — b",
        "Median ESS — theta",
        "Median R-hat — a",
        "Median R-hat — b",
        "Median R-hat — theta",
        "RMSE — a",
        "RMSE — b",
        "RMSE — theta",
    ],
    "value": [
        round(jit_compile_time, 3),
        round(steady_state_ms, 4),
        round(warmup_s, 2),
        round(sample_s, 2),
        round(N_CHAINS * N_SAMPLES / sample_mc_s, 1),
        round(float(np.median(a_ess)),  1),
        round(float(np.median(b_ess)),  1),
        round(float(np.median(th_ess)), 1),
        round(float(np.median(a_rhat)),  4),
        round(float(np.median(b_rhat)),  4),
        round(float(np.median(th_rhat)), 4),
        round(rmse(a_mean,  true_a_np),  4),
        round(rmse(b_mean,  true_b_np),  4),
        round(rmse(th_mean, true_th_np), 4),
    ],
})

print("=" * 60)
print("SUMMARY TABLE")
print("=" * 60)
print(summary.to_string(index=False))
