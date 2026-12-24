"""Pure Python / NumPy reference implementation of Lee-Carter (1992) + BDV (2002)
Poisson Bilinear MLE + Random-Walk-with-Drift Stochastic Longevity & Life-Annuity Fan.

Implements the exact mathematical specification shared with dist/leecarter_arm64
and c_baseline/leecarter_c{,_simd}, including identical SplitMix64 PRNG + Box-Muller
ordering so outputs match bit-for-bit up to IEEE-754 rounding.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from src.wire import FullOutput


def _life_expectancy_from_mx(mx: np.ndarray, x_ann: int) -> tuple[float, float]:
    """Period e_0 and e_{x_ann} from central death rates m_x (ages 0..A-1, open tail A-1).

    Uses constant force of mortality p_x = exp(-m_x), separation factor a_0 = 0.1 and
    a_x = 0.5 for x >= 1, and exact open-interval tail T_{A-1} = l_{A-1} / m_{A-1}.
    """
    A = len(mx)
    p = np.exp(-mx)
    l_surv = 1.0
    T0 = 0.0
    T_ann = 0.0
    l_ann = 1.0
    for x in range(A - 1):
        if x == x_ann:
            l_ann = l_surv
        a_sep = 0.1 if x == 0 else 0.5
        l_next = l_surv * p[x]
        Lx = l_surv * a_sep + l_next * (1.0 - a_sep)
        T0 += Lx
        if x >= x_ann:
            T_ann += Lx
        l_surv = l_next
    # Open terminal age A-1
    L_last = l_surv / mx[A - 1]
    T0 += L_last
    T_ann += L_last
    return float(T0), float(T_ann / l_ann)


def _static_annuity_from_mx(mx: np.ndarray, x_ann: int, discount_rate: float) -> float:
    """Static immediate life annuity a_{x_ann} using base-year mortality (no improvement)."""
    A = len(mx)
    v = 1.0 / (1.0 + discount_rate)
    S = 1.0
    vk = 1.0
    ann = 0.0
    for x in range(x_ann, A - 1):
        S *= math.exp(-float(mx[x]))
        vk *= v
        ann += vk * S
    # Exact geometric open-age tail at A-1
    p_tail = math.exp(-float(mx[A - 1]))
    vp = v * p_tail
    ann += S * (vk * vp) / (1.0 - vp)
    return float(ann)


def _poisson_deviance(D: np.ndarray, E: np.ndarray, a: np.ndarray, b: np.ndarray, k: np.ndarray) -> float:
    D_hat = E * np.exp(a[:, None] + b[:, None] * k[None, :])
    return float(2.0 * np.sum(D * np.log(D / D_hat) - (D - D_hat)))


def solvency2_art138_shock_annuity(
    mx: np.ndarray,
    x_ann: int,
    discount_rate: float,
    shock_factor: float = 0.80,
) -> dict[str, float]:
    """Deterministic EIOPA Solvency II Article 138 longevity stress comparator.

    Applies a permanent 20% reduction to annual mortality probabilities q_x = 1 - exp(-m_x),
    yielding shocked survival probabilities p_x' = 1 - shock_factor * (1 - exp(-m_x)),
    and compares the resulting static immediate annuity a_{x_ann} against base a_{x_ann}.
    """
    A = len(mx)
    v = 1.0 / (1.0 + discount_rate)
    base_a = _static_annuity_from_mx(mx, x_ann, discount_rate)

    S = 1.0
    vk = 1.0
    ann_shock = 0.0
    for x in range(x_ann, A - 1):
        p_base = math.exp(-float(mx[x]))
        q_base = 1.0 - p_base
        p_shock = 1.0 - shock_factor * q_base
        S *= p_shock
        vk *= v
        ann_shock += vk * S
    p_tail_base = math.exp(-float(mx[A - 1]))
    p_tail_shock = 1.0 - shock_factor * (1.0 - p_tail_base)
    vp = v * p_tail_shock
    ann_shock += S * (vk * vp) / (1.0 - vp)
    delta_abs = ann_shock - base_a
    delta_pct = 100.0 * delta_abs / base_a
    return {
        "base_a65_static": float(base_a),
        "shocked_a65_art138_minus20pct_q": float(ann_shock),
        "delta_abs": float(delta_abs),
        "delta_pct": float(delta_pct),
    }


def _splitmix64_mix(z: np.ndarray) -> np.ndarray:
    """Bijective SplitMix64 (Stafford Mix13) finalizer on uint64 array."""
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _splitmix64_block(state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized SplitMix64 step on uint64 state array (returns next_state, u in (0, 1))."""
    s = (state + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = _splitmix64_mix(s)
    # Map top 53 bits to (0, 1) strictly open away from 0: ((z >> 11) + 0.5) * 2^-53
    u = ((z >> np.uint64(11)).astype(np.float64) + 0.5) * (2.0**-53)
    return s, u


def _quantile_stats(vals: np.ndarray) -> tuple[float, float, float, float, float]:
    """Return (mean, p05, p50, p95, p995) using exact order-statistic indices."""
    s = np.sort(vals)
    M = len(s)
    i05 = min(M - 1, int(0.05 * (M - 1)))
    i50 = min(M - 1, int(0.50 * (M - 1)))
    i95 = min(M - 1, int(0.95 * (M - 1)))
    i995 = min(M - 1, int(0.995 * (M - 1)))
    return float(np.mean(s)), float(s[i05]), float(s[i50]), float(s[i95]), float(s[i995])


def run_reference(
    D: np.ndarray,
    E: np.ndarray,
    H: int = 40,
    x_ann: int = 65,
    M: int = 100_000,
    n_bdv_iter: int = 80,
    discount_rate: float = 0.0545,
    seed: int = 0x9E3779B97F4A7C15,
) -> FullOutput:
    t0 = time.perf_counter_ns()
    D = np.asarray(D, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    A, T = D.shape

    # --- Stage 1: Lee-Carter (1992) Rank-1 SVD ---
    mx_obs = D / E
    log_m = np.log(mx_obs)
    a_lc = np.mean(log_m, axis=1)
    Z = log_m - a_lc[:, None]
    frob2 = float(np.sum(Z * Z))

    # Deterministic power iteration on G = Z^T Z (matches ARM64 & C exact algorithm)
    G = Z.T @ Z
    v = np.arange(T, dtype=np.float64) - 0.5 * (T - 1)
    nv = float(np.linalg.norm(v))
    v = v / nv if nv > 0.0 else np.ones(T, dtype=np.float64) / math.sqrt(T)
    for _ in range(64):
        w = G @ v
        nw = float(np.linalg.norm(w))
        if nw <= 0.0:
            break
        v = w / nw
    u = Z @ v
    sigma1 = float(np.linalg.norm(u))
    if not (sigma1 > 0.0):
        raise ValueError("Zero-rank mortality panel (sigma1 == 0)")
    u = u / sigma1
    S_b = float(np.sum(u))
    if not (abs(S_b) > 0.0):
        raise ValueError("Degenerate SVD loading sum (S_b == 0)")
    if S_b < 0.0:
        u = -u
        v = -v
        S_b = -S_b
    b_lc = u / S_b
    k_svd = sigma1 * S_b * v
    k_svd = k_svd - float(np.mean(k_svd))
    svd_r2 = (sigma1 * sigma1) / frob2 if frob2 > 0.0 else 1.0

    # --- Stage 2: Lee-Carter (1992) Exact Death-Count Re-estimation ---
    D_tot_t = np.sum(D, axis=0)
    k_lc2 = k_svd.copy()
    for t in range(T):
        kt = float(k_lc2[t])
        et = E[:, t]
        dt_obs = float(D_tot_t[t])
        for _ in range(30):
            dh = et * np.exp(a_lc + b_lc * kt)
            f_val = float(np.sum(dh)) - dt_obs
            if abs(f_val) <= 1e-12 * dt_obs:
                break
            fp_val = float(np.sum(b_lc * dh))
            if abs(fp_val) < 1e-30:
                break
            step = max(-50.0, min(50.0, f_val / fp_val))
            kt -= step
        k_lc2[t] = kt

    k_bar = float(np.mean(k_lc2))
    a_lc2 = a_lc + b_lc * k_bar
    k_lc2 = k_lc2 - k_bar
    b_lc2 = b_lc.copy()

    D_hat_lc2 = E * np.exp(a_lc2[:, None] + b_lc2[:, None] * k_lc2[None, :])
    max_death_match_rel_err = float(np.max(np.abs(np.sum(D_hat_lc2, axis=0) - D_tot_t) / D_tot_t))
    deviance_lc2 = _poisson_deviance(D, E, a_lc2, b_lc2, k_lc2)

    # --- Stage 3: Brouhns-Denuit-Vermunt (2002) Poisson Bilinear MLE ---
    t_bdv0 = time.perf_counter_ns()
    a_bdv = a_lc2.copy()
    b_bdv = b_lc2.copy()
    k_bdv = k_lc2.copy()
    for _ in range(n_bdv_iter):
        # 1) Update a_x
        D_hat = E * np.exp(a_bdv[:, None] + b_bdv[:, None] * k_bdv[None, :])
        num_a = np.sum(D - D_hat, axis=1)
        den_a = np.sum(D_hat, axis=1)
        a_bdv += np.clip(num_a / np.maximum(den_a, 1e-30), -2.0, 2.0)

        # 2) Update k_t + recenter
        D_hat = E * np.exp(a_bdv[:, None] + b_bdv[:, None] * k_bdv[None, :])
        num_k = np.sum(b_bdv[:, None] * (D - D_hat), axis=0)
        den_k = np.sum((b_bdv * b_bdv)[:, None] * D_hat, axis=0)
        k_bdv += np.clip(num_k / np.maximum(den_k, 1e-30), -20.0, 20.0)
        kb = float(np.mean(k_bdv))
        a_bdv += b_bdv * kb
        k_bdv -= kb

        # 3) Update b_x + renormalize sum(b) = 1
        D_hat = E * np.exp(a_bdv[:, None] + b_bdv[:, None] * k_bdv[None, :])
        num_b = np.sum(k_bdv[None, :] * (D - D_hat), axis=1)
        den_b = np.sum((k_bdv * k_bdv)[None, :] * D_hat, axis=1)
        b_bdv += np.clip(num_b / np.maximum(den_b, 1e-30), -0.5, 0.5)
        sb = float(np.sum(b_bdv))
        b_bdv /= sb
        k_bdv *= sb
    t_bdv1 = time.perf_counter_ns()

    deviance_bdv = _poisson_deviance(D, E, a_bdv, b_bdv, k_bdv)

    # --- Base-year observed & fitted life expectancy + static annuity ---
    base_e0_obs, base_e65_obs = _life_expectancy_from_mx(mx_obs[:, T - 1], x_ann)
    mx_fit_base = np.exp(a_bdv + b_bdv * k_bdv[T - 1])
    base_e0_fit, base_e65_fit = _life_expectancy_from_mx(mx_fit_base, x_ann)
    base_a65_static = _static_annuity_from_mx(mx_fit_base, x_ann, discount_rate)

    # --- Stage 4: RWD with Drift Parameter Uncertainty + M-path Monte Carlo ---
    t_mc0 = time.perf_counter_ns()
    dk = np.diff(k_bdv)
    rwd_mu = float((k_bdv[T - 1] - k_bdv[0]) / (T - 1))
    rwd_var = float(np.sum((dk - rwd_mu) ** 2) / (T - 2)) if T > 2 else 0.0
    rwd_sigma = math.sqrt(max(0.0, rwd_var))
    rwd_se_mu = rwd_sigma / math.sqrt(T - 1)

    # Deterministic per-path SplitMix64 seeding via bijective finalizer (zero overlap at seed=0)
    m_idx = np.arange(M, dtype=np.uint64) + np.uint64(1)
    raw_key = (np.uint64(seed) ^ (m_idx * np.uint64(0x9E3779B97F4A7C15))) & np.uint64(0xFFFFFFFFFFFFFFFF)
    states = _splitmix64_mix(raw_key)

    # Draw per-path drift uncertainty z_mu and first shock z_0 via Box-Muller
    states, u1 = _splitmix64_block(states)
    states, u2 = _splitmix64_block(states)
    rad = np.sqrt(-2.0 * np.log(u1))
    ang = (2.0 * math.pi) * u2
    z_mu = rad * np.cos(ang)
    z_spare = rad * np.sin(ang)
    mu_path = rwd_mu + rwd_se_mu * z_mu

    # Simulate kappa paths h = 1..H
    k_paths = np.empty((H, M), dtype=np.float64)
    k_curr = np.full(M, float(k_bdv[T - 1]), dtype=np.float64)
    has_spare = True
    for h in range(H):
        if has_spare:
            eps = z_spare
            has_spare = False
        else:
            states, u1 = _splitmix64_block(states)
            states, u2 = _splitmix64_block(states)
            rad = np.sqrt(-2.0 * np.log(u1))
            ang = (2.0 * math.pi) * u2
            eps = rad * np.cos(ang)
            z_spare = rad * np.sin(ang)
            has_spare = True
        k_curr = k_curr + mu_path + rwd_sigma * eps
        k_paths[h] = k_curr

    k_proj_mean = np.mean(k_paths, axis=1)
    k_proj_std = np.std(k_paths, axis=1, ddof=0)
    k_H = k_paths[H - 1]

    # Cohort remaining e_{x_ann} and immediate life annuity a_{x_ann}
    v_disc = 1.0 / (1.0 + discount_rate)
    S_coh = np.ones(M, dtype=np.float64)
    e65_coh = np.zeros(M, dtype=np.float64)
    a65 = np.zeros(M, dtype=np.float64)
    vk = 1.0
    for k_step in range(A - 1 - x_ann):
        age = x_ann + k_step
        h_idx = min(k_step, H - 1)
        m_c = np.exp(a_bdv[age] + b_bdv[age] * k_paths[h_idx])
        p_c = np.exp(-m_c)
        S_next = S_coh * p_c
        e65_coh += 0.5 * (S_coh + S_next)
        vk *= v_disc
        a65 += vk * S_next
        S_coh = S_next
    # Open terminal age A-1 for cohort
    h_tail = min(A - 1 - x_ann, H - 1)
    m_tail = np.exp(a_bdv[A - 1] + b_bdv[A - 1] * k_paths[h_tail])
    p_tail = np.exp(-m_tail)
    e65_coh += S_coh / m_tail
    vp = v_disc * p_tail
    a65 += S_coh * (vk * vp) / (1.0 - vp)

    # Period life expectancy e_0^{(H)} and e_{x_ann}^{(H)} at horizon year H
    l_p = np.ones(M, dtype=np.float64)
    T0_p = np.zeros(M, dtype=np.float64)
    T65_p = np.zeros(M, dtype=np.float64)
    l65_p = np.ones(M, dtype=np.float64)
    for x in range(A - 1):
        if x == x_ann:
            l65_p = l_p.copy()
        a_sep = 0.1 if x == 0 else 0.5
        m_h = np.exp(a_bdv[x] + b_bdv[x] * k_H)
        p_h = np.exp(-m_h)
        l_next = l_p * p_h
        Lx = l_p * a_sep + l_next * (1.0 - a_sep)
        T0_p += Lx
        if x >= x_ann:
            T65_p += Lx
        l_p = l_next
    m_last = np.exp(a_bdv[A - 1] + b_bdv[A - 1] * k_H)
    L_last = l_p / m_last
    T0_p += L_last
    T65_p += L_last
    e0_H = T0_p
    e65_H = T65_p / l65_p

    e0_stats = _quantile_stats(e0_H)
    e65_stats = _quantile_stats(e65_H)
    coh_stats = _quantile_stats(e65_coh)
    a65_stats = _quantile_stats(a65)
    kH_stats = _quantile_stats(k_H)

    runoff_995_cap_abs = a65_stats[4] - a65_stats[0]
    runoff_995_cap_pct = 100.0 * runoff_995_cap_abs / a65_stats[0]
    t_mc1 = time.perf_counter_ns()
    t1 = time.perf_counter_ns()

    scalars: dict[str, Any] = {
        "svd_sigma1": sigma1,
        "svd_r2": svd_r2,
        "deviance_lc2": deviance_lc2,
        "deviance_bdv": deviance_bdv,
        "rwd_mu": rwd_mu,
        "rwd_sigma": rwd_sigma,
        "rwd_se_mu": rwd_se_mu,
        "base_e0_obs": base_e0_obs,
        "base_e65_obs": base_e65_obs,
        "base_e0_fit": base_e0_fit,
        "base_e65_fit": base_e65_fit,
        "base_a65_static": base_a65_static,
        "e0_H_mean": e0_stats[0],
        "e0_H_p05": e0_stats[1],
        "e0_H_p50": e0_stats[2],
        "e0_H_p95": e0_stats[3],
        "e0_H_p995": e0_stats[4],
        "e65_H_mean": e65_stats[0],
        "e65_H_p05": e65_stats[1],
        "e65_H_p50": e65_stats[2],
        "e65_H_p95": e65_stats[3],
        "e65_H_p995": e65_stats[4],
        "e65_coh_mean": coh_stats[0],
        "e65_coh_p05": coh_stats[1],
        "e65_coh_p50": coh_stats[2],
        "e65_coh_p95": coh_stats[3],
        "e65_coh_p995": coh_stats[4],
        "a65_mean": a65_stats[0],
        "a65_p05": a65_stats[1],
        "a65_p50": a65_stats[2],
        "a65_p95": a65_stats[3],
        "a65_p995": a65_stats[4],
        "runoff_995_cap_abs": runoff_995_cap_abs,
        "runoff_995_cap_pct": runoff_995_cap_pct,
        "kappa_H_mean": kH_stats[0],
        "kappa_H_p05": kH_stats[1],
        "kappa_H_p50": kH_stats[2],
        "kappa_H_p95": kH_stats[3],
        "kappa_H_p995": kH_stats[4],
        "max_death_match_rel_err": max_death_match_rel_err,
    }

    return FullOutput(
        A=A,
        T=T,
        H=H,
        M=M,
        ticks_total=t1 - t0,
        cntfrq=1_000_000_000,
        ticks_bdv=t_bdv1 - t_bdv0,
        ticks_mc=t_mc1 - t_mc0,
        scalars=scalars,
        a_lc2=a_lc2,
        b_lc2=b_lc2,
        k_svd=k_svd,
        k_lc2=k_lc2,
        a_bdv=a_bdv,
        b_bdv=b_bdv,
        k_bdv=k_bdv,
        k_proj_mean=k_proj_mean,
        k_proj_std=k_proj_std,
    )
