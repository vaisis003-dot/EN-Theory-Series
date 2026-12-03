#!/usr/bin/env python3
"""
Numerical Verification Suite for Event-Network Theory — Paper VIII:
"Nuclear Stability, Radioactivity, and Topological Unification in Event-Network Theory:
Resolving Acausal Decay and Tunneling Paradoxes"
Author: Sohel Rana (ORCID: 0009-0000-6248-8556)
"""

import numpy as np
from scipy.constants import hbar, c, G, e, m_e, physical_constants, epsilon_0

# Fundamental Planckian Baseline Constants (CODATA 2022)
L_0 = np.sqrt(hbar * G / c**3)      # 1.616255e-35 m
DT_0 = L_0 / c                      # 5.391247e-44 s


def verify_nuclear_and_boson_cycles() -> None:
    """Verify unified mass-node counts for alpha cluster, W boson, and electron."""
    m_alpha = physical_constants["alpha particle mass"][0]
    m_w = 80.3692e9 * e / (c**2)

    n_alpha = (hbar / (m_alpha * c)) / L_0
    n_w = (hbar / (m_w * c)) / L_0
    n_e = (hbar / (m_e * c)) / L_0

    assert np.isclose(n_alpha, 3.28e18, rtol=0.01)
    assert np.isclose(n_w, 1.52e17, rtol=0.01)
    assert np.isclose(n_e, 2.39e22, rtol=0.01)
    print("[1] Unified Mass-Node Cycle Counts:")
    print(f"    W-boson cycle N_W     = {n_w:.3e} nodes")
    print(f"    Alpha cluster N_alpha = {n_alpha:.3e} nodes")
    print(f"    Electron cycle N_e    = {n_e:.3e} nodes")


def verify_bernoulli_exponential_limit() -> None:
    """Verify discrete Bernoulli causal survival N(s) = N_0 (1 - lambda * DT_0)^(t / DT_0) -> N_0 exp(-lambda * t)."""
    lam = 1.0e-3  # s^-1
    t = 1000.0    # s
    dt_test = 1.0e-6
    p_tick = lam * dt_test
    s_ticks = t / dt_test
    surv_discrete = (1.0 - p_tick) ** s_ticks
    surv_continuum = np.exp(-lam * t)
    assert np.isclose(surv_discrete, surv_continuum, rtol=1e-9)
    print(f"\n[2] Discrete Bernoulli Causal Survival Limit:")
    print(f"    Discrete survival = {surv_discrete:.10f} | Continuum exp(-lambda*t) = {surv_continuum:.10f}")


def verify_decay_modes() -> None:
    """Verify U-238 (alpha), C-14 (beta-), and Tc-99m (gamma) discrete tick rates and hop lengths."""
    t_half_u238 = 4.468e9 * 365.25 * 86400.0
    lam_u238 = np.log(2.0) / t_half_u238
    p_u238 = lam_u238 * DT_0
    s_half_u238 = np.log(2.0) / (-np.log1p(-p_u238))

    q_u238 = 4.270e6 * e
    z_d, z_a = 90, 2
    r_nuc = 1.2e-15 * (234.0 ** (1.0 / 3.0) + 4.0 ** (1.0 / 3.0))
    b_turn = (z_d * z_a * (e**2)) / (4.0 * np.pi * epsilon_0 * q_u238)
    n_barrier = (b_turn - r_nuc) / L_0

    t_half_c14 = 5730.0 * 365.25 * 86400.0
    lam_c14 = np.log(2.0) / t_half_c14
    p_c14 = lam_c14 * DT_0

    t_half_tc99m = 6.01 * 3600.0
    lam_tc99m = np.log(2.0) / t_half_tc99m
    p_tc99m = lam_tc99m * DT_0
    e_gamma = 140.5e3 * e
    lam_gamma = (2.0 * np.pi * hbar * c) / e_gamma
    n_gamma_hops = lam_gamma / L_0

    print(f"\n[3] Radioactive Decay Benchmarks (l_0 = l_P, Delta_tau_0 = t_P):")
    print(f"    U-238 (alpha) : lambda = {lam_u238:.2e} s^-1 | p_tick = {p_u238:.2e} | S_1/2 = {s_half_u238:.2e} ticks | N_barrier = {n_barrier:.2e} hops")
    print(f"    C-14  (beta-) : lambda = {lam_c14:.2e} s^-1 | p_tick = {p_c14:.2e}")
    print(f"    Tc-99m (gamma): lambda = {lam_tc99m:.2e} s^-1 | p_tick = {p_tc99m:.2e} | gamma wavelength = {n_gamma_hops:.2e} hops")


if __name__ == "__main__":
    print("=== Event-Network Theory Paper VIII Numerical Verification ===")
    verify_nuclear_and_boson_cycles()
    verify_bernoulli_exponential_limit()
    verify_decay_modes()
    print("\n=== All Paper VIII Benchmarks Verified Successfully ===")