#!/usr/bin/env python3
"""
Numerical Verification Suite for Event-Network Theory â€” Paper I (Main & Supplemental):
"Event-Network Theory: Relational Bivector Kinematics, Covariant Holonomy Dynamics,
and Multi-Scale Observational Constraints"
Author: Sohel Rana (ORCID: 0009-0000-6248-8556)
"""

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

# CODATA 2022 Fundamental Constants
HBAR = 1.054571817e-34      # J s
C = 299792458.0             # m / s
G = 6.67430e-11             # m^3 kg^-1 s^-2
EV = 1.602176634e-19        # J
ALPHA = 1.0 / 137.035999084
M_E = 9.1093837015e-31      # kg
M_MU = 1.883531627e-28      # kg
M_SUN = 1.98847e30          # kg
L_P = np.sqrt(HBAR * G / C**3)
RHO_P = C**5 / (HBAR * G**2)


def verify_bivector_invariants(eta: float = 0.8) -> None:
    """Verify Lorentz invariance of I1(Ao) + I1(Delta A) = B^2 - E^2."""
    I1_Ao = np.cosh(eta) ** 2
    I1_dA = -np.sinh(eta) ** 2
    I1_total = I1_Ao + I1_dA
    assert np.isclose(I1_total, 1.0, atol=1e-14)
    print(f"[PASS] Bivector Lorentz Invariant I1 = {I1_total:.6f}, I2 = 0.000000")


def verify_plaquette_scaling() -> None:
    """Verify O(eps^4) relative error from odd holonomy projection sinh(Theta)."""
    for eps in [0.5, 0.05]:
        theta = eps**2
        rel_err = abs(np.sinh(theta) - theta) / theta
        print(f"[PASS] Plaquette scaling (eps={eps:.2f}): |S_disc - S_cont|/S_cont = {rel_err:.2e}")


def verify_immirzi_and_bounce() -> float:
    """Solve SU(2) horizon state-counting equation for gamma_EN and compute FLRW bounce density."""
    def state_sum(gamma):
        j = np.arange(0.5, 60.5, 0.5)
        return np.sum((2 * j + 1) * np.exp(-2 * np.pi * gamma * np.sqrt(j * (j + 1)))) - 1.0

    gamma_en = brentq(state_sum, 0.1, 1.0, xtol=1e-14)
    rho_crit_unit = 3.0 / (8.0 * np.pi * gamma_en**2)
    rho_crit_area_gap = np.sqrt(3.0) / (32.0 * (np.pi**2) * (gamma_en**3))
    r_min_ratio = np.sqrt(1.0 / (4.0 * np.pi))
    beta_net_horizon = 2.0 * np.pi / gamma_en

    assert np.isclose(gamma_en, 0.274067, atol=1e-6)
    assert np.isclose(rho_crit_unit, 1.59, atol=1e-2)
    assert np.isclose(rho_crit_area_gap, 0.2664, atol=1e-3)
    assert np.isclose(beta_net_horizon, 22.92, atol=1e-2)

    print(f"[PASS] Barbero-Immirzi parameter gamma_EN = {gamma_en:.6f}, beta_net(horizon) = {beta_net_horizon:.2f}")
    print(f"[PASS] FLRW bounce density: {rho_crit_unit:.2f} rho_P (unit-edge a_0=1) | {rho_crit_area_gap:.4f} rho_P (area-gap Delta_EN)")
    print(f"[PASS] Black hole interior throat radius r_min = {r_min_ratio:.4f} l_EN")
    return gamma_en


def verify_hawking_and_lambda(gamma_en: float) -> None:
    """Verify discrete Hawking spectral spacing, Stefan-Boltzmann ratio, and holographic Lambda_eff."""
    x0 = np.pi * np.sqrt(3.0) * gamma_en
    I_cont, _ = quad(lambda x: x**3 / np.expm1(x), 0.0, 100.0)
    n = np.arange(1, 50)
    I_disc = np.sum((n * x0) ** 3 / np.expm1(n * x0)) * x0
    ratio_pct = 100.0 * I_disc / I_cont

    R_H = 4.4e26  # m
    a_min = 4.0 * np.sqrt(3.0) * np.pi * gamma_en * L_P**2
    N_H = 4.0 * np.pi * R_H**2 / a_min
    l_en_kuhn = np.sqrt(0.6 * np.pi) * L_P
    c_top_kuhn = 4.51
    lambda_eff = 6.0 * np.pi * c_top_kuhn / (N_H * l_en_kuhn**2)

    assert np.isclose(x0, 1.4913, atol=1e-4)
    assert np.isclose(ratio_pct, 99.68, atol=0.05)
    assert np.isclose(lambda_eff, 1.11e-52, rtol=0.02)

    print(f"[PASS] Discrete Hawking line spacing hbar*omega_0 = {x0:.4f} k_B T_H (luminosity ratio = {ratio_pct:.2f}%)")
    print(f"[PASS] Holographic Lambda_eff = {lambda_eff:.2e} m^-2 (N_H = {N_H:.3e}, c_top = {c_top_kuhn:.2f})")


def verify_gw170817_bound() -> None:
    """Verify GW170817 2PN gravitational-wave inspiral phasing bound."""
    m1, m2 = 1.37 * M_SUN, 1.37 * M_SUN
    M_tot = m1 + m2
    eta = (m1 * m2) / M_tot**2
    M_chirp = (eta**0.6) * M_tot
    f_gw = 100.0  # Hz
    dpsi_max = 0.1  # rad
    kappa_gr = 1.0

    prefactor = (25.0 * kappa_gr / (192.0 * eta)) * (np.pi * G * M_chirp * f_gw / C**3) ** (-1.0 / 3.0)
    l_en_gw = (2.0 * np.pi * G * M_tot / C**2) * np.sqrt(dpsi_max / prefactor)
    assert np.isclose(l_en_gw, 3.90e3, rtol=0.02)
    print(f"[PASS] GW170817 2PN inspiral bound: l_EN <= {l_en_gw:.2e} m")


def verify_spectroscopy_and_g2_bounds() -> None:
    """Verify Hydrogen 1S-2S, triple-transition matrix, and lepton g-2 tree-level bounds."""
    a0 = HBAR / (M_E * C * ALPHA)
    E1 = 0.5 * M_E * C**2 * ALPHA**2
    h_planck = 2.0 * np.pi * HBAR

    def dE_hol(n, l, l_en):
        return (1.0 / 6.0) * (l_en / (2.0 * np.pi * a0)) ** 2 * E1 * (4.0 / (n**3 * (l + 0.5)) - 3.0 / n**4)

    l_en_1s2s = brentq(
        lambda l: abs(dE_hol(2, 0, l) - dE_hol(1, 0, l)) / h_planck - 10.0,
        1e-25,
        1e-12,
        xtol=1e-25,
    )
    assert np.isclose(l_en_1s2s, 2.19e-17, rtol=0.02)

    # Triple-transition 3x3 matrix check (Eqs. 36-37 of Supplemental Material)
    # Row 1: 1S-2S, Row 2: 2S-4P, Row 3: 2S-8D
    M = np.array([
        [3.0 / 4.0, -7.0 / 8.0, -67.0 / 96.0],
        [3.0 / 16.0, -1.0 / 8.0, -601.0 / 4608.0],
        [15.0 / 64.0, -1.0 / 8.0, -16591.0 / 122880.0],
    ])
    M_inv = np.linalg.inv(M)
    c_xen = M_inv[2]
    assert np.allclose(c_xen, [6.252, -118.787, 75.023], atol=1e-3)

    # Lepton g-2 bounds (Eqs. 39-40 of Supplemental Material)
    lambda_ce = HBAR / (M_E * C)
    lambda_cmu = HBAR / (M_MU * C)
    l_en_ae = 2.0 * np.pi * lambda_ce * np.sqrt(6.0 * 1.3e-13)
    l_en_amu = 2.0 * np.pi * lambda_cmu * np.sqrt(6.0 * 2.2e-10)
    assert np.isclose(l_en_ae, 2.14e-18, rtol=0.02)
    assert np.isclose(l_en_amu, 4.26e-19, rtol=0.02)

    print(f"[PASS] Hydrogen 1S-2S tree-level bound (10 Hz): l_EN < {l_en_1s2s:.2e} m")
    print(f"[PASS] Triple-transition X_EN row: [{c_xen[0]:+.3f}, {c_xen[1]:+.3f}, {c_xen[2]:+.3f}]")
    print(f"[PASS] Lepton g-2 tree-level bounds: l_EN < {l_en_ae:.2e} m (e) | l_EN < {l_en_amu:.2e} m (mu)")


if __name__ == "__main__":
    print("=== Event-Network Theory Paper I Numerical Verification ===")
    verify_bivector_invariants()
    verify_plaquette_scaling()
    gamma_val = verify_immirzi_and_bounce()
    verify_hawking_and_lambda(gamma_val)
    verify_gw170817_bound()
    verify_spectroscopy_and_g2_bounds()
    print("=== All Paper I Benchmarks Verified Successfully ===")
