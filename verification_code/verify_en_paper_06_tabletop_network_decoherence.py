#!/usr/bin/env python3
"""
Numerical Verification Suite for Event-Network Theory — Paper VI (Audited):
"Tabletop Detection of Discrete Spacetime Network Decoherence in Levitated Nano-Optomechanics"
Author: Sohel Rana (ORCID: 0009-0000-6248-8556)
Verifies:
1. Parameter-free EN decoherence coupling gamma_0 = beta * l_EN / (2 * hbar^2 * c)
2. Geometric overlap functions Phi_1(u) and Phi_2(u) = [Phi_1(u)]^2
3. Baseline microsphere signal Gamma_EN (m^4 / R^2 scaling) & crossover pressure P_crit
4. Protocol B iso-volume differential mass cancellation (hollow silica vs. solid osmium)
5. Interferometric fringe visibility V(t_exp) across protocols
"""

import numpy as np
from scipy.constants import hbar, c, G, k as k_B, atomic_mass

l_EN = 1.62e-19            # Fundamental EN length bound (m)
beta = 1.0                 # Quadrilateral plaquette parameter (N_e = 4)
gamma_0 = (beta * l_EN) / (2.0 * (hbar**2) * c)
m_He = 4.002602 * atomic_mass

def phi1(u: float) -> float:
    """Standard spherical self-energy overlap factor Phi_1(u) for u = dx / R."""
    if u <= 2.0:
        return (u**2) / 2.0 - 3.0 * (u**3) / 16.0 + (u**5) / 160.0
    return 1.0 - 6.0 / (5.0 * u)

def phi2(u: float) -> float:
    """Squared geometric overlap factor Phi_2(u) = [Phi_1(u)]^2 in Gamma_EN."""
    return phi1(u)**2

def gamma_en_rate(m: float, R: float, dx: float, rho_ratio: float = 1.0) -> float:
    """Exact parameter-free EN decoherence rate Gamma_EN = gamma_0 * (Delta E_G)^2 * (rho_net/rho_0)^2."""
    dE_G = (G * (m**2) / R) * phi1(dx / R)
    return gamma_0 * (dE_G**2) * (rho_ratio**2)

def gamma_gas_rate(P_mbar: float, R: float, T_env: float) -> float:
    """Short-wavelength residual helium gas collision rate (P converted from mbar to Pa)."""
    P_Pa = P_mbar * 100.0
    return (4.0 * np.pi * (R**2) * P_Pa) / np.sqrt(2.0 * np.pi * m_He * k_B * T_env)

print("=" * 76)
print("EVENT-NETWORK (EN) THEORY — PAPER 6 LEVITATED OPTOMECHANICS VERIFICATION")
print("=" * 76)
print(f"[1] Fundamental Coupling gamma_0 = {gamma_0:.4e} J^-2 s^-1")
print(f"    Overlap Phi_1(1.0) = {phi1(1.0):.6f} | Phi_2(1.0) = {phi2(1.0):.6f}\n")

# Baseline Osmium-core/Silica-shell microsphere (R = 8.0 um, m = 4.84e-8 kg)
R_base = 8.0e-6
m_os = 4.84e-8
dx_base = 8.0e-6
T_env = 15e-3
P_base = 1.0e-14
t_exp = 0.250

g_en_base = gamma_en_rate(m_os, R_base, dx_base, rho_ratio=1.0)
g_gas_base = gamma_gas_rate(P_base, R_base, T_env)
P_crit_mbar = P_base * (g_en_base / g_gas_base)

print("[2] Baseline Microsphere Noise Budget & Protocol A Crossover:")
print(f"    Predicted EN Signal Gamma_EN    = {g_en_base:.4f} s^-1")
print(f"    Residual Gas Rate Gamma_gas     = {g_gas_base:.4f} s^-1 (at P = {P_base:.1e} mbar)")
print(f"    Protocol A Crossover P_crit     = {P_crit_mbar:.2e} mbar\n")

# Protocol B: Iso-Volume Differential Mass Comparison (hollow silica m1 vs solid osmium m2)
m_hollow = 2.0e-9
g_en_hollow = gamma_en_rate(m_hollow, R_base, dx_base, rho_ratio=1.0)
diff_gamma = g_en_base - g_en_hollow
vis_ratio = np.exp(-diff_gamma * t_exp)

print("[3] Protocol B — Iso-Volume Differential Mass Comparison (R = 8.0 um):")
print(f"    Hollow SiO2 (m1 = 2.0e-9 kg)    -> Gamma_EN(m1) = {g_en_hollow:.3e} s^-1")
print(f"    Solid Os    (m2 = 4.84e-8 kg)   -> Gamma_EN(m2) = {g_en_base:.4f} s^-1")
print(f"    Differential Signal Delta_Gamma = {diff_gamma:.4f} s^-1")
print(f"    Differential Visibility Ratio   = {vis_ratio:.4f} (at t_exp = {t_exp*1e3:.0f} ms)")