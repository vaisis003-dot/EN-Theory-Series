"""
Numerical Verification Script for Paper A:
Parameter-Free Generalized Uncertainty Principle and One-Loop Ultraviolet
Regularization in Quantum Electrodynamics from Compact SU(2) Holonomy Geometry
Author: Sohel Rana (ORCID: 0009-0000-6248-8556)
"""

import numpy as np
from scipy import integrate

# Fundamental CODATA constants (SI units)
hbar = 1.054571817e-34      # J s
c = 2.99792458e8            # m / s
e_charge = 1.602176634e-19  # C
alpha = 7.2973525693e-3     # Fine-structure constant
m_e = 9.1093837015e-31      # Electron mass (kg)
m_mu = 1.883531627e-28      # Muon mass (kg)
m_tau = 3.16754e-27         # Tau mass (kg)
R_inf_J = 2.1798723611035e-18  # Rydberg energy (J)
h_planck = 6.62607015e-34   # J s
a_0 = 5.29177210903e-11     # Bohr radius (m)

def beta_from_Ne(N_e):
    """Topological locking of GUP parameter from plaquette boundary edge count."""
    return (N_e / 4.0) ** 2

def delta_a_lepton_analytic(m_l, l_EN, beta=1.0):
    """Leading-order holonomy shift to lepton anomalous magnetic moment."""
    dimless = (m_l * c * l_EN) / hbar
    return -(alpha / (2.0 * np.pi)) * (2.0 * beta / 3.0) * (dimless ** 2)

def delta_a_lepton_exact_integral(m_l, l_EN, beta=1.0):
    """Exact 1-loop Feynman parameter integral for F_2(0) - alpha/(2*pi)."""
    eps2 = beta * ((m_l * c * l_EN) / hbar) ** 2
    def integrand(z):
        # Integrating over x from 0 to 1-z gives factor (1-z)
        num = 2.0 * z * ((1.0 - z) ** 2)
        den = ((1.0 - z) ** 2) + eps2 * (z / (1.0 - z))
        return (num / den) - 2.0 * z
    val, _ = integrate.quad(integrand, 0.0, 1.0, epsabs=1e-15, epsrel=1e-13)
    return (alpha / (2.0 * np.pi)) * val

def delta_nu_1s2s(l_EN, beta=1.0):
    """Hydrogen 1S-2S transition frequency shift (Hz)."""
    R_inf_Hz = R_inf_J / h_planck
    return -(59.0 / 16.0) * beta * (alpha ** 2) * R_inf_Hz * ((l_EN / a_0) ** 2)

def main():
    print("=" * 72)
    print("PAPER A NUMERICAL VERIFICATION SUITE (EPJC)")
    print("=" * 72)

    beta_quad = beta_from_Ne(4)
    beta_simp = beta_from_Ne(3)
    print(f"Topological GUP parameter: beta(N_e=4) = {beta_quad:.4f}, beta(N_e=3) = {beta_simp:.4f}\n")

    # 1. Bound from Muon (g-2)_mu
    da_mu_limit = 2.5e-9
    l_EN_mu = (hbar / (m_mu * c)) * np.sqrt((3.0 * np.pi * da_mu_limit) / (alpha * beta_quad))
    E_EN_GeV = (hbar * c) / (l_EN_mu * e_charge * 1e9)
    print(f"[1] Muon (g-2)_mu bound (|da_mu| <= {da_mu_limit:.2e}):")
    print(f"    l_EN <= {l_EN_mu:.4e} m  (E_EN >= {E_EN_GeV/1000:.3f} TeV)")

    # Cross-check exact integral vs analytic approximation at l_EN_mu
    da_mu_ana = delta_a_lepton_analytic(m_mu, l_EN_mu, beta_quad)
    da_mu_num = delta_a_lepton_exact_integral(m_mu, l_EN_mu, beta_quad)
    print(f"    Analytic da_mu = {da_mu_ana:.6e} | Exact Integral da_mu = {da_mu_num:.6e}\n")

    # 2. Bound from Electron (g-2)_e
    da_e_limit = 1.1e-12
    l_EN_e = (hbar / (m_e * c)) * np.sqrt((3.0 * np.pi * da_e_limit) / (alpha * beta_quad))
    print(f"[2] Electron (g-2)_e bound (|da_e| <= {da_e_limit:.2e}):")
    print(f"    l_EN <= {l_EN_e:.4e} m\n")

    # 3. Bound from Hydrogen 1S-2S
    dnu_limit = 10.0  # Hz
    R_inf_Hz = R_inf_J / h_planck
    l_EN_H = a_0 * np.sqrt((16.0 * dnu_limit) / (59.0 * beta_quad * (alpha ** 2) * R_inf_Hz))
    print(f"[3] Hydrogen 1S-2S bound (|dnu| <= {dnu_limit:.1f} Hz):")
    print(f"    l_EN <= {l_EN_H:.4e} m\n")

    # 4. Prediction for Tau (g-2)_tau at l_EN = 1.62e-19 m
    l_ref = 1.62e-19
    da_tau_quad = abs(delta_a_lepton_analytic(m_tau, l_ref, beta_quad))
    da_tau_simp = abs(delta_a_lepton_analytic(m_tau, l_ref, beta_simp))
    print(f"[4] Tau (g-2)_tau falsifiable prediction at l_EN = {l_ref:.2e} m:")
    print(f"    |da_tau| <= {da_tau_quad:.4e} (beta=1) | {da_tau_simp:.4e} (beta=9/16)")
    print("=" * 72)

if __name__ == "__main__":
    main()
