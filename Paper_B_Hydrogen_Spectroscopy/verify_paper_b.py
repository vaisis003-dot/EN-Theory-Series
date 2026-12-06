"""
Numerical and Symbolic Verification Script for Paper B:
"Proton-Radius-Free Triple-Transition Hydrogenic Spectroscopy as a Precision Probe
of Short-Distance Spacetime Discreteness"
Author: Sohel Rana
"""

import math
import sympy as sp

def verify_symbolic_invariant():
    # Dimensionless structural function F(n, L) from Theorem 1
    def F(n, L):
        return sp.Rational(4, n**3) * (sp.Rational(2, L + sp.Rational(1, 2)) - sp.Rational(3, 4 * n))

    states = {
        "(1,0) [1S]": F(1, 0),
        "(2,0) [2S]": F(2, 0),
        "(4,1) [4P]": F(4, 1),
        "(8,2) [8D]": F(8, 2),
    }
    print("=== State Structural Coefficients F(n, L) ===")
    for label, val in states.items():
        print(f"F{label} = {val}")

    # Transition coefficients (R_i, S_i, K_i)
    # 1: 1S -> 2S, 2: 2S -> 4P, 3: 2S -> 8D
    R1, S1, K1 = sp.Rational(1, 1**2) - sp.Rational(1, 2**2), sp.Rational(1, 2**3) - sp.Rational(1, 1**3), F(2, 0) - F(1, 0)
    R2, S2, K2 = sp.Rational(1, 2**2) - sp.Rational(1, 4**2), sp.Rational(0, 4**3) - sp.Rational(1, 2**3), F(4, 1) - F(2, 0)
    R3, S3, K3 = sp.Rational(1, 2**2) - sp.Rational(1, 8**2), sp.Rational(0, 8**3) - sp.Rational(1, 2**3), F(8, 2) - F(2, 0)

    print("\n=== Transition Coefficients (R_i, S_i, K_i) ===")
    print(f"1S-2S: R1 = {R1}, S1 = {S1}, K1 = {K1}")
    print(f"2S-4P: R2 = {R2}, S2 = {S2}, K2 = {K2}")
    print(f"2S-8D: R3 = {R3}, S3 = {S3}, K3 = {K3}")

    # Exact rational weights eliminating R_infinity and r_p^2
    det23 = R2 * S3 - R3 * S2
    w1 = sp.Integer(1)
    w2 = (R3 * S1 - R1 * S3) / det23
    w3 = (R1 * S2 - R2 * S1) / det23

    assert w1 * R1 + w2 * R2 + w3 * R3 == 0, "Rydberg cancellation failed!"
    assert w1 * S1 + w2 * S2 + w3 * S3 == 0, "Proton radius cancellation failed!"

    K_eff = w1 * K1 + w2 * K2 + w3 * K3
    print("\n=== Triple-Transition Invariant Weights ===")
    print(f"det_23(M) = {det23}")
    print(f"w1 = {w1}, w2 = {w2}, w3 = {w3}")
    print(f"K_eff = {K_eff} ({float(K_eff):.6f})")
    return float(w1), float(w2), float(w3), float(K1), float(K2), float(K3), float(K_eff)

def verify_experimental_bounds(w1, w2, w3, K1, K2, K3, K_eff):
    # CODATA 2018/2022 fundamental constants (SI units)
    alpha = 7.2973525693e-3
    c = 299792458.0
    R_inf = 10973731.568160
    m_e = 9.1093837015e-31
    m_p = 1.67262192369e-27
    hbar = 1.054571817e-34

    m_r = (m_e * m_p) / (m_e + m_p)
    R_M = R_inf * (m_r / m_e)
    a0 = hbar / (m_r * c * alpha)
    C_EN = (alpha**2 * c * R_M) / (a0**2)

    def l_bound(sigma_hz, K_val, Z, beta):
        return math.sqrt(sigma_hz / (Z**4 * abs(K_val) * C_EN * beta))

    print("\n=== Fundamental Constants ===")
    print(f"Reduced Bohr radius a0 = {a0:.6e} m")
    print(f"Holonomy coupling C_EN = {C_EN:.6e} Hz/m^2")

    # Individual transitions (Z = 1)
    transitions = [
        ("1S-2S (Parthey 2011)", K1, 10.0),
        ("2S-4P (Beyer 2017)", K2, 2300.0),
        ("2S-8D (Brandt 2022)", K3, 4400.0),
    ]
    print("\n=== Individual Transition Bounds (1-sigma, Z=1) ===")
    for name, K_val, sig in transitions:
        print(f"{name:22s}: sigma = {sig:6.1f} Hz -> l_EN <= {l_bound(sig, K_val, 1, 1.0):.2e} m (beta=1) | {l_bound(sig, K_val, 1, 9/16):.2e} m (beta=9/16)")

    # Triple-transition invariant I_EN
    sigma_I = math.sqrt((w1 * 10.0)**2 + (w2 * 2300.0)**2 + (w3 * 4400.0)**2)
    sigma_comb = math.sqrt((w1 * 10.0)**2 + (w2 * 10.0)**2 + (w3 * 10.0)**2)
    sigma_He = math.sqrt((w1 * 1.0)**2 + (w2 * 1.0)**2 + (w3 * 1.0)**2)

    print("\n=== Triple-Transition Invariant I_EN Bounds (1-sigma) ===")
    print(f"Current H Triplet     : sigma_I = {sigma_I/1e3:6.2f} kHz -> l_EN <= {l_bound(sigma_I, K_eff, 1, 1.0):.2e} m (beta=1) | {l_bound(sigma_I, K_eff, 1, 9/16):.2e} m (beta=9/16)")
    print(f"Optical Comb H (10Hz) : sigma_I = {sigma_comb:6.2f} Hz  -> l_EN <= {l_bound(sigma_comb, K_eff, 1, 1.0):.2e} m (beta=1) | {l_bound(sigma_comb, K_eff, 1, 9/16):.2e} m (beta=9/16)")
    print(f"Sub-Hz He+ (Z=2, 1Hz) : sigma_I = {sigma_He:6.2f} Hz  -> l_EN <= {l_bound(sigma_He, K_eff, 2, 1.0):.2e} m (beta=1) | {l_bound(sigma_He, K_eff, 2, 9/16):.2e} m (beta=9/16)")

if __name__ == "__main__":
    params = verify_symbolic_invariant()
    verify_experimental_bounds(*params)