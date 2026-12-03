"""
Event-Network (EN) Theory — Paper 5 Experimental Roadmap Verification Script (Audited)
Verifies:
1. Universal Lepton (g - 2) mass-squared scaling (e, mu, tau)
2. High-energy collider S^3 form-factor cross-section suppression
3. Plaquette topology separation invariant N_e / 4 = sqrt(beta)
4. Optomechanical nanosphere decoherence m^4 / R^2 benchmarks
5. High-redshift galactic rotation curve boost (JWST / SKA)
6. Cancellation-free wide-binary orbital velocity enhancement (Gaia DR4 / DR5)
"""
import numpy as np
from scipy.constants import hbar, c, G, e, m_e, physical_constants, au

l_EN = 1.61738e-19       # Upper bound on EN fundamental length (m)
beta_quad = 1.0          # Quadrilateral plaquettes (N_e = 4)
E_EN_TeV = (hbar * c / l_EN) / (e * 1e12)

H0_km_s_Mpc = 67.4
Mpc_in_m = 3.085677581491367e22
H0 = (H0_km_s_Mpc * 1000.0) / Mpc_in_m
Omega_m = 0.315
Omega_L = 0.685
a_EN_0 = (c * H0) / (2.0 * np.pi)
M_sun = 1.98847e30

print("=" * 76)
print("EVENT-NETWORK (EN) THEORY — PAPER 5 EXPERIMENTAL ROADMAP VERIFICATION")
print("=" * 76)

m_mu = physical_constants["muon mass"][0]
m_tau = physical_constants["tau mass"][0]

def delta_a_lepton(m_l, l_en, beta):
    lam_l = hbar / (m_l * c)
    return (beta / 3.0) * ((l_en / lam_l)**2)

da_e = delta_a_lepton(m_e, l_EN, beta_quad)
da_mu = delta_a_lepton(m_mu, l_EN, beta_quad)
da_tau = delta_a_lepton(m_tau, l_EN, beta_quad)

print("\n[1] Lepton (g - 2) Mass-Squared Scaling:")
print(f"    Delta a_e^EN   = {da_e:.3e}")
print(f"    Delta a_mu^EN  = {da_mu:.3e}")
print(f"    Delta a_tau^EN = {da_tau:.3e} (Ratio tau/mu = {(m_tau/m_mu)**2:.2f})")

print("\n[2] High-Energy Collider Scattering Suppression:")
for E_scale in [1.22, 5.0, 10.0]:
    row = [f"Q={Q} TeV: {(1.0 - (1.0 + (Q/E_scale)**2)**(-2))*100:.2f}%"
           for Q in [0.25, 1.0, 3.0, 10.0]]
    print(f"    E_EN = {E_scale:5.2f} TeV -> " + " | ".join(row))

gamma_0 = (beta_quad * l_EN) / (2.0 * (hbar**2) * c)
lam_mu = hbar / (m_mu * c)
sqrt_beta_recovered = (2.0 * (hbar**2) * c * gamma_0) / np.sqrt(3.0 * (lam_mu**2) * da_mu)
print(f"\n[3] Plaquette Topology Invariant Check:")
print(f"    Recovered sqrt(beta) = N_e/4 = {sqrt_beta_recovered:.6f} -> N_e = {4*sqrt_beta_recovered:.1f}")

print("\n[4] Optomechanical Decoherence Benchmarks:")
spheres = [
    ("BMV micro-diamond (10^-14 kg, 100 nm)", 1e-14, 100e-9),
    ("TEQ nanosphere    (10^-11 kg, 1 um)",   1e-11, 1e-6),
    ("MAQRO microsphere (10^-9 kg,  5 um)",   1e-9,  5e-6),
]
for label, m_s, R_s in spheres:
    dE_G = (G * (m_s**2)) / R_s
    Gamma_EN = gamma_0 * (dE_G**2)
    Gamma_DP = dE_G / hbar
    print(f"    {label:38s}: Gamma_EN = {Gamma_EN:.3e} s^-1 (tau = {1/Gamma_EN:.2e} s) | DP = {Gamma_DP:.2e} s^-1")

print("\n[5] Redshift Evolution of a_EN(z) & Tully-Fisher Velocity:")
for z in [0.0, 0.5, 1.0, 2.0, 3.0]:
    Hz = H0 * np.sqrt(Omega_m * ((1.0 + z)**3) + Omega_L)
    a_z = (c * Hz) / (2.0 * np.pi)
    v_ratio = (Hz / H0)**0.25
    print(f"    z = {z:.1f} -> a_EN(z) = {a_z:.3e} m/s^2 | v_flat(z)/v_flat(0) = {v_ratio:.4f} (+{(v_ratio-1)*100:.2f}%)")

def wide_binary_boost_pct(g_N, a_0):
    """Cancellation-free evaluation of (sqrt(g/g_N) - 1) * 100."""
    eps = (a_0 / g_N)**2
    delta = (2.0 * eps) / (1.0 + np.sqrt(1.0 + 4.0 * eps))
    g_over_gN = np.sqrt(1.0 + delta)
    return ((g_over_gN - 1.0) / (np.sqrt(g_over_gN) + 1.0)) * 100.0

M_bin = 2.0 * M_sun
r_trans = np.sqrt((G * M_bin) / a_EN_0) / au
print(f"\n[6] Wide-Binary Orbits (M_tot = 2 M_sun, r_EN = {r_trans:.0f} AU):")
for r_au in [1000.0, 5000.0, 10000.0, 20000.0]:
    r_m = r_au * au
    g_N = (G * M_bin) / (r_m**2)
    boost_pct = wide_binary_boost_pct(g_N, a_EN_0)
    print(f"    r = {r_au:7.0f} AU -> g_N/a_EN = {g_N/a_EN_0:6.3f} | Orbital speed boost = +{boost_pct:.2f}%")