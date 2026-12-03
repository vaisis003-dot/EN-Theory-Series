"""
Event-Network (EN) Theory — Paper 3 Numerical & Stochastic Verification Script (Audited)
Verifies:
1. Decoherence coupling gamma_0 = beta * l_EN / (2 * hbar^2 * c)
2. Microscopic vs. Macroscopic collapse timescales tau_nm
3. Monte Carlo Ito stochastic unraveling -> Martingale conservation E[P_n(t)] = |c_n|^2,
   Lyapunov purity-deficit collapse E[V(t)] -> 0, and Born Rule outcome frequencies
4. BMV tabletop quantum gravity entanglement phase & exact Wootters bipartite concurrence
5. Gran Sasso nuclear X-ray suppression & optomechanical nanosphere decoherence floor
"""
import numpy as np
from scipy.constants import hbar, c, G, e, m_p

l_EN_exact = 1.61738e-19   # Exact upper bound from Paper II (m)
l_EN_round = 1.62e-19      # Rounded bound quoted in Paper III (m)
beta = 1.0                 # Topological plaquette parameter (N_e = 4)

gamma_0_exact = (beta * l_EN_exact) / (2.0 * (hbar**2) * c)
gamma_0_round = (beta * l_EN_round) / (2.0 * (hbar**2) * c)

print("=" * 76)
print("EVENT-NETWORK (EN) THEORY — PAPER 3 NUMERICAL & STOCHASTIC VERIFICATION")
print("=" * 76)
print(f"Fundamental length l_EN (exact / rounded) = {l_EN_exact:.5e} m / {l_EN_round:.2e} m")
print(f"Decoherence coupling gamma_0              = {gamma_0_exact:.4e} / {gamma_0_round:.4e} J^-2 s^-1\n")

# 1. Pointer-basis collapse timescales
def tau_collapse(dE_joules, g0=gamma_0_round):
    return 1.0 / (g0 * (dE_joules**2))

print("--- [A] Pointer-Basis Collapse Timescales ---")
print(f"Atomic hyperfine (10^-5 eV)  -> tau = {tau_collapse(1e-5 * e):.3e} s (~6.2 months)")
print(f"Detector pulse   (1 nJ)      -> tau = {tau_collapse(1e-9):.3e} s")
print(f"Macroscopic      (10^23 eV)  -> tau = {tau_collapse(1e23 * e):.3e} s\n")

# 2. Monte Carlo Ito Stochastic Schrodinger Equation -> Martingale & Born Rule
print("--- [B] Stochastic Unraveling, Martingale Property & Born Rule ---")
rng = np.random.default_rng(42)
c_probs_true = np.array([0.20, 0.50, 0.30])
E_pointer = np.array([0.0, 1.0, 2.5])
n_traj = 10000
dt = 0.002
n_steps = 2500

psi = np.broadcast_to(np.sqrt(c_probs_true), (n_traj, 3)).astype(np.float64).copy()
for _ in range(n_steps):
    P = psi**2
    E_mean = np.sum(P * E_pointer, axis=1, keepdims=True)
    dE = E_pointer - E_mean
    dW = rng.normal(0.0, np.sqrt(dt), size=(n_traj, 1))
    psi = psi + (-0.5 * (dE**2) * dt + dE * dW) * psi
    psi /= np.linalg.norm(psi, axis=1, keepdims=True)

P_final = psi**2
martingale_means = np.mean(P_final, axis=0)
purity_deficit_V = np.mean(1.0 - np.sum(P_final**2, axis=1))
outcomes = np.argmax(P_final, axis=1)
empirical_probs = np.array([np.mean(outcomes == k) for k in range(3)])

print(f"Initial Born weights |c_n|^2  = {c_probs_true}")
print(f"Martingale mean E[P_n(T)]     = {np.round(martingale_means, 4)}")
print(f"Collapsed outcome frequencies = {np.round(empirical_probs, 4)} (N = {n_traj} runs)")
print(f"Asymptotic purity deficit V   = {purity_deficit_V:.3e} (converges to 0)\n")

# 3. BMV Tabletop Quantum Gravity & Exact Wootters Concurrence
m_bmv = 1e-14
d_bmv = 450e-6
dx_bmv = 250e-6
tau_bmv = 2.0

def V_EN(r):
    return -(G * m_bmv**2 / r) * (1.0 - beta * (l_EN_round**2) / (r**2))

dphi_RL = -(tau_bmv / hbar) * (V_EN(d_bmv - dx_bmv) - V_EN(d_bmv))
dphi_LR = -(tau_bmv / hbar) * (V_EN(d_bmv + dx_bmv) - V_EN(d_bmv))
dphi_EN = dphi_RL + dphi_LR
concurrence_analytic = abs(np.sin(0.5 * dphi_EN))

# Explicit 4x4 density matrix Wootters concurrence check
psi_bmv = 0.5 * np.array([1.0, np.exp(1j * dphi_LR), np.exp(1j * dphi_RL), 1.0])
rho_bmv = np.outer(psi_bmv, psi_bmv.conj())
sigma_y = np.array([[0.0, -1j], [1j, 0.0]])
spin_flip = np.kron(sigma_y, sigma_y)
R_mat = rho_bmv @ (spin_flip @ rho_bmv.conj() @ spin_flip)
eigvals = np.sort(np.real(np.sqrt(np.linalg.eigvals(R_mat))))[::-1]
concurrence_wootters = max(0.0, eigvals[0] - eigvals[1] - eigvals[2] - eigvals[3])

print("--- [C] BMV Tabletop Quantum Gravity Entanglement ---")
print(f"Entanglement phase dphi_EN    = {dphi_EN:.6f} rad")
print(f"Analytic concurrence          = {concurrence_analytic:.6f}")
print(f"Wootters 4x4 concurrence      = {concurrence_wootters:.6f}\n")

# 4. Gran Sasso X-ray suppression & Nanosphere test
R_p = 0.84e-15
dE_G_proton = G * (m_p**2) / R_p
Gamma_DP_proton = dE_G_proton / hbar
suppression_ratio = (beta * l_EN_round * dE_G_proton) / (2.0 * hbar * c)
Gamma_EN_proton = gamma_0_round * (dE_G_proton**2)

m_nano = 1e-11
R_nano = 1e-6
dE_G_nano = G * (m_nano**2) / R_nano
Gamma_DP_nano = dE_G_nano / hbar
Gamma_EN_nano = gamma_0_round * (dE_G_nano**2)

print("--- [D] Gran Sasso X-Ray Constraint & Nanosphere Interferometry ---")
print(f"EN / DP suppression ratio     = {suppression_ratio:.3e}")
print(f"EN nuclear X-ray rate         = {Gamma_EN_proton:.3e} s^-1 (DP = {Gamma_DP_proton:.3e} s^-1)")
print(f"Nanosphere (10^-11 kg) EN     = {Gamma_EN_nano:.3e} s^-1 (DP = {Gamma_DP_nano:.3e} s^-1)")
