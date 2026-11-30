"""
Controlled synthetic verification for the IACSC-LT manuscript extension.
This is an implementation check only, not clinical validation.
Python 3; requires numpy and scipy.
"""
import numpy as np
from scipy.linalg import null_space

SEED = 20261102
N = 240
HORIZON = 1.0
CENSOR_RATE = 0.18
rng = np.random.default_rng(SEED)

# K4 observation graph: six unordered taxon pairs.
edges = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)]
H = np.zeros((len(edges), 4))
for e, (a,b) in enumerate(edges):
    H[e,a] = H[e,b] = 1.0
W = null_space(H.T)             # orthonormal basis of ker(H^T)
assert W.shape == (6, 2)
assert np.linalg.norm(H.T @ W) < 1e-10
assert np.linalg.norm(W.T @ W - np.eye(2)) < 1e-10

# Synthetic longitudinal graph-signature states and velocities.
group = rng.binomial(1, 0.5, N)
q0 = rng.normal(0.0, 0.45, (N, 2))
velocity = np.column_stack((
    rng.normal(0.0, 0.35, N) + 0.85 * group,
    rng.normal(0.0, 0.35, N) - 0.35 * group
))
q1 = q0 + velocity

# Pair observations include unrestricted additive endpoint nuisance.
x0 = rng.normal(size=(N, 4))
x1 = rng.normal(size=(N, 4))
eps0 = rng.normal(0.0, 0.08, (N, 6))
eps1 = rng.normal(0.0, 0.08, (N, 6))
y0 = np.array([H @ x0[i] + W @ q0[i] + eps0[i] for i in range(N)])
y1 = np.array([H @ x1[i] + W @ q1[i] + eps1[i] for i in range(N)])
q0_hat = y0 @ W
q1_hat = y1 @ W
v_hat = q1_hat - q0_hat
phi = np.column_stack((q1_hat, v_hat))

# Event and independent censoring times.
hazard = np.exp(-1.35 + 1.05 * velocity[:, 0])
T = rng.exponential(1.0 / hazard)
C = rng.exponential(1.0 / CENSOR_RATE, N)
observed = np.minimum(T, C)
event = (T <= C).astype(int)
ascertainable = ((event == 1) & (observed <= HORIZON)) | (observed > HORIZON)
Z = ((event == 1) & (observed <= HORIZON)).astype(int)

# IPCW: event before h is weighted at its event time; event-free through h at h.
G = lambda u: np.exp(-CENSOR_RATE * np.asarray(u))
weights = np.zeros(N)
for i in range(N):
    if ascertainable[i]:
        weights[i] = 1.0 / G(min(observed[i], HORIZON))

def centroid(c, weighted=True):
    mask = ascertainable & (Z == c)
    w = weights[mask] if weighted else np.ones(mask.sum())
    return np.sum(w[:, None] * phi[mask], axis=0) / w.sum()

mu1, mu0 = centroid(1), centroid(0)
mu1_raw, mu0_raw = centroid(1, False), centroid(0, False)
d = mu1 - mu0

# Transparent regularized separation direction for the stability check.
S0 = np.cov(phi[ascertainable & (Z == 0)].T)
S1 = np.cov(phi[ascertainable & (Z == 1)].T)
Areg = 0.5 * (S0 + S1) + 0.05 * np.eye(phi.shape[1])
direction = d / np.sqrt(d @ Areg @ d)
midpoint = 0.5 * (mu1 + mu0)
score = (phi - midpoint) @ direction

# Numerical invariance and perturbation checks.
nuisance = np.array([H @ rng.normal(size=4) for _ in range(N)])
invariance_error = np.max(np.abs((y0 + nuisance) @ W - q0_hat))
projected_error = np.linalg.norm(eps0 @ W, axis=1)
raw_error = np.linalg.norm(eps0, axis=1)
bound_violation = np.max(projected_error - raw_error)

epsilon_phi = np.sqrt(2.0) * 0.03
score_bound = np.linalg.norm(direction) * epsilon_phi
perturbation = rng.normal(size=phi.shape)
perturbation = (perturbation /
                np.linalg.norm(perturbation, axis=1, keepdims=True)
                * epsilon_phi)
max_score_change = np.max(np.abs((phi + perturbation - midpoint) @ direction - score))

print(f"graph n,m,r = 4,6,{W.shape[1]}")
print(f"ascertainable = {ascertainable.sum()}")
print(f"events = {np.sum(ascertainable & (Z == 1))}")
print(f"non-events = {np.sum(ascertainable & (Z == 0))}")
print(f"censored before horizon = {(~ascertainable).sum()}")
print(f"weighted centroid separation = {np.linalg.norm(d):.4f}")
print(f"unweighted centroid separation = {np.linalg.norm(mu1_raw-mu0_raw):.4f}")
print(f"nuisance invariance error = {invariance_error:.3e}")
print(f"projected-error bound violation = {bound_violation:.3e}")
print(f"score perturbation bound = {score_bound:.4f}")
print(f"maximum tested score change = {max_score_change:.4f}")
assert invariance_error < 1e-10
assert bound_violation <= 1e-10
assert max_score_change <= score_bound + 1e-10
