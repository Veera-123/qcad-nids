"""Vectorised statevector simulation of a second-order Pauli-Z (IQP / ZZ) feature map.

U(x) = [D(x) H^{(x)n}]^R , applied to |0...0>,
D(x) = exp( i * sum_i g*x_i Z_i  + i * sum_{(i,j) in E} g^2 * x_i x_j Z_i Z_j )

g is the kernel bandwidth.  D(x) is diagonal in the computational basis, and
H^{(x)n} is the Walsh-Hadamard transform, so the full state is obtained with
O(R * n * 2^n) operations per sample.  The fidelity kernel is
k(x, x') = |<psi(x)|psi(x')>|^2.
"""
import numpy as np


def ring_edges(n):
    if n < 2:
        return []
    if n == 2:
        return [(0, 1)]
    return [(i, (i + 1) % n) for i in range(n)]


def z_signs(n):
    """z[b, i] = +1 if bit i of basis index b is 0, else -1 (qubit 0 = least significant bit)."""
    b = np.arange(2 ** n)[:, None]
    bits = (b >> np.arange(n)[None, :]) & 1
    return (1 - 2 * bits).astype(np.float64)


def fwht(a):
    """Normalised Walsh-Hadamard transform along the last axis (in place on a copy)."""
    a = a.copy()
    d = a.shape[-1]
    h = 1
    while h < d:
        a = a.reshape(a.shape[:-1] + (d // (2 * h), 2, h))
        x = a[..., 0, :].copy()
        y = a[..., 1, :]
        a[..., 0, :] = x + y
        a[..., 1, :] = x - y
        a = a.reshape(a.shape[:-3] + (d,))
        h *= 2
    return a / np.sqrt(d)


def full_edges(n):
    return [(i, j) for i in range(n) for j in range(i + 1, n)]


def states(X, gamma=1.0, reps=2, batch=512, dtype=np.complex128, standard=False):
    """Return the feature-map statevectors for every row of X (shape N x 2^n).

    standard=True reproduces Qiskit's ZZFeatureMap (full entanglement):
    phi_i = x_i, phi_ij = (pi - x_i)(pi - x_j); inputs are expected in [0, pi].
    """
    X = np.asarray(X, dtype=np.float64)
    N, n = X.shape
    Z = z_signs(n)                      # 2^n x n
    E = full_edges(n) if standard else ring_edges(n)
    ZZ = np.stack([Z[:, i] * Z[:, j] for i, j in E], axis=1) if E else np.zeros((2 ** n, 0))
    out = np.empty((N, 2 ** n), dtype=dtype)
    for s in range(0, N, batch):
        xb = X[s:s + batch]
        if standard:
            pair = np.stack([(np.pi - xb[:, i]) * (np.pi - xb[:, j]) for i, j in E], axis=1)
            phase = xb @ Z.T + pair @ ZZ.T
        else:
            pair = np.stack([xb[:, i] * xb[:, j] for i, j in E], axis=1) if E else np.zeros((len(xb), 0))
            phase = gamma * xb @ Z.T + gamma ** 2 * pair @ ZZ.T          # B x 2^n
        D = np.exp(1j * phase)
        psi = np.full((len(xb), 2 ** n), 1.0 / np.sqrt(2 ** n), dtype=np.complex128)  # H|0>
        for r in range(reps):
            psi = D * psi
            if r < reps - 1:
                psi = fwht(psi)
        out[s:s + batch] = psi
    return out


def fidelity_kernel(SA, SB):
    return np.abs(SA.conj() @ SB.T) ** 2


def kernel(XA, XB=None, gamma=1.0, reps=2):
    SA = states(XA, gamma, reps)
    SB = SA if XB is None else states(XB, gamma, reps)
    return fidelity_kernel(SA, SB)


def shot_noise(K, shots, rng):
    """Finite-shot estimate: the compute-uncompute circuit returns |0..0> with probability k."""
    if shots is None:
        return K
    Kc = np.clip(K, 0.0, 1.0)
    return rng.binomial(shots, Kc) / shots


def depolarize(K, p, n_qubits, depth_layers):
    """Global depolarising model: k -> (1-p)^L k + (1 - (1-p)^L) / 2^n."""
    if p == 0:
        return K
    f = (1 - p) ** depth_layers
    return f * K + (1 - f) / 2 ** n_qubits


def pauli_features(S, n):
    """Single-qubit reduced-state expectations <X_k>, <Y_k>, <Z_k> for each statevector (N x 3n)."""
    N = S.shape[0]
    idx = np.arange(2 ** n)
    P = np.abs(S) ** 2
    feats = []
    for k in range(n):
        bit = (idx >> k) & 1
        z = (P * (1 - 2 * bit)).sum(1)
        i0 = idx[bit == 0]
        i1 = i0 | (1 << k)
        c = (S[:, i0].conj() * S[:, i1]).sum(1)   # <0|rho_k|1> summed
        feats += [2 * c.real, 2 * c.imag, z]
    return np.stack(feats, axis=1)
