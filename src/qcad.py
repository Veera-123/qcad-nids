"""QCAD: concentration-aware quantum kernel one-class anomaly detection.

Components
  * PA calibration: label-free hyper-parameter selection that separates held-out normal flows from
    column-permuted copies (pseudo-anomalies that keep every marginal and break feature dependencies).
  * Projected quantum kernel (PQK): one-qubit reduced-state features <X_k>,<Y_k>,<Z_k>, so the
    kernel needs 3 circuit settings per flow instead of one circuit per pair of flows.
  * Fidelity quantum kernel (FQK) with a shot-aware concentration guard (used as comparison and
    for the concentration analysis).
"""
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
from qkernel import states, fidelity_kernel, shot_noise, depolarize, pauli_features

GAMMA_GRID = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8]
BETA_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
RBF_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]


def n_edges(n):
    return 0 if n < 2 else (1 if n == 2 else n)


def permute_columns(X, rng):
    return np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])


def _auc(a, b):
    return roc_auc_score(np.r_[np.zeros(len(a)), np.ones(len(b))], np.r_[a, b])


# ----------------------------------------------------------------------------- fidelity kernel
class FidelityOCSVM:
    def __init__(self, gamma=1.0, nu=0.05, reps=2, shots=None, p_depol=0.0, seed=0):
        self.gamma, self.nu, self.reps, self.shots, self.p = gamma, nu, reps, shots, p_depol
        self.rng = np.random.default_rng(seed)

    def _k(self, SA, SB):
        K = fidelity_kernel(SA, SB)
        K = depolarize(K, self.p, self.n, 4 * self.reps * n_edges(self.n))
        return shot_noise(K, self.shots, self.rng)

    def fit(self, X):
        self.n = X.shape[1]
        self.S = states(X, self.gamma, self.reps)
        K = self._k(self.S, self.S)
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
        self.m = OneClassSVM(kernel="precomputed", nu=self.nu).fit(K)
        self.sv = self.m.support_
        self.circuits_train = len(X) * (len(X) - 1) // 2
        self.circuits_infer = len(self.sv)
        return self

    def score(self, X):
        Kt = self._k(states(X, self.gamma, self.reps), self.S[self.sv])
        return -(Kt @ self.m.dual_coef_.ravel() + self.m.intercept_[0])


def offdiag_stats(X, gamma, reps=2, max_n=400, seed=0):
    rng = np.random.default_rng(seed)
    Xs = X[rng.choice(len(X), min(max_n, len(X)), replace=False)]
    S = states(Xs, gamma, reps)
    K = fidelity_kernel(S, S)
    off = K[~np.eye(len(K), dtype=bool)]
    return dict(median=float(np.median(off)), mean=float(off.mean()), var=float(off.var()))


def calibrate_fidelity(Xtr, Xval, grid=GAMMA_GRID, nu=0.05, shots=None, kappa=10, seed=0):
    """PA criterion + shot-aware guard: keep g only if median off-diagonal kernel >= kappa/shots."""
    rng = np.random.default_rng(seed)
    Xpa = permute_columns(Xval, rng)
    tau = 0.0 if shots is None else kappa / shots
    trace = []
    for g in grid:
        st = offdiag_stats(Xtr, g, seed=seed)
        m = FidelityOCSVM(gamma=g, nu=nu, seed=seed).fit(Xtr)
        trace.append(dict(gamma=g, crit=_auc(m.score(Xval), m.score(Xpa)),
                          admissible=st["median"] >= tau, **st))
    ok = [t for t in trace if t["admissible"]] or trace[:1]
    return max(ok, key=lambda t: t["crit"])["gamma"], trace


# ----------------------------------------------------------------------------- projected kernel
class ProjectedQK:
    """Projected quantum kernel k(x,x') = exp(-beta * ||f(x) - f(x')||^2), f = one-qubit Pauli expectations.

    shots   : finite-shot estimate of every expectation (3 measurement settings per flow)
    p_depol : global depolarising strength per CNOT (expectations shrink by (1-p)^#CNOT)
    """

    def __init__(self, gamma=0.5, beta=1.0, nu=0.05, reps=2, shots=None, p_depol=0.0, seed=0):
        self.gamma, self.beta, self.nu, self.reps = gamma, beta, nu, reps
        self.shots, self.p, self.rng = shots, p_depol, np.random.default_rng(seed)

    def features(self, X):
        n = X.shape[1]
        F = pauli_features(states(X, self.gamma, self.reps), n)
        if self.p > 0:
            F = F * (1 - self.p) ** (2 * self.reps * n_edges(n))
        if self.shots is not None:
            pr = np.clip((1 + F) / 2, 0, 1)
            F = 2 * self.rng.binomial(self.shots, pr) / self.shots - 1
        return F

    def fit(self, X, F=None):
        F = self.features(X) if F is None else F
        self.m = OneClassSVM(gamma=self.beta, nu=self.nu).fit(F)
        self.circuits_train = 3 * len(X)
        self.circuits_infer = 3
        return self

    def score(self, X=None, F=None):
        F = self.features(X) if F is None else F
        return -self.m.decision_function(F)


def calibrate_projected(Xtr, Xval, gamma_grid=GAMMA_GRID, beta_grid=BETA_GRID, nu=0.05, shots=None,
                        p_depol=0.0, seed=0):
    """Joint label-free selection of the encoding bandwidth gamma and projection width beta."""
    rng = np.random.default_rng(seed)
    Xpa = permute_columns(Xval, rng)
    best, trace = None, []
    for g in gamma_grid:
        fe = ProjectedQK(gamma=g, shots=shots, p_depol=p_depol, seed=seed)
        Ftr, Fva, Fpa = fe.features(Xtr), fe.features(Xval), fe.features(Xpa)
        for b in beta_grid:
            m = OneClassSVM(gamma=b, nu=nu).fit(Ftr)
            c = _auc(-m.decision_function(Fva), -m.decision_function(Fpa))
            trace.append(dict(gamma=g, beta=b, crit=c))
            if best is None or c > best[0]:
                best = (c, g, b)
    return best[1], best[2], trace


def calibrate_rbf(Xtr, Xval, grid=RBF_GRID, nu=0.05, seed=0):
    """The same PA criterion applied to the classical RBF one-class SVM (fair classical baseline)."""
    rng = np.random.default_rng(seed)
    Xpa = permute_columns(Xval, rng)
    best = None
    for g in grid:
        m = OneClassSVM(gamma=g, nu=nu).fit(Xtr)
        c = _auc(-m.decision_function(Xval), -m.decision_function(Xpa))
        if best is None or c > best[0]:
            best = (c, g)
    return best[1]
