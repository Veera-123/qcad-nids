"""Check the vectorised simulator against an explicit Qiskit circuit."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qkernel import states, ring_edges


def qiskit_state(x, gamma, reps):
    n = len(x)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for r in range(reps):
        # exp(i a Z) = RZ(-2a) up to global phase
        for i in range(n):
            qc.rz(-2 * gamma * x[i], i)
        for i, j in ring_edges(n):
            qc.cx(i, j)
            qc.rz(-2 * gamma ** 2 * x[i] * x[j], j)
            qc.cx(i, j)
        if r < reps - 1:
            qc.h(range(n))
    return Statevector(qc).data, qc


rng = np.random.default_rng(0)
worst = 0.0
for n in [2, 3, 4, 6, 8]:
    X = rng.uniform(-2, 2, size=(6, n))
    for g in [0.3, 1.0]:
        S = states(X, g, reps=2)
        Q = np.array([qiskit_state(x, g, 2)[0] for x in X])
        Kq = np.abs(Q.conj() @ Q.T) ** 2
        Ks = np.abs(S.conj() @ S.T) ** 2
        worst = max(worst, np.abs(Kq - Ks).max())
_, qc = qiskit_state(X[0], 1.0, 2)
print("max |K_qiskit - K_sim| =", worst)
print("8-qubit circuit depth:", qc.depth(), "ops:", dict(qc.count_ops()))

# standard Qiskit ZZFeatureMap (full entanglement, reps=2) against states(..., standard=True)
from qiskit.circuit.library import ZZFeatureMap
worst2 = 0.0
for n in [2, 4, 6]:
    X = rng.uniform(0, np.pi, size=(5, n))
    fm = ZZFeatureMap(n, reps=2, entanglement="full")
    Q = np.array([Statevector(fm.assign_parameters(x)).data for x in X])
    S = states(X, reps=2, standard=True)
    worst2 = max(worst2, np.abs(np.abs(Q.conj() @ Q.T) ** 2 - np.abs(S.conj() @ S.T) ** 2).max())
print("max |K_ZZFeatureMap - K_sim(standard)| =", worst2)
