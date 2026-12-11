"""Circuit resources of the QCAD feature map and of the two kernels (C9).

Builds the parameterised 8-qubit feature map U(x; gamma) of Eq. (4) in Qiskit, the three projected-kernel
measurement circuits and the fidelity compute-uncompute circuit, and reports qubits, depth and gate counts
(i) for an all-to-all device with basis {CX, RZ, SX, X} and (ii) after transpilation to the 133-qubit
IBM Torino (heavy-hex, CZ) backend model, including the estimated success probability (product of gate
and readout fidelities from the backend calibration snapshot).
"""
import paths as _P
import json
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit_ibm_runtime.fake_provider import FakeTorino

R = str(_P.RESULTS) + "/"


def ring(n):
    return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]


def feature_map(n, reps=2, name="a"):
    """Angles are free parameters: th[k] = -2*gamma*x_k, ph[e] = -2*gamma^2*x_j*x_k (Eq. 4 up to global phase)."""
    th, ph = ParameterVector(f"th_{name}", n), ParameterVector(f"ph_{name}", len(ring(n)))
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for r in range(reps):
        for k in range(n):
            qc.rz(th[k], k)
        for e, (i, j) in enumerate(ring(n)):
            qc.cx(i, j); qc.rz(ph[e], j); qc.cx(i, j)
        if r < reps - 1:
            qc.h(range(n))
    return qc, th, ph


def projected_circuits(n, reps=2):
    out = {}
    for basis in "ZXY":
        qc, th, ph = feature_map(n, reps)
        if basis == "X":
            qc.h(range(n))
        if basis == "Y":
            qc.sdg(range(n)); qc.h(range(n))
        qc.measure_all()
        out[basis] = qc
    return out


def fidelity_circuit(n, reps=2):
    a, _, _ = feature_map(n, reps, "a")
    b, _, _ = feature_map(n, reps, "b")
    qc = a.compose(b.inverse())
    qc.measure_all()
    return qc


def esp(tqc, backend):
    """Estimated success probability: product of (1 - error) over all gates and measurements."""
    t = backend.target
    p = 1.0
    for inst in tqc.data:
        name = inst.operation.name
        if name in ("barrier", "delay"):
            continue
        qargs = tuple(tqc.find_bit(q).index for q in inst.qubits)
        props = t[name].get(qargs) if name in t.operation_names else None
        if props is not None and props.error is not None:
            p *= 1 - props.error
    return p


def stats(qc, backend=None, seed=7):
    if backend is None:
        tq = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=3, seed_transpiler=seed)
    else:
        tq = transpile(qc, backend=backend, optimization_level=3, seed_transpiler=seed)
    ops = dict(tq.count_ops())
    two = sum(v for k, v in ops.items() if k in ("cx", "cz", "ecr", "swap"))
    one = sum(v for k, v in ops.items() if k not in ("cx", "cz", "ecr", "swap", "measure", "barrier", "delay"))
    d = dict(depth=tq.depth(), depth_2q=tq.depth(lambda i: i.operation.num_qubits == 2), two_qubit=two,
             one_qubit=one, measure=ops.get("measure", 0), ops={k: int(v) for k, v in ops.items()},
             active_qubits=len({tq.find_bit(q).index for inst in tq.data for q in inst.qubits}))
    if backend is not None:
        d["esp"] = esp(tq, backend)
    return d, tq


def main():
    be = FakeTorino()
    out = {"backend": be.name, "backend_qubits": be.num_qubits, "results": {}}
    for n in [4, 6, 8, 10, 12]:
        logical, _, _ = feature_map(n)
        lo = dict(logical.count_ops())
        res = {"logical_feature_map": dict(qubits=n, depth=logical.depth(), cx=int(lo.get("cx", 0)),
                                           rz=int(lo.get("rz", 0)), h=int(lo.get("h", 0)))}
        pc = projected_circuits(n)
        for b, qc in pc.items():
            res[f"projected_{b}_alltoall"], _ = stats(qc)
            res[f"projected_{b}_torino"], _ = stats(qc, be)
        fc = fidelity_circuit(n)
        res["fidelity_alltoall"], _ = stats(fc)
        res["fidelity_torino"], _ = stats(fc, be)
        out["results"][n] = res
        print(n, "logical", res["logical_feature_map"], "| PQK-X torino", {k: res["projected_X_torino"][k] for k in ("depth", "two_qubit", "one_qubit", "esp")},
              "| FQK torino", {k: res["fidelity_torino"][k] for k in ("depth", "two_qubit", "one_qubit", "esp")}, flush=True)
    json.dump(out, open(R + "review_resources.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
