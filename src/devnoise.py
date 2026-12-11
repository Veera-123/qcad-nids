"""QCAD under a device-calibrated noise model (C10).

The three projected-kernel circuits are executed with Qiskit Aer (density-matrix method) under an 8-qubit noise
model built from the IBM Torino calibration snapshot (gate errors, T1/T2 relaxation, readout errors and SWAP
routing overhead on the physical qubits chosen by the transpiler), 1,024 shots per circuit. Single-qubit expectations are estimated from
the measured bit strings. Calibration (gamma, beta) is re-run under this noise; results are compared with
exact expectations and with shot noise only, on identical subsets.

usage: python devnoise.py <dataset> <first_seed> <last_seed>
"""
import paths as _P
import json, sys, time, os
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeTorino
from sklearn.svm import OneClassSVM
from sklearn.metrics import roc_auc_score
from data import make_split
from qcad import permute_columns, _auc, ProjectedQK, BETA_GRID
from resources import projected_circuits, ring
from run_main import metrics

R = str(_P.RESULTS) + "/"
N_Q, SHOTS, NU = 8, 1024, 0.05
G_GRID = [0.05, 0.1, 0.5, 1.0]
M_TR, M_VA, N_TE = 500, 250, 500          # per class in the test set -> 1,000 test flows


def device_noise_model(seed=7):
    """8-qubit noise model built from the IBM Torino calibration snapshot.

    The logical ring circuit is placed on the physical qubits chosen by the transpiler for Torino. Each logical
    qubit receives the SX error, readout error and T1/T2 of its physical qubit; each logical CX receives the CZ
    error and duration of the physical coupler, or, for edges that are not physically coupled, the error of
    (1 + 3s) CZ gates where s is the number of SWAPs needed (shortest-path distance minus one).
    """
    from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error, ReadoutError
    be = FakeTorino()
    t = be.target
    qc = projected_circuits(N_Q)["Z"]
    tq = transpile(qc, backend=be, optimization_level=3, seed_transpiler=seed)
    lay = tq.layout.initial_layout
    phys = [lay[qc.qubits[k]] for k in range(N_Q)]
    cmap = be.coupling_map
    cz_err = np.median([v.error for v in t["cz"].values() if v is not None and v.error is not None])
    cz_dur = np.median([v.duration for v in t["cz"].values() if v is not None and v.duration is not None])
    nm = NoiseModel(basis_gates=["cx", "rz", "sx", "x", "measure"])
    info = dict(physical_qubits=phys, edges={})
    T = {}
    for k, p in enumerate(phys):
        qp = t.qubit_properties[p]
        T1, T2 = qp.t1, min(qp.t2, 2 * qp.t1)
        sx = t["sx"][(p,)]
        e1 = depolarizing_error(sx.error, 1).compose(thermal_relaxation_error(T1, T2, sx.duration))
        nm.add_quantum_error(e1, ["sx", "x"], [k])
        ro = t["measure"][(p,)].error
        nm.add_readout_error(ReadoutError([[1 - ro, ro], [ro, 1 - ro]]), [k])
        T[k] = (T1, T2)
        info.setdefault("qubits", []).append(dict(phys=int(p), sx_error=sx.error, readout_error=ro, T1=T1, T2=T2))
    for (i, j) in ring(N_Q):
        pi, pj = phys[i], phys[j]
        if (pi, pj) in t["cz"] or (pj, pi) in t["cz"]:
            pr = t["cz"].get((pi, pj)) or t["cz"].get((pj, pi))
            e, dur, sw = pr.error, pr.duration, 0
        else:
            sw = cmap.distance(pi, pj) - 1
            e, dur, sw = 1 - (1 - cz_err) ** (1 + 3 * sw), (1 + 3 * sw) * cz_dur, sw
        err = depolarizing_error(e, 2).compose(
            thermal_relaxation_error(*T[i], dur).expand(thermal_relaxation_error(*T[j], dur)))
        nm.add_quantum_error(err, ["cx"], [i, j])
        info["edges"][f"{i}-{j}"] = dict(error=e, swaps=int(sw), duration=dur)
    return nm, info


class DeviceSim:
    def __init__(self, seed=0):
        self.nm, self.info = device_noise_model()
        self.sim = AerSimulator(method="density_matrix", noise_model=self.nm, seed_simulator=seed)
        self.circs = {b: transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=7)
                      for b, qc in projected_circuits(N_Q).items()}

    def angles(self, X, gamma):
        th = -2 * gamma * X
        ph = np.stack([-2 * gamma ** 2 * X[:, i] * X[:, j] for i, j in ring(N_Q)], axis=1)
        return th, ph

    def features(self, X, gamma):
        th, ph = self.angles(X, gamma)
        F = np.zeros((len(X), 3 * N_Q))
        for bi, b in enumerate("XYZ"):
            tq = self.circs[b]
            params = list(tq.parameters)
            idx = [(p.name.startswith("ph"), int(p.name.split("[")[1][:-1])) for p in params]
            binds = [tq.assign_parameters([ph[r, i] if isph else th[r, i] for isph, i in idx]) for r in range(len(X))]
            res = self.sim.run(binds, shots=SHOTS).result()
            for r in range(len(X)):
                ev, tot = np.zeros(N_Q), 0
                for bits, c in res.get_counts(r).items():
                    bits = bits.replace(" ", "")
                    ev += c * np.array([1 - 2 * int(bits[-1 - k]) for k in range(N_Q)]); tot += c
                F[r, [3 * k + bi for k in range(N_Q)]] = ev / tot
        return F


def exact_features(X, gamma, shots=None, seed=0):
    fe = ProjectedQK(gamma=gamma, shots=shots, seed=seed)
    F = fe.features(X)                          # order per qubit: X, Y, Z  (pauli_features)
    return F


def calib_and_eval(feats, y):
    best = None
    for g, F in feats.items():
        for b in BETA_GRID:
            m = OneClassSVM(gamma=b, nu=NU).fit(F["tr"])
            c = _auc(-m.decision_function(F["va"]), -m.decision_function(F["pa"]))
            if best is None or c > best[0]:
                best = (c, g, b, m)
    _, g, b, m = best
    st, sv = -m.decision_function(feats[g]["te"]), -m.decision_function(feats[g]["va"])
    res, _ = metrics(y, st, sv)
    return dict(gamma=g, beta=b, **res)


def main(name, s0, s1):
    out_f = R + f"review_devnoise_{name}.json"
    rows = json.load(open(out_f)) if os.path.exists(out_f) else []
    done = {r["seed"] for r in rows}
    dev = DeviceSim()
    for seed in range(s0, s1 + 1):
        if seed in done:
            continue
        t0 = time.time()
        s = make_split(name, seed, N_Q, m_train=M_TR, m_val=M_VA, n_test_norm=N_TE, n_test_att=N_TE)
        Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
        Xpa = permute_columns(Xva, np.random.default_rng(seed))
        r = dict(seed=seed)
        for mode in ["exact", "shots", "device"]:
            feats = {}
            for g in G_GRID:
                if mode == "device":
                    dev.sim.set_options(seed_simulator=seed)
                    feats[g] = {k: dev.features(X, g) for k, X in [("tr", Xtr), ("va", Xva), ("pa", Xpa), ("te", Xte)]}
                else:
                    sh = None if mode == "exact" else SHOTS
                    feats[g] = {k: exact_features(X, g, sh, seed + i) for i, (k, X) in enumerate([("tr", Xtr), ("va", Xva), ("pa", Xpa), ("te", Xte)])}
            r[mode] = calib_and_eval(feats, y)
        gr = None
        from qcad import calibrate_rbf
        gr = calibrate_rbf(Xtr, Xva, nu=NU, seed=seed)
        m = OneClassSVM(gamma=gr, nu=NU).fit(Xtr)
        r["rbf_pa"], _ = metrics(y, -m.decision_function(Xte), -m.decision_function(Xva))
        r["time_s"] = time.time() - t0
        rows.append(r)
        json.dump(rows, open(out_f, "w"), indent=1, default=float)
        print(name, seed, {k: (round(v["AUROC"], 4), v.get("gamma")) for k, v in r.items() if isinstance(v, dict)}, "%.0fs" % r["time_s"], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "time":
        dev = DeviceSim()
        s = make_split("NSL-KDD", 0, N_Q)
        t = time.time(); F = dev.features(s["Xtr"][:40], 0.5); dt = time.time() - t
        Fe = exact_features(s["Xtr"][:40], 0.5)
        print("sec per flow (3 circuits):", dt / 40)
        print("mean |device - exact| per feature:", np.abs(F - Fe).mean(), " corr:", np.corrcoef(F.ravel(), Fe.ravel())[0, 1])
        print("ratio of norms (shrinkage):", np.linalg.norm(F) / np.linalg.norm(Fe))
    else:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
