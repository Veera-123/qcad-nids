"""Run QCAD's projected-kernel circuits on IBM Quantum hardware (or a local simulator) and evaluate the detector.

Every flow needs three circuits (X, Y and Z measurement settings). The script builds them, transpiles them for the
chosen backend, submits them with SamplerV2 in batches, turns the counts into single-qubit expectations, calibrates
(gamma, beta) with the permutation criterion on the measured features, and reports test metrics.

Hardware use (needs an IBM Quantum account):
    export QISKIT_IBM_TOKEN=<your token>        # and optionally QISKIT_IBM_INSTANCE=<crn or hub/group/project>
    python run_ibm_hardware.py --dataset NSL-KDD --backend ibm_torino --train 200 --val 100 --test 200 --shots 1024

Local check without an account:
    python run_ibm_hardware.py --backend aer --train 60 --val 30 --test 60

Circuit budget = 3 settings x (train + 2*val + test) flows x |gamma grid|; with the defaults above on hardware this is
3 x 600 x 3 = 5,400 circuits of 1,024 shots. Reduce --gammas to one value (e.g. --gammas 0.05) to fit a small allocation.
"""
import argparse, json, os, time
import numpy as np
from qiskit import transpile
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from sklearn.svm import OneClassSVM
from data import make_split
from qcad import permute_columns, _auc, BETA_GRID
from resources import projected_circuits, ring
from run_main import metrics


def get_backend(name):
    if name == "aer":
        from qiskit_aer import AerSimulator
        return AerSimulator(), True
    from qiskit_ibm_runtime import QiskitRuntimeService
    kw = {"token": os.environ["QISKIT_IBM_TOKEN"]} if "QISKIT_IBM_TOKEN" in os.environ else {}
    if "QISKIT_IBM_INSTANCE" in os.environ:
        kw["instance"] = os.environ["QISKIT_IBM_INSTANCE"]
    svc = QiskitRuntimeService(channel="ibm_quantum_platform", **kw)
    return (svc.least_busy(operational=True, simulator=False) if name == "least_busy" else svc.backend(name)), False


class HardwareFeatures:
    def __init__(self, backend, local, n, shots, batch):
        self.n, self.shots, self.batch, self.local = n, shots, batch, local
        self.backend = backend
        pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=7)
        self.circs = {b: pm.run(qc) for b, qc in projected_circuits(n).items()}
        if local:
            self.sampler = None
        else:
            from qiskit_ibm_runtime import SamplerV2
            self.sampler = SamplerV2(mode=backend)
        self.job_ids = []

    def _bind(self, tq, th, ph):
        idx = [(p.name.startswith("ph"), int(p.name.split("[")[1][:-1])) for p in tq.parameters]
        return np.array([[ph[r, i] if isph else th[r, i] for isph, i in idx] for r in range(len(th))])

    def features(self, X, gamma):
        n = self.n
        th = -2 * gamma * X
        ph = np.stack([-2 * gamma ** 2 * X[:, i] * X[:, j] for i, j in ring(n)], axis=1)
        F = np.zeros((len(X), 3 * n))
        for bi, b in enumerate("XYZ"):
            tq = self.circs[b]
            vals = self._bind(tq, th, ph)
            for s in range(0, len(X), self.batch):
                v = vals[s:s + self.batch]
                if self.local:
                    circs = [tq.assign_parameters(row) for row in v]
                    res = self.backend.run(circs, shots=self.shots).result()
                    counts = [res.get_counts(i) for i in range(len(circs))]
                else:
                    job = self.sampler.run([(tq, v)], shots=self.shots)
                    self.job_ids.append(job.job_id())
                    reg = job.result()[0].data.meas          # measure_all() names the classical register "meas"
                    counts = [reg.get_counts(i) for i in range(len(v))]
                for r, c in enumerate(counts):
                    ev, tot = np.zeros(n), 0
                    for bits, k in c.items():
                        bits = bits.replace(" ", "")
                        ev += k * np.array([1 - 2 * int(bits[-1 - q]) for q in range(n)]); tot += k
                    F[s + r, [3 * q + bi for q in range(n)]] = ev / tot
        return F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="NSL-KDD", choices=["NSL-KDD", "UNSW-NB15", "Edge-IIoTset"])
    ap.add_argument("--backend", default="aer", help="aer | least_busy | <IBM backend name>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--qubits", type=int, default=8)
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--val", type=int, default=100)
    ap.add_argument("--test", type=int, default=200, help="test flows per class")
    ap.add_argument("--shots", type=int, default=1024)
    ap.add_argument("--gammas", default="0.05,0.5,1.0")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--out", default="ibm_hardware_result.json")
    a = ap.parse_args()
    backend, local = get_backend(a.backend)
    s = make_split(a.dataset, a.seed, a.qubits, m_train=a.train, m_val=a.val, n_test_norm=a.test, n_test_att=a.test)
    Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
    Xpa = permute_columns(Xva, np.random.default_rng(a.seed))
    hw = HardwareFeatures(backend, local, a.qubits, a.shots, a.batch)
    t0 = time.time()
    best = None
    for g in [float(v) for v in a.gammas.split(",")]:
        F = {k: hw.features(X, g) for k, X in [("tr", Xtr), ("va", Xva), ("pa", Xpa), ("te", Xte)]}
        for b in BETA_GRID:
            m = OneClassSVM(gamma=b, nu=0.05).fit(F["tr"])
            c = _auc(-m.decision_function(F["va"]), -m.decision_function(F["pa"]))
            if best is None or c > best[0]:
                best = (c, g, b, -m.decision_function(F["te"]), -m.decision_function(F["va"]))
    c, g, b, st, sv = best
    res, _ = metrics(y, st, sv)
    out = dict(dataset=a.dataset, backend=str(getattr(backend, "name", backend)), seed=a.seed, gamma=g, beta=b,
               criterion=c, shots=a.shots, n_train=a.train, n_val=a.val, n_test=int(len(y)),
               wall_time_s=time.time() - t0, job_ids=hw.job_ids, **res)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
