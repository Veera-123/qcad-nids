"""E1 main comparison (10 seeds x 2 datasets, n = 8 qubits) + per-category detection rates."""
import paths as _P
import json, sys, time, warnings
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, \
    recall_score, matthews_corrcoef
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from data import make_split
from qcad import (FidelityOCSVM, ProjectedQK, calibrate_fidelity, calibrate_projected, calibrate_rbf,
                  offdiag_stats, GAMMA_GRID, BETA_GRID)
from qkernel import states, fidelity_kernel

warnings.filterwarnings("ignore")
N_QUBITS, NU, SHOTS = 8, 0.05, 1024
OUT = str(_P.RESULTS) + "/"

KDD_CAT = {}
for a in "back land neptune pod smurf teardrop apache2 udpstorm processtable mailbomb".split():
    KDD_CAT[a] = "DoS"
for a in "satan ipsweep nmap portsweep mscan saint".split():
    KDD_CAT[a] = "Probe"
for a in ("guess_passwd ftp_write imap phf multihop warezmaster warezclient spy xlock xsnoop "
          "snmpguess snmpgetattack sendmail named worm").split():
    KDD_CAT[a] = "R2L"
for a in "buffer_overflow loadmodule rootkit perl sqlattack xterm ps httptunnel".split():
    KDD_CAT[a] = "U2R"


def metrics(y, s_test, s_val):
    thr = np.quantile(s_val, 0.95)               # 5 % target false-alarm rate on normal validation flows
    p = (s_test > thr).astype(int)
    fpr = ((p == 1) & (y == 0)).sum() / (y == 0).sum()
    return dict(AUROC=roc_auc_score(y, s_test), AUPRC=average_precision_score(y, s_test),
                F1=f1_score(y, p), Precision=precision_score(y, p, zero_division=0),
                DR=recall_score(y, p), FPR=fpr, MCC=matthews_corrcoef(y, p)), p


class StandardZZ:
    """Conventional quantum kernel OC-SVM: min-max to [0, pi] + Qiskit ZZFeatureMap (full, reps=2)."""

    def fit(self, X):
        self.lo, self.hi = X.min(0), X.max(0)
        self.S = states(self._s(X), standard=True)
        self.m = OneClassSVM(kernel="precomputed", nu=NU).fit(fidelity_kernel(self.S, self.S))
        return self

    def _s(self, X):
        return np.clip((X - self.lo) / (self.hi - self.lo + 1e-12), 0, 1) * np.pi

    def score(self, X):
        return -self.m.decision_function(fidelity_kernel(states(self._s(X), standard=True), self.S))


class AE:
    def fit(self, X):
        self.m = MLPRegressor(hidden_layer_sizes=(16, 4, 16), max_iter=500, random_state=0,
                              early_stopping=True).fit(X, X)
        return self

    def score(self, X):
        return ((self.m.predict(X) - X) ** 2).sum(1)


def sk(m):
    return lambda X: -m.decision_function(X)


def run(name, seed):
    s = make_split(name, seed, N_QUBITS)
    Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
    cats = s["atk"] if name != "NSL-KDD" else np.array([KDD_CAT.get(a, "Normal") for a in s["atk"]])
    R, info, catdr = {}, {"evr": float(s["evr"])}, {}

    def add(key, scorer, t0):
        st, sv = scorer(Xte), scorer(Xva)
        R[key], p = metrics(y, st, sv)
        R[key]["time_s"] = time.time() - t0
        catdr[key] = {c: float(p[cats == c].mean()) for c in np.unique(cats)}

    t = time.time(); add("OCSVM-RBF", sk(OneClassSVM(gamma="scale", nu=NU).fit(Xtr)), t)
    t = time.time(); gr = calibrate_rbf(Xtr, Xva, nu=NU, seed=seed)
    add("OCSVM-RBF + PA", sk(OneClassSVM(gamma=gr, nu=NU).fit(Xtr)), t); info["rbf_gamma"] = gr
    t = time.time(); add("iForest", sk(IsolationForest(n_estimators=200, random_state=seed).fit(Xtr)), t)
    t = time.time(); add("LOF", sk(LocalOutlierFactor(n_neighbors=20, novelty=True).fit(Xtr)), t)
    t = time.time(); m = ECOD().fit(Xtr); add("ECOD", m.decision_function, t)
    t = time.time(); m = COPOD().fit(Xtr); add("COPOD", m.decision_function, t)
    t = time.time(); m = AE().fit(Xtr); add("Autoencoder", m.score, t)

    t = time.time(); m = StandardZZ().fit(Xtr); add("FQK-ZZ (standard)", m.score, t)
    t = time.time(); m = FidelityOCSVM(gamma=1.0, nu=NU).fit(Xtr); add("FQK (g=1)", m.score, t)
    t = time.time()
    gv = max(GAMMA_GRID, key=lambda g: offdiag_stats(Xtr, g, seed=seed)["var"])
    m = FidelityOCSVM(gamma=gv, nu=NU).fit(Xtr); add("FQK (max-variance g)", m.score, t); info["var_gamma"] = gv
    t = time.time(); gf, trace_f = calibrate_fidelity(Xtr, Xva, nu=NU, shots=SHOTS, seed=seed)
    m = FidelityOCSVM(gamma=gf, nu=NU).fit(Xtr); add("FQK + PA", m.score, t)
    info.update(fqk_gamma=gf, fqk_trace=trace_f, fqk_nsv=int(len(m.sv)))

    t = time.time(); m = ProjectedQK(gamma=1.0, beta="scale", nu=NU).fit(Xtr); add("PQK (default)", m.score, t)
    t = time.time(); g, b, trace_p = calibrate_projected(Xtr, Xva, nu=NU, seed=seed)
    m = ProjectedQK(gamma=g, beta=b, nu=NU).fit(Xtr); add("QCAD (proposed)", m.score, t)
    info.update(qcad_gamma=g, qcad_beta=b)
    t = time.time(); g2, b2, _ = calibrate_projected(Xtr, Xva, nu=NU, shots=SHOTS, seed=seed)
    m = ProjectedQK(gamma=g2, beta=b2, nu=NU, shots=SHOTS, seed=seed).fit(Xtr)
    add("QCAD (1024 shots)", m.score, t); info.update(qcad_shot_gamma=g2, qcad_shot_beta=b2)

    # oracle reference for the calibration study (uses test labels; NOT a competitor)
    orc, best = [], -1
    for gg in GAMMA_GRID:
        fe = ProjectedQK(gamma=gg); Ftr, Fte = fe.features(Xtr), fe.features(Xte)
        for bb in BETA_GRID:
            a = roc_auc_score(y, -OneClassSVM(gamma=bb, nu=NU).fit(Ftr).decision_function(Fte))
            orc.append(dict(gamma=gg, beta=bb, auroc=a))
            best = max(best, a)
    info["qcad_oracle_auroc"] = best
    info["qcad_grid_auroc"] = orc
    info["qcad_trace"] = trace_p
    return R, info, catdr


if __name__ == "__main__":
    names = sys.argv[1:] or ["NSL-KDD", "UNSW-NB15"]
    for name in names:
        allr = []
        for seed in range(10):
            t0 = time.time()
            R, info, catdr = run(name, seed)
            allr.append(dict(seed=seed, results=R, info=info, category_dr=catdr))
            print(name, seed, "QCAD %.4f (g=%s,b=%s, oracle %.4f) | RBF+PA %.4f | FQK+PA %.4f | %.0fs" % (
                R["QCAD (proposed)"]["AUROC"], info["qcad_gamma"], info["qcad_beta"],
                info["qcad_oracle_auroc"], R["OCSVM-RBF + PA"]["AUROC"], R["FQK + PA"]["AUROC"],
                time.time() - t0), flush=True)
        json.dump(allr, open(OUT + f"main_{name}.json", "w"), default=float, indent=1)
