"""E2 bandwidth sweep, E3 qubit scaling, E4 shots / depolarising noise, E5 training-set size."""
import paths as _P
import json, sys, time, warnings
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from data import make_split
from qcad import (FidelityOCSVM, ProjectedQK, calibrate_fidelity, calibrate_projected, calibrate_rbf,
                  offdiag_stats, permute_columns, _auc, GAMMA_GRID, BETA_GRID)

warnings.filterwarnings("ignore")
OUT = str(_P.RESULTS) + "/"
NU = 0.05
DATASETS = ["NSL-KDD", "UNSW-NB15"]
QG = [0.05, 0.1, 0.2, 0.5, 1.0]   # reduced gamma grid for the noisy re-calibrations


def sweep(seeds=range(5)):
    rows = []
    for name in DATASETS:
        for seed in seeds:
            s = make_split(name, seed, 8)
            Xpa = permute_columns(s["Xva"], np.random.default_rng(seed))
            for g in GAMMA_GRID:
                st = offdiag_stats(s["Xtr"], g, seed=seed)
                m = FidelityOCSVM(gamma=g, nu=NU).fit(s["Xtr"])
                fa = roc_auc_score(s["yte"], m.score(s["Xte"]))
                fc = _auc(m.score(s["Xva"]), m.score(Xpa))
                fe = ProjectedQK(gamma=g)
                Ftr, Fva, Fpa, Fte = (fe.features(X) for X in (s["Xtr"], s["Xva"], Xpa, s["Xte"]))
                best = None
                for b in BETA_GRID:
                    mm = OneClassSVM(gamma=b, nu=NU).fit(Ftr)
                    c = _auc(-mm.decision_function(Fva), -mm.decision_function(Fpa))
                    if best is None or c > best[0]:
                        best = (c, b, roc_auc_score(s["yte"], -mm.decision_function(Fte)))
                rows.append(dict(dataset=name, seed=seed, gamma=g, fqk_auroc=fa, fqk_crit=fc,
                                 pqk_auroc=best[2], pqk_crit=best[0], pqk_beta=best[1], **st))
            print("sweep", name, seed, flush=True)
    json.dump(rows, open(OUT + "sweep.json", "w"), default=float, indent=1)


def qubits(ns=(4, 6, 8, 10, 12), seeds=range(3)):
    rows = []
    for name in DATASETS:
        for n in ns:
            for seed in seeds:
                t = time.time()
                s = make_split(name, seed, n)
                Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
                r = dict(dataset=name, n=n, seed=seed, evr=float(s["evr"]))
                st = offdiag_stats(Xtr, 1.0, seed=seed)
                r.update(var_g1=st["var"], mean_g1=st["mean"])
                r["fqk_g1"] = roc_auc_score(y, FidelityOCSVM(gamma=1.0, nu=NU).fit(Xtr).score(Xte))
                gf, _ = calibrate_fidelity(Xtr, Xva, nu=NU, shots=1024, seed=seed)
                r["fqk_pa"], r["fqk_pa_gamma"] = roc_auc_score(y, FidelityOCSVM(gamma=gf, nu=NU).fit(Xtr).score(Xte)), gf
                st = offdiag_stats(Xtr, gf, seed=seed)
                r.update(var_pa=st["var"], mean_pa=st["mean"])
                g, b, _ = calibrate_projected(Xtr, Xva, nu=NU, seed=seed)
                r["qcad"], r["qcad_gamma"], r["qcad_beta"] = roc_auc_score(
                    y, ProjectedQK(gamma=g, beta=b, nu=NU).fit(Xtr).score(Xte)), g, b
                gr = calibrate_rbf(Xtr, Xva, nu=NU, seed=seed)
                r["rbf_pa"] = roc_auc_score(y, -OneClassSVM(gamma=gr, nu=NU).fit(Xtr).decision_function(Xte))
                r["time_s"] = time.time() - t
                rows.append(r)
                print("qubits", name, n, seed, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)},
                      flush=True)
                json.dump(rows, open(OUT + f"qubits{SUFFIX}.json", "w"), default=float, indent=1)


def noise(seeds=range(3)):
    rows = []
    shots_list = [16, 64, 256, 1024, 4096, None]
    p_list = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
    for name in DATASETS:
        for seed in seeds:
            s = make_split(name, seed, 8)
            Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
            g_free, _ = calibrate_fidelity(Xtr, Xva, nu=NU, shots=None, seed=seed)
            for S in shots_list:
                r = dict(dataset=name, seed=seed, shots=S if S else 0, p=0.0)
                r["fqk_noguard"] = roc_auc_score(y, FidelityOCSVM(gamma=g_free, nu=NU, shots=S, seed=seed).fit(Xtr).score(Xte))
                gg, _ = calibrate_fidelity(Xtr, Xva, nu=NU, shots=S, seed=seed)
                r["fqk_guard"], r["guard_gamma"] = roc_auc_score(
                    y, FidelityOCSVM(gamma=gg, nu=NU, shots=S, seed=seed).fit(Xtr).score(Xte)), gg
                g, b, _ = calibrate_projected(Xtr, Xva, gamma_grid=QG, nu=NU, shots=S, seed=seed)
                r["qcad"] = roc_auc_score(y, ProjectedQK(gamma=g, beta=b, nu=NU, shots=S, seed=seed).fit(Xtr).score(Xte))
                rows.append(r)
            gg, _ = calibrate_fidelity(Xtr, Xva, nu=NU, shots=1024, seed=seed)
            for p in p_list:
                r = dict(dataset=name, seed=seed, shots=1024, p=p)
                r["fqk_guard"] = roc_auc_score(
                    y, FidelityOCSVM(gamma=gg, nu=NU, shots=1024, p_depol=p, seed=seed).fit(Xtr).score(Xte))
                g, b, _ = calibrate_projected(Xtr, Xva, gamma_grid=QG, nu=NU, shots=1024, p_depol=p, seed=seed)
                r["qcad"] = roc_auc_score(
                    y, ProjectedQK(gamma=g, beta=b, nu=NU, shots=1024, p_depol=p, seed=seed).fit(Xtr).score(Xte))
                rows.append(r)
            print("noise", name, seed, flush=True)
            json.dump(rows, open(OUT + f"noise{SUFFIX}.json", "w"), default=float, indent=1)


def trainsize(sizes=(250, 500, 1000, 2000), seeds=range(3)):
    rows = []
    for name in DATASETS:
        for m_tr in sizes:
            for seed in seeds:
                s = make_split(name, seed, 8, m_train=m_tr)
                Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
                r = dict(dataset=name, m=m_tr, seed=seed)
                t = time.time(); g, b, _ = calibrate_projected(Xtr, Xva, nu=NU, seed=seed)
                r["qcad"] = roc_auc_score(y, ProjectedQK(gamma=g, beta=b, nu=NU).fit(Xtr).score(Xte)); r["qcad_t"] = time.time() - t
                t = time.time(); gf, _ = calibrate_fidelity(Xtr, Xva, nu=NU, shots=1024, seed=seed)
                r["fqk_pa"] = roc_auc_score(y, FidelityOCSVM(gamma=gf, nu=NU).fit(Xtr).score(Xte)); r["fqk_t"] = time.time() - t
                gr = calibrate_rbf(Xtr, Xva, nu=NU, seed=seed)
                r["rbf_pa"] = roc_auc_score(y, -OneClassSVM(gamma=gr, nu=NU).fit(Xtr).decision_function(Xte))
                r["iforest"] = roc_auc_score(y, -IsolationForest(n_estimators=200, random_state=seed).fit(Xtr).decision_function(Xte))
                rows.append(r)
                print("size", name, m_tr, seed, flush=True)
            json.dump(rows, open(OUT + f"trainsize{SUFFIX}.json", "w"), default=float, indent=1)


SUFFIX = ""

if __name__ == "__main__":
    # usage: run_extra.py <experiment> [first_seed last_seed]  -> seeds first..last, written to <exp>_s<first>-<last>.json
    fn = {"sweep": sweep, "qubits": qubits, "noise": noise, "trainsize": trainsize}[sys.argv[1]]
    if len(sys.argv) > 3:
        a, b = int(sys.argv[2]), int(sys.argv[3])
        SUFFIX = f"_s{a}-{b}"
        fn(seeds=range(a, b + 1))
    else:
        fn()
