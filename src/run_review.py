"""Experiments added in response to the review (C2, C4, C5, C6, C8, C11 and the cost part of C9).

usage: python run_review.py <experiment> [dataset ...]
experiments: baselines | fulltest | audit | fpr | pa | category | cost
All experiments reuse the seeded splits of run_main.py and, where a calibrated setting is needed,
the setting stored in results/main_<dataset>.json, so no test label is ever used for selection.
"""
import paths as _P
import json, sys, time, warnings, tracemalloc, pickle
import numpy as np
from scipy.stats import spearmanr, ks_2samp
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import roc_auc_score
from pyod.models.ecod import ECOD
from pyod.models.copod import COPOD
from pyod.models.knn import KNN
from pyod.models.hbos import HBOS
from pyod.models.gmm import GMM
from pyod.models.kde import KDE
from pyod.models.pca import PCA as PCAOD
from pyod.models.mcd import MCD
from data import make_split
from qcad import (FidelityOCSVM, ProjectedQK, calibrate_rbf, permute_columns, _auc, GAMMA_GRID, BETA_GRID,
                  RBF_GRID)
from run_main import metrics, StandardZZ, AE, KDD_CAT

warnings.filterwarnings("ignore")
R = str(_P.RESULTS) + "/"
DATASETS = ["NSL-KDD", "UNSW-NB15", "Edge-IIoTset"]
NU, SEEDS = 0.05, range(10)


def main_info(name):
    return {r["seed"]: r["info"] for r in json.load(open(R + f"main_{name}.json"))}


def categories(name, atk):
    return atk if name != "NSL-KDD" else np.array([KDD_CAT.get(a, "Normal") for a in atk])


def calibrated_models(info):
    """The three PA-calibrated detectors, rebuilt with the settings selected in the main run."""
    return {"QCAD (proposed)": lambda: ProjectedQK(gamma=info["qcad_gamma"], beta=info["qcad_beta"], nu=NU),
            "OCSVM-RBF + PA": lambda: _RBF(info["rbf_gamma"]),
            "FQK + PA": lambda: FidelityOCSVM(gamma=info["fqk_gamma"], nu=NU)}


class _RBF:
    def __init__(self, g):
        self.m = OneClassSVM(gamma=g, nu=NU)

    def fit(self, X):
        self.m.fit(X); return self

    def score(self, X):
        return -self.m.decision_function(X)


class _SK:
    def __init__(self, m, pyod=False):
        self.m, self.pyod = m, pyod

    def fit(self, X):
        self.m.fit(X); return self

    def score(self, X):
        return self.m.decision_function(X) if self.pyod else -self.m.decision_function(X)


# ------------------------------------------------------------------------------------------- inductive ECOD / COPOD
class InductiveECDF:
    """ECOD (Li et al. 2023) and COPOD with empirical distributions estimated from the training flows only.

    The PyOD implementations re-estimate the distributions on [training + scored batch], so a flow's score depends
    on the composition of the batch it is scored in. Here each flow is scored against the training ECDFs alone.
    """

    def __init__(self, kind="ecod"):
        self.kind = kind

    def fit(self, X):
        self.Xs = np.sort(X, axis=0)
        self.n = len(X)
        from scipy.stats import skew
        self.sk = np.sign(skew(X, axis=0))
        return self

    def score(self, X):
        n = self.n
        left = np.stack([np.searchsorted(self.Xs[:, j], X[:, j], side="right") for j in range(X.shape[1])], 1)
        right = np.stack([n - np.searchsorted(self.Xs[:, j], X[:, j], side="left") for j in range(X.shape[1])], 1)
        Ul = -np.log((left + 1) / (n + 1))
        Ur = -np.log((right + 1) / (n + 1))
        Us = np.where(self.sk < 0, Ul, Ur)
        O = np.maximum(np.maximum(Ul, Ur), Us) if self.kind == "ecod" else np.maximum(Us, (Ul + Ur) / 2)
        return O.sum(1)


def ecdf_fix(names):
    """Re-evaluate ECOD and COPOD inductively on the balanced and on the full test sets."""
    out = {}
    for name in names:
        rows = []
        for seed in SEEDS:
            r = dict(seed=seed)
            for full in (False, True):
                s = make_split(name, seed, 8, full_test=full)
                cats = categories(name, s["atk"])
                for kind in ("ecod", "copod"):
                    m = InductiveECDF(kind).fit(s["Xtr"])
                    res, p = metrics(s["yte"], m.score(s["Xte"]), m.score(s["Xva"]))
                    res["category_dr"] = {c: float(p[cats == c].mean()) for c in np.unique(cats)}
                    r[("full_" if full else "bal_") + kind] = res
            rows.append(r)
        out[name] = rows
        print("ecdf", name, {k: round(np.mean([x[k]["AUROC"] for x in rows]), 4) for k in rows[0] if k != "seed"}, flush=True)
    json.dump(out, open(R + "review_ecdf.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C2
def baselines(names):
    """Additional established unsupervised detectors on the same inputs and splits."""
    try:
        from pyod.models.deep_svdd import DeepSVDD
        have_dsvdd = True
    except Exception:
        have_dsvdd = False
    for name in names:
        rows = []
        for seed in SEEDS:
            s = make_split(name, seed, 8)
            Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
            dets = {"kNN (k=5)": _SK(KNN(n_neighbors=5), True), "HBOS": _SK(HBOS(), True),
                    "GMM (4 comp.)": _SK(GMM(n_components=4, random_state=seed), True),
                    "KDE": _SK(KDE(), True), "PCA reconstruction": _SK(PCAOD(n_components=4), True),
                    "MCD": _SK(MCD(random_state=seed), True)}
            if have_dsvdd:
                dets["Deep SVDD"] = _SK(DeepSVDD(n_features=8, epochs=50, random_state=seed, verbose=0), True)
            res = {}
            for k, m in dets.items():
                t = time.time(); m.fit(Xtr)
                res[k], _ = metrics(y, m.score(Xte), m.score(Xva)); res[k]["time_s"] = time.time() - t
            rows.append(dict(seed=seed, results=res))
            print("baselines", name, seed, {k: round(v["AUROC"], 4) for k, v in res.items()}, flush=True)
        json.dump(rows, open(R + f"review_baselines_{name}.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C5
def fulltest(names):
    """Same models and thresholds, evaluated on the complete official test file (natural class ratio)."""
    for name in names:
        info_all, rows = main_info(name), []
        for seed in SEEDS:
            info = info_all[seed]
            s = make_split(name, seed, 8, full_test=True)
            Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
            cats = categories(name, s["atk"])
            dets = {**{k: f() for k, f in calibrated_models(info).items()},
                    "FQK-ZZ (standard)": StandardZZ(),
                    "OCSVM-RBF": _SK(OneClassSVM(gamma="scale", nu=NU)),
                    "iForest": _SK(IsolationForest(n_estimators=200, random_state=seed)),
                    "LOF": _SK(LocalOutlierFactor(n_neighbors=20, novelty=True)),
                    "ECOD": _SK(ECOD(), True), "COPOD": _SK(COPOD(), True), "Autoencoder": AE()}
            res, catdr = {}, {}
            for k, m in dets.items():
                m.fit(Xtr)
                st, sv = m.score(Xte), m.score(Xva)
                res[k], p = metrics(y, st, sv)
                catdr[k] = {c: float(p[cats == c].mean()) for c in np.unique(cats)}
            rows.append(dict(seed=seed, n_test=int(len(y)), attack_frac=float(y.mean()), results=res, category_dr=catdr))
            print("fulltest", name, seed, len(y), {k: (round(v["AUROC"], 4), round(v["Precision"], 3))
                                                    for k, v in res.items() if k in ("QCAD (proposed)", "OCSVM-RBF + PA")}, flush=True)
        json.dump(rows, open(R + f"review_fulltest_{name}.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C4
def audit(names):
    """Index overlap, exact feature-vector duplicates across subsets, and a duplicate-free re-evaluation."""
    out = {}
    for name in names:
        info_all, rows = main_info(name), []
        for seed in SEEDS:
            s = make_split(name, seed, 8)
            key = lambda F: {r.tobytes() for r in np.round(F, 8)}
            ktr, kva = key(s["Ftr"]), key(s["Fva"])
            kte_rows = [r.tobytes() for r in np.round(s["Fte"], 8)]
            dup_te_tr = np.array([k in ktr for k in kte_rows])
            dup_te_va = np.array([k in kva for k in kte_rows])
            m = ProjectedQK(gamma=info_all[seed]["qcad_gamma"], beta=info_all[seed]["qcad_beta"], nu=NU).fit(s["Xtr"])
            sc = m.score(s["Xte"])
            keep = ~(dup_te_tr | dup_te_va)
            rows.append(dict(seed=seed, train_val_identical_vectors=len(ktr & kva),
                             test_identical_to_train=int(dup_te_tr.sum()), test_identical_to_val=int(dup_te_va.sum()),
                             test_identical_normal=int((dup_te_tr | dup_te_va)[s["yte"] == 0].sum()),
                             test_identical_attack=int((dup_te_tr | dup_te_va)[s["yte"] == 1].sum()),
                             auroc_all=roc_auc_score(s["yte"], sc), auroc_dedup=roc_auc_score(s["yte"][keep], sc[keep]),
                             n_test=int(len(sc)), n_test_dedup=int(keep.sum())))
        out[name] = rows
        r = rows[0]
        print("audit", name, {k: v for k, v in r.items()}, flush=True)
        print("   mean AUROC all %.4f dedup %.4f" % (np.mean([x["auroc_all"] for x in rows]), np.mean([x["auroc_dedup"] for x in rows])))
    json.dump(out, open(R + "review_audit.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C6
def fpr(names):
    """Why the realised FPR differs from the 5 % target: held-out vs test-file normal traffic."""
    from data import load_raw, Preprocessor
    out = {}
    qs = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    for name in names:
        info_all, rows = main_info(name), []
        tr, ytr, te, yte, atk, cat = load_raw(name)
        for seed in SEEDS:
            info = info_all[seed]
            s = make_split(name, seed, 8, full_test=True)
            pp = s["pp"]
            rng = np.random.default_rng(1000 + seed)
            # normal training-file flows outside the training and validation sets (same distribution as D_val)
            used = set(map(tuple, np.round(np.vstack([s["Ftr"], s["Fva"]]), 8)))
            cand = np.flatnonzero(ytr == 0)
            cand = rng.choice(cand, size=min(6000, len(cand)), replace=False)
            Fc = pp.full(tr.iloc[cand])
            fresh = [i for i, f in zip(cand, np.round(Fc, 8)) if tuple(f) not in used][:2000]
            Xho = pp.transform(tr.iloc[fresh])
            y = s["yte"]
            Xte_n, Xte_a = s["Xte"][y == 0], s["Xte"][y == 1]
            r = dict(seed=seed, n_holdout=len(fresh))
            for k, f in calibrated_models(info).items():
                if k == "FQK + PA":
                    continue
                m = f().fit(s["Xtr"])
                sv, sho, sn, sa = m.score(s["Xva"]), m.score(Xho), m.score(Xte_n), m.score(Xte_a)
                tau = np.quantile(sv, 0.95)
                d = dict(fpr_val_target=0.05, fpr_holdout_trainfile=float((sho > tau).mean()),
                         fpr_testfile_normal=float((sn > tau).mean()), dr=float((sa > tau).mean()),
                         ks_val_vs_testnormal=float(ks_2samp(sv, sn).statistic),
                         ks_val_vs_holdout=float(ks_2samp(sv, sho).statistic),
                         sweep=[dict(q=q, fpr=float((sn > np.quantile(sv, q)).mean()),
                                     dr=float((sa > np.quantile(sv, q)).mean())) for q in qs])
                # re-estimating tau from 500 unlabeled-but-clean test-period normal flows (disjoint from evaluation)
                idx = rng.permutation(len(sn))
                ref, ev = sn[idx[:500]], sn[idx[500:]]
                tau2 = np.quantile(ref, 0.95)
                d.update(fpr_recalibrated=float((ev > tau2).mean()), dr_recalibrated=float((sa > tau2).mean()))
                r[k] = d
            # distribution shift between training-file and test-file normal traffic (domain classifier)
            Xa = np.vstack([Xho, Xte_n[rng.choice(len(Xte_n), min(len(Xho), len(Xte_n)), replace=False)]])
            ya = np.r_[np.zeros(len(Xho)), np.ones(len(Xa) - len(Xho))]
            rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
            r["domain_auc_train_vs_test_normal"] = float(cross_val_score(rf, Xa, ya, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc").mean())
            rows.append(r)
            print("fpr", name, seed, {k: (round(v["fpr_holdout_trainfile"], 3), round(v["fpr_testfile_normal"], 3), round(v["fpr_recalibrated"], 3))
                                       for k, v in r.items() if isinstance(v, dict)}, "domainAUC %.3f" % r["domain_auc_train_vs_test_normal"], flush=True)
        out[name] = rows
    json.dump(out, open(R + "review_fpr.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C8
def make_pa(strategy, Xv, rng):
    if strategy == "Column permutation (QCAD)":
        return permute_columns(Xv, rng)
    if strategy == "Partial permutation (half of features)":
        P = permute_columns(Xv, rng)
        mask = rng.random(Xv.shape) < 0.5
        return np.where(mask, P, Xv)
    if strategy == "Uniform in bounding box":
        return rng.uniform(Xv.min(0), Xv.max(0), size=Xv.shape)
    if strategy == "Gaussian perturbation (sigma = 1)":
        return Xv + rng.normal(0, 1.0, Xv.shape)
    if strategy == "Gaussian perturbation (sigma = 0.3)":
        return Xv + rng.normal(0, 0.3, Xv.shape)
    raise ValueError(strategy)


PA_STRATS = ["Column permutation (QCAD)", "Partial permutation (half of features)", "Uniform in bounding box",
             "Gaussian perturbation (sigma = 1)", "Gaussian perturbation (sigma = 0.3)"]


def pa(names):
    out = {}
    for name in names:
        rows = []
        for seed in SEEDS:
            s = make_split(name, seed, 8)
            Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
            pas = {st: make_pa(st, Xva, np.random.default_rng(seed)) for st in PA_STRATS}
            feats = {}
            for g in GAMMA_GRID:
                fe = ProjectedQK(gamma=g)
                feats[g] = dict(tr=fe.features(Xtr), va=fe.features(Xva), te=fe.features(Xte),
                                pa={st: fe.features(P) for st, P in pas.items()})
            grid = {st: [] for st in PA_STRATS}
            for g in GAMMA_GRID:
                F = feats[g]
                for b in BETA_GRID:
                    m = OneClassSVM(gamma=b, nu=NU).fit(F["tr"])
                    sva, ste = -m.decision_function(F["va"]), -m.decision_function(F["te"])
                    a = roc_auc_score(y, ste)
                    for st in PA_STRATS:
                        grid[st].append((_auc(sva, -m.decision_function(F["pa"][st])), a, g, b))
            r = dict(seed=seed)
            # realism: kNN distance (to training normal flows) of validation normal, pseudo-anomalies and real attacks
            nn = NearestNeighbors(n_neighbors=5).fit(Xtr)
            kd = lambda X: nn.kneighbors(X)[0].mean(1)
            r["knn_dist_median"] = {"Validation normal": float(np.median(kd(Xva))),
                                    "Real attacks (test)": float(np.median(kd(Xte[y == 1]))),
                                    **{st: float(np.median(kd(P))) for st, P in pas.items()}}
            r["within_normal_range"] = {st: float(np.mean(np.all((P >= Xtr.min(0)) & (P <= Xtr.max(0)), axis=1))) for st, P in pas.items()}
            for st in PA_STRATS:
                G = np.array(grid[st])
                best = G[np.argmax(G[:, 0])]
                gr = []
                for gg in RBF_GRID:
                    mm = OneClassSVM(gamma=gg, nu=NU).fit(Xtr)
                    gr.append((_auc(-mm.decision_function(Xva), -mm.decision_function(pas[st])),
                               roc_auc_score(y, -mm.decision_function(Xte))))
                gr = np.array(gr)
                r[st] = dict(qcad_auroc=float(best[1]), qcad_gamma=float(best[2]), qcad_beta=float(best[3]),
                             spearman=float(spearmanr(G[:, 0], G[:, 1]).correlation),
                             rbf_auroc=float(gr[np.argmax(gr[:, 0]), 1]), oracle=float(G[:, 1].max()))
            rows.append(r)
            print("pa", name, seed, {st[:12]: (round(r[st]["qcad_auroc"], 4), round(r[st]["spearman"], 3)) for st in PA_STRATS}, flush=True)
        out[name] = rows
        json.dump(out, open(R + "review_pa.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C11
def category(names):
    out = {}
    for name in names:
        info_all, rows = main_info(name), []
        for seed in SEEDS:
            info = info_all[seed]
            s = make_split(name, seed, 8)
            Xtr, Xva, Xte, y = s["Xtr"], s["Xva"], s["Xte"], s["yte"]
            cats = categories(name, s["atk"])
            # detectors: uncalibrated PQK, calibrated QCAD, QCAD restricted to gamma >= 0.5, RBF+PA on all features
            tr_ = [t for t in info["qcad_trace"] if t["gamma"] >= 0.5]
            bq = max(tr_, key=lambda t: t["crit"])
            gF = calibrate_rbf(s["Ftr"], s["Fva"], nu=NU, seed=seed)
            dets = {"PQK (default)": (ProjectedQK(gamma=1.0, beta="scale", nu=NU), "X"),
                    "QCAD (proposed)": (ProjectedQK(gamma=info["qcad_gamma"], beta=info["qcad_beta"], nu=NU), "X"),
                    "QCAD, gamma >= 0.5": (ProjectedQK(gamma=bq["gamma"], beta=bq["beta"], nu=NU), "X"),
                    "OCSVM-RBF + PA, all features": (_RBF(gF), "F")}
            r = dict(seed=seed, auroc={}, dr={})
            for k, (m, sp) in dets.items():
                A, V, T = (s["Xtr"], s["Xva"], s["Xte"]) if sp == "X" else (s["Ftr"], s["Fva"], s["Fte"])
                m.fit(A)
                st, sv = m.score(T), m.score(V)
                tau = np.quantile(sv, 0.95)
                r["auroc"][k] = {c: float(roc_auc_score(np.r_[np.zeros((y == 0).sum()), np.ones((cats == c).sum())],
                                                        np.r_[st[y == 0], st[cats == c]])) for c in np.unique(cats) if c != "Normal"}
                r["dr"][k] = {c: float((st[cats == c] > tau).mean()) for c in np.unique(cats) if c != "Normal"}
            # supervised separability upper bound (analysis only: uses labels) and nearest-neighbour overlap
            r["sup_auc_full"], r["sup_auc_pca8"], r["nn_overlap"] = {}, {}, {}
            nnF = NearestNeighbors(n_neighbors=1).fit(s["Ftr"])
            d_norm = nnF.kneighbors(s["Fva"])[0][:, 0]
            thr = np.quantile(d_norm, 0.95)
            for c in np.unique(cats):
                if c == "Normal" or (cats == c).sum() < 10:
                    continue
                for key, (Tn, Ta) in {"sup_auc_full": (s["Fte"][y == 0], s["Fte"][cats == c]),
                                      "sup_auc_pca8": (Xte[y == 0], Xte[cats == c])}.items():
                    Xs = np.vstack([Tn, Ta]); ys = np.r_[np.zeros(len(Tn)), np.ones(len(Ta))]
                    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1)
                    k_ = min(5, int(ys.sum()))
                    r[key][c] = float(cross_val_score(rf, Xs, ys, cv=StratifiedKFold(k_, shuffle=True, random_state=seed), scoring="roc_auc").mean())
                da = nnF.kneighbors(s["Fte"][cats == c])[0][:, 0]
                r["nn_overlap"][c] = float((da <= thr).mean())
            rows.append(r)
            print("category", name, seed, flush=True)
        out[name] = rows
        json.dump(out, open(R + "review_category.json", "w"), default=float, indent=1)


# ------------------------------------------------------------------------------------------- C2/C9
def _size(obj):
    return len(pickle.dumps(obj))


def cost(names):
    out = {}
    for name in names:
        info_all, rows = main_info(name), []
        for seed in SEEDS:
            info = info_all[seed]
            s = make_split(name, seed, 8)
            Xtr, Xva, Xte = s["Xtr"], s["Xva"], s["Xte"]
            r = dict(seed=seed)
            for k, f in calibrated_models(info).items():
                m = f()
                tracemalloc.start()
                t0 = time.perf_counter(); m.fit(Xtr); t_fit = time.perf_counter() - t0
                _, peak_fit = tracemalloc.get_traced_memory(); tracemalloc.stop()
                tracemalloc.start()
                t0 = time.perf_counter(); m.score(Xte); t_inf = time.perf_counter() - t0
                _, peak_inf = tracemalloc.get_traced_memory(); tracemalloc.stop()
                inner = m.m if hasattr(m, "m") else m
                n_sv = int(len(inner.support_)) if hasattr(inner, "support_") else None
                if k == "FQK + PA":
                    model_bytes = m.S[m.sv].nbytes + m.m.dual_coef_.nbytes
                elif k == "QCAD (proposed)":
                    model_bytes = m.m.support_vectors_.nbytes + m.m.dual_coef_.nbytes
                else:
                    model_bytes = m.m.support_vectors_.nbytes + m.m.dual_coef_.nbytes
                r[k] = dict(fit_s=t_fit, infer_ms_per_flow=1000 * t_inf / len(Xte), peak_fit_MB=peak_fit / 2**20,
                            peak_infer_MB=peak_inf / 2**20, model_kB=model_bytes / 1024, n_sv=n_sv)
            # calibration wall time (grid search) for QCAD and RBF+PA
            t0 = time.perf_counter()
            from qcad import calibrate_projected
            calibrate_projected(Xtr, Xva, nu=NU, seed=seed)
            r["QCAD (proposed)"]["calib_s"] = time.perf_counter() - t0
            t0 = time.perf_counter(); calibrate_rbf(Xtr, Xva, nu=NU, seed=seed)
            r["OCSVM-RBF + PA"]["calib_s"] = time.perf_counter() - t0
            rows.append(r)
            print("cost", name, seed, {k: (round(v["fit_s"], 3), round(v["infer_ms_per_flow"], 4), v["n_sv"]) for k, v in r.items() if isinstance(v, dict)}, flush=True)
        out[name] = rows
    json.dump(out, open(R + "review_cost.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    exp = sys.argv[1]
    names = sys.argv[2:] or DATASETS
    {"baselines": baselines, "fulltest": fulltest, "audit": audit, "fpr": fpr, "pa": pa,
     "category": category, "cost": cost, "ecdf": ecdf_fix}[exp](names)
