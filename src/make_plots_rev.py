"""Figures of the revised manuscript (vector PDF, Arial-type lettering, 174 mm width)."""
import paths as _P
import json, os, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import spearmanr
import make_plots_qmi as B
from make_plots_qmi import (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED, INK, MUTED, HATCH_FAM, HATCHES,
                            ORDER, LABEL, family)
from make_tables_rev import load_main
from review_stats import ci95
LABEL = {k: v.replace(" (ours)", "") for k, v in LABEL.items()}

warnings.filterwarnings("ignore")
R = str(_P.RESULTS) + "/"
F = str(_P.FIGURES) + "/"
os.makedirs(F, exist_ok=True)
DS = ["NSL-KDD", "UNSW-NB15", "Edge-IIoTset"]
W = 6.85


def save(fig, name):
    fig.savefig(F + name + ".pdf")
    plt.close(fig)
    print("saved", name)


def merged(name):
    rows = json.load(open(R + f"{name}.json"))
    p = R + f"{name}_s3-9.json"
    if os.path.exists(p):
        rows += json.load(open(p))
    return rows


def band(ax, x, vals, c, mk, ls, lab):
    m = np.array([ci95(v)[0] for v in vals]); h = np.array([ci95(v)[1] for v in vals])
    ax.plot(x, m, color=c, marker=mk, ls=ls, label=lab)
    ax.fill_between(x, m - h, m + h, color=c, alpha=0.15, lw=0)


# --------------------------------------------------------------------------------------------- Fig. AUROC
def fig_main(M):
    fig, axes = plt.subplots(1, 3, figsize=(W, 4.5), sharey=True)
    for ax, n in zip(axes, DS):
        d = M[n]
        mu = [np.mean([r["results"][k]["AUROC"] for r in d]) for k in ORDER]
        sd = [np.std([r["results"][k]["AUROC"] for r in d], ddof=1) for k in ORDER]
        y = np.arange(len(ORDER))
        bars = ax.barh(y, mu, xerr=sd, height=0.62, color=[family(k) for k in ORDER], edgecolor="white",
                       linewidth=0.8, error_kw=dict(ecolor=MUTED, lw=0.8, capsize=1.5))
        for b_, k in zip(bars, ORDER):
            b_.set_hatch(HATCH_FAM[family(k)])
        for yi, m, e in zip(y, mu, sd):
            ax.text(min(m + e + 0.01, 1.0), yi, f"{m:.3f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0.45, 1.12); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_title(n, fontweight="bold"); ax.set_xlabel("AUROC (mean ± s.d.)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(ORDER)))
    axes[0].set_yticklabels([LABEL.get(k, k).replace("(ours)", "").strip() + (" ‡" if k in ("ECOD", "COPOD") else "") for k in ORDER])
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor="white", hatch=HATCH_FAM[BLUE], label="Classical detectors"),
                        Patch(facecolor=ORANGE, edgecolor="white", hatch=HATCH_FAM[ORANGE], label="Quantum-kernel baselines"),
                        Patch(facecolor=AQUA, edgecolor="white", hatch=HATCH_FAM[AQUA], label="Proposed QCAD")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "auroc")


def fig_metrics(M):
    keys = ["iForest", "Autoencoder", "FQK-ZZ (standard)", "FQK + PA", "OCSVM-RBF + PA", "QCAD (proposed)"]
    cols = [BLUE, MAGENTA, ORANGE, YELLOW, VIOLET, AQUA]
    mets = ["AUPRC", "F1", "DR", "MCC"]
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.9), sharey=True)
    w = 0.13
    for ax, n in zip(axes, DS):
        for i, (k, c) in enumerate(zip(keys, cols)):
            mu = [np.mean([r["results"][k][m] for r in M[n]]) for m in mets]
            ax.bar(np.arange(4) + (i - 2.5) * w, mu, w * 0.92, color=c, label=LABEL.get(k, k), edgecolor="white", lw=0.4, hatch=HATCHES[i])
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["AUPRC", "F1", "DR", "MCC"])
        ax.set_ylim(0, 1.0); ax.set_title(n, fontweight="bold"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    save(fig, "metrics")


def fig_roc(M):
    from sklearn.metrics import roc_curve
    from sklearn.svm import OneClassSVM
    from sklearn.ensemble import IsolationForest
    from data import make_split
    from qcad import FidelityOCSVM, ProjectedQK
    from run_main import StandardZZ
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6))
    for ax, n in zip(axes, DS):
        info = M[n][0]["info"]
        s = make_split(n, 0, 8)
        Xtr, Xte, y = s["Xtr"], s["Xte"], s["yte"]
        curves = [("iForest", BLUE, "-", -IsolationForest(n_estimators=200, random_state=0).fit(Xtr).decision_function(Xte)),
                  ("FQK, ZZ map", ORANGE, "--", StandardZZ().fit(Xtr).score(Xte)),
                  ("FQK + PA", YELLOW, "-.", FidelityOCSVM(gamma=info["fqk_gamma"]).fit(Xtr).score(Xte)),
                  ("OCSVM-RBF + PA", VIOLET, ":", -OneClassSVM(gamma=info["rbf_gamma"], nu=0.05).fit(Xtr).decision_function(Xte)),
                  ("QCAD", AQUA, "-", ProjectedQK(gamma=info["qcad_gamma"], beta=info["qcad_beta"]).fit(Xtr).score(Xte))]
        for lab, c, ls, sc in curves:
            fpr, tpr, _ = roc_curve(y, sc)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.5, label=lab)
        ax.plot([0, 1], [0, 1], color="#b5b4ae", lw=0.8)
        ax.axvline(0.05, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("Detection rate")
        ax.set_title(n, fontweight="bold"); ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01)
    axes[2].legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#d0d0cc", fontsize=7)
    fig.tight_layout()
    save(fig, "roc")


def fig_calibration(M):
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7))
    for ax, n, c in zip(axes, DS, [BLUE, ORANGE, VIOLET]):
        xs, ys, rs, sel = [], [], [], []
        for r in M[n]:
            A = {(g["gamma"], g["beta"]): g["auroc"] for g in r["info"]["qcad_grid_auroc"]}
            cr = [t["crit"] for t in r["info"]["qcad_trace"]]
            au = [A[(t["gamma"], t["beta"])] for t in r["info"]["qcad_trace"]]
            xs += cr; ys += au; rs.append(spearmanr(cr, au).correlation)
            sel.append((r["results"]["QCAD (proposed)"]["AUROC"], r["info"]["qcad_oracle_auroc"]))
            b = int(np.argmax(cr))
            ax.scatter(cr[b], au[b], s=36, marker="*", color=INK, zorder=3)
        ax.scatter(xs, ys, s=6, color=c, alpha=0.35, linewidths=0)
        ax.set_xlabel("Criterion $J$"); ax.set_ylabel("Test AUROC")
        sel = np.array(sel)
        ax.set_title(f"{n}: ρ = {np.mean(rs):.3f}", fontweight="bold")
        ax.text(0.03, 0.97, f"selected {sel[:, 0].mean():.4f}\noracle   {sel[:, 1].mean():.4f}", transform=ax.transAxes,
                va="top", fontsize=7.5, family="monospace", color=INK)
    fig.legend(handles=[plt.Line2D([], [], ls="", marker="o", color=MUTED, ms=4, label="grid point (γ, β), 10 seeds"),
                        plt.Line2D([], [], ls="", marker="*", color=INK, ms=8, label="selected setting")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "calibration")


def fig_category(M):
    keys = ["iForest", "FQK-ZZ (standard)", "OCSVM-RBF + PA", "QCAD (proposed)"]
    cols = [BLUE, ORANGE, VIOLET, AQUA]
    E = json.load(open(R + "review_ecdf.json"))
    fig = plt.figure(figsize=(W, 5.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[4, 5], height_ratios=[1, 1.1])
    axes = {"NSL-KDD": fig.add_subplot(gs[0, 0]), "Edge-IIoTset": fig.add_subplot(gs[0, 1]), "UNSW-NB15": fig.add_subplot(gs[1, :])}
    for n, ax in axes.items():
        d = M[n]
        cats = [c for c in d[0]["category_dr"]["QCAD (proposed)"] if c != "Normal"]
        if n == "NSL-KDD":
            cats = [c for c in ["DoS", "Probe", "R2L", "U2R"] if c in cats]
        w = 0.2
        for i, (k, c) in enumerate(zip(keys, cols)):
            mu = [np.nanmean([r["category_dr"][k].get(ct, np.nan) for r in d]) for ct in cats]
            ax.bar(np.arange(len(cats)) + (i - 1.5) * w, mu, w * 0.92, color=c, label=LABEL.get(k, k).replace("(ours)", "").strip(),
                   edgecolor="white", lw=0.4, hatch=HATCHES[i])
        ax.set_xticks(np.arange(len(cats))); ax.set_xticklabels([{"Reconnaissance": "Recon."}.get(c, c.replace("_", " ")) for c in cats])
        ax.set_ylim(0, 1.05); ax.set_title(n, fontweight="bold"); ax.grid(axis="x", visible=False)
        ax.set_ylabel("Detection rate")
    h, l = axes["NSL-KDD"].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "category")


# --------------------------------------------------------------------------------------------- robustness (10 seeds)
def fig_qubits():
    Q = merged("qubits")
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.7))
    series = [("fqk_g1", ORANGE, "o", "--", "FQK (γ = 1)"), ("fqk_pa", YELLOW, "^", "-.", "FQK + PA"),
              ("rbf_pa", VIOLET, "D", ":", "OCSVM-RBF + PA"), ("qcad", AQUA, "s", "-", "QCAD")]
    for j, n in enumerate(DS[:2]):
        rows = [r for r in Q if r["dataset"] == n]
        N = sorted(set(r["n"] for r in rows))
        for k, c, mk, ls, lab in series:
            band(axes[j], N, [[r[k] for r in rows if r["n"] == q] for q in N], c, mk, ls, lab)
        axes[j].set_xticks(N); axes[j].set_xlabel("Number of qubits $n$"); axes[j].set_ylabel("Test AUROC")
        axes[j].set_title(f"({'ab'[j]}) {n}", fontweight="bold"); axes[j].set_ylim(*[(0.75, 1.0), (0.5, 0.95)][j])
    axes[1].legend(loc="lower right", frameon=False, fontsize=7)
    ax = axes[2]
    for n, c, mk in zip(DS[:2], [BLUE, VIOLET], ["o", "^"]):
        rows = [r for r in Q if r["dataset"] == n]
        N = sorted(set(r["n"] for r in rows))
        band(ax, N, [[r["var_g1"] for r in rows if r["n"] == q] for q in N], c, mk, "-", n)
    ax.set_yscale("log"); ax.set_xticks(N); ax.set_xlabel("Number of qubits $n$")
    ax.set_ylabel("Var. of off-diagonal $k_F$ (γ = 1)"); ax.set_title("(c) Concentration", fontweight="bold")
    ax.legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "qubits")


def fig_noise():
    Z = merged("noise")
    fig, axes = plt.subplots(2, 2, figsize=(W, 5.0))
    for j, n in enumerate(DS[:2]):
        rows = [r for r in Z if r["dataset"] == n and "fqk_noguard" in r]
        Sx = sorted(set(r["shots"] for r in rows if r["shots"] > 0))
        ax = axes[0, j]
        for k, c, mk, ls, lab in [("fqk_noguard", RED, "x", ":", "FQK + PA, no guard"),
                                  ("fqk_guard", ORANGE, "o", "--", "FQK + PA, shot guard"), ("qcad", AQUA, "s", "-", "QCAD")]:
            band(ax, Sx, [[r[k] for r in rows if r["shots"] == s] for s in Sx], c, mk, ls, lab)
            ax.axhline(np.mean([r[k] for r in rows if r["shots"] == 0]), color=c, lw=0.7, alpha=0.6)
        ax.set_xscale("log", base=2); ax.set_xticks(Sx); ax.set_xticklabels([str(s) for s in Sx])
        ax.set_xlabel("Shots per circuit setting $S$"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'ab'[j]}) {n}: finite shots", fontweight="bold")
        ax.legend(loc="lower right", frameon=False, fontsize=7)
        rows = [r for r in Z if r["dataset"] == n and "fqk_noguard" not in r]
        P = sorted(set(r["p"] for r in rows))
        ax = axes[1, j]
        for k, c, mk, ls, lab in [("fqk_guard", ORANGE, "o", "--", "FQK + PA"), ("qcad", AQUA, "s", "-", "QCAD")]:
            band(ax, [p * 100 for p in P], [[r[k] for r in rows if r["p"] == p] for p in P], c, mk, ls, lab)
        ax.set_xlabel("Depolarising error per CNOT (%), $S$ = 1,024"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'cd'[j]}) {n}: gate noise", fontweight="bold")
        ax.legend(loc="lower left", frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "noise")


def fig_trainsize():
    T = merged("trainsize")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.7))
    for j, n in enumerate(DS[:2]):
        rows = [r for r in T if r["dataset"] == n]
        Ms = sorted(set(r["m"] for r in rows))
        for k, c, mk, ls, lab in [("iforest", BLUE, "o", "--", "iForest"), ("fqk_pa", ORANGE, "^", "-.", "FQK + PA"),
                                  ("rbf_pa", VIOLET, "D", ":", "OCSVM-RBF + PA"), ("qcad", AQUA, "s", "-", "QCAD")]:
            band(axes[j], Ms, [[r[k] for r in rows if r["m"] == m] for m in Ms], c, mk, ls, lab)
        axes[j].set_xscale("log", base=2); axes[j].set_xticks(Ms); axes[j].set_xticklabels([f"{m:,}" for m in Ms])
        axes[j].set_xlabel("Normal training flows $N$"); axes[j].set_ylabel("Test AUROC")
        axes[j].set_title(f"({'ab'[j]}) {n}", fontweight="bold")
    axes[1].legend(loc="center right", bbox_to_anchor=(1.0, 0.36), frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, "trainsize")


# --------------------------------------------------------------------------------------------- FPR analysis (C6)
def fig_fpr(M):
    from data import make_split, load_raw
    from qcad import ProjectedQK
    Fp = json.load(open(R + "review_fpr.json"))
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.6))
    # (a) score distributions, UNSW-NB15 seed 0
    n = "UNSW-NB15"; info = M[n][0]["info"]
    s = make_split(n, 0, 8, full_test=True)
    tr, ytr, te, yte, atk, cat = load_raw(n)
    rng = np.random.default_rng(1000)
    used = set(map(tuple, np.round(np.vstack([s["Ftr"], s["Fva"]]), 8)))
    cand = rng.choice(np.flatnonzero(ytr == 0), 6000, replace=False)
    Fc = s["pp"].full(tr.iloc[cand])
    fresh = [i for i, f in zip(cand, np.round(Fc, 8)) if tuple(f) not in used][:2000]
    m = ProjectedQK(gamma=info["qcad_gamma"], beta=info["qcad_beta"]).fit(s["Xtr"])
    sv, sh, sn = m.score(s["Xva"]), m.score(s["pp"].transform(tr.iloc[fresh])), m.score(s["Xte"][s["yte"] == 0])
    tau = np.quantile(sv, 0.95)
    ax = axes[0]
    for v, c, ls, lab in [(sv, BLUE, "-", "$D_{val}$"), (sh, VIOLET, "--", "unused training-file normal"),
                          (sn, ORANGE, "-", "test-file normal")]:
        v = np.sort(v)
        ax.step(v, 1 - np.arange(1, len(v) + 1) / len(v), where="post", color=c, ls=ls, lw=1.3,
                label=f"{lab} ({100 * np.mean(v > tau):.1f}% > τ)")
    ax.axvline(tau, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(tau, 0.5, "τ ", fontsize=8, ha="right")
    ax.set_yscale("log"); ax.set_ylim(5e-3, 1.05)
    ax.set_xlabel("QCAD anomaly score"); ax.set_ylabel("Fraction of normal flows above score")
    ax.set_title("(a) UNSW-NB15, seed 0", fontweight="bold")
    ax.legend(loc="lower left", frameon=False, fontsize=6)
    # (b, c) threshold sweep on test-file normal / attacks
    for n, c, mk in zip(DS, [BLUE, ORANGE, VIOLET], ["o", "s", "^"]):
        rows = Fp[n]
        qs = [x["q"] for x in rows[0]["QCAD (proposed)"]["sweep"]]
        band(axes[1], [100 * (1 - q) for q in qs], [[r["QCAD (proposed)"]["sweep"][i]["fpr"] * 100 for r in rows] for i in range(len(qs))], c, mk, "-", n)
        band(axes[2], [100 * (1 - q) for q in qs], [[r["QCAD (proposed)"]["sweep"][i]["dr"] for r in rows] for i in range(len(qs))], c, mk, "-", n)
    axes[1].plot([1, 10], [1, 10], color=MUTED, lw=0.8, ls=":", label="target")
    axes[1].set_xlabel("Target FPR on $D_{val}$ (%)"); axes[1].set_ylabel("Realised FPR, test normal (%)")
    axes[1].set_title("(b) False-positive rate", fontweight="bold"); axes[1].legend(frameon=False, fontsize=6.5)
    axes[2].set_xlabel("Target FPR on $D_{val}$ (%)"); axes[2].set_ylabel("Detection rate")
    axes[2].set_title("(c) Detection rate", fontweight="bold"); axes[2].set_ylim(0.4, 1.02)
    fig.tight_layout()
    save(fig, "fpr")


if __name__ == "__main__":
    which = sys.argv[1:] or ["main"]
    M = load_main()
    if "main" in which:
        fig_main(M); fig_metrics(M); fig_calibration(M); fig_category(M); fig_roc(M)
    if "fpr" in which: fig_fpr(M)
    if "qubits" in which: fig_qubits()
    if "noise" in which: fig_noise()
    if "trainsize" in which: fig_trainsize()
