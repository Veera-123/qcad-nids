"""Result figures: 600-dpi PNG + vector PDF, Times-metric serif font."""
import paths as _P
import json, sys, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
R = str(_P.RESULTS) + "/"
F = str(_P.FIGURES) + "/"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "hatch.linewidth": 0.6, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e0",
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.8, "lines.markersize": 5.5,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, MUTED = "#0b0b0b", "#52514e"
HATCH_FAM = {BLUE: "", ORANGE: "////", AQUA: "xxxx"}
HATCHES = ["", "////", "\\\\\\\\", "xxxx", "....", "++++"]
DS = ["NSL-KDD", "UNSW-NB15"]


def save(fig, name):
    fig.savefig(F + name + ".pdf")
    plt.close(fig)
    print("saved", name)


def load_main():
    return {n: json.load(open(R + f"main_{n}.json")) for n in DS}


ORDER = ["ECOD", "LOF", "COPOD", "OCSVM-RBF", "iForest", "Autoencoder", "OCSVM-RBF + PA",
         "PQK (default)", "FQK (max-variance g)", "FQK (g=1)", "FQK-ZZ (standard)", "FQK + PA",
         "QCAD (1024 shots)", "QCAD (proposed)"]
LABEL = {"FQK (max-variance g)": "FQK (max-variance γ)", "FQK (g=1)": "FQK (γ = 1)",
         "OCSVM-RBF + PA": "OCSVM-RBF + PA (ours)", "FQK + PA": "FQK + PA (ours)",
         "QCAD (1024 shots)": "QCAD, 1,024 shots", "QCAD (proposed)": "QCAD (proposed)"}


def family(k):
    if k.startswith("QCAD"):
        return AQUA
    if k.startswith(("FQK", "PQK")):
        return ORANGE
    return BLUE


def fig_main(M):
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 4.4), sharey=True)
    for ax, n in zip(axes, DS):
        d = M[n]
        mu = [np.mean([r["results"][k]["AUROC"] for r in d]) for k in ORDER]
        sd = [np.std([r["results"][k]["AUROC"] for r in d], ddof=1) for k in ORDER]
        y = np.arange(len(ORDER))
        bars = ax.barh(y, mu, xerr=sd, height=0.62, color=[family(k) for k in ORDER], edgecolor="white",
                       linewidth=0.8, error_kw=dict(ecolor=MUTED, lw=0.8, capsize=1.8))
        for b_, k in zip(bars, ORDER):
            b_.set_hatch(HATCH_FAM[family(k)])
        for yi, m, e in zip(y, mu, sd):
            ax.text(m + e + 0.012, yi, f"{m:.3f}", va="center", fontsize=7, color=INK)
        ax.set_xlim(0.45, 1.06)
        ax.set_title(n, fontweight="bold")
        ax.set_xlabel("AUROC (mean ± s.d., 10 seeds)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(ORDER)))
    axes[0].set_yticklabels([LABEL.get(k, k) for k in ORDER])
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor="white", hatch=HATCH_FAM[BLUE], label="Classical detectors"),
                        Patch(facecolor=ORANGE, edgecolor="white", hatch=HATCH_FAM[ORANGE], label="Quantum-kernel baselines"),
                        Patch(facecolor=AQUA, edgecolor="white", hatch=HATCH_FAM[AQUA], label="Proposed QCAD")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.55, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "fig5_auroc_comparison")


def fig_metrics(M):
    keys = ["iForest", "Autoencoder", "FQK-ZZ (standard)", "FQK + PA", "OCSVM-RBF + PA", "QCAD (proposed)"]
    cols = [BLUE, MAGENTA, ORANGE, YELLOW, VIOLET, AQUA]
    mets = ["AUPRC", "F1", "DR", "MCC"]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.9), sharey=True)
    w = 0.13
    for ax, n in zip(axes, DS):
        d = M[n]
        for i, (k, c) in enumerate(zip(keys, cols)):
            mu = [np.mean([r["results"][k][m] for r in d]) for m in mets]
            ax.bar(np.arange(4) + (i - 2.5) * w, mu, w * 0.92, color=c, label=LABEL.get(k, k), edgecolor="white", lw=0.4, hatch=HATCHES[i])
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["AUPRC", "F1", "Detection rate", "MCC"])
        ax.set_ylim(0, 1.0); ax.set_title(n, fontweight="bold"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Score at 5 % target FPR (AUPRC threshold-free)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "fig6_threshold_metrics")


def fig_roc():
    """ROC curves for seed 0 (models re-fitted with the calibrated settings stored in main_*.json)."""
    from sklearn.metrics import roc_curve
    from sklearn.svm import OneClassSVM
    from sklearn.ensemble import IsolationForest
    from data import make_split
    from qcad import FidelityOCSVM, ProjectedQK
    from run_main import StandardZZ
    M = load_main()
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.3))
    for ax, n in zip(axes, DS):
        info = M[n][0]["info"]
        s = make_split(n, 0, 8)
        Xtr, Xte, y = s["Xtr"], s["Xte"], s["yte"]
        curves = [
            ("iForest", BLUE, "-", -IsolationForest(n_estimators=200, random_state=0).fit(Xtr).decision_function(Xte)),
            ("FQK-ZZ (standard)", ORANGE, "--", StandardZZ().fit(Xtr).score(Xte)),
            ("FQK + PA (ours)", YELLOW, "-.", FidelityOCSVM(gamma=info["fqk_gamma"]).fit(Xtr).score(Xte)),
            ("OCSVM-RBF + PA (ours)", GREEN, ":", -OneClassSVM(gamma=info["rbf_gamma"], nu=0.05).fit(Xtr).decision_function(Xte)),
            ("QCAD (proposed)", AQUA, "-", ProjectedQK(gamma=info["qcad_gamma"], beta=info["qcad_beta"]).fit(Xtr).score(Xte)),
        ]
        for lab, c, ls, sc in curves:
            fpr, tpr, _ = roc_curve(y, sc)
            ax.plot(fpr, tpr, color=c, ls=ls, lw=1.6, label=lab)
        ax.plot([0, 1], [0, 1], color="#b5b4ae", lw=0.8)
        ax.axvline(0.05, color=MUTED, lw=0.7, ls=(0, (2, 2)))
        ax.text(0.065, 0.06, "5 % FPR", fontsize=8, color=MUTED)
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("Detection rate (TPR)")
        ax.set_title(f"{n} (seed 0)", fontweight="bold"); ax.set_xlim(-0.01, 1); ax.set_ylim(0, 1.01)
    axes[1].legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#d0d0cc")
    fig.tight_layout()
    save(fig, "fig7_roc_curves")


def fig_calibration(M):
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.1))
    for ax, n, c in zip(axes, DS, [BLUE, ORANGE]):
        xs, ys, rs, sel = [], [], [], []
        for r in M[n]:
            A = {(g["gamma"], g["beta"]): g["auroc"] for g in r["info"]["qcad_grid_auroc"]}
            cr = [t["crit"] for t in r["info"]["qcad_trace"]]
            au = [A[(t["gamma"], t["beta"])] for t in r["info"]["qcad_trace"]]
            xs += cr; ys += au; rs.append(spearmanr(cr, au).correlation)
            sel.append((r["results"]["QCAD (proposed)"]["AUROC"], r["info"]["qcad_oracle_auroc"]))
        ax.scatter(xs, ys, s=7, color=c, alpha=0.35, linewidths=0, label="grid point (γ, β), 10 seeds")
        best = [max(zip([t["crit"] for t in r["info"]["qcad_trace"]],
                        [{(g["gamma"], g["beta"]): g["auroc"] for g in r["info"]["qcad_grid_auroc"]}[(t["gamma"], t["beta"])]
                         for t in r["info"]["qcad_trace"]])) for r in M[n]]
        ax.scatter([b[0] for b in best], [b[1] for b in best], s=40, marker="*", color=INK, zorder=3,
                   label="selected setting")
        ax.set_xlabel("Label-free criterion $J$ (normal vs pseudo-anomaly AUROC)")
        ax.set_ylabel("Test AUROC (attacks)")
        sel = np.array(sel)
        ax.set_title(f"{n}: Spearman ρ = {np.mean(rs):.3f}", fontweight="bold")
        ax.text(0.03, 0.97, f"selected {sel[:,0].mean():.4f}\noracle   {sel[:,1].mean():.4f}",
                transform=ax.transAxes, va="top", fontsize=8.5, family="monospace", color=INK)
        ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "fig9_calibration_fidelity")


def fig_sweep():
    S = json.load(open(R + "sweep.json"))
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.4))
    for j, n in enumerate(DS):
        rows = [r for r in S if r["dataset"] == n]
        G = sorted(set(r["gamma"] for r in rows))
        agg = lambda k: (np.array([np.mean([r[k] for r in rows if r["gamma"] == g]) for g in G]),
                         np.array([np.std([r[k] for r in rows if r["gamma"] == g], ddof=1) for g in G]))
        ax = axes[0, j]
        for k, c, mk, lab in [("fqk_auroc", ORANGE, "o", "Fidelity kernel (FQK)"),
                              ("pqk_auroc", AQUA, "s", "Projected kernel (β by PA)")]:
            m, s = agg(k)
            ax.plot(G, m, color=c, marker=mk, label=lab)
            ax.fill_between(G, m - s, m + s, color=c, alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_ylim(0.4, 1.0)
        ax.set_xlabel("Encoding bandwidth γ"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'ab'[j]}) {n}", fontweight="bold")
        ax.legend(loc="lower right", frameon=False)
        ax = axes[1, j]
        for k, c, mk, lab in [("mean", BLUE, "o", "mean off-diagonal $k_F$"),
                              ("var", VIOLET, "^", "variance of off-diagonal $k_F$")]:
            m, s = agg(k)
            ax.plot(G, m, color=c, marker=mk, label=lab)
        ax.axhline(1 / 2 ** 8, color=RED, lw=1, ls="--")
        ax.text(0.25, 1 / 2 ** 8 * 0.45, "$1/2^n$ (fully concentrated)", fontsize=8, color=INK, va="top")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-4, 30)
        ax.set_xlabel("Encoding bandwidth γ"); ax.set_ylabel("Kernel statistic (log scale)")
        ax.set_title(f"({'cd'[j]}) {n}: kernel concentration", fontweight="bold")
        ax.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    save(fig, "fig8_bandwidth_sweep")


def fig_qubits():
    Q = json.load(open(R + "qubits.json"))
    fig, axes = plt.subplots(1, 3, figsize=(6.85, 2.8))
    series = [("fqk_g1", ORANGE, "o", "--", "FQK (γ = 1)"), ("fqk_pa", YELLOW, "^", "-.", "FQK + PA"),
              ("rbf_pa", GREEN, "D", ":", "OCSVM-RBF + PA"), ("qcad", AQUA, "s", "-", "QCAD")]
    for j, n in enumerate(DS):
        rows = [r for r in Q if r["dataset"] == n]
        N = sorted(set(r["n"] for r in rows))
        ax = axes[j]
        for k, c, mk, ls, lab in series:
            m = [np.mean([r[k] for r in rows if r["n"] == q]) for q in N]
            ax.plot(N, m, color=c, marker=mk, ls=ls, label=lab)
        ax.set_xticks(N); ax.set_xlabel("Number of qubits $n$"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'ab'[j]}) {n}", fontweight="bold"); ax.set_ylim(0.45, 1.0)
    axes[0].legend(loc="lower left", frameon=False)
    ax = axes[2]
    for n, c, mk in zip(DS, [BLUE, VIOLET], ["o", "^"]):
        rows = [r for r in Q if r["dataset"] == n]
        N = sorted(set(r["n"] for r in rows))
        ax.plot(N, [np.mean([r["var_g1"] for r in rows if r["n"] == q]) for q in N], color=c, marker=mk, label=n)
    ax.set_yscale("log"); ax.set_xticks(N); ax.set_xlabel("Number of qubits $n$")
    ax.set_ylabel("Var. of off-diagonal $k_F$ (γ = 1)"); ax.set_title("(c) Concentration", fontweight="bold")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    save(fig, "fig10_qubit_scaling")


def fig_noise():
    Z = json.load(open(R + "noise.json"))
    fig, axes = plt.subplots(2, 2, figsize=(6.85, 5.2))
    for j, n in enumerate(DS):
        rows = [r for r in Z if r["dataset"] == n and r["p"] == 0.0 and not (r["shots"] == 1024 and "fqk_noguard" not in r)]
        rows = [r for r in rows if "fqk_noguard" in r]
        Sx = sorted(set(r["shots"] for r in rows if r["shots"] > 0))
        ax = axes[0, j]
        for k, c, mk, ls, lab in [("fqk_noguard", RED, "x", ":", "FQK + PA, no guard"),
                                  ("fqk_guard", ORANGE, "o", "--", "FQK + PA, shot-aware guard"),
                                  ("qcad", AQUA, "s", "-", "QCAD")]:
            m = [np.mean([r[k] for r in rows if r["shots"] == s]) for s in Sx]
            ax.plot(Sx, m, color=c, marker=mk, ls=ls, label=lab)
            ex = np.mean([r[k] for r in rows if r["shots"] == 0])
            ax.axhline(ex, color=c, lw=0.7, alpha=0.6)
        ax.set_xscale("log", base=2); ax.set_xticks(Sx); ax.set_xticklabels([str(s) for s in Sx])
        ax.set_xlabel("Shots per circuit setting $S$"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'ab'[j]}) {n}: finite shots", fontweight="bold")
        ax.legend(loc="lower right", frameon=False)
        rows = [r for r in Z if r["dataset"] == n and "fqk_noguard" not in r]
        P = sorted(set(r["p"] for r in rows))
        ax = axes[1, j]
        for k, c, mk, ls, lab in [("fqk_guard", ORANGE, "o", "--", "FQK + PA"), ("qcad", AQUA, "s", "-", "QCAD")]:
            m = [np.mean([r[k] for r in rows if r["p"] == p]) for p in P]
            ax.plot([p * 100 for p in P], m, color=c, marker=mk, ls=ls, label=lab)
        ax.set_xlabel("Depolarising error per CNOT (%), $S$ = 1,024"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'cd'[j]}) {n}: gate noise", fontweight="bold")
        ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    save(fig, "fig11_shots_noise")


def fig_trainsize():
    T = json.load(open(R + "trainsize.json"))
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 2.8))
    for j, n in enumerate(DS):
        rows = [r for r in T if r["dataset"] == n]
        Ms = sorted(set(r["m"] for r in rows))
        ax = axes[j]
        for k, c, mk, ls, lab in [("iforest", BLUE, "o", "--", "iForest"), ("fqk_pa", ORANGE, "^", "-.", "FQK + PA"),
                                  ("rbf_pa", GREEN, "D", ":", "OCSVM-RBF + PA"), ("qcad", AQUA, "s", "-", "QCAD")]:
            ax.plot(Ms, [np.mean([r[k] for r in rows if r["m"] == m]) for m in Ms], color=c, marker=mk, ls=ls, label=lab)
        ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels([f"{m:,}" for m in Ms])
        ax.set_xlabel("Normal training flows $N$"); ax.set_ylabel("Test AUROC")
        ax.set_title(f"({'ab'[j]}) {n}", fontweight="bold")
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout()
    save(fig, "fig12_training_size")


def fig_category(M):
    keys = ["iForest", "FQK-ZZ (standard)", "OCSVM-RBF + PA", "QCAD (proposed)"]
    cols = [BLUE, ORANGE, VIOLET, AQUA]
    fig, axes = plt.subplots(1, 2, figsize=(6.85, 3.0), gridspec_kw=dict(width_ratios=[4, 9]))
    for ax, n in zip(axes, DS):
        d = M[n]
        cats = [c for c in d[0]["category_dr"]["QCAD (proposed)"] if c != "Normal"]
        if n == "NSL-KDD":
            cats = [c for c in ["DoS", "Probe", "R2L", "U2R"] if c in cats]
        w = 0.2
        for i, (k, c) in enumerate(zip(keys, cols)):
            mu = [np.nanmean([r["category_dr"][k].get(ct, np.nan) for r in d]) for ct in cats]
            ax.bar(np.arange(len(cats)) + (i - 1.5) * w, mu, w * 0.92, color=c, label=LABEL.get(k, k), edgecolor="white", lw=0.4, hatch=HATCHES[i])
        ax.set_xticks(np.arange(len(cats)))
        ax.set_xticklabels(cats, rotation=30 if len(cats) > 5 else 0, ha="right" if len(cats) > 5 else "center")
        ax.set_ylim(0, 1.0); ax.set_title(n, fontweight="bold"); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Detection rate at 5 % target FPR")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig13_category_detection")


if __name__ == "__main__":
    which = sys.argv[1:] or ["main"]
    M = load_main()
    if "main" in which:
        fig_main(M); fig_metrics(M); fig_calibration(M); fig_category(M); fig_roc()
    if "sweep" in which: fig_sweep()
    if "qubits" in which: fig_qubits()
    if "noise" in which: fig_noise()
    if "trainsize" in which: fig_trainsize()
