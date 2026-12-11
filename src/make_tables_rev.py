"""All tables of the revised manuscript and of Online Resource 1, generated from the result files only."""
import paths as _P
import json, os
import numpy as np
from review_stats import ci95, wilcoxon_p, tost

R = str(_P.RESULTS) + "/"
T = str(_P.TABLES) + "/"
os.makedirs(T, exist_ok=True)
DS = ["NSL-KDD", "UNSW-NB15", "Edge-IIoTset"]
SHORT = {"NSL-KDD": "NSL-KDD", "UNSW-NB15": "UNSW-NB15", "Edge-IIoTset": "Edge-IIoTset"}
MET = ["AUROC", "AUPRC", "F1", "DR", "FPR", "MCC"]
ROWS = [("ECOD", "ECOD$^{\\ddagger}$"), ("COPOD", "COPOD$^{\\ddagger}$"), ("LOF", "LOF"), ("iForest", "iForest"),
        ("Autoencoder", "Autoencoder"), ("OCSVM-RBF", "OC-SVM (RBF, $\\gamma$=scale)"),
        ("OCSVM-RBF + PA", "OC-SVM (RBF) + PA$^{\\dagger}$"),
        ("FQK-ZZ (standard)", "FQK, ZZ map, $[0,\\pi]$ scaling"), ("FQK (g=1)", "FQK ($\\gamma=1$)"),
        ("FQK (max-variance g)", "FQK (max-variance $\\gamma$)"), ("FQK + PA", "FQK + PA$^{\\dagger}$"),
        ("PQK (default)", "PQK ($\\gamma=1$, default $\\beta$)"), ("QCAD (1024 shots)", "QCAD, 1,024 shots"),
        ("QCAD (proposed)", "\\textbf{QCAD (proposed)}")]
LAB = dict(ROWS)


def J(f):
    p = R + f
    return json.load(open(p)) if os.path.exists(p) else None


def save(name, body):
    open(T + name, "w").write(body)


def tab(cols, header, lines, rules=()):
    s = "\\begin{tabular}{" + cols + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
    for i, l in enumerate(lines):
        if i in rules:
            s += "\\midrule\n"
        s += l + " \\\\\n"
    return s + "\\botrule\n\\end{tabular}\n"


def pm(a, d=3):
    a = np.asarray(a, float)
    return f"{a.mean():.{d}f}$\\pm${a.std(ddof=1):.{d}f}"


def load_main():
    """Main results with ECOD and COPOD replaced by the inductive (training-only ECDF) versions."""
    M = {n: json.load(open(R + f"main_{n}.json")) for n in DS}
    E = J("review_ecdf.json")
    for n in DS:
        for r, e in zip(M[n], E[n]):
            assert r["seed"] == e["seed"]
            r["results"]["ECOD"] = {k: v for k, v in e["bal_ecod"].items() if k != "category_dr"}
            r["results"]["COPOD"] = {k: v for k, v in e["bal_copod"].items() if k != "category_dr"}
    return M


# ------------------------------------------------------------------------------ main result tables (Tables 3-5)
def main_tables(M):
    for n in DS:
        d = M[n]
        q = [r["results"]["QCAD (proposed)"]["AUROC"] for r in d]
        best = {m: max(np.mean([r["results"][k][m] for r in d]) for k, _ in ROWS) for m in MET if m != "FPR"}
        lines = []
        for k, lab in ROWS:
            cells = []
            for m in MET:
                a = [r["results"][k][m] for r in d]
                c = pm(a)
                if m != "FPR" and abs(np.mean(a) - best[m]) < 5e-4:
                    c = "\\textbf{" + c + "}"
                cells.append(c)
            a = [r["results"][k]["AUROC"] for r in d]
            cells.append("--" if k == "QCAD (proposed)" else f"{wilcoxon_p(q, a):.3f}")
            lines.append(lab + " & " + " & ".join(cells))
        save(f"main_{n}.tex", tab("lccccccc", "Method & AUROC & AUPRC & F1 & DR & FPR & MCC & $p$", lines, rules=(7,)))


# ------------------------------------------------------------------------------ calibration vs kernel (C1)
def factorial(M):
    pairs = [("RBF (classical)", "OCSVM-RBF", "OCSVM-RBF + PA"), ("Fidelity quantum kernel", "FQK (g=1)", "FQK + PA"),
             ("Projected quantum kernel", "PQK (default)", "QCAD (proposed)")]
    lines, rules = [], []
    for n in DS:
        rules.append(len(lines))
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{n}}}}}")
        ref = np.array([r["results"]["OCSVM-RBF + PA"]["AUROC"] for r in M[n]])
        for lab, a, b in pairs:
            x = np.array([r["results"][a]["AUROC"] for r in M[n]]); y = np.array([r["results"][b]["AUROC"] for r in M[n]])
            ke = "--" if a == "OCSVM-RBF" else f"{(y - ref).mean():+.3f}".replace("-0.000", "$-$0.000").replace("+0.000", "0.000")
            lines.append(f"\\quad {lab} & {x.mean():.3f} & {y.mean():.3f} & {(y - x).mean():+.3f} & {ke}")
    save("factorial.tex", tab("lcccc", "Kernel & Default & PA & \\makecell{Calibration\\\\gain} & \\makecell{Kernel effect\\\\vs RBF (both PA)}",
                              lines, rules=tuple(rules[1:])))

# ------------------------------------------------------------------------------ QCAD vs RBF+PA: accuracy and cost (C2)
def qcad_vs_rbf(M):
    C = J("review_cost.json")
    cols = {n: [] for n in DS}
    for n in DS:
        q = [r["results"]["QCAD (proposed)"]["AUROC"] for r in M[n]]; b = [r["results"]["OCSVM-RBF + PA"]["AUROC"] for r in M[n]]
        mq, hq = ci95(q); mb, hb = ci95(b)
        dm, lo, hi, pt = tost(q, b, 0.005)
        b_, e_ = f"{pt:.1e}".split("e")
        cols[n] = [f"{mq:.4f} [{mq - hq:.4f}, {mq + hq:.4f}]", f"{mb:.4f} [{mb - hb:.4f}, {mb + hb:.4f}]",
                   f"{dm:+.4f} [{lo:+.4f}, {hi:+.4f}]".replace("-", "$-$"), f"{wilcoxon_p(q, b):.3f}", f"${b_}\\times10^{{{int(e_)}}}$"]
    labs = ["QCAD AUROC", "\\quad 95\\% CI", "OCSVM-RBF + PA AUROC", "\\quad 95\\% CI", "Difference (QCAD $-$ RBF)", "\\quad 90\\% CI",
            "Wilcoxon $p$", "TOST $p$ (margin $\\pm0.005$)"]
    for n in DS:
        a, b_, c, w, t = cols[n]
        sp = lambda x: (x.split(" [")[0], "[" + x.split(" [")[1])
        cols[n] = [*sp(a), *sp(b_), *sp(c), w, t]
    lines = [lab + " & " + " & ".join(cols[n][i] for n in DS) for i, lab in enumerate(labs)]
    save("equivalence.tex", tab("lccc", "Quantity & " + " & ".join(DS), lines))
    if C is None:
        return
    keys = [("QCAD (proposed)", "QCAD"), ("OCSVM-RBF + PA", "RBF + PA")]
    lines = []
    for metric, lab, f in [("calib_s", "Calibration time (s)", "{:.1f}"), ("fit_s", "Final training time (s)", "{:.3f}"),
                           ("infer_ms_per_flow", "Inference time (ms per flow)", "{:.4f}"),
                           ("peak_fit_MB", "Peak memory, training (MB)", "{:.1f}"),
                           ("peak_infer_MB", "Peak memory, inference (MB)", "{:.1f}"),
                           ("model_kB", "Stored model (kB)", "{:.1f}"), ("n_sv", "Support vectors", "{:.0f}")]:
        cells = []
        for n in DS:
            for k, _ in keys:
                v = [r[k].get(metric) for r in C[n] if r[k].get(metric) is not None]
                cells.append(f.format(np.mean(v)) if v else "--")
        lines.append(lab + " & " + " & ".join(cells))
    h = ("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n in DS) + " \\\\\n"
         + "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
         + "Quantity & " + " & ".join(kl for n in DS for _, kl in keys))
    save("cost_compare.tex", tab("l" + "cc" * 3, h, lines))


# ------------------------------------------------------------------------------ additional baselines (C2)
def extra_baselines(M):
    B = {n: J(f"review_baselines_{n}.json") for n in DS}
    if any(v is None for v in B.values()):
        return
    names = list(B[DS[0]][0]["results"].keys())
    lines = []
    for k in names + ["QCAD (proposed)"]:
        cells = []
        for n in DS:
            src = M[n] if k == "QCAD (proposed)" else B[n]
            cells += [f"{np.mean([r['results'][k][m] for r in src]):.3f}" for m in ("AUROC", "AUPRC", "F1")]
        lab = "\\textbf{QCAD}" if k.startswith("QCAD") else {"kNN (k=5)": "kNN ($k=5$)", "GMM (4 comp.)": "GMM",
                                                             "PCA reconstruction": "PCA recon."}.get(k, k)
        lines.append(lab + " & " + " & ".join(cells))
    h = ("& " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{n}}}" for n in DS) + " \\\\\n"
         "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
         "Detector & " + " & ".join(["AUROC", "AUPRC", "F1"] * 3))
    save("extra_baselines.tex", tab("l" + "ccc" * 3, h, lines, rules=(len(names),)))

# ------------------------------------------------------------------------------ natural test distribution (C5)
def fulltest():
    E = J("review_ecdf.json")
    keys = [("QCAD (proposed)", "\\textbf{QCAD}"), ("OCSVM-RBF + PA", "OC-SVM-RBF + PA"), ("FQK + PA", "FQK + PA"),
            ("FQK-ZZ (standard)", "FQK, ZZ map"), ("iForest", "iForest"), ("Autoencoder", "Autoencoder"),
            ("ECOD", "ECOD$^{\\ddagger}$")]
    mets = [("Precision", "Precision"), ("DR", "Recall (DR)"), ("F1", "F1"), ("AUROC", "AUROC"), ("AUPRC", "AUPRC"), ("FPR", "FPR")]
    lines, rules, full_all = [], [], []
    for n in DS:
        F = J(f"review_fulltest_{n}.json")
        rules.append(len(lines))
        lines.append(f"\\multicolumn{{7}}{{l}}{{\\textit{{{n}: {F[0]['n_test']:,} test flows, {100 * F[0]['attack_frac']:.1f}\\% attacks}}}}")
        for k, lab in keys:
            if k == "ECOD":
                src = [e["full_ecod"] for e in E[n]]
            else:
                src = [r["results"][k] for r in F]
            lines.append(lab + " & " + " & ".join(f"{np.mean([s[m] for s in src]):.3f}" for m, _ in mets))
        # all detectors (Online Resource)
        for k in F[0]["results"]:
            src = [e["full_" + k.lower()] for e in E[n]] if k in ("ECOD", "COPOD") else [r["results"][k] for r in F]
            full_all.append(f"{n} & {LAB.get(k, k)} & " + " & ".join(pm([s[m] for s in src]) for m, _ in mets))
    save("fulltest.tex", tab("lcccccc", "Detector & " + " & ".join(l for _, l in mets), lines, rules=tuple(rules[1:])))
    save("S_fulltest_all.tex", tab("llcccccc", "Dataset & Detector & " + " & ".join(l for _, l in mets), full_all))


# ------------------------------------------------------------------------------ false-positive rate (C6)
def fpr_table():
    F = J("review_fpr.json")
    lines = []
    k = "QCAD (proposed)"
    for n in DS:
        rows = F[n]
        g = lambda key: ci95([r[k][key] for r in rows])
        f = lambda key: "{:.1f}$\\pm${:.1f}".format(*[100 * v for v in g(key)])
        dom = ci95([r["domain_auc_train_vs_test_normal"] for r in rows])[0]
        lines.append(f"{n} & {f('fpr_holdout_trainfile')} & {f('fpr_testfile_normal')} & "
                     f"{np.mean([r[k]['ks_val_vs_holdout'] for r in rows]):.3f} & {np.mean([r[k]['ks_val_vs_testnormal'] for r in rows]):.3f} & "
                     f"{dom:.3f} & {f('fpr_recalibrated')} & {np.mean([r[k]['dr'] for r in rows]):.3f} / {np.mean([r[k]['dr_recalibrated'] for r in rows]):.3f}")
    save("fpr.tex", tab("lccccccc", "Dataset & \\makecell{FPR (\\%),\\\\held-out} & \\makecell{FPR (\\%),\\\\test normal} & "
                        "\\makecell{KS,\\\\held-out} & \\makecell{KS,\\\\test normal} & \\makecell{Domain\\\\AUC} & "
                        "\\makecell{FPR (\\%),\\\\new $\\tau$} & \\makecell{DR before /\\\\after}", lines))
    dom = {n: ci95([r["domain_auc_train_vs_test_normal"] for r in F[n]]) for n in DS}
    json.dump(dom, open(T + "fpr_domain.json", "w"))

# ------------------------------------------------------------------------------ pseudo-anomaly strategies (C8)
def pa_table():
    P = J("review_pa.json")
    if P is None:
        return
    strats = [k for k in P[DS[0]][0] if isinstance(P[DS[0]][0][k], dict) and "qcad_auroc" in P[DS[0]][0][k]]
    lines, rules = [], []
    for n in DS:
        rows = P[n]
        rules.append(len(lines))
        lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{n}}}}}")
        for st in strats:
            lines.append("\\quad " + st.replace("sigma", "$\\sigma$") + f" & {pm([r[st]['qcad_auroc'] for r in rows])} & "
                         f"{np.mean([r[st]['spearman'] for r in rows]):.3f} & {np.mean([r[st]['rbf_auroc'] for r in rows]):.3f}")
    save("pa.tex", tab("lccc", "Pseudo-anomaly strategy & QCAD AUROC & Spearman $\\rho$ & RBF + PA AUROC", lines, rules=tuple(rules[1:])))
    # realism (Online Resource)
    lines = []
    groups = ["Validation normal"] + strats + ["Real attacks (test)"]
    for gname in groups:
        cells = []
        for n in DS:
            if n not in P:
                cells += ["--", "--"]; continue
            rows = P[n]
            cells.append(f"{np.mean([r['knn_dist_median'][gname] for r in rows]):.3f}")
            cells.append("--" if gname in ("Validation normal", "Real attacks (test)") else f"{100 * np.mean([r['within_normal_range'][gname] for r in rows]):.1f}")
        lines.append(gname.replace("sigma", "$\\sigma$") + " & " + " & ".join(cells))
    h = "Sample set & " + " & ".join(f"\\makecell{{{SHORT[n]}\\\\median 5-NN dist.}} & \\makecell{{{SHORT[n]}\\\\in normal range (\\%)}}" for n in DS)
    save("S_pa_realism.tex", tab("l" + "cc" * 3, h, lines))


# ------------------------------------------------------------------------------ attack categories (C11)
def category_table():
    Cc = J("review_category.json")
    if Cc is None:
        return
    lines, rules = [], []
    for n in DS:
        if n not in Cc or n == "Edge-IIoTset":
            continue
        rows = Cc[n]
        cats = [c for c in rows[0]["sup_auc_full"]]
        rules.append(len(lines))
        lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{n}}}}}")
        for c in cats:
            g = lambda key, det=None: np.nanmean([r[key][det][c] if det else r[key][c] for r in rows if (r[key][det] if det else r[key]).get(c) is not None])
            lines.append(f"\\quad {c.replace('_', ' ')} & {g('auroc', 'QCAD (proposed)'):.3f} & {g('dr', 'QCAD (proposed)'):.3f} & "
                         f"{g('dr', 'PQK (default)'):.3f} & {g('dr', 'QCAD, gamma >= 0.5'):.3f} & {g('dr', 'OCSVM-RBF + PA, all features'):.3f} & "
                         f"{g('sup_auc_pca8'):.3f} & {100 * g('nn_overlap'):.1f}")
    h = ("Category & \\makecell{QCAD\\\\AUROC} & \\makecell{QCAD\\\\DR} & \\makecell{DR, PQK\\\\default} & "
         "\\makecell{DR, QCAD\\\\$\\gamma\\ge0.5$} & \\makecell{DR, RBF,\\\\all feat.} & \\makecell{Sup.\\\\AUC} & "
         "\\makecell{NN\\\\overlap (\\%)}")
    save("category.tex", tab("lccccccc", h, lines, rules=tuple(rules[1:])))

# ------------------------------------------------------------------------------ circuit resources (C9)
def resources_table():
    Rz = J("review_resources.json")
    r8 = Rz["results"]["8"]
    rows = [("Feature map $U(\\x;\\gamma)$", r8["logical_feature_map"]["qubits"], r8["logical_feature_map"]["depth"],
             r8["logical_feature_map"]["cx"], r8["logical_feature_map"]["rz"] + r8["logical_feature_map"]["h"], "--", "--")]
    for key, lab in [("projected_X_alltoall", "PQK $X$ setting, all-to-all"), ("projected_X_torino", "PQK $X$ setting, Torino"),
                     ("projected_Y_torino", "PQK $Y$ setting, Torino"), ("projected_Z_torino", "PQK $Z$ setting, Torino"),
                     ("fidelity_alltoall", "FQK circuit, all-to-all"), ("fidelity_torino", "FQK circuit, Torino")]:
        v = r8[key]
        rows.append((lab, v["active_qubits"], v["depth"], v["two_qubit"], v["one_qubit"], v["measure"],
                     f"{v['esp']:.3f}" if "esp" in v else "--"))
    lines = [" & ".join(str(x) for x in r) for r in rows]
    save("resources.tex", tab("lcccccc", "Circuit & Qubits & Depth & \\makecell{Two-qubit\\\\gates} & \\makecell{One-qubit\\\\gates} & "
                              "Measurements & ESP", lines, rules=(1, 5)))
    lines = []
    for n, v in Rz["results"].items():
        p, f = v["projected_X_torino"], v["fidelity_torino"]
        lines.append(f"{n} & {v['logical_feature_map']['depth']} & {v['logical_feature_map']['cx']} & {p['active_qubits']} & {p['depth']} & "
                     f"{p['two_qubit']} & {p['esp']:.3f} & {f['depth']} & {f['two_qubit']} & {f['esp']:.3f}")
    save("S_resources_n.tex", tab("cccccccccc", "$n$ & \\makecell{Logical\\\\depth} & \\makecell{Logical\\\\CNOT} & "
                                  "\\makecell{Torino\\\\qubits} & \\makecell{PQK\\\\depth} & \\makecell{PQK\\\\2q gates} & \\makecell{PQK\\\\ESP} & "
                                  "\\makecell{FQK\\\\depth} & \\makecell{FQK\\\\2q gates} & \\makecell{FQK\\\\ESP}", lines))


# ------------------------------------------------------------------------------ device-calibrated noise (C10)
def devnoise_table():
    lines = []
    for n in DS:
        D = J(f"review_devnoise_{n}.json")
        if not D:
            continue
        cells = []
        for k in ["exact", "shots", "device", "rbf_pa"]:
            m, h = ci95([r[k]["AUROC"] for r in D])
            cells.append(f"{m:.3f}$\\pm${h:.3f}")
        gs = [r["device"]["gamma"] for r in D]
        lines.append(f"{n} & {len(D)} & " + " & ".join(cells) + f" & {', '.join(f'{g:g}' for g in sorted(set(gs)))}")
    save("devnoise.tex", tab("lcccccc", "Dataset & Seeds & \\makecell{Exact} & \\makecell{Shots\\\\only} & "
                             "\\makecell{Device\\\\noise} & \\makecell{OCSVM-RBF\\\\+ PA} & \\makecell{$\\gamma^*$\\\\(device)}", lines))


# ------------------------------------------------------------------------------ other tables
def calib_table(M):
    f = lambda v: ", ".join(f"{x:g}" for x in sorted(set(v)))
    rows = [("QCAD $\\gamma^*$", lambda d: f([r['info']['qcad_gamma'] for r in d])),
            ("QCAD $\\beta^*$", lambda d: f([r['info']['qcad_beta'] for r in d])),
            ("FQK + PA $\\gamma^*$", lambda d: f([r['info']['fqk_gamma'] for r in d])),
            ("OCSVM-RBF + PA $\\gamma_{\\mathrm{RBF}}^*$", lambda d: f([r['info']['rbf_gamma'] for r in d])),
            ("QCAD AUROC, selected", lambda d: f"{np.mean([r['results']['QCAD (proposed)']['AUROC'] for r in d]):.4f}"),
            ("QCAD AUROC, oracle", lambda d: f"{np.mean([r['info']['qcad_oracle_auroc'] for r in d]):.4f}")]
    lines = [lab + " & " + " & ".join(fn(M[n]) for n in DS) for lab, fn in rows]
    save("calibration.tex", tab("lL{2.6cm}L{2.6cm}L{3.2cm}", "Quantity & " + " & ".join(DS), lines))


def regime_table(M):
    lines = []
    for gmin in [0.05, 0.2, 0.5, 1.0]:
        cells = []
        for n in DS:
            v = []
            for r in M[n]:
                tr = [t for t in r["info"]["qcad_trace"] if t["gamma"] >= gmin]
                b = max(tr, key=lambda t: t["crit"])
                A = {(x["gamma"], x["beta"]): x["auroc"] for x in r["info"]["qcad_grid_auroc"]}
                v.append((A[(b["gamma"], b["beta"])], max(a for (g, _), a in A.items() if g >= gmin)))
            v = np.array(v)
            cells += [f"{v[:, 0].mean():.4f}", f"{v[:, 1].mean():.4f}"]
        lines.append(f"$\\gamma\\geq{gmin:g}$ & " + " & ".join(cells))
    h = ("& " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{n}}}" for n in DS) + " \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
         "Allowed $\\gamma$ & " + " & ".join(["Selected", "Oracle"] * 3))
    save("regime.tex", tab("l" + "cc" * 3, h, lines))


def audit_table():
    A = J("review_audit.json")
    lines = []
    for n in DS:
        rows = A[n]
        lines.append(f"{n} & 0 & {np.mean([r['train_val_identical_vectors'] for r in rows]):.1f} & "
                     f"{np.mean([r['test_identical_normal'] for r in rows]):.1f} & {np.mean([r['test_identical_attack'] for r in rows]):.1f} & "
                     f"{np.mean([r['auroc_all'] for r in rows]):.4f} & {np.mean([r['auroc_dedup'] for r in rows]):.4f}")
    save("audit.tex", tab("lcccccc", "Dataset & \\makecell{Shared\\\\records} & \\makecell{$D_{\\mathrm{val}}$ in\\\\$D_{\\mathrm{tr}}$ (\\%)} & "
                          "\\makecell{Test normal in\\\\$D_{\\mathrm{tr}}\\cup D_{\\mathrm{val}}$ (\\%)} & \\makecell{Test attacks\\\\in $D_{\\mathrm{tr}}\\cup D_{\\mathrm{val}}$ (\\%)} & "
                          "\\makecell{AUROC,\\\\all test} & \\makecell{AUROC,\\\\deduplicated}", lines))


if __name__ == "__main__":
    M = load_main()
    for f in (main_tables, factorial, qcad_vs_rbf, extra_baselines, calib_table, regime_table):
        f(M)
    for f in (fulltest, fpr_table, pa_table, category_table, resources_table, devnoise_table, audit_table):
        f()
    print(sorted(os.listdir(T)))
