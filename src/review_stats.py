"""Statistics for the revision: 95 % confidence intervals, paired Wilcoxon tests and TOST equivalence tests."""
import numpy as np
from scipy import stats


def ci95(a):
    """Mean and half-width of the two-sided 95 % t confidence interval."""
    a = np.asarray(a, float)
    if len(a) < 2:
        return float(a.mean()), float("nan")
    h = stats.t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return float(a.mean()), float(h)


def wilcoxon_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.all(np.abs(d) < 1e-12):
        return 1.0
    return float(stats.wilcoxon(a, b).pvalue)


def tost(a, b, margin=0.005):
    """Paired two one-sided t-tests: H0 |mean(a-b)| >= margin. Returns (mean diff, 90 % CI low, high, p)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n, m, s = len(d), d.mean(), d.std(ddof=1)
    if s == 0:
        return float(m), float(m), float(m), 0.0 if abs(m) < margin else 1.0
    se = s / np.sqrt(n)
    p1 = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p2 = stats.t.cdf((m - margin) / se, n - 1)
    h = stats.t.ppf(0.95, n - 1) * se
    return float(m), float(m - h), float(m + h), float(max(p1, p2))
