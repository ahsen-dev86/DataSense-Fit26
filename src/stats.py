"""Paired comparison helpers.

The distinction this module exists to enforce: a significance test asks
whether a difference exists, an equivalence test asks whether it is small
enough to ignore. When the finding is an absence, only the second is
informative, so both are reported everywhere.
"""
import numpy as np
from scipy import stats

from . import config as C


def paired_ci(diff: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    return stats.t.interval(1 - alpha, len(diff) - 1, loc=diff.mean(), scale=se)


def tost(diff: np.ndarray, margin: float = C.EQUIVALENCE_MARGIN) -> float:
    """Two one-sided tests. Returns the larger of the two p-values.

    p < 0.05 means the paired difference lies inside +/- margin, i.e. the two
    models are equivalent at that margin.
    """
    n = len(diff)
    se = diff.std(ddof=1) / np.sqrt(n)
    df = n - 1
    p_lower = 1 - stats.t.cdf((diff.mean() + margin) / se, df)
    p_upper = stats.t.cdf((diff.mean() - margin) / se, df)
    return max(p_lower, p_upper)


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Paired signed-rank p-value.

    With n pairs the smallest attainable value is 2 / 2**n, so report it as a
    bound rather than a precise figure when every pair is concordant.
    """
    return float(stats.wilcoxon(a, b).pvalue)


def bootstrap_ratio(num: np.ndarray, den: np.ndarray,
                    n_boot: int = C.N_BOOTSTRAP, seed: int = 42):
    """Bootstrap CI for median(num) / median(den)."""
    rng = np.random.default_rng(seed)
    draws = [
        np.median(rng.choice(num, len(num), replace=True))
        / np.median(rng.choice(den, len(den), replace=True))
        for _ in range(n_boot)
    ]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(np.median(num) / np.median(den)), float(lo), float(hi)


def summarise(name: str, diff: np.ndarray) -> dict:
    lo, hi = paired_ci(diff)
    return dict(comparison=name, delta=float(diff.mean()),
                ci_low=float(lo), ci_high=float(hi),
                tost_p=float(tost(diff)), n_folds=len(diff))
