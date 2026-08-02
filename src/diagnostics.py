"""Experiments 3-5: training cost, MQTT silence, group-aware robustness."""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier

from . import config as C, data as D, stats as S


# --------------------------------------------------------------- timing
def timing(consensus: list[str]) -> pd.DataFrame:
    """Interleaved fit-time measurement.

    Arms alternate so that a scheduling stall on shared cloud CPU cannot land
    entirely on one of them. Report the separation as well as the ratio: it is
    assumption-free and more convincing than a median.
    """
    df = D.load_frame()
    net, _ = D.feature_sets(df)
    atk = D.attack_only(df)
    y, classes, _ = D.encode(atk)
    params = dict(C.XGB_PARAMS, num_class=len(classes))

    X_full = D.matrix(atk, net)
    X_small = X_full[:, [net.index(c) for c in consensus]]

    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=42)
    train, _ = next(iter(skf.split(X_full, y)))

    def one(X):
        clf = XGBClassifier(**params)
        t0 = time.perf_counter()
        clf.fit(X[train], y[train])
        return time.perf_counter() - t0

    t_full, t_small = [], []
    for _ in range(C.TIMING_REPEATS):
        t_full.append(one(X_full))
        t_small.append(one(X_small))
    t_full, t_small = np.asarray(t_full), np.asarray(t_small)

    ratio, lo, hi = S.bootstrap_ratio(t_full, t_small)
    out = pd.DataFrame([dict(
        n_runs_per_arm=len(t_full),
        median_full_s=float(np.median(t_full)),
        median_compact_s=float(np.median(t_small)),
        speedup=ratio, ci_low=lo, ci_high=hi,
        complete_separation=bool(t_full.min() > t_small.max()),
        min_full_s=float(t_full.min()), max_compact_s=float(t_small.max()),
    )])
    np.save(C.RESULTS / "fit_times_full.npy", t_full)
    np.save(C.RESULTS / "fit_times_compact.npy", t_small)
    out.to_csv(C.RESULTS / "timing_w10.csv", index=False)
    print(out.round(3).to_string(index=False))
    return out


# --------------------------------------------------------------- silence
def silence() -> pd.DataFrame:
    """Fraction of windows with zero MQTT messages, by category.

    Publishers only. Across all 38 devices this table is an artifact: web and
    brute force read as 100% silent purely because they target devices that
    never publish.
    """
    df = D.load_frame()
    pubs = D.publisher_subset(df)
    col = "log_messages_count"

    out = (pubs.assign(silent=pubs[col] == 0)
           .groupby(C.LABEL_COLUMN)["silent"]
           .agg(pct_silent=lambda s: 100 * s.mean(), n="size")
           .sort_values("pct_silent")
           .round(1))
    out.to_csv(C.RESULTS / "silence_w10.csv")
    print(out.to_string())
    return out.reset_index()


# --------------------------------------------------------- group split
def group_split(consensus: list[str]) -> pd.DataFrame:
    """Hold out whole attack runs.

    This measures generalisation to unseen attack subtypes, which is a harder
    and different task than the stratified split. MITM, malware and brute
    force have 3, 2 and 2 runs respectively, so a two-fold split trains on one
    run and tests on the rest; those categories are pure extrapolation and
    their per-class scores should be read with the group counts beside them.
    """
    df = D.load_frame()
    net, _ = D.feature_sets(df)
    atk = D.attack_only(df)
    y, classes, groups = D.encode(atk)
    params = dict(C.XGB_PARAMS, num_class=len(classes))

    X_full = D.matrix(atk, net)
    arms = {"full-64": X_full,
            f"compact-{len(consensus)}": X_full[:, [net.index(c) for c in consensus]]}

    rows = []
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42)
    for name, X in arms.items():
        for fold, (train, test) in enumerate(sgkf.split(X, y, groups=groups)):
            clf = XGBClassifier(**params).fit(X[train], y[train])
            pred = clf.predict(X[test])
            per_class = f1_score(y[test], pred, average=None,
                                 labels=range(len(classes)))
            for idx, cls in enumerate(classes):
                rows.append(dict(
                    model=name, fold=fold, cls=cls, f1=per_class[idx],
                    n_test=int((y[test] == idx).sum()),
                    n_groups_train=len(np.unique(groups[train][y[train] == idx])),
                    n_groups_test=len(np.unique(groups[test][y[test] == idx])),
                ))
            rows.append(dict(model=name, fold=fold, cls="__macro__",
                             f1=f1_score(y[test], pred, average="macro"),
                             n_test=len(test), n_groups_train=-1, n_groups_test=-1))

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "group_split_w10.csv", index=False)
    macro = out[out.cls == "__macro__"].groupby("model")["f1"].agg(["mean", "std"])
    print(macro.round(4).to_string())
    return out


if __name__ == "__main__":
    with open(C.RESULTS / "compact_model_w10.json") as f:
        consensus = json.load(f)["consensus_features"]
    timing(consensus)
    silence()
    group_split(consensus)
