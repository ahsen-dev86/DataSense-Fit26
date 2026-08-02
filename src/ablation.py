"""Experiment 1 - controlled modality ablation.

NET vs SEN vs FUSED, on all devices and on publishers only. The model is
identical in all three arms; only the input matrix changes.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from . import config as C, data as D, stats as S


def fold_scores(X: np.ndarray, y: np.ndarray, seeds=C.SEEDS) -> np.ndarray:
    """macro-F1 over len(seeds) x N_FOLDS folds."""
    out = []
    params = dict(C.XGB_PARAMS, num_class=len(np.unique(y)))
    for seed in seeds:
        skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)
        for train, test in skf.split(X, y):
            clf = XGBClassifier(**params).fit(X[train], y[train])
            out.append(f1_score(y[test], clf.predict(X[test]), average="macro"))
    return np.asarray(out)


def run() -> pd.DataFrame:
    df = D.load_frame()
    net, sen = D.feature_sets(df)
    atk = D.attack_only(df)

    subsets = {
        "all devices": atk,
        "publishers only": D.publisher_subset(atk),
    }

    rows = []
    for label, frame in subsets.items():
        y, classes, _ = D.encode(frame)
        arms = {
            "NET": D.matrix(frame, net),
            "SEN": D.matrix(frame, sen),
            "FUSED": D.matrix(frame, net + sen),
        }
        scores = {name: fold_scores(X, y) for name, X in arms.items()}
        diff = scores["FUSED"] - scores["NET"]
        lo, hi = S.paired_ci(diff)

        rows.append(dict(
            subset=label, n_rows=len(frame), n_classes=len(classes),
            NET=scores["NET"].mean(), SEN=scores["SEN"].mean(),
            FUSED=scores["FUSED"].mean(),
            delta=diff.mean(), ci_low=lo, ci_high=hi,
            wilcoxon_p=S.wilcoxon_p(scores["FUSED"], scores["NET"]),
            tost_p=S.tost(diff), n_folds=len(diff),
        ))
        np.save(C.RESULTS / f"folds_net_{label.split()[0]}.npy", scores["NET"])
        np.save(C.RESULTS / f"folds_fused_{label.split()[0]}.npy", scores["FUSED"])

    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "ablation_w10.csv", index=False)
    print(out.round(4).to_string(index=False))
    return out


if __name__ == "__main__":
    run()
