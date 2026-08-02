"""Experiment 2 - nested SHAP-guided feature selection.

Ranking happens inside each training fold and never touches that fold's test
rows. Selecting once on the full set and then cross-validating on the same
rows lets selection see test data; on this dataset the resulting optimism is
+0.0003 macro-F1, but that is a measurement, not a general guarantee, so the
nested estimate is the one reported.
"""
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from . import config as C, data as D, stats as S
from .ablation import fold_scores


def _shap_importance(model, X_sub: np.ndarray) -> np.ndarray:
    """Mean |SHAP| per feature, averaged over classes."""
    values = shap.TreeExplainer(model).shap_values(X_sub)
    per_feature = np.abs(values).mean(axis=2) if values.ndim == 3 else np.abs(values)
    return per_feature.mean(axis=0)


def run() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    df = D.load_frame()
    net, _ = D.feature_sets(df)
    atk = D.attack_only(df)
    y, classes, _ = D.encode(atk)
    X = D.matrix(atk, net)
    params = dict(C.XGB_PARAMS, num_class=len(classes))

    rank_rows, sweep_rows = [], []
    fold_id = 0

    for seed in C.SEEDS:
        skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=seed)
        for train, test in skf.split(X, y):
            full = XGBClassifier(**params).fit(X[train], y[train])

            n_sub = min(C.SHAP_SUBSAMPLE, len(train))
            sub, _ = train_test_split(train, train_size=n_sub,
                                      stratify=y[train], random_state=seed)
            importance = _shap_importance(full, X[sub])
            order = np.argsort(-importance)

            for position, j in enumerate(order):
                rank_rows.append(dict(fold=fold_id, feature=net[j],
                                      rank=position + 1,
                                      mean_abs_shap=float(importance[j])))

            for k in C.K_GRID:
                cols = order[:k]
                clf = XGBClassifier(**params).fit(X[train][:, cols], y[train])
                sweep_rows.append(dict(
                    fold=fold_id, k=k,
                    macro_f1=f1_score(y[test], clf.predict(X[test][:, cols]),
                                      average="macro")))
            fold_id += 1
            print(f"  fold {fold_id}/{len(C.SEEDS) * C.N_FOLDS}", flush=True)

    ranks = pd.DataFrame(rank_rows)
    sweep = pd.DataFrame(sweep_rows)
    ranks.to_csv(C.RESULTS / "shap_ranks_by_fold_w10.csv", index=False)
    sweep.to_csv(C.RESULTS / "ksweep_nested_w10.csv", index=False)

    # ---- rank stability and the consensus set
    agg = (ranks.groupby("feature")
           .agg(mean_rank=("rank", "mean"), sd_rank=("rank", "std"),
                best=("rank", "min"), worst=("rank", "max"),
                mean_abs_shap=("mean_abs_shap", "mean"))
           .sort_values("mean_rank"))
    agg["top15_freq"] = (ranks[ranks["rank"] <= C.K_STAR]
                         .groupby("feature").size()
                         .reindex(agg.index).fillna(0).astype(int))
    agg.to_csv(C.RESULTS / "shap_rank_stability_w10.csv")
    consensus = agg.index[:C.K_STAR].tolist()

    summary = (sweep.groupby("k")["macro_f1"].agg(["mean", "std", "count"]))
    summary["retention"] = summary["mean"] / summary.loc[64, "mean"]
    summary.to_csv(C.RESULTS / "ksweep_summary_w10.csv")

    # ---- consensus model vs full model, and the optimism gap
    f_full = fold_scores(X, y)
    f_cons = fold_scores(X[:, [net.index(c) for c in consensus]], y)
    diff = f_cons - f_full
    lo, hi = S.paired_ci(diff)

    nested_k = summary.loc[C.K_STAR, "mean"]
    report = dict(
        macro_f1_full=float(f_full.mean()), sd_full=float(f_full.std(ddof=1)),
        macro_f1_consensus=float(f_cons.mean()), sd_consensus=float(f_cons.std(ddof=1)),
        macro_f1_nested=float(nested_k),
        optimism_gap=float(f_cons.mean() - nested_k),
        delta=float(diff.mean()), ci_low=float(lo), ci_high=float(hi),
        tost_p=float(S.tost(diff)), margin=C.EQUIVALENCE_MARGIN,
        n_folds=len(diff), consensus_features=consensus,
    )
    pd.Series(report).to_json(C.RESULTS / "compact_model_w10.json", indent=2)

    np.save(C.RESULTS / "folds_full64.npy", f_full)
    np.save(C.RESULTS / "folds_consensus15.npy", f_cons)

    print(summary.round(4).to_string())
    print(f"\noptimism gap {report['optimism_gap']:+.4f}  "
          f"TOST p={report['tost_p']:.3g} at +/-{C.EQUIVALENCE_MARGIN}")
    return summary.reset_index(), agg.reset_index(), consensus


if __name__ == "__main__":
    run()
