"""What happens if we drop highly correlated launch measures?

For each threshold: group measures whose |correlation| is above it and keep one per group
(the member most correlated with the rest of its group). Then rerun OLS / Ridge / Lasso
on the same 5 folds and compare RMSE and multicollinearity (max VIF).
The groups use the predictors only (never grand_depart), so the outcome does not leak in.
"""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from q1_regression import MODELS, OUT, SKEWED, X, y
from common import evaluate

logX = X.copy()
logX[SKEWED] = np.log1p(logX[SKEWED])
corr = logX.corr()
tree = linkage(squareform((1 - corr.abs()).clip(lower=0).to_numpy(), checks=False), "average")


def keep_one_per_group(threshold):
    groups = fcluster(tree, t=1 - threshold, criterion="distance")
    keep, dropped = [], {}
    for g in np.unique(groups):
        members = corr.index[groups == g]
        rep = corr.loc[members, members].abs().mean().idxmax()
        keep.append(rep)
        if len(members) > 1:
            dropped[rep] = [m for m in members if m != rep]
    return keep, dropped


def max_vif(cols):
    """VIF of each measure = diagonal of the inverse correlation matrix; report the largest."""
    return np.diag(np.linalg.inv(corr.loc[cols, cols])).max()


linear_models = {m: MODELS[m] for m in ("ols", "ridge", "lasso")}
rows = []
for threshold in [None, 0.95, 0.90, 0.80]:
    cols, dropped = (list(X.columns), {}) if threshold is None else keep_one_per_group(threshold)
    label = "all 40" if threshold is None else f"|r| > {threshold}"
    print(f"\n{label}: keep {len(cols)} measures, max VIF {max_vif(cols):,.0f}")
    for rep, gone in dropped.items():
        print(f"   keep {rep:<22} drop {', '.join(gone)}")

    tbl, _ = evaluate(linear_models, X[cols], y, "neg_root_mean_squared_error")
    tbl["rmse"] = -tbl.pop("neg_root_mean_squared_error")
    for m, r in tbl.groupby("model", sort=False).rmse.agg(["mean", "std"]).iterrows():
        rows.append({"rule": label, "n": len(cols), "max_vif": round(max_vif(cols)),
                     "model": m, "rmse": round(r["mean"], 2), "sd": round(r["std"], 2)})

out = pd.DataFrame(rows)
out.to_csv(OUT / "q1_drop_correlated.csv", index=False)
print("\nCV RMSE (same 5 folds):")
print(out.pivot(index=["rule", "n", "max_vif"], columns="model", values="rmse")
      .reindex(columns=["ols", "ridge", "lasso"]).sort_index(level="n", ascending=False).to_string())
