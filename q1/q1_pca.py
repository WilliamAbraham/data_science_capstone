"""Q1 extra: principal components regression (PCA -> linear regression).

PCA is fit inside each training fold (it is part of the pipeline), so validation players never shape the components.
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import randint
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

from q1_regression import OUT, X, linear, y
from common import evaluate, folds

pipe = linear(LinearRegression())
pipe.steps.insert(-1, ("pca", PCA()))  # log1p -> scale -> PCA -> OLS

# 1. How much variance does each component capture? (descriptive only)
ratio = pipe[:-1].fit(X).named_steps["pca"].explained_variance_ratio_
print("Variance explained by first 5 components:", ratio[:5].round(3), " cumulative:", ratio[:5].sum().round(3))
print("Components needed for 90% of variance:", int(np.argmax(ratio.cumsum() >= 0.9)) + 1)

# 2. CV RMSE for every number of components k (same 5 folds as the other models).
ks = range(1, X.shape[1] + 1)
rmse = [-cross_val_score(pipe.set_params(pca__n_components=k), X, y, cv=folds(),
                         scoring="neg_root_mean_squared_error").mean() for k in ks]
print("CV RMSE at k=1, 5, 10, 20, 40:", [round(float(rmse[k - 1]), 1) for k in (1, 5, 10, 20, 40)])

# 3. Honest estimate: tune k with the standard randomized search inside each fold (nested CV).
tbl, _ = evaluate({"pcr": (pipe, {"pca__n_components": randint(1, X.shape[1] + 1)})}, X, y,
                  "neg_root_mean_squared_error")
tbl["rmse"] = -tbl.pop("neg_root_mean_squared_error")
tbl.to_csv(OUT / "q1_pca_rmse_by_fold.csv", index=False)
print(f"Tuned PCR RMSE: {tbl.rmse.mean():.2f} ± {tbl.rmse.std():.2f}  "
      f"(k chosen per fold: {[p['pca__n_components'] for p in tbl.best_params]})")

# Plots: scree and RMSE vs k.
fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
a.bar(ks, ratio)
a.plot(ks, ratio.cumsum(), color="black", marker=".")
a.set(xlabel="Component", ylabel="Share of variance", title="Scree plot (40 launch measures)")
b.plot(ks, rmse, marker=".")
b.axhline(81.13, color="grey", ls="--", label="Lasso (81.1)")
b.set(xlabel="Number of components k", ylabel="5-fold CV RMSE (points)", title="PCA regression: RMSE vs k")
b.legend()
fig.tight_layout()
fig.savefig(OUT / "q1_pca.png", dpi=150)
