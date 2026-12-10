"""Q1 final model: Lasso + ratios, tuned with RandomizedSearchCV.

The random search tunes the Lasso penalty AND the preprocessing choices together:
  - alpha          : Lasso penalty strength (log-uniform 0.001 to 10)
  - ratios         : add the 16 engineered ratios, or not
  - log transform  : log1p the skewed measures, or leave them raw
  - scaler         : StandardScaler or RobustScaler (Lasso's penalty depends on feature scale)
Step 1 estimates accuracy honestly (nested CV: the search runs inside each training fold).
Step 2 runs the same search on all 9,600 labeled players and predicts the 2,400 test players.
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, RobustScaler, StandardScaler

from q1_features import RATIOS, add_ratios
from q1_regression import OUT, SKEWED, X, test, y, FEATURES
from common import evaluate, tuner

N_ITER = 60
SCORING = "neg_root_mean_squared_error"
log1p = FunctionTransformer(np.log1p, feature_names_out="one-to-one")
to_log = lambda df: [c for c in df.columns if c in SKEWED or c in RATIOS]

pipe = Pipeline([
    ("ratios", FunctionTransformer(add_ratios)),
    ("log", ColumnTransformer([("log", log1p, to_log)], remainder="passthrough")),
    ("scale", StandardScaler()),
    ("lasso", Lasso(max_iter=20000)),
])
params = {
    "lasso__alpha": loguniform(1e-3, 10),
    "ratios": [FunctionTransformer(add_ratios), "passthrough"],
    "log__log": [log1p, "passthrough"],
    "scale": [StandardScaler(), RobustScaler()],
}


def describe(p):
    """Readable version of a best_params_ dict."""
    return {"alpha": round(float(p["lasso__alpha"]), 4),
            "ratios": p["ratios"] != "passthrough",
            "log": p["log__log"] != "passthrough",
            "scaler": type(p["scale"]).__name__}


if __name__ == "__main__":
    # 1. Honest accuracy: nested CV on the same 5 folds as every other Q1 model.
    tbl, _ = evaluate({"lasso_ratios_tuned": (pipe, params)}, X, y, SCORING, n_iter=N_ITER)
    tbl["rmse"] = -tbl.pop(SCORING)
    print("\nNested CV RMSE per fold:", tbl.rmse.round(2).tolist())
    print(f"Mean: {tbl.rmse.mean():.2f} ± {tbl.rmse.std():.2f}")
    for k, p in enumerate(tbl.best_params):
        print(f"  fold {k} best: {describe(p)}")

    # 2. Final model: same search on all 9,600 labeled players.
    search = tuner(pipe, params, SCORING, n_iter=N_ITER).fit(X, y)
    best = describe(search.best_params_)
    print(f"\nFinal search best: {best}  (inner CV RMSE {-search.best_score_:.2f})")

    res = pd.DataFrame(search.cv_results_)
    res = pd.DataFrame({
        "alpha": res.param_lasso__alpha.astype(float),
        "ratios": res.param_ratios.astype(str) != "passthrough",
        "log": res.param_log__log.astype(str) != "passthrough",
        "scaler": res.param_scale.astype(str).str.split("(").str[0],
        "rmse": -res.mean_test_score,
    }).sort_values("rmse")
    res.to_csv(OUT / "q1_final_search.csv", index=False)
    print("\nTop 5 settings tried:\n" + res.head().round(3).to_string(index=False))
    print("\nBest RMSE by preprocessing choice:")
    for col in ["ratios", "log", "scaler"]:
        print(f"  {col}: {res.groupby(col).rmse.min().round(2).to_dict()}")

    pred = test[["player_id"]].assign(grand_depart=search.predict(test[FEATURES]).round(1))
    pred.to_csv(OUT / "q1_predictions.csv", index=False)
    json.dump({"model": "lasso + ratios, tuned with RandomizedSearchCV",
               "nested_cv_rmse_mean": round(float(tbl.rmse.mean()), 2),
               "nested_cv_rmse_sd": round(float(tbl.rmse.std()), 2),
               "final_params": best, "n_iter": N_ITER},
              open(OUT / "q1_choice.json", "w"), indent=2)
    print(f"\nSaved {len(pred)} predictions to q1/outputs/q1_predictions.csv")

    # Plot: RMSE vs alpha for every setting tried.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (r, l), g in res.groupby(["ratios", "log"]):
        ax.scatter(g.alpha, g.rmse, label=f"ratios={r}, log={l}", s=18)
    ax.set(xscale="log", xlabel="Lasso alpha", ylabel="Inner CV RMSE (points)",
           title=f"Q1: randomized search ({N_ITER} settings) on all labeled players")
    ax.set_ylim(res.rmse.min() - 1, res.rmse.min() + 15)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "q1_final_search.png", dpi=150)
