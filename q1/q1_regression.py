"""Q1: predict Grand Départ scores from the 40 launch measures (days 1-75)."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import loguniform, randint
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, for common.py
from common import SEED, evaluate, load, tuner

OUT = Path(__file__).parent / "outputs"
OUT.mkdir(exist_ok=True)

players, *_ = load()
FEATURES = [c for c in players.columns if c not in ("player_id", "grand_depart")]
# Bounded, roughly symmetric measures stay as-is; every other (right-skewed) measure gets log1p.
BOUNDED = ["tutorial_score", "days_since_signup", "activity_types", "districts_visited"]
SKEWED = [c for c in FEATURES if c not in BOUNDED]

train = players[players.grand_depart.notna()]
test = players[players.grand_depart.isna()]
X, y = train[FEATURES], train.grand_depart


def linear(model):
    """log1p skewed columns -> standardize -> model (all fitted inside each training fold)."""
    skewed = lambda df: [c for c in df.columns if c in SKEWED]  # works for any subset of the 40 measures
    prep = ColumnTransformer([("log", FunctionTransformer(np.log1p), skewed)], remainder="passthrough")
    return make_pipeline(prep, StandardScaler(), model)


MODELS = {
    "mean": (make_pipeline(DummyRegressor()), None),
    "ols": (linear(LinearRegression()), None),
    "ridge": (linear(Ridge()), {"ridge__alpha": loguniform(1e-3, 1e3)}),
    "lasso": (linear(Lasso(max_iter=20000)), {"lasso__alpha": loguniform(1e-2, 10)}),
    "gbm": (make_pipeline(HistGradientBoostingRegressor(random_state=SEED)),
            {"histgradientboostingregressor__learning_rate": loguniform(0.01, 0.3),
             "histgradientboostingregressor__max_depth": randint(2, 8),
             "histgradientboostingregressor__max_iter": randint(100, 600),
             "histgradientboostingregressor__min_samples_leaf": randint(10, 100)}),
}

if __name__ == "__main__":
    print(f"Labeled: {len(train)}  Test: {len(test)}  Features: {len(FEATURES)}")
    folds_tbl, fitted = evaluate(MODELS, X, y, "neg_root_mean_squared_error")
    folds_tbl["rmse"] = -folds_tbl.pop("neg_root_mean_squared_error")
    folds_tbl.to_csv(OUT / "q1_rmse_by_fold.csv", index=False)

    summary = (folds_tbl.groupby("model", sort=False).rmse.agg(["mean", "std"])
               .round(2).rename(columns={"mean": "rmse_mean", "std": "rmse_sd"}))
    summary.to_csv(OUT / "q1_rmse_summary.csv")
    print("\nRMSE by fold (rows = model):")
    print(folds_tbl.pivot(index="model", columns="fold", values="rmse").round(2).loc[summary.index].to_string())
    print("\nSummary:\n" + summary.to_string())
    print("\nBest params per fold:")
    for _, r in folds_tbl[folds_tbl.best_params.astype(bool)].iterrows():
        print(f"  {r.model} fold {r.fold}: { {k.split('__')[-1]: round(float(v), 4) for k, v in r.best_params.items()} }")

    # Selection: lowest mean CV RMSE.
    choice = summary.rmse_mean.idxmin()
    print(f"\nChosen model: {choice}")

    # Plot RMSE per fold for each model.
    fig, ax = plt.subplots(figsize=(7, 4))
    order = summary.sort_values("rmse_mean").index
    ax.boxplot([folds_tbl.loc[folds_tbl.model == m, "rmse"] for m in order], tick_labels=order)
    ax.set_ylabel("Validation RMSE (points)")
    ax.set_title("Q1: 5-fold CV RMSE by model (same folds)")
    fig.tight_layout()
    fig.savefig(OUT / "q1_rmse_by_model.png", dpi=150)

    # Refit chosen model (with tuning) on all 9,600 labeled players and predict the 2,400.
    final = tuner(*MODELS[choice], "neg_root_mean_squared_error").fit(X, y)
    params = getattr(final, "best_params_", {})
    pred = test[["player_id"]].assign(grand_depart=final.predict(test[FEATURES]).round(1))
    pred.to_csv(OUT / "q1_predictions.csv", index=False)
    json.dump({"chosen": choice,
               "cv_rmse_mean": float(summary.loc[choice, "rmse_mean"]),
               "cv_rmse_sd": float(summary.loc[choice, "rmse_sd"]),
               "final_params": {k: float(v) for k, v in params.items()}},
              open(OUT / "q1_choice.json", "w"), indent=2)
    print(f"Final params: { {k: round(float(v), 4) for k, v in params.items()} }\nSaved {len(pred)} predictions to outputs/q1_predictions.csv")
