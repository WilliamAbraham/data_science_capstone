"""Q1 feature engineering: does adding ratios or non-linear transformations beat the plain Lasso?

All engineered features are built only from the 40 launch measures, row by row (no fitting),
so they cannot leak information across folds. Splines are fitted inside each training fold.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

from q1_regression import OUT, SKEWED, X, y
from common import evaluate

# Each engineered feature -> (numerator, denominator). Lets Q2 trace features back to the original measures.
RATIOS = {
    "fail_rate":            ("challenges_failed", "challenges_attempted"),
    "replay_share":         ("route_replays", "challenges_attempted"),
    "race_share":           ("races_entered", "challenges_attempted"),
    "completed_per_try":    ("activities_completed", "challenges_attempted"),
    "riding_share":         ("riding_hours", "hours_played"),
    "competitive_share":    ("competitive_hours", "hours_played"),
    "coop_share":           ("coop_hours", "hours_played"),
    "night_share":          ("night_hours", "hours_played"),
    "speed_kmh":            ("distance_km", "riding_hours"),
    "crashes_per_km":       ("crashes", "distance_km"),
    "drills_per_hour":      ("practice_drills", "hours_played"),
    "hours_per_active_day": ("hours_played", "active_days"),
    "active_day_rate":      ("active_days", "days_since_signup"),
    "upgrades_per_bike":    ("upgrades_bought", "bikes_owned"),
    "spokes_spent_share":   ("spokes_spent", "spokes_earned"),
    "usd_per_hour":         ("usd_spent", "hours_played"),
}


def add_ratios(df):
    df = df.copy()
    for name, (num, den) in RATIOS.items():
        df[name] = np.where(df[den] > 0, df[num] / df[den].where(df[den] > 0), 0.0)
    return df


def pipeline(model, ratios=False, splines=False):
    """[ratios] -> log1p skewed columns -> standardize -> [splines] -> model."""
    to_log = lambda df: [c for c in df.columns if c in SKEWED or c in RATIOS]  # all are non-negative
    steps = [ColumnTransformer([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), to_log)], remainder="passthrough"),
             StandardScaler()]
    if ratios:
        steps.insert(0, FunctionTransformer(add_ratios))
    if splines:
        steps.append(SplineTransformer(n_knots=5, degree=3))  # a smooth curve per feature, still additive
    return make_pipeline(*steps, model)


alpha = lambda name, lo, hi: {f"{name}__alpha": loguniform(lo, hi)}
MODELS = {
    "lasso (40 measures)":            (pipeline(Lasso(max_iter=20000)), alpha("lasso", 1e-2, 10)),
    "lasso + ratios":                 (pipeline(Lasso(max_iter=20000), ratios=True), alpha("lasso", 1e-2, 10)),
    "ridge + splines":                (pipeline(Ridge(), splines=True), alpha("ridge", 1e-1, 1e4)),
    "ridge + ratios + splines":       (pipeline(Ridge(), ratios=True, splines=True), alpha("ridge", 1e-1, 1e4)),
}

if __name__ == "__main__":
    tbl, fitted = evaluate(MODELS, X, y, "neg_root_mean_squared_error")
    tbl["rmse"] = -tbl.pop("neg_root_mean_squared_error")
    summary = tbl.groupby("model", sort=False).rmse.agg(["mean", "std"]).round(2)
    summary.to_csv(OUT / "q1_features_rmse.csv")
    print("\nCV RMSE (same 5 folds):\n" + summary.to_string())

    # Which ratios did the Lasso keep? (refit on all labeled players with the median tuned alpha)
    a = float(np.median([p["lasso__alpha"] for p in tbl.loc[tbl.model == "lasso + ratios", "best_params"]]))
    m = pipeline(Lasso(alpha=a, max_iter=20000), ratios=True).fit(X, y)
    names = [n.split("__")[-1] for n in m[1].get_feature_names_out()]
    coef = pd.Series(m[-1].coef_, index=names)
    print("\nLasso + ratios: standardized coefficients of the engineered features")
    print(coef[list(RATIOS)].sort_values(key=abs, ascending=False).round(2).to_string())
    coef.to_csv(OUT / "q1_features_lasso_coef.csv", header=["coef"])

    fig, ax = plt.subplots(figsize=(8, 4))
    fig.subplots_adjust(left=0.3)
    ax.barh(summary.index[::-1], summary["mean"][::-1], xerr=summary["std"][::-1])
    ax.set_xlim(75, summary["mean"].max() + 3)
    ax.set_xlabel("5-fold CV RMSE (points)")
    ax.set_title("Q1: effect of feature engineering")
    fig.tight_layout()
    fig.savefig(OUT / "q1_features.png", dpi=150)
