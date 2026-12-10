"""Shared helpers for the PTB VI capstone: data, folds, tuning, evaluation."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_validate

SEED = 42
DATA = Path(__file__).parent

# Q5 cost matrix: rows = true type, columns = action
TYPES = ["normie", "pro", "cheater", "griefer"]
ACTIONS = ["encourage", "retain", "warn", "terminate"]
COST = np.array([[0, 1, 5, 30],
                 [4, 0, 18, 100],
                 [6, 10, 0, 20],
                 [24, 30, 10, 0]])


def load():
    """Return players, weekly, outcomes, league DataFrames."""
    return tuple(pd.read_csv(DATA / f"PTB_VI_{name}.csv")
                 for name in ["Players", "Weekly", "Outcomes", "League"])


def folds(stratify=False):
    """The same 5 folds for every model in a question."""
    cls = StratifiedKFold if stratify else KFold
    return cls(n_splits=5, shuffle=True, random_state=SEED)


def tuner(pipe, params, scoring, stratify=False, n_iter=25):
    """Standard randomized hyper-parameter search. No params -> plain pipeline."""
    if not params:
        return pipe
    return RandomizedSearchCV(pipe, params, n_iter=n_iter, scoring=scoring,
                              cv=folds(stratify), random_state=SEED, n_jobs=-1)


def evaluate(models, X, y, scoring, stratify=False, n_iter=25):
    """Nested CV: tune inside each outer training fold, score on its validation fold.

    models: {name: (pipeline, param_distributions)}
    scoring: a single sklearn scorer name, or a list (first one is used for tuning).
    Returns (per-fold table, {name: list of fitted fold estimators}).
    """
    scorers = [scoring] if isinstance(scoring, str) else list(scoring)
    rows, fitted = [], {}
    for name, (pipe, params) in models.items():
        cv = cross_validate(tuner(pipe, params, scorers[0], stratify, n_iter), X, y,
                            cv=folds(stratify), scoring=scorers,
                            return_estimator=True, return_indices=True, n_jobs=1)
        fitted[name] = cv
        for k, est in enumerate(cv["estimator"]):
            row = {"model": name, "fold": k}
            for s in scorers:
                row[s] = cv[f"test_{s}"][k]
            row["best_params"] = getattr(est, "best_params_", {})
            rows.append(row)
        print(f"  done: {name}")
    return pd.DataFrame(rows), fitted
