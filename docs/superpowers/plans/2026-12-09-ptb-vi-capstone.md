# PTB VI Capstone Plan (simple version)

**Goal:** Answer the five questions with simple, reproducible scikit-learn scripts that produce the tables, figures and predictions for the report. The report and video are written by the user, not part of this plan.

**Spec:** `PTB_VI_Capstone_Specs (1).pdf`

**Approach:** One short script per question plus a small shared `common.py`. All supervised modelling (Q1–Q4) uses one fixed **5-fold CV** (the same folds for every model) and one standard **randomized search** for hyper-parameter tuning. Seed 42 everywhere. No tests, no subsampling.

## Files

```
common.py          data loading, SEED, COST, folds(), tuner(), evaluate()
q1_regression.py
q2_importance.py
q34_classify.py    churn and monetization (one function, run twice)
q5_segments.py
outputs/           figures (.png), tables (.csv), predictions (.csv)
```

## Rules to respect (from the spec)

- Q1–Q2: use only the 40 launch measures; drop `player_id` and `grand_depart` from X.
- Q3–Q4: use only the weekly data, the 40 launch measures and `eligible`. Never use `player_id`, `grand_depart`, `churn` or `monetization` as features.
- Q4: use eligible players only (7,619 labeled, 1,889 to predict).
- Q5: use league data only, and never in Q1–Q4.
- Keep all preprocessing inside an sklearn `Pipeline`, and tune only on the training part of each split.

---

### Step 0: Setup and shared helpers (`common.py`)
- Create `.venv` and `pip install pandas numpy scipy scikit-learn matplotlib seaborn umap-learn`.
- `load()` returns the four DataFrames; `SEED = 42`; `COST = np.array([[0,1,5,30],[4,0,18,100],[6,10,0,20],[24,30,10,0]])`.
- **`folds(stratify=False)`**: returns `KFold(5, shuffle=True, random_state=SEED)` (or `StratifiedKFold` for classification). Every model in a question uses these same folds.
- **`tuner(pipe, params, scoring, n_iter=25)`**: the standard tuning for every model: `RandomizedSearchCV(pipe, params, n_iter=n_iter, scoring=scoring, cv=folds(...), random_state=SEED, n_jobs=-1)`. `params` are scipy distributions (`loguniform`, `randint`, `uniform`). Models with no hyper-parameters (mean, OLS) skip the search.
- **`evaluate(models, X, y, scoring)`**: nested CV in one line per model, `cross_validate(tuner(...), X, y, cv=folds(...), scoring=..., return_estimator=True)`. Tuning happens only inside each outer training fold. It returns a table of score per fold, the mean ± SD, and the best params chosen in each fold.

### Step 1: Q1, predicting the Grand Départ score (`q1_regression.py`)
- X = the 40 measures; y = `grand_depart`; 9,600 labeled players; `folds()`.
- Pipelines are `log1p` on skewed columns, then `StandardScaler`, then the model. Search spaces:
  - Mean (`DummyRegressor`) and OLS: none.
  - Ridge: `alpha ~ loguniform(1e-3, 1e3)`.
  - Lasso: `alpha ~ loguniform(1e-4, 10)`.
  - Optional `HistGradientBoostingRegressor`: `learning_rate ~ loguniform(0.01, 0.3)`, `max_depth ~ randint(2, 8)`, `max_iter ~ randint(100, 600)`.
- `evaluate(..., scoring="neg_root_mean_squared_error")` gives a table of RMSE per fold and mean ± SD, plus a plot of RMSE by model.
- Choice: pick the lowest mean RMSE, or the simpler model when the gap is smaller than one SD.
- Final model: fit `tuner()` for the chosen model on all 9,600 players, predict the 2,400, and save `outputs/q1_predictions.csv`.

### Step 2: Q2, which variables matter (`q2_importance.py`)
- Correlation heatmap to find variables that tell the same story (e.g. `distance_km` and `odometer_miles`).
- Define "best" as the largest RMSE increase when a variable is shuffled. Run `permutation_importance` on the validation fold of each of the 5 Q1 folds, using the tuned model from that fold (returned by `evaluate`).
- Stability: rank each variable in each fold, and report the median rank and how often it lands in the top 5.
- Racing vs Finance: run `evaluate()` on three versions of the chosen model, using hours/practice variables only, spending variables only, and both.
- Output: a top-10 chart with error bars across splits, a stability table, and notes on direction and causation.

### Step 3: Q3 churn and Q4 monetization (`q34_classify.py`)
- Features: pivot the weekly file wide (one column per variable × week), plus `weeks_since_active`, the 40 launch measures and `eligible`.
- `folds(stratify=True)`: every model uses the same validation players. Each player is one row, so their weeks stay together.
- Models and search spaces, all through `tuner()` with `scoring="roc_auc"` (Q3) or `"average_precision"` (Q4):
  - `LogisticRegression`: `C ~ loguniform(1e-3, 1e2)`.
  - `SVC` (scaled, RBF): `C ~ loguniform(1e-2, 1e2)`, `gamma ~ loguniform(1e-4, 1e-1)`, `probability=False` (rank with `decision_function`).
  - `RandomForestClassifier`: `min_samples_leaf ~ randint(1, 50)`, `max_features ~ uniform(0.1, 0.6)`.
  - `HistGradientBoostingClassifier`: `learning_rate ~ loguniform(0.01, 0.3)`, `max_depth ~ randint(2, 8)`, `max_iter ~ randint(100, 500)`.
- Table of ROC AUC and AP (mean ± SD) per model, compared with 0.5 and with the validation prevalence (about 0.28 for churn, about 0.12 for monetization).
- Cutoff: using out-of-fold scores (`cross_val_predict`), show precision and recall when contacting the top 10/20/30%; pick one and justify it.
- Final model: fit `tuner()` for the best model on all labeled players and save `outputs/q3_churn.csv` and `outputs/q4_monetization.csv` (`player_id, score`).
- Runs:
  - `run(target="churn", eligible_only=False, scoring="roc_auc")`
  - `run(target="monetization", eligible_only=True, scoring="average_precision")`

### Step 4: Q5, segments and actions (`q5_segments.py`)
- Preprocess: `log1p` the counts, add a few rates (win rate, reports per encounter, collisions per km, etc.), then `StandardScaler`.
- Projections: PCA and UMAP (or t-SNE) scatter plots.
- Clustering and stability:
  - k-means for k = 2..8, choosing k by silhouette
  - DBSCAN to find outliers
  - Stability across settings: rerun with different seeds and nearby k / eps values, and compare labels with ARI
- Profile each cluster (median of the original measures) and map clusters to normie/pro/cheater/griefer. **Pause here to review the mapping together.**
- `GaussianMixture` gives the probability of each type for every player. The action is `argmin(P @ COST)`, the lowest expected cost.
- Save `outputs/q5_labels.csv` (`player_id, type, action`), plus examples of clear and ambiguous players.
