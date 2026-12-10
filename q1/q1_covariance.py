"""Covariance matrix of the 40 launch measures, after the same log1p + standardize step PCA uses.

After standardizing, the covariance matrix equals the correlation matrix (diagonal = 1).
Rows/columns are ordered by hierarchical clustering so related measures sit together.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from sklearn.linear_model import LinearRegression

from q1_regression import BOUNDED, OUT, SKEWED, X, linear

Z = linear(LinearRegression())[:-1].fit_transform(X)  # log1p -> StandardScaler (what PCA sees)
cov = pd.DataFrame(np.cov(Z, rowvar=False), index=SKEWED + BOUNDED, columns=SKEWED + BOUNDED)
order = cov.index[leaves_list(linkage(squareform((1 - cov.abs()).clip(lower=0).to_numpy(), checks=False), "average"))]
cov = cov.loc[order, order]
cov.round(3).to_csv(OUT / "q1_covariance.csv")

# Most strongly related pairs
pairs = cov.where(np.triu(np.ones(cov.shape, bool), k=1)).stack()
print("Top 15 pairs by |covariance|:")
print(pairs.reindex(pairs.abs().sort_values(ascending=False).index).head(15).round(3).to_string())

fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(cov, cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax,
            cbar_kws={"label": "covariance (= correlation after standardizing)"})
ax.set_title("Covariance of the 40 launch measures (log1p + standardized, clustered order)")
fig.tight_layout()
fig.savefig(OUT / "q1_covariance.png", dpi=150)
