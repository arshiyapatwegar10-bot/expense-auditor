from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
def _normalize_0_1(values: np.ndarray) -> np.ndarray:
    """Normalize a 1D array to [0, 1] safely even when all values are identical."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return arr
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if np.isclose(vmax - vmin, 0.0):
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - vmin) / (vmax - vmin), 0.0, 1.0)
def run_unsupervised_models(
    df: pd.DataFrame,
    X_scaled: np.ndarray,
    n_clusters: int = 4,
    contamination: float = 0.05,
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit K-Means, Isolation Forest, and Local Outlier Factor and attach normalized scores."""
    out = df.copy()
    n_samples = len(out)
    if n_samples == 0 or X_scaled.size == 0:
        out["kmeans_cluster"] = pd.Series(dtype=int)
        out["kmeans_dist_score"] = pd.Series(dtype=float)
        out["isolation_forest_score"] = pd.Series(dtype=float)
        out["lof_score"] = pd.Series(dtype=float)
        return out
    # 1. K-Means Clustering + centroid distance anomaly score
    k = max(1, min(int(n_clusters), n_samples))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    cluster_labels = kmeans.fit_predict(X_scaled)
    centroids = kmeans.cluster_centers_[cluster_labels]
    distances = np.linalg.norm(X_scaled - centroids, axis=1)
    # 2. Isolation Forest (higher score = more anomalous)
    contam = float(np.clip(contamination, 0.01, 0.25))
    iso = IsolationForest(
        n_estimators=150,
        contamination=contam,
        random_state=random_state,
    )
    iso.fit(X_scaled)
    # decision_function is higher for normal points and lower for outliers
    raw_iso_anomaly = -iso.decision_function(X_scaled)
    # 3. Local Outlier Factor (higher score = more anomalous)
    if n_samples > 1:
        n_neighbors = max(1, min(20, n_samples - 1))
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contam)
        lof.fit_predict(X_scaled)
        # negative_outlier_factor_ is more negative for outliers
        raw_lof_anomaly = -lof.negative_outlier_factor_
    else:
        raw_lof_anomaly = np.zeros(n_samples, dtype=float)
    out["kmeans_cluster"] = cluster_labels.astype(int)
    out["kmeans_dist_score"] = np.round(_normalize_0_1(distances), 4)
    out["isolation_forest_score"] = np.round(_normalize_0_1(raw_iso_anomaly), 4)
    out["lof_score"] = np.round(_normalize_0_1(raw_lof_anomaly), 4)
    return out
