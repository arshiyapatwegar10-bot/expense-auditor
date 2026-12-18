from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
def build_feature_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Engineer behavioral and contextual features and return an enriched DataFrame + scaled matrix."""
    feat_df = df.copy()
    feat_df["claim_date"] = pd.to_datetime(feat_df["claim_date"])
    feat_df["amount"] = pd.to_numeric(feat_df["amount"], errors="coerce").fillna(0.0)
    # Skew-adjusted amount and category-relative spend
    feat_df["log_amount"] = np.log1p(np.maximum(feat_df["amount"], 0.0))
    cat_means = feat_df.groupby("category")["amount"].transform("mean").replace(0, np.nan)
    feat_df["amount_vs_cat_avg"] = (feat_df["amount"] / cat_means).fillna(1.0).clip(0.0, 20.0)
    # Temporal & employee activity features
    feat_df["day_of_week"] = feat_df["claim_date"].dt.dayofweek.astype(int)
    feat_df["is_weekend"] = feat_df["day_of_week"].isin([5, 6]).astype(int)
    emp_counts = feat_df.groupby("employee_id")["claim_id"].transform("count")
    feat_df["emp_claim_freq"] = emp_counts.astype(float)
    num_cols = ["amount", "log_amount", "amount_vs_cat_avg", "day_of_week", "is_weekend", "emp_claim_freq"]
    cat_dummies = pd.get_dummies(
        feat_df[["department", "category"]],
        prefix=["dept", "cat"],
        dtype=float,
    )
    X_raw = pd.concat([feat_df[num_cols].astype(float), cat_dummies], axis=1).fillna(0.0)
    if len(X_raw) == 0:
        return feat_df, np.empty((0, X_raw.shape[1]), dtype=float)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw.to_numpy(dtype=float))
    return feat_df, X_scaled
