from __future__ import annotations
import numpy as np
import pandas as pd
def compute_budget_variance(
    expenses_df: pd.DataFrame,
    budgets_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare actual spend per department against allocated budgets."""
    actuals = (
        expenses_df.groupby("department", as_index=False)
        .agg(
            actual_spend=("amount", "sum"),
            claim_count=("claim_id", "count"),
        )
    )
    # Include any departments present in either expenses or budgets
    all_depts = sorted(
        set(budgets_df["department"].astype(str)).union(set(actuals["department"].astype(str)))
    )
    base = pd.DataFrame({"department": all_depts})
    merged = (
        base.merge(budgets_df, on="department", how="left")
        .merge(actuals, on="department", how="left")
    )
    merged["period"] = merged["period"].fillna("Current Period")
    merged["allocated_budget"] = pd.to_numeric(merged["allocated_budget"], errors="coerce").fillna(0.0)
    merged["actual_spend"] = pd.to_numeric(merged["actual_spend"], errors="coerce").fillna(0.0)
    merged["claim_count"] = pd.to_numeric(merged["claim_count"], errors="coerce").fillna(0).astype(int)
    merged["variance"] = (merged["actual_spend"] - merged["allocated_budget"]).round(2)
    merged["utilization_pct"] = np.where(
        merged["allocated_budget"] > 0,
        ((merged["actual_spend"] / merged["allocated_budget"]) * 100.0).round(2),
        0.0,
    )
    merged["variance_pct"] = np.where(
        merged["allocated_budget"] > 0,
        (((merged["actual_spend"] - merged["allocated_budget"]) / merged["allocated_budget"]) * 100.0).round(2),
        0.0,
    )
    def _status(row: pd.Series) -> str:
        if row["allocated_budget"] <= 0:
            return "No Budget"
        if row["actual_spend"] > row["allocated_budget"]:
            return "Over Budget"
        if row["utilization_pct"] >= 90.0:
            return "Near Limit"
        return "Within Budget"
    merged["budget_status"] = merged.apply(_status, axis=1)
    return merged.sort_values("utilization_pct", ascending=False).reset_index(drop=True)
def apply_rules_and_variance(
    expenses_df: pd.DataFrame,
    budgets_df: pd.DataFrame,
    high_value_threshold: float = 25000.0,
    duplicate_window_days: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply IQR, high-value, duplicate rules, and attach department budget status."""
    df = expenses_df.copy()
    df["claim_date"] = pd.to_datetime(df["claim_date"])
    # 1. Per-category IQR upper fence: Q3 + 1.5 * IQR
    cat_stats = (
        df.groupby("category")["amount"]
        .agg(
            q1=lambda s: float(np.percentile(s, 25)),
            q3=lambda s: float(np.percentile(s, 75)),
        )
        .reset_index()
    )
    cat_stats["iqr"] = cat_stats["q3"] - cat_stats["q1"]
    cat_stats["iqr_upper_fence"] = cat_stats["q3"] + 1.5 * cat_stats["iqr"]
    df = df.merge(
        cat_stats[["category", "q1", "q3", "iqr", "iqr_upper_fence"]],
        on="category",
        how="left",
    )
    df["is_iqr_outlier"] = df["amount"] > df["iqr_upper_fence"]
    # 2. High-value business rule
    df["is_high_value"] = df["amount"] > float(high_value_threshold)
    # 3. Duplicate / near-duplicate claims: same employee_id, merchant, amount within window
    df_sorted = df.sort_values(["employee_id", "merchant", "amount", "claim_date", "claim_id"]).copy()
    prev_date = df_sorted.groupby(["employee_id", "merchant", "amount"])["claim_date"].shift(1)
    day_diff = (df_sorted["claim_date"] - prev_date).dt.days
    dup_flags = day_diff.notna() & (day_diff >= 0) & (day_diff <= int(duplicate_window_days))
    # Also mark the earlier claim in a matched pair so both sides of a duplicate are visible
    later_dup_indices = df_sorted.index[dup_flags]
    all_dup_indices = set(later_dup_indices)
    for idx in later_dup_indices:
        pos = df_sorted.index.get_loc(idx)
        if isinstance(pos, int) and pos > 0:
            prev_idx = df_sorted.index[pos - 1]
            if (
                df_sorted.loc[prev_idx, "employee_id"] == df_sorted.loc[idx, "employee_id"]
                and df_sorted.loc[prev_idx, "merchant"] == df_sorted.loc[idx, "merchant"]
                and df_sorted.loc[prev_idx, "amount"] == df_sorted.loc[idx, "amount"]
            ):
                all_dup_indices.add(prev_idx)
    df["is_duplicate_claim"] = df.index.isin(all_dup_indices)
    # 4. Budget variance per department
    variance_df = compute_budget_variance(df, budgets_df)
    dept_lookup = variance_df.set_index("department")[
        ["allocated_budget", "actual_spend", "variance", "variance_pct", "utilization_pct", "budget_status"]
    ]
    df = df.merge(dept_lookup, on="department", how="left")
    df["is_dept_over_budget"] = df["budget_status"] == "Over Budget"
    # Rule score (0.0 to 1.0) and human-readable rule reasons
    rule_reasons_list: list[list[str]] = []
    rule_scores: list[float] = []
    for _, row in df.iterrows():
        reasons: list[str] = []
        score = 0.0
        if row["is_iqr_outlier"]:
            reasons.append(f"IQR Outlier ({row['category']} > {row['iqr_upper_fence']:,.0f})")
            score += 0.40
        if row["is_high_value"]:
            reasons.append(f"High Value (> {high_value_threshold:,.0f})")
            score += 0.30
        if row["is_duplicate_claim"]:
            reasons.append(f"Potential Duplicate ({row['merchant']} within {duplicate_window_days}d)")
            score += 0.45
        if row["is_dept_over_budget"]:
            reasons.append(f"Dept Over Budget ({row['department']} at {row['utilization_pct']:.1f}%)")
            score += 0.15
        rule_reasons_list.append(reasons)
        rule_scores.append(min(1.0, round(score, 4)))
    df["rule_reasons"] = rule_reasons_list
    df["rule_score"] = rule_scores
    df["rule_flagged"] = df["is_iqr_outlier"] | df["is_high_value"] | df["is_duplicate_claim"]
    return df.sort_values(["claim_date", "claim_id"]).reset_index(drop=True), variance_df
