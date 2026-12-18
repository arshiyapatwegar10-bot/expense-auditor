from __future__ import annotations
import numpy as np
import pandas as pd
def score_and_rank_claims(
    df: pd.DataFrame,
    if_weight: float = 0.30,
    lof_weight: float = 0.25,
    kmeans_weight: float = 0.15,
    rule_weight: float = 0.30,
) -> pd.DataFrame:
    """Combine ML anomaly scores and rule signals into an explainable 0-100 risk score."""
    scored = df.copy()
    total_w = if_weight + lof_weight + kmeans_weight + rule_weight
    if total_w <= 0:
        total_w = 1.0
    w_if = if_weight / total_w
    w_lof = lof_weight / total_w
    w_km = kmeans_weight / total_w
    w_rule = rule_weight / total_w
    if_score = pd.to_numeric(scored.get("isolation_forest_score", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    lof_score = pd.to_numeric(scored.get("lof_score", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    km_score = pd.to_numeric(scored.get("kmeans_dist_score", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    rule_score = pd.to_numeric(scored.get("rule_score", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    composite = 100.0 * (
        w_if * if_score
        + w_lof * lof_score
        + w_km * km_score
        + w_rule * rule_score
    )
    scored["risk_score"] = np.round(composite.clip(0.0, 100.0), 2)
    if_p95 = float(np.quantile(if_score, 0.95)) if len(if_score) else 1.0
    lof_p95 = float(np.quantile(lof_score, 0.95)) if len(lof_score) else 1.0
    km_p95 = float(np.quantile(km_score, 0.95)) if len(km_score) else 1.0
    reason_tags_col: list[str] = []
    explanations_col: list[str] = []
    levels_col: list[str] = []
    flagged_col: list[bool] = []
    for idx, row in scored.iterrows():
        tags: list[str] = []
        raw_rules = row.get("rule_reasons", [])
        if isinstance(raw_rules, list):
            tags.extend(str(r) for r in raw_rules if r)
        r_if = float(if_score.loc[idx])
        r_lof = float(lof_score.loc[idx])
        r_km = float(km_score.loc[idx])
        score_val = float(scored.loc[idx, "risk_score"])
        if r_if >= if_p95 and r_if > 0:
            tags.append(f"Isolation Forest Top 5% ({r_if:.2f})")
        if r_lof >= lof_p95 and r_lof > 0:
            tags.append(f"LOF Local Outlier ({r_lof:.2f})")
        if r_km >= km_p95 and r_km > 0:
            tags.append(f"Cluster Centroid Outlier (C{int(row.get('kmeans_cluster', 0))})")
        if score_val >= 70.0:
            level = "High"
        elif score_val >= 40.0:
            level = "Medium"
        else:
            level = "Low"
        is_flagged = bool(row.get("rule_flagged", False)) or (level in {"High", "Medium"})
        if tags:
            tag_str = " | ".join(tags)
            explanation = (
                f"Claim {row['claim_id']} ({row['employee_id']}, {row['department']}) for "
                f"INR {float(row['amount']):,.2f} scored {score_val:.1f}/100 ({level} risk) due to: {tag_str}."
            )
        else:
            tag_str = "Normal Pattern"
            explanation = (
                f"Claim {row['claim_id']} ({row['employee_id']}, {row['department']}) for "
                f"INR {float(row['amount']):,.2f} aligns with normal spending patterns ({score_val:.1f}/100)."
            )
        reason_tags_col.append(tag_str)
        explanations_col.append(explanation)
        levels_col.append(level)
        flagged_col.append(is_flagged)
    scored["reason_tags"] = reason_tags_col
    scored["explanation"] = explanations_col
    scored["risk_level"] = levels_col
    scored["is_flagged"] = flagged_col
    return scored.sort_values(["risk_score", "amount"], ascending=[False, False]).reset_index(drop=True)
