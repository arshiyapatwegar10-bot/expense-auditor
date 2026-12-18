from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data_generator import generate_synthetic_data
from src.data_loader import load_budgets, load_expenses
from src.db import delete_audit_run, list_audit_runs, load_run_claims, save_audit_run
from src.features import build_feature_matrix
from src.models import run_unsupervised_models
from src.rules_and_variance import apply_rules_and_variance, compute_budget_variance
from src.scoring import score_and_rank_claims
st.set_page_config(
    page_title="Corporate Expense Anomaly Auditor",
    page_icon="📊",
    layout="wide",
)
st.markdown(
    """
    <style>
        .main-header {
            font-size: 1.9rem;
            font-weight: 700;
            margin-bottom: 0.15rem;
        }
        .sub-header {
            color: #6b7280;
            font-size: 0.98rem;
            margin-bottom: 1.1rem;
        }
        .explanation-box {
            background-color: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 0.85rem 1rem;
            border-radius: 0.35rem;
            color: #0f172a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)
def _format_inr(amount: float) -> str:
    return f"₹{amount:,.2f}"
@st.cache_data(show_spinner=False)
def _load_default_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    expenses_df = load_expenses("data/expenses.csv")
    budgets_df = load_budgets("data/budgets.csv")
    return expenses_df, budgets_df
def _run_audit_pipeline(
    expenses_df: pd.DataFrame,
    budgets_df: pd.DataFrame,
    high_value_threshold: float,
    duplicate_window_days: int,
    n_clusters: int,
    contamination: float,
    if_weight: float,
    lof_weight: float,
    kmeans_weight: float,
    rule_weight: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ruled_df, variance_df = apply_rules_and_variance(
        expenses_df=expenses_df,
        budgets_df=budgets_df,
        high_value_threshold=high_value_threshold,
        duplicate_window_days=duplicate_window_days,
    )
    feat_df, X_scaled = build_feature_matrix(ruled_df)
    ml_df = run_unsupervised_models(
        df=feat_df,
        X_scaled=X_scaled,
        n_clusters=n_clusters,
        contamination=contamination,
    )
    scored_df = score_and_rank_claims(
        df=ml_df,
        if_weight=if_weight,
        lof_weight=lof_weight,
        kmeans_weight=kmeans_weight,
        rule_weight=rule_weight,
    )
    return scored_df, variance_df
def main() -> None:
    st.markdown('<div class="main-header">Corporate Expense Anomaly Auditor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Hybrid unsupervised ML (K-Means, Isolation Forest, LOF), IQR/duplicate rules, and departmental budget-variance decision support</div>',
        unsafe_allow_html=True,
    )
    # Sidebar controls
    with st.sidebar:
        st.header("Data & Audit Controls")
        data_mode = st.radio(
            "Data Source",
            options=["Synthetic Demo Dataset", "Upload CSV Files"],
            index=0,
        )
        expenses_df: pd.DataFrame | None = None
        budgets_df: pd.DataFrame | None = None
        if data_mode == "Synthetic Demo Dataset":
            if st.button("Regenerate Synthetic Data", use_container_width=True):
                generate_synthetic_data()
                _load_default_data.clear()
                st.success("Regenerated data/expenses.csv and data/budgets.csv")
            try:
                expenses_df, budgets_df = _load_default_data()
            except FileNotFoundError:
                generate_synthetic_data()
                _load_default_data.clear()
                expenses_df, budgets_df = _load_default_data()
        else:
            exp_file = st.file_uploader("Upload expenses.csv", type=["csv"])
            bud_file = st.file_uploader("Upload budgets.csv", type=["csv"])
            if exp_file is not None and bud_file is not None:
                try:
                    expenses_df = load_expenses(exp_file)
                    budgets_df = load_budgets(bud_file)
                except Exception as exc:
                    st.error(f"Validation error: {exc}")
                    return
            else:
                st.info("Upload both `expenses.csv` and `budgets.csv` to run the audit.")
                return
        st.divider()
        st.subheader("Rules & ML Parameters")
        high_value_threshold = st.slider(
            "High-Value Threshold (₹)",
            min_value=5000,
            max_value=100000,
            value=25000,
            step=2500,
        )
        duplicate_window_days = st.slider(
            "Duplicate Window (days)",
            min_value=0,
            max_value=7,
            value=2,
            step=1,
        )
        contamination = st.slider(
            "Isolation Forest / LOF Contamination",
            min_value=0.01,
            max_value=0.20,
            value=0.05,
            step=0.01,
        )
        n_clusters = st.slider(
            "K-Means Clusters",
            min_value=2,
            max_value=8,
            value=4,
            step=1,
        )
        with st.expander("Composite Risk Weights"):
            if_weight = st.slider("Isolation Forest", 0.0, 1.0, 0.30, 0.05)
            lof_weight = st.slider("LOF Density", 0.0, 1.0, 0.25, 0.05)
            kmeans_weight = st.slider("K-Means Distance", 0.0, 1.0, 0.15, 0.05)
            rule_weight = st.slider("Rules & IQR", 0.0, 1.0, 0.30, 0.05)
        st.divider()
        run_label = st.text_input("Run Label (optional)", placeholder="e.g., Q4-2026 Review")
        save_clicked = st.button("Save Run to SQLite", type="primary", use_container_width=True)
    scored_df, variance_df = _run_audit_pipeline(
        expenses_df=expenses_df,
        budgets_df=budgets_df,
        high_value_threshold=float(high_value_threshold),
        duplicate_window_days=int(duplicate_window_days),
        n_clusters=int(n_clusters),
        contamination=float(contamination),
        if_weight=float(if_weight),
        lof_weight=float(lof_weight),
        kmeans_weight=float(kmeans_weight),
        rule_weight=float(rule_weight),
    )
    if save_clicked:
        run_id = save_audit_run(
            scored_df=scored_df,
            variance_df=variance_df,
            high_value_threshold=float(high_value_threshold),
            contamination=float(contamination),
            run_label=run_label or None,
        )
        st.toast(f"Saved audit run #{run_id} to audit_history.db", icon="✅")
    # Top-level filters
    col_f1, col_f2, col_f3 = st.columns([2, 2, 2])
    with col_f1:
        dept_options = sorted(scored_df["department"].unique().tolist())
        selected_depts = st.multiselect("Departments", dept_options, default=dept_options)
    with col_f2:
        risk_options = ["High", "Medium", "Low"]
        selected_risks = st.multiselect("Risk Levels", risk_options, default=risk_options)
    with col_f3:
        flagged_only = st.toggle("Show Flagged / Rule-Triggered Only", value=False)
    filtered_df = scored_df[
        scored_df["department"].isin(selected_depts or dept_options)
        & scored_df["risk_level"].isin(selected_risks or risk_options)
    ].copy()
    if flagged_only:
        filtered_df = filtered_df[filtered_df["is_flagged"]].copy()
    # KPI Row
    total_spend = float(scored_df["amount"].sum())
    total_budget = float(variance_df["allocated_budget"].sum())
    high_risk_count = int((scored_df["risk_level"] == "High").sum())
    flagged_count = int(scored_df["is_flagged"].sum())
    over_budget_depts = int((variance_df["budget_status"] == "Over Budget").sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Total Spend vs. Budget",
        _format_inr(total_spend),
        delta=f"Budget: {_format_inr(total_budget)}",
        delta_color="off",
    )
    k2.metric("Claims Analyzed", f"{len(scored_df)}", delta=f"{flagged_count} flagged")
    k3.metric(
        "High-Risk Anomalies",
        f"{high_risk_count}",
        delta=f"{(high_risk_count / max(len(scored_df), 1)) * 100:.1f}% of claims",
        delta_color="inverse",
    )
    k4.metric("Over-Budget Departments", f"{over_budget_depts} / {len(variance_df)}")
    # Tabs
    tab_overview, tab_queue, tab_ml, tab_history = st.tabs(
        ["Overview & Variance", "Anomaly Queue", "ML Insights", "Run History (SQLite)"]
    )
    with tab_overview:
        st.subheader("Departmental Budget Variance")
        fig_budget = go.Figure()
        fig_budget.add_bar(
            name="Allocated Budget",
            x=variance_df["department"],
            y=variance_df["allocated_budget"],
            marker_color="#94a3b8",
        )
        fig_budget.add_bar(
            name="Actual Spend",
            x=variance_df["department"],
            y=variance_df["actual_spend"],
            marker_color="#2563eb",
        )
        fig_budget.update_layout(
            barmode="group",
            yaxis_title="Amount (₹)",
            height=380,
            margin=dict(t=20, b=30),
        )
        st.plotly_chart(fig_budget, use_container_width=True)
        st.dataframe(
            variance_df[
                [
                    "department",
                    "period",
                    "claim_count",
                    "allocated_budget",
                    "actual_spend",
                    "variance",
                    "variance_pct",
                    "utilization_pct",
                    "budget_status",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    with tab_queue:
        st.subheader("Ranked Anomaly Review Queue")
        display_cols = [
            "claim_id",
            "employee_id",
            "department",
            "category",
            "merchant",
            "amount",
            "risk_score",
            "risk_level",
            "reason_tags",
        ]
        st.dataframe(
            filtered_df[display_cols],
            use_container_width=True,
            hide_index=True,
        )
        if not filtered_df.empty:
            selected_claim = st.selectbox(
                "Inspect Claim Explanation",
                options=filtered_df["claim_id"].tolist(),
            )
            row = filtered_df[filtered_df["claim_id"] == selected_claim].iloc[0]
            st.markdown(
                f'<div class="explanation-box"><strong>{row["risk_level"]} Risk ({row["risk_score"]:.2f}/100)</strong><br/>{row["explanation"]}</div>',
                unsafe_allow_html=True,
            )
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Isolation Forest", f"{row['isolation_forest_score']:.3f}")
            m2.metric("LOF Score", f"{row['lof_score']:.3f}")
            m3.metric("K-Means Dist", f"{row['kmeans_dist_score']:.3f}")
            m4.metric("Rule Score", f"{row['rule_score']:.3f}")
        csv_bytes = filtered_df[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Queue (CSV)",
            data=csv_bytes,
            file_name="flagged_expenses.csv",
            mime="text/csv",
        )
    with tab_ml:
        st.subheader("Unsupervised Spending Clusters & Anomaly Scores")
        c_left, c_right = st.columns(2)
        with c_left:
            plot_df = scored_df.copy()
            plot_df["cluster_label"] = "Cluster " + plot_df["kmeans_cluster"].astype(str)
            fig_scatter = px.scatter(
                plot_df,
                x="claim_date",
                y="amount",
                color="cluster_label",
                size="risk_score",
                hover_data=["claim_id", "department", "category", "risk_level", "reason_tags"],
                title="Claims Over Time by K-Means Cluster (size = Risk Score)",
                height=410,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        with c_right:
            fig_hist = px.histogram(
                scored_df,
                x="risk_score",
                color="risk_level",
                nbins=20,
                title="Distribution of Composite Risk Scores",
                color_discrete_map={"High": "#dc2626", "Medium": "#d97706", "Low": "#16a34a"},
                height=410,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
    with tab_history:
        st.subheader("Saved SQLite Audit Runs")
        runs_df = list_audit_runs()
        if runs_df.empty:
            st.info("No saved audit runs yet. Click 'Save Run to SQLite' in the sidebar.")
        else:
            st.dataframe(runs_df, use_container_width=True, hide_index=True)
            run_ids = runs_df["run_id"].tolist()
            chosen_run = st.selectbox("Select Run ID to Inspect", options=run_ids)
            col_a, col_b = st.columns([1, 5])
            with col_a:
                if st.button("Delete Run", type="secondary"):
                    delete_audit_run(int(chosen_run))
                    st.rerun()
            hist_claims = load_run_claims(int(chosen_run))
            if not hist_claims.empty:
                hist_budget_var = compute_budget_variance(hist_claims, budgets_df)
                st.caption(f"Showing {len(hist_claims)} persisted claims for Run #{chosen_run}")
                st.dataframe(
                    hist_claims[
                        [
                            "claim_id",
                            "department",
                            "category",
                            "amount",
                            "risk_score",
                            "risk_level",
                            "reason_tags",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                st.dataframe(hist_budget_var, use_container_width=True, hide_index=True)
if __name__ == "__main__":
    main()
