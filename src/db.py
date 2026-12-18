from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import pandas as pd
DEFAULT_DB_PATH = Path("audit_history.db")
def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection and ensure required tables exist."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_label TEXT NOT NULL,
            created_at TEXT NOT NULL,
            total_claims INTEGER NOT NULL,
            flagged_count INTEGER NOT NULL,
            high_risk_count INTEGER NOT NULL,
            total_spend REAL NOT NULL,
            total_budget REAL NOT NULL,
            high_value_threshold REAL NOT NULL,
            contamination REAL NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS scored_claims (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            claim_id TEXT NOT NULL,
            employee_id TEXT NOT NULL,
            department TEXT NOT NULL,
            category TEXT NOT NULL,
            merchant TEXT NOT NULL,
            amount REAL NOT NULL,
            claim_date TEXT NOT NULL,
            description TEXT,
            kmeans_cluster INTEGER,
            isolation_forest_score REAL,
            lof_score REAL,
            kmeans_dist_score REAL,
            rule_score REAL,
            risk_score REAL NOT NULL,
            risk_level TEXT NOT NULL,
            is_flagged INTEGER NOT NULL,
            reason_tags TEXT,
            explanation TEXT,
            FOREIGN KEY (run_id) REFERENCES audit_runs (run_id) ON DELETE CASCADE
        )
        """
    )
    conn.commit()
    return conn
def save_audit_run(
    scored_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    high_value_threshold: float,
    contamination: float,
    run_label: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Persist an audit run summary and its scored claims to SQLite."""
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    label = run_label.strip() if run_label and run_label.strip() else f"Audit {created_at}"
    total_claims = int(len(scored_df))
    flagged_count = int(scored_df["is_flagged"].sum()) if "is_flagged" in scored_df.columns else 0
    high_risk_count = int((scored_df["risk_level"] == "High").sum()) if "risk_level" in scored_df.columns else 0
    total_spend = float(pd.to_numeric(scored_df["amount"], errors="coerce").sum()) if total_claims else 0.0
    total_budget = (
        float(pd.to_numeric(variance_df["allocated_budget"], errors="coerce").sum())
        if not variance_df.empty
        else 0.0
    )
    conn = get_connection(db_path)
    try:
        cur = conn.execute(
            """
            INSERT INTO audit_runs (
                run_label, created_at, total_claims, flagged_count, high_risk_count,
                total_spend, total_budget, high_value_threshold, contamination
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                label,
                created_at,
                total_claims,
                flagged_count,
                high_risk_count,
                round(total_spend, 2),
                round(total_budget, 2),
                float(high_value_threshold),
                float(contamination),
            ),
        )
        run_id = int(cur.lastrowid)
        rows_to_insert = []
        for _, r in scored_df.iterrows():
            claim_dt = pd.to_datetime(r["claim_date"], errors="coerce")
            date_str = claim_dt.strftime("%Y-%m-%d") if pd.notna(claim_dt) else str(r["claim_date"])
            rows_to_insert.append(
                (
                    run_id,
                    str(r["claim_id"]),
                    str(r["employee_id"]),
                    str(r["department"]),
                    str(r["category"]),
                    str(r["merchant"]),
                    float(r["amount"]),
                    date_str,
                    str(r.get("description", "")),
                    int(r.get("kmeans_cluster", 0)),
                    float(r.get("isolation_forest_score", 0.0)),
                    float(r.get("lof_score", 0.0)),
                    float(r.get("kmeans_dist_score", 0.0)),
                    float(r.get("rule_score", 0.0)),
                    float(r.get("risk_score", 0.0)),
                    str(r.get("risk_level", "Low")),
                    1 if bool(r.get("is_flagged", False)) else 0,
                    str(r.get("reason_tags", "")),
                    str(r.get("explanation", "")),
                )
            )
        conn.executemany(
            """
            INSERT INTO scored_claims (
                run_id, claim_id, employee_id, department, category, merchant,
                amount, claim_date, description, kmeans_cluster,
                isolation_forest_score, lof_score, kmeans_dist_score, rule_score,
                risk_score, risk_level, is_flagged, reason_tags, explanation
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows_to_insert,
        )
        conn.commit()
        return run_id
    finally:
        conn.close()
def list_audit_runs(db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Return all saved audit runs ordered from newest to oldest."""
    conn = get_connection(db_path)
    try:
        return pd.read_sql_query(
            "SELECT * FROM audit_runs ORDER BY run_id DESC",
            conn,
        )
    finally:
        conn.close()
def load_run_claims(run_id: int, db_path: str | Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    """Load all scored claims belonging to a specific audit run."""
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(
            "SELECT * FROM scored_claims WHERE run_id = ? ORDER BY risk_score DESC, amount DESC",
            conn,
            params=(int(run_id),),
        )
        if not df.empty:
            df["claim_date"] = pd.to_datetime(df["claim_date"], errors="coerce")
            df["is_flagged"] = df["is_flagged"].astype(bool)
        return df
    finally:
        conn.close()
def delete_audit_run(run_id: int, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Delete a saved audit run and its associated claims."""
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM scored_claims WHERE run_id = ?", (int(run_id),))
        conn.execute("DELETE FROM audit_runs WHERE run_id = ?", (int(run_id),))
        conn.commit()
    finally:
        conn.close()
