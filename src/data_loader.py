from __future__ import annotations
from pathlib import Path
from typing import BinaryIO
import pandas as pd
REQUIRED_EXPENSE_COLS = {
    "claim_id",
    "employee_id",
    "department",
    "category",
    "merchant",
    "amount",
    "claim_date",
}
REQUIRED_BUDGET_COLS = {
    "department",
    "allocated_budget",
}
def load_expenses(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Load and validate expense claims from a path or uploaded file object."""
    df = pd.read_csv(source)
    missing = REQUIRED_EXPENSE_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Expenses data is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["claim_id"] = df["claim_id"].astype(str).str.strip()
    df["employee_id"] = df["employee_id"].astype(str).str.strip()
    df["department"] = df["department"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["merchant"] = df["merchant"].astype(str).str.strip()
    if "description" not in df.columns:
        df["description"] = ""
    else:
        df["description"] = df["description"].fillna("").astype(str).str.strip()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    df["claim_date"] = pd.to_datetime(df["claim_date"], errors="coerce")
    invalid_rows = df["amount"].isna() | df["claim_date"].isna() | (df["amount"] <= 0)
    if invalid_rows.any():
        bad_count = int(invalid_rows.sum())
        raise ValueError(f"Found {bad_count} expense row(s) with invalid amount (<=0/NaN) or invalid claim_date.")
    return df.sort_values(["claim_date", "claim_id"]).reset_index(drop=True)
def load_budgets(source: str | Path | BinaryIO) -> pd.DataFrame:
    """Load and validate departmental budget allocations."""
    df = pd.read_csv(source)
    missing = REQUIRED_BUDGET_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Budgets data is missing required columns: {sorted(missing)}")
    df = df.copy()
    df["department"] = df["department"].astype(str).str.strip()
    if "period" not in df.columns:
        df["period"] = "Current Period"
    else:
        df["period"] = df["period"].fillna("Current Period").astype(str).str.strip()
    df["allocated_budget"] = pd.to_numeric(df["allocated_budget"], errors="coerce")
    invalid_rows = df["allocated_budget"].isna() | (df["allocated_budget"] <= 0)
    if invalid_rows.any():
        bad_count = int(invalid_rows.sum())
        raise ValueError(f"Found {bad_count} budget row(s) with non-positive or invalid allocated_budget.")
    return df.groupby("department", as_index=False).agg(
        period=("period", "first"),
        allocated_budget=("allocated_budget", "sum"),
    )
