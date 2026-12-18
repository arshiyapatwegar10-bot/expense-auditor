from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
DEPARTMENTS = ["Engineering", "Sales", "Marketing", "Operations", "HR"]
BUDGET_ALLOCATIONS = {
    "Engineering": 650000.0,
    "Sales": 500000.0,
    "Marketing": 350000.0,
    "Operations": 400000.0,
    "HR": 220000.0,
}
CATEGORY_CONFIG = {
    "Travel": {
        "mean": 8500.0,
        "sigma": 0.45,
        "merchants": ["IndiGo", "Air India", "Uber Business", "IRCTC", "MakeMyTrip"],
        "descriptions": ["Client site visit", "On-site deployment", "Regional conference travel", "Airport transfer"],
    },
    "Meals & Entertainment": {
        "mean": 1800.0,
        "sigma": 0.40,
        "merchants": ["Swiggy Corporate", "Zomato", "Taj Dining", "Third Wave Coffee", "Barbeque Nation"],
        "descriptions": ["Team lunch", "Client dinner", "Working lunch", "Offsite refreshments"],
    },
    "Software & Cloud": {
        "mean": 12000.0,
        "sigma": 0.35,
        "merchants": ["AWS", "GitHub", "JetBrains", "Figma", "Notion"],
        "descriptions": ["Cloud sandbox usage", "Developer seat license", "Design tool subscription", "API credits"],
    },
    "Office Supplies": {
        "mean": 2500.0,
        "sigma": 0.40,
        "merchants": ["Amazon Business", "Staples", "Flipkart", "BlueDart"],
        "descriptions": ["Stationery restock", "Monitor cables & adapters", "Courier dispatch", "Desk accessories"],
    },
    "Training & Events": {
        "mean": 9500.0,
        "sigma": 0.42,
        "merchants": ["Coursera", "Udemy", "Eventbrite", "O'Reilly"],
        "descriptions": ["Technical workshop", "Certification course", "Industry seminar pass", "Skill webinar"],
    },
}
def generate_synthetic_data(
    output_dir: str | Path = "data",
    num_claims: int = 260,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic expenses and departmental budgets with realistic anomalies."""
    rng = np.random.default_rng(seed)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    employees = [f"EMP{str(i).zfill(3)}" for i in range(1, 36)]
    emp_dept = {emp: DEPARTMENTS[i % len(DEPARTMENTS)] for i, emp in enumerate(employees)}
    start_date = pd.Timestamp("2026-10-01")
    date_offsets = rng.integers(0, 75, size=num_claims)
    claim_dates = [start_date + pd.Timedelta(days=int(d)) for d in date_offsets]
    categories = list(CATEGORY_CONFIG.keys())
    rows: list[dict] = []
    for idx in range(num_claims):
        emp_id = str(rng.choice(employees))
        dept = emp_dept[emp_id]
        if dept == "Marketing":
            cat = str(rng.choice(categories, p=[0.20, 0.25, 0.15, 0.10, 0.30]))
        elif dept == "Sales":
            cat = str(rng.choice(categories, p=[0.45, 0.30, 0.05, 0.05, 0.15]))
        else:
            cat = str(rng.choice(categories, p=[0.25, 0.20, 0.25, 0.15, 0.15]))
        cfg = CATEGORY_CONFIG[cat]
        raw_amt = rng.lognormal(mean=np.log(cfg["mean"]), sigma=cfg["sigma"])
        if dept == "Marketing":
            raw_amt *= 1.35
        amount = round(float(np.clip(raw_amt, 350.0, 45000.0)), 2)
        merchant = str(rng.choice(cfg["merchants"]))
        desc = str(rng.choice(cfg["descriptions"]))
        rows.append(
            {
                "claim_id": f"CLM-{str(idx + 1).zfill(4)}",
                "employee_id": emp_id,
                "department": dept,
                "category": cat,
                "merchant": merchant,
                "amount": amount,
                "claim_date": claim_dates[idx].strftime("%Y-%m-%d"),
                "description": desc,
            }
        )
    df = pd.DataFrame(rows)
    high_value_indices = [12, 47, 93, 148, 205]
    high_amounts = [118500.0, 94000.0, 142000.0, 86500.0, 110000.0]
    for i, amt in zip(high_value_indices, high_amounts):
        if i < len(df):
            df.loc[i, "amount"] = amt
            df.loc[i, "description"] = "Urgent unscheduled bulk claim"
    dup_sources = [25, 68, 130, 184]
    for offset, src_idx in enumerate(dup_sources):
        target_idx = len(df) - 1 - offset
        if target_idx > max(dup_sources):
            src_row = df.loc[src_idx].copy()
            src_date = pd.to_datetime(src_row["claim_date"]) + pd.Timedelta(days=1)
            df.loc[target_idx, "employee_id"] = src_row["employee_id"]
            df.loc[target_idx, "department"] = src_row["department"]
            df.loc[target_idx, "category"] = src_row["category"]
            df.loc[target_idx, "merchant"] = src_row["merchant"]
            df.loc[target_idx, "amount"] = src_row["amount"]
            df.loc[target_idx, "claim_date"] = src_date.strftime("%Y-%m-%d")
            df.loc[target_idx, "description"] = f"Resubmission - {src_row['description']}"
    weekend_dates = ["2026-10-04", "2026-10-11", "2026-10-18", "2026-10-25", "2026-11-01"]
    for i, w_date in enumerate(weekend_dates):
        row_idx = 15 + i * 20
        df.loc[row_idx, "employee_id"] = "EMP003"
        df.loc[row_idx, "department"] = emp_dept["EMP003"]
        df.loc[row_idx, "category"] = "Meals & Entertainment"
        df.loc[row_idx, "merchant"] = "Swiggy Corporate"
        df.loc[row_idx, "amount"] = round(float(rng.uniform(4500.0, 8200.0)), 2)
        df.loc[row_idx, "claim_date"] = w_date
        df.loc[row_idx, "description"] = "Weekend meal expense"
    budgets_df = pd.DataFrame(
        [
            {"department": dept, "period": "Q4-2026", "allocated_budget": BUDGET_ALLOCATIONS[dept]}
            for dept in DEPARTMENTS
        ]
    )
    df = df.sort_values(["claim_date", "claim_id"]).reset_index(drop=True)
    df.to_csv(out_path / "expenses.csv", index=False)
    budgets_df.to_csv(out_path / "budgets.csv", index=False)
    return df, budgets_df
if __name__ == "__main__":
    exp_df, bud_df = generate_synthetic_data()
    print(f"Generated {len(exp_df)} expense rows -> data/expenses.csv")
    print(f"Generated {len(bud_df)} budget rows  -> data/budgets.csv")
