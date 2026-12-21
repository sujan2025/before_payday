import pandas as pd
import numpy as np


INVOICE_COLUMNS = [
    "invoice_id",
    "customer",
    "issue_date",
    "due_date",
    "amount",
    "status"
]

EXPENSE_COLUMNS = [
    "expense_id",
    "category",
    "due_date",
    "amount"
]


def validate_common(df, required, id_column):

    df = df.copy()

    df.columns = df.columns.str.strip().str.lower()

    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names detected.")

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    df = df[required].copy()

    if df.empty:
        raise ValueError("The uploaded file is empty.")

    for col in required:
        if df[col].isna().any():
            raise ValueError(
                f"Missing values in {col}."
            )

        if df[col].astype(str).str.strip().eq("").any():
            raise ValueError(
                f"Empty values in {col}."
            )

    df[id_column] = (
        df[id_column].astype(str).str.strip()
    )

    if df[id_column].duplicated().any():
        raise ValueError(
            f"Duplicate {id_column} detected."
        )

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    )

    if not np.isfinite(df["amount"]).all():
        raise ValueError(
            "Amounts must be finite numbers."
        )

    if (df["amount"] <= 0).any():
        raise ValueError(
            "Amounts must be greater than zero."
        )

    df["due_date"] = pd.to_datetime(
        df["due_date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    if df["due_date"].isna().any():
        raise ValueError(
            "Invalid due date. Use YYYY-MM-DD."
        )

    return df


def validate_invoices(df):

    df = validate_common(
        df,
        INVOICE_COLUMNS,
        "invoice_id"
    )

    df["issue_date"] = pd.to_datetime(
        df["issue_date"],
        format="%Y-%m-%d",
        errors="coerce"
    )

    if df["issue_date"].isna().any():
        raise ValueError(
            "Invalid invoice issue date."
        )

    if (df["due_date"] < df["issue_date"]).any():
        raise ValueError(
            "Due date cannot precede issue date."
        )

    df["customer"] = (
        df["customer"].astype(str).str.strip()
    )

    df["status"] = (
        df["status"].astype(str).str.strip().str.lower()
    )

    if not df["status"].isin(
        ["paid", "unpaid"]
    ).all():
        raise ValueError(
            "Invoice status must be paid or unpaid."
        )

    return df


def validate_expenses(df):

    df = validate_common(
        df,
        EXPENSE_COLUMNS,
        "expense_id"
    )

    df["category"] = (
        df["category"].astype(str).str.strip()
    )

    return df


if __name__ == "__main__":

    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    invoices = validate_invoices(
        pd.read_csv(root / "data/raw/invoices.csv")
    )

    expenses = validate_expenses(
        pd.read_csv(root / "data/raw/expenses.csv")
    )

    print("DATA VALIDATION REPORT")
    print("-" * 40)
    print("Invoice validation: PASSED")
    print("Expense validation: PASSED")
    print(f"Valid invoices: {len(invoices)}")
    print(f"Valid expenses: {len(expenses)}")
    print(f"Total invoice amount: {invoices.amount.sum():,.2f}")
    print(f"Total expense amount: {expenses.amount.sum():,.2f}")
    print("Validation completed successfully.")
