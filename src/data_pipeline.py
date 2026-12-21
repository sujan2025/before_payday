from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DATA = ROOT / "data" / "raw"


def load_invoices():
    df = pd.read_csv(RAW_DATA / "invoices.csv")

    df["issue_date"] = pd.to_datetime(df["issue_date"])
    df["due_date"] = pd.to_datetime(df["due_date"])
    df["amount"] = pd.to_numeric(df["amount"])

    if df.isnull().any().any():
        raise ValueError("Missing invoice values detected")

    if df["invoice_id"].duplicated().any():
        raise ValueError("Duplicate invoice IDs detected")

    if (df["amount"] <= 0).any():
        raise ValueError("Invalid invoice amount")

    if (df["due_date"] < df["issue_date"]).any():
        raise ValueError("Invalid invoice due date")

    return df


def load_expenses():
    df = pd.read_csv(RAW_DATA / "expenses.csv")

    df["due_date"] = pd.to_datetime(df["due_date"])
    df["amount"] = pd.to_numeric(df["amount"])

    if df.isnull().any().any():
        raise ValueError("Missing expense values detected")

    if df["expense_id"].duplicated().any():
        raise ValueError("Duplicate expense IDs detected")

    if (df["amount"] <= 0).any():
        raise ValueError("Invalid expense amount")

    return df


if __name__ == "__main__":
    invoices = load_invoices()
    expenses = load_expenses()

    print("Data validation successful")
    print(f"Invoices loaded: {len(invoices)}")
    print(f"Expenses loaded: {len(expenses)}")
    print(f"Total invoices: ${invoices['amount'].sum():,.2f}")
    print(f"Total expenses: ${expenses['amount'].sum():,.2f}")
