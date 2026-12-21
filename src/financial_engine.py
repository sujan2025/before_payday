import pandas as pd

from src.upload import validate_invoices, validate_expenses


def build_forecast(
    invoices,
    expenses,
    opening_balance=12000,
    start_date="2026-12-20",
    days=30,
    payment_delay=0
):

    invoices = validate_invoices(invoices)

    expenses = validate_expenses(expenses)

    start = pd.Timestamp(start_date).normalize()

    if days < 0 or payment_delay < 0:
        raise ValueError("Days and delays cannot be negative.")

    invoices = invoices[
        (invoices["status"] == "unpaid")
        & (invoices["issue_date"] <= start)
    ].copy()

    invoices["payment_date"] = (
        invoices["due_date"]
        + pd.Timedelta(days=payment_delay)
    )

    invoices["payment_date"] = (
        invoices["payment_date"].clip(lower=start)
    )

    expenses["payment_date"] = (
        expenses["due_date"].clip(lower=start)
    )

    dates = pd.date_range(
        start=start,
        periods=days + 1,
        freq="D"
    )

    forecast = pd.DataFrame({"date": dates})

    incoming = invoices.groupby(
        "payment_date"
    )["amount"].sum()

    outgoing = expenses.groupby(
        "payment_date"
    )["amount"].sum()

    forecast["inflow"] = (
        forecast["date"].map(incoming).fillna(0)
    )

    forecast["outflow"] = (
        forecast["date"].map(outgoing).fillna(0)
    )

    forecast["net_cash_flow"] = (
        forecast["inflow"] - forecast["outflow"]
    )

    forecast["cash_balance"] = (
        opening_balance
        + forecast["net_cash_flow"].cumsum()
    )

    forecast["cash_shortage"] = (
        forecast["cash_balance"] < 0
    )

    return forecast


if __name__ == "__main__":

    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    invoices = pd.read_csv(
        root / "data/raw/invoices.csv"
    )

    expenses = pd.read_csv(
        root / "data/raw/expenses.csv"
    )

    for delay in [0, 14]:

        result = build_forecast(
            invoices,
            expenses,
            payment_delay=delay
        )

        print("-" * 40)
        print(f"Payment delay: {delay} days")
        print(f"Closing balance: {result.cash_balance.iloc[-1]:,.2f}")
        print(f"Lowest balance: {result.cash_balance.min():,.2f}")
        print(f"Shortage days: {result.cash_shortage.sum()}")

    print("Flexible forecasting engine completed.")
