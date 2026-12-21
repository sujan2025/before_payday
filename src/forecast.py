from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "before_payday.duckdb"


def forecast_cash_flow(
    opening_balance=12000,
    start_date="2026-12-20",
    days=30,
    payment_delay=0
):
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        con.execute("SET threads = 1")
        con.execute("SET memory_limit = '256MB'")

        invoices = con.execute("""
            SELECT due_date, amount
            FROM invoices
            WHERE status = 'unpaid'
        """).fetchdf()

        expenses = con.execute("""
            SELECT due_date, amount
            FROM expenses
        """).fetchdf()

    invoices["due_date"] = (
        pd.to_datetime(invoices["due_date"])
        + pd.Timedelta(days=payment_delay)
    )

    expenses["due_date"] = pd.to_datetime(
        expenses["due_date"]
    )

    start = pd.Timestamp(start_date)

    dates = pd.date_range(
        start=start,
        periods=days + 1,
        freq="D"
    )

    forecast = pd.DataFrame({"date": dates})

    incoming = invoices.groupby("due_date")["amount"].sum()
    outgoing = expenses.groupby("due_date")["amount"].sum()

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
    result = forecast_cash_flow()

    print(result.to_string(index=False))

    print("\nFORECAST SUMMARY")
    print("-" * 35)

    print(
        f"Closing balance: "
        f"${result['cash_balance'].iloc[-1]:,.2f}"
    )

    print(
        f"Lowest balance: "
        f"${result['cash_balance'].min():,.2f}"
    )

    print(
        f"Cash shortage days: "
        f"{result['cash_shortage'].sum()}"
    )
