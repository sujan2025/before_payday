import numpy as np
import pandas as pd

from src.upload import validate_expenses
from src.dynamic_predict import predict_dynamic
from src.simulation import get_residuals
from src.payment_uncertainty import conditional_payment_days


def simulate_dynamic(
    invoices,
    expenses,
    opening_balance=12000,
    start_date="2026-12-20",
    days=30,
    simulations=5000,
    seed=42
):

    if not np.isfinite(opening_balance):
        raise ValueError("Opening balance must be finite.")

    if opening_balance < 0:
        raise ValueError("Opening balance cannot be negative.")

    if not 1 <= simulations <= 10000:
        raise ValueError("Use between 1 and 10000 simulations.")

    if not 1 <= days <= 365:
        raise ValueError("Forecast horizon must be 1 to 365 days.")

    rng = np.random.default_rng(seed)

    start = pd.Timestamp(start_date).normalize()

    residuals = get_residuals()

    predictions = predict_dynamic(
        invoices,
        start_date=start,
        residuals=residuals
    )

    expenses = validate_expenses(expenses)

    dates = pd.date_range(
        start=start,
        periods=days + 1,
        freq="D"
    )

    flows = np.zeros(
        (simulations, days + 1)
    )

    for expense in expenses.itertuples():

        day = max(
            0,
            (expense.due_date - start).days
        )

        if day <= days:
            flows[:, day] -= expense.amount

    for invoice in predictions.itertuples():

        if invoice.manual_review:
            continue

        candidates = conditional_payment_days(
            due_date=invoice.due_date,
            start_date=start,
            model_delay=invoice.model_delay,
            residuals=residuals
        )

        if len(candidates) == 0:
            continue

        payment_days = rng.choice(
            candidates,
            size=simulations,
            replace=True
        )

        valid = payment_days <= days
        rows = np.arange(simulations)[valid]

        flows[
            rows,
            payment_days[valid]
        ] += invoice.amount

    balances = (
        opening_balance
        + np.cumsum(flows, axis=1)
    )

    shortages = balances < 0

    funding_gaps = np.maximum(
        0,
        -balances.min(axis=1)
    )

    daily = pd.DataFrame({
        "date": dates,
        "mean_balance": balances.mean(axis=0),
        "p05": np.percentile(balances, 5, axis=0),
        "p50": np.percentile(balances, 50, axis=0),
        "p95": np.percentile(balances, 95, axis=0),
        "shortage_probability": shortages.mean(axis=0)
    })

    summary = {
        "simulations": simulations,
        "manual_review_count": int(predictions["manual_review"].sum()),
        "manual_review_amount": float(
            predictions.loc[
                predictions["manual_review"], "amount"
            ].sum()
        ),
        "shortage_probability": shortages.any(axis=1).mean(),
        "expected_closing_balance": balances[:, -1].mean(),
        "expected_funding_gap": funding_gaps.mean(),
        "p95_funding_gap": np.percentile(funding_gaps, 95),
        "maximum_funding_gap": funding_gaps.max()
    }

    return daily, balances, summary, predictions


if __name__ == "__main__":

    from pathlib import Path

    root = Path(__file__).resolve().parents[1]

    invoices = pd.read_csv(
        root / "data/raw/invoices.csv"
    )

    expenses = pd.read_csv(
        root / "data/raw/expenses.csv"
    )

    daily, balances, summary, predictions = simulate_dynamic(
        invoices,
        expenses
    )

    print("DYNAMIC MONTE CARLO RISK REPORT")
    print("-" * 50)

    print("Simulations:", summary["simulations"])

    print(
        "Shortage probability:",
        format(summary["shortage_probability"], ".2%")
    )

    for key in [
        "expected_closing_balance",
        "expected_funding_gap",
        "p95_funding_gap",
        "maximum_funding_gap"
    ]:
        print(
            key.replace("_", " ").title(),
            format(summary[key], ",.2f")
        )

    worst = daily.loc[
        daily["shortage_probability"].idxmax()
    ]

    print("Highest daily risk date:", worst["date"].date())

    print(
        "Highest daily risk:",
        format(worst["shortage_probability"], ".2%")
    )

    print("Dynamic simulation completed successfully.")
