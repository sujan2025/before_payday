from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def get_residuals():

    history = pd.read_csv(
        ROOT / "data/raw/historical_invoices.csv",
        parse_dates=["issue_date"]
    ).sort_values("issue_date")

    cutoff = history["issue_date"].iloc[
        int(len(history) * 0.8)
    ]

    evaluation = history[
        history["issue_date"] >= cutoff
    ]

    model = joblib.load(
        ROOT / "models/ridge_delay.joblib"
    )

    features = [
        "customer",
        "amount",
        "payment_terms"
    ]

    predicted = model.predict(evaluation[features])

    residuals = (
        evaluation["delay_days"].to_numpy()
        - predicted
    )

    return residuals


def simulate_cash_flow(
    opening_balance=12000,
    start_date="2026-12-20",
    days=30,
    simulations=5000,
    seed=42
):

    rng = np.random.default_rng(seed)

    invoices = pd.read_csv(
        ROOT / "data/processed/payment_predictions.csv",
        parse_dates=["predicted_payment_date"]
    )

    expenses = pd.read_csv(
        ROOT / "data/raw/expenses.csv",
        parse_dates=["due_date"]
    )

    residuals = get_residuals()

    start = pd.Timestamp(start_date)

    dates = pd.date_range(
        start=start,
        periods=days + 1
    )

    flows = np.zeros((simulations, days + 1))

    for expense in expenses.itertuples():

        day = max(
            0,
            (expense.due_date - start).days
        )

        if day <= days:
            flows[:, day] -= expense.amount

    for invoice in invoices.itertuples():

        expected_day = (
            invoice.predicted_payment_date - start
        ).days

        errors = rng.choice(
            residuals,
            size=simulations,
            replace=True
        )

        payment_days = np.maximum(
            0,
            np.rint(expected_day + errors).astype(int)
        )

        valid = payment_days <= days

        rows = np.arange(simulations)[valid]

        flows[rows, payment_days[valid]] += invoice.amount

    balances = (
        opening_balance
        + np.cumsum(flows, axis=1)
    )

    shortages = balances < 0

    probability = shortages.any(axis=1).mean()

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

    daily.to_csv(
        ROOT / "data/processed/risk_forecast.csv",
        index=False
    )

    print("MONTE CARLO RISK REPORT")
    print("-" * 45)
    print(f"Simulations: {simulations:,}")
    print(f"Shortage probability: {probability:.2%}")
    print(f"Expected closing balance: ${balances[:, -1].mean():,.2f}")
    print(f"Expected maximum funding gap: ${funding_gaps.mean():,.2f}")
    print(f"95th percentile funding gap: ${np.percentile(funding_gaps, 95):,.2f}")

    worst_day = daily.loc[
        daily["shortage_probability"].idxmax()
    ]

    print("Highest daily risk date:", worst_day["date"].date())
    print("Highest daily risk:", round(worst_day["shortage_probability"] * 100, 2), "%")

    print("Risk forecast saved successfully.")

    return daily, balances


if __name__ == "__main__":
    simulate_cash_flow()
