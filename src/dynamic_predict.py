from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.upload import validate_invoices

ROOT = Path(__file__).resolve().parents[1]


def predict_dynamic(
    invoices,
    start_date="2026-12-20"
):

    invoices = validate_invoices(invoices)

    start = pd.Timestamp(start_date).normalize()

    result = invoices[
        (invoices["status"] == "unpaid")
        & (invoices["issue_date"] <= start)
    ].copy()

    model = joblib.load(
        ROOT / "models/ridge_delay.joblib"
    )

    encoder = model.named_steps[
        "preprocessor"
    ].named_transformers_["customer"]

    known_customers = set(
        encoder.categories_[0]
    )

    result["customer_known"] = (
        result["customer"].isin(known_customers)
    )

    result["payment_terms"] = (
        result["due_date"] - result["issue_date"]
    ).dt.days

    result["overdue_days"] = (
        start - result["due_date"]
    ).dt.days.clip(lower=0)

    if result.empty:

        result["predicted_delay"] = pd.Series(dtype=int)

        result["predicted_payment_date"] = pd.Series(
            dtype="datetime64[ns]"
        )

        result["prediction_basis"] = pd.Series(dtype=str)

        return result

    features = [
        "customer",
        "amount",
        "payment_terms"
    ]

    delays = model.predict(result[features])

    result["predicted_delay"] = np.rint(
        delays
    ).astype(int)

    result["predicted_delay"] = np.maximum(
        result["predicted_delay"],
        -result["payment_terms"]
    )

    result["predicted_payment_date"] = (
        result["due_date"]
        + pd.to_timedelta(
            result["predicted_delay"],
            unit="D"
        )
    )

    result["prediction_basis"] = np.where(
        result["customer_known"],
        "Synthetic customer history",
        "General model estimate"
    )

    overdue = result["due_date"] < start

    earliest = start + pd.Timedelta(days=1)

    result.loc[
        overdue,
        "predicted_payment_date"
    ] = result.loc[
        overdue,
        "predicted_payment_date"
    ].clip(lower=earliest)

    result["predicted_payment_date"] = (
        result["predicted_payment_date"].clip(lower=start)
    )

    result["predicted_delay"] = (
        result["predicted_payment_date"]
        - result["due_date"]
    ).dt.days

    return result


if __name__ == "__main__":

    invoices = pd.read_csv(
        ROOT / "data/raw/invoices.csv"
    )

    predictions = predict_dynamic(invoices)

    columns = [
        "invoice_id",
        "customer",
        "customer_known",
        "overdue_days",
        "predicted_delay",
        "predicted_payment_date",
        "prediction_basis"
    ]

    print("DYNAMIC PAYMENT PREDICTIONS")
    print("-" * 70)

    print(
        predictions[columns].to_string(index=False)
    )

    print("Dynamic inference completed successfully.")
