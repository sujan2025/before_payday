from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.upload import validate_invoices
from src.simulation import get_residuals
from src.payment_uncertainty import conditional_payment_days

ROOT = Path(__file__).resolve().parents[1]


def predict_dynamic(
    invoices,
    start_date="2026-12-20",
    residuals=None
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

    known_customers = set(encoder.categories_[0])

    result["customer_known"] = (
        result["customer"].isin(known_customers)
    )

    result["payment_terms"] = (
        result["due_date"] - result["issue_date"]
    ).dt.days

    result["overdue_days"] = (
        start - result["due_date"]
    ).dt.days.clip(lower=0)

    result["model_delay"] = np.nan
    result["predicted_delay"] = pd.Series(
        pd.NA, index=result.index, dtype="Int64"
    )
    result["predicted_payment_date"] = pd.NaT
    result["prediction_basis"] = ""
    result["manual_review"] = False
    result["feasible_observations"] = 0

    if result.empty:
        return result

    if residuals is None:
        residuals = get_residuals()

    features = [
        "customer",
        "amount",
        "payment_terms"
    ]

    result["model_delay"] = model.predict(
        result[features]
    )

    for idx, invoice in result.iterrows():

        candidates = conditional_payment_days(
            due_date=invoice["due_date"],
            start_date=start,
            model_delay=invoice["model_delay"],
            residuals=residuals
        )

        result.at[idx, "feasible_observations"] = len(
            candidates
        )

        if len(candidates) == 0:
            result.at[idx, "manual_review"] = True
            result.at[idx, "prediction_basis"] = (
                "Manual review - insufficient evidence"
            )
            continue

        median_day = int(np.rint(np.median(candidates)))

        payment_date = start + pd.Timedelta(
            days=median_day
        )

        result.at[idx, "predicted_payment_date"] = (
            payment_date
        )

        result.at[idx, "predicted_delay"] = (
            payment_date - invoice["due_date"]
        ).days

        basis = (
            "Synthetic customer history"
            if invoice["customer_known"]
            else "General model estimate"
        )

        result.at[idx, "prediction_basis"] = (
            basis + " - conditional"
        )

    return result


if __name__ == "__main__":

    invoices = pd.read_csv(
        ROOT / "data/raw/invoices.csv"
    )

    predictions = predict_dynamic(invoices)

    print("CONDITIONAL PAYMENT PREDICTIONS")
    print(predictions.to_string(index=False))
