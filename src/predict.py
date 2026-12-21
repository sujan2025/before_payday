from pathlib import Path

import joblib
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models/ridge_delay.joblib"


def predict_payments(invoices):

    model = joblib.load(MODEL_PATH)

    result = invoices.copy()

    result["issue_date"] = pd.to_datetime(
        result["issue_date"]
    )

    result["due_date"] = pd.to_datetime(
        result["due_date"]
    )

    result["payment_terms"] = (
        result["due_date"] - result["issue_date"]
    ).dt.days

    features = [
        "customer",
        "amount",
        "payment_terms"
    ]

    delays = model.predict(result[features])

    result["predicted_delay"] = np.maximum(
        np.rint(delays).astype(int),
        -result["payment_terms"]
    )

    result["predicted_payment_date"] = (
        result["due_date"]
        + pd.to_timedelta(
            result["predicted_delay"],
            unit="D"
        )
    )

    return result


if __name__ == "__main__":

    invoices = pd.read_csv(
        ROOT / "data/raw/invoices.csv"
    )

    invoices = invoices[
        invoices["status"] == "unpaid"
    ].copy()

    customer_mapping = {
        "Customer A": "CUST020",
        "Customer B": "CUST018",
        "Customer C": "CUST044"
    }

    invoices["customer"] = invoices[
        "customer"
    ].replace(customer_mapping)

    predictions = predict_payments(invoices)

    columns = [
        "invoice_id",
        "customer",
        "amount",
        "due_date",
        "predicted_delay",
        "predicted_payment_date"
    ]

    print("PAYMENT PREDICTIONS")
    print("-" * 70)

    print(
        predictions[columns].to_string(index=False)
    )

    predictions.to_csv(
        ROOT / "data/processed/payment_predictions.csv",
        index=False
    )

    print("Predictions saved successfully.")
