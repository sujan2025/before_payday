from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

rng = np.random.default_rng(42)

records = []

customers = [f"CUST{i:03d}" for i in range(1, 51)]

customer_risk = {
    customer: rng.uniform(0, 20)
    for customer in customers
}

for i in range(5000):

    customer = rng.choice(customers)

    issue_date = (
        pd.Timestamp("2024-01-01")
        + pd.Timedelta(days=int(rng.integers(0, 900)))
    )

    amount = round(
        float(rng.uniform(100, 25000)), 2
    )

    terms = int(rng.choice([15, 30, 45, 60]))

    due_date = issue_date + pd.Timedelta(days=terms)

    delay = int(round(
        customer_risk[customer]
        + amount / 10000
        + rng.normal(0, 7)
        - 5
    ))

    delay = max(-terms, delay)

    payment_date = due_date + pd.Timedelta(days=delay)

    records.append({
        "invoice_id": f"HIST{i+1:05d}",
        "customer": customer,
        "issue_date": issue_date,
        "due_date": due_date,
        "payment_date": payment_date,
        "amount": amount,
        "payment_terms": terms,
        "delay_days": delay
    })

df = pd.DataFrame(records)

df = df.sort_values("issue_date")

output = ROOT / "data" / "raw" / "historical_invoices.csv"

df.to_csv(output, index=False)

print("Synthetic dataset generated")
print(f"Total invoices: {len(df)}")
print(f"Unique customers: {df['customer'].nunique()}")
print(f"Average delay: {df['delay_days'].mean():.2f} days")
print(f"Late payments: {(df['delay_days'] > 0).mean():.2%}")
print(f"Saved to: {output}")
