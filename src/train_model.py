from pathlib import Path

import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/raw/historical_invoices.csv",
    parse_dates=[
        "issue_date",
        "due_date",
        "payment_date"
    ]
)

df = df.sort_values("issue_date")

cutoff = df["issue_date"].iloc[int(len(df) * 0.8)]

train = df[
    (df["issue_date"] < cutoff)
    & (df["payment_date"] < cutoff)
].copy()

test = df[
    df["issue_date"] >= cutoff
].copy()

features = [
    "customer",
    "amount",
    "payment_terms"
]

target = "delay_days"

X_train = train[features]
y_train = train[target]

X_test = test[features]
y_test = test[target]

preprocessor = ColumnTransformer([
    (
        "customer",
        OneHotEncoder(handle_unknown="ignore"),
        ["customer"]
    ),
    (
        "numeric",
        "passthrough",
        ["amount", "payment_terms"]
    )
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=1
    ))
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)

baseline = np.full(
    len(y_test),
    y_train.median()
)

customer_medians = train.groupby(
    "customer"
)[target].median()

customer_baseline = (
    test["customer"]
    .map(customer_medians)
    .fillna(y_train.median())
)

print("\nTRAINING SUMMARY")
print("-" * 40)
print(f"Training records: {len(train)}")
print(f"Testing records: {len(test)}")
print(f"Cutoff date: {cutoff.date()}")

print("\nMODEL PERFORMANCE")
print("-" * 40)

print(f"Global baseline MAE: "
      f"{mean_absolute_error(y_test, baseline):.2f} days")

print(f"Customer baseline MAE: "
      f"{mean_absolute_error(y_test, customer_baseline):.2f} days")

print(f"Random Forest MAE: "
      f"{mean_absolute_error(y_test, predictions):.2f} days")

print(f"Random Forest RMSE: "
      f"{np.sqrt(mean_squared_error(y_test, predictions)):.2f} days")

print(f"R-squared: "
      f"{r2_score(y_test, predictions):.4f}")

output = ROOT / "models/payment_delay.joblib"

joblib.dump(model, output)

print(f"\nModel saved to: {output}")
