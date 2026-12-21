from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(
    ROOT / "data/raw/historical_invoices.csv",
    parse_dates=["issue_date", "payment_date"]
).sort_values("issue_date")

cutoff = df["issue_date"].iloc[int(len(df) * 0.8)]

train = df[
    (df["issue_date"] < cutoff)
    & (df["payment_date"] < cutoff)
]

test = df[df["issue_date"] >= cutoff]

features = ["customer", "amount", "payment_terms"]

X_train = train[features]
y_train = train["delay_days"]
X_test = test[features]
y_test = test["delay_days"]

preprocessor = ColumnTransformer([
    ("customer", OneHotEncoder(handle_unknown="ignore"), ["customer"]),
    ("numeric", StandardScaler(), ["amount", "payment_terms"])
])

ridge = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", Ridge(alpha=1.0))
])

ridge.fit(X_train, y_train)

forest = joblib.load(ROOT / "models/payment_delay.joblib")

customer_medians = train.groupby("customer")["delay_days"].median()

predictions = {
    "Global median": np.full(len(test), y_train.median()),
    "Customer median": test["customer"].map(customer_medians).fillna(y_train.median()),
    "Random Forest": forest.predict(X_test),
    "Ridge Regression": ridge.predict(X_test)
}

results = pd.DataFrame([
    {"model": name, "MAE": mean_absolute_error(y_test, prediction)}
    for name, prediction in predictions.items()
]).sort_values("MAE")

print("MODEL COMPARISON")
print(results.to_string(index=False))

joblib.dump(ridge, ROOT / "models/ridge_delay.joblib")

results.to_csv(
    ROOT / "data/processed/model_comparison.csv",
    index=False
)

print("Comparison completed successfully.")
