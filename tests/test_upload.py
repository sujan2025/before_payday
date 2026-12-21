import unittest
from pathlib import Path

import pandas as pd

from src.upload import validate_invoices, validate_expenses

ROOT = Path(__file__).resolve().parents[1]


class TestUploadValidation(unittest.TestCase):

    def setUp(self):

        self.invoices = pd.read_csv(
            ROOT / "data/raw/invoices.csv"
        )

        self.expenses = pd.read_csv(
            ROOT / "data/raw/expenses.csv"
        )

    def test_valid_invoices(self):

        result = validate_invoices(self.invoices)

        self.assertEqual(len(result), 3)
        self.assertEqual(result.amount.sum(), 24500)

    def test_valid_expenses(self):

        result = validate_expenses(self.expenses)

        self.assertEqual(len(result), 4)
        self.assertEqual(result.amount.sum(), 17600)

    def test_missing_column(self):

        bad = self.invoices.drop(columns=["amount"])

        with self.assertRaises(ValueError):
            validate_invoices(bad)

    def test_duplicate_invoice(self):

        bad = pd.concat(
            [self.invoices, self.invoices.iloc[[0]]],
            ignore_index=True
        )

        with self.assertRaises(ValueError):
            validate_invoices(bad)

    def test_negative_amount(self):

        self.invoices.loc[0, "amount"] = -500

        with self.assertRaises(ValueError):
            validate_invoices(self.invoices)

    def test_zero_amount(self):

        self.expenses.loc[0, "amount"] = 0

        with self.assertRaises(ValueError):
            validate_expenses(self.expenses)

    def test_invalid_date(self):

        self.invoices.loc[0, "due_date"] = "invalid"

        with self.assertRaises(ValueError):
            validate_invoices(self.invoices)

    def test_due_before_issue(self):

        self.invoices.loc[0, "due_date"] = "2020-01-01"

        with self.assertRaises(ValueError):
            validate_invoices(self.invoices)

    def test_invalid_status(self):

        self.invoices.loc[0, "status"] = "unknown"

        with self.assertRaises(ValueError):
            validate_invoices(self.invoices)

    def test_empty_file(self):

        bad = self.invoices.iloc[0:0]

        with self.assertRaises(ValueError):
            validate_invoices(bad)

    def test_missing_value(self):

        self.invoices.loc[0, "customer"] = None

        with self.assertRaises(ValueError):
            validate_invoices(self.invoices)


if __name__ == "__main__":
    unittest.main()
