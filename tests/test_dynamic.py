import unittest

import numpy as np
import pandas as pd

from src.dynamic_predict import predict_dynamic
from src.dynamic_simulation import simulate_dynamic
from src.payment_uncertainty import conditional_payment_days


class TestDynamicEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.invoices = pd.read_csv(
            "data/test/invoices.csv"
        )
        cls.expenses = pd.read_csv(
            "data/test/expenses.csv"
        )

    def simulate(self, invoices=None):
        if invoices is None:
            invoices = self.invoices.copy()

        return simulate_dynamic(
            invoices,
            self.expenses,
            opening_balance=10000,
            start_date="2026-12-20",
            simulations=1000,
            seed=42
        )

    def test_simulation_dimensions(self):
        daily, balances, summary, predictions = self.simulate()
        self.assertEqual(balances.shape, (1000, 31))
        self.assertEqual(len(daily), 31)

    def test_reproducibility(self):
        _, first, _, _ = self.simulate()
        _, second, _, _ = self.simulate()
        np.testing.assert_array_equal(first, second)

    def test_shortage_probability(self):
        _, balances, summary, _ = self.simulate()

        expected = (balances < 0).any(axis=1).mean()

        self.assertAlmostEqual(
            summary["shortage_probability"],
            expected
        )

    def test_funding_gap(self):
        _, balances, summary, _ = self.simulate()

        gaps = np.maximum(
            0, -balances.min(axis=1)
        )

        self.assertAlmostEqual(
            summary["expected_funding_gap"],
            gaps.mean()
        )

        self.assertAlmostEqual(
            summary["p95_funding_gap"],
            np.percentile(gaps, 95)
        )

    def test_cash_conservation(self):
        _, balances, _, _ = self.simulate()

        possible = [
            -18000, -10000, -6000, -3000,
            2000, 5000, 9000, 17000
        ]

        self.assertTrue(
            np.all(np.isin(balances[:, -1], possible))
        )

    def test_overdue_manual_review(self):
        invoices = self.invoices.copy()

        invoices.loc[0, "issue_date"] = "2026-09-01"
        invoices.loc[0, "due_date"] = "2026-10-01"

        _, balances, summary, predictions = self.simulate(
            invoices
        )

        self.assertEqual(
            summary["manual_review_count"], 1
        )

        self.assertEqual(
            summary["manual_review_amount"], 15000
        )

        self.assertTrue(
            pd.isna(
                predictions.iloc[0]["predicted_payment_date"]
            )
        )

        self.assertTrue(
            np.all(np.isin(
                balances[:, -1],
                [-18000, -10000, -6000, 2000]
            ))
        )

    def test_paid_invoices_excluded(self):
        invoices = self.invoices.copy()
        invoices.loc[0, "status"] = "paid"

        predictions = predict_dynamic(invoices)

        self.assertNotIn(
            "TEST001",
            predictions["invoice_id"].tolist()
        )

    def test_all_paid_invoices(self):
        invoices = self.invoices.copy()
        invoices["status"] = "paid"

        _, balances, summary, predictions = self.simulate(
            invoices
        )

        self.assertTrue(predictions.empty)

        self.assertTrue(
            np.all(balances[:, -1] == -18000)
        )

    def test_future_invoices_excluded(self):
        invoices = self.invoices.copy()

        invoices.loc[0, "issue_date"] = "2026-12-25"

        predictions = predict_dynamic(invoices)

        self.assertNotIn(
            "TEST001",
            predictions["invoice_id"].tolist()
        )

    def test_impossible_payment_dates(self):
        candidates = conditional_payment_days(
            due_date="2026-12-15",
            start_date="2026-12-20",
            model_delay=7,
            residuals=np.arange(-20, 21),
            min_support=1
        )

        self.assertGreater(len(candidates), 0)
        self.assertTrue(np.all(candidates >= 1))


if __name__ == "__main__":
    unittest.main()
