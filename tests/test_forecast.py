import unittest

from src.forecast import forecast_cash_flow


class TestForecast(unittest.TestCase):

    def test_on_time_payments(self):
        result = forecast_cash_flow(payment_delay=0)

        self.assertAlmostEqual(
            result["cash_balance"].iloc[-1],
            18900
        )

        self.assertEqual(
            result["cash_shortage"].sum(),
            0
        )

    def test_delayed_payments(self):
        result = forecast_cash_flow(payment_delay=14)

        self.assertAlmostEqual(
            result["cash_balance"].min(),
            -5000
        )

        self.assertEqual(
            result["cash_shortage"].sum(),
            3
        )

        self.assertAlmostEqual(
            result["cash_balance"].iloc[-1],
            14400
        )

    def test_first_shortage_date(self):
        result = forecast_cash_flow(payment_delay=14)

        shortages = result[result["cash_shortage"]]

        self.assertEqual(
            str(shortages["date"].iloc[0].date()),
            "2027-01-07"
        )

    def test_cash_conservation(self):
        result = forecast_cash_flow()

        expected = (
            12000
            + result["inflow"].sum()
            - result["outflow"].sum()
        )

        self.assertAlmostEqual(
            result["cash_balance"].iloc[-1],
            expected
        )


if __name__ == "__main__":
    unittest.main()
