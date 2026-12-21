from pathlib import Path

import duckdb

from src.data_pipeline import load_invoices, load_expenses

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "before_payday.duckdb"


def build_database():
    invoices = load_invoices()
    expenses = load_expenses()

    with duckdb.connect(str(DB_PATH)) as con:
        con.execute("SET threads = 1")
        con.execute("SET memory_limit = '256MB'")

        con.register("invoice_data", invoices)
        con.register("expense_data", expenses)

        con.execute("""
            CREATE OR REPLACE TABLE invoices AS
            SELECT * FROM invoice_data
        """)

        con.execute("""
            CREATE OR REPLACE TABLE expenses AS
            SELECT * FROM expense_data
        """)

        print("Database created successfully")

        print("\nInvoices:")
        print(con.execute("""
            SELECT * FROM invoices
        """).fetchdf())

        print("\nExpenses:")
        print(con.execute("""
            SELECT * FROM expenses
        """).fetchdf())


if __name__ == "__main__":
    build_database()
