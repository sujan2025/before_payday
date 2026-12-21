import streamlit as st
import pandas as pd

from pathlib import Path

from src.upload import validate_invoices, validate_expenses

ROOT = Path(__file__).resolve().parents[1]


def load_financial_data():

    st.sidebar.subheader("Financial Data")

    source = st.sidebar.radio(
        "Choose your data source",
        [
            "Sample financial data",
            "Upload my financial data"
        ]
    )

    if source == "Sample financial data":

        invoices = pd.read_csv(
            ROOT / "data/raw/invoices.csv"
        )

        expenses = pd.read_csv(
            ROOT / "data/raw/expenses.csv"
        )

        return (
            validate_invoices(invoices),
            validate_expenses(expenses),
            "sample"
        )

    invoice_file = st.sidebar.file_uploader(
        "Upload invoices CSV",
        type=["csv"],
        key="invoice_upload"
    )

    expense_file = st.sidebar.file_uploader(
        "Upload expenses CSV",
        type=["csv"],
        key="expense_upload"
    )

    st.sidebar.download_button(
        "Download invoice template",
        data=(ROOT / "data/raw/invoices.csv").read_bytes(),
        file_name="invoice_template.csv",
        mime="text/csv"
    )

    st.sidebar.download_button(
        "Download expense template",
        data=(ROOT / "data/raw/expenses.csv").read_bytes(),
        file_name="expense_template.csv",
        mime="text/csv"
    )

    if invoice_file is None or expense_file is None:

        st.info(
            "Upload both CSV files to continue."
        )

        st.stop()

    try:

        for uploaded in [invoice_file, expense_file]:

            if uploaded.size > 2 * 1024 * 1024:

                raise ValueError(
                    "Each file must be smaller than 2 MB."
                )

        invoices = pd.read_csv(
            invoice_file,
            dtype=str,
            nrows=10001
        )

        expenses = pd.read_csv(
            expense_file,
            dtype=str,
            nrows=10001
        )

        if len(invoices) > 10000 or len(expenses) > 10000:

            raise ValueError(
                "Maximum 10000 records per file."
            )

        invoices = validate_invoices(invoices)

        expenses = validate_expenses(expenses)

    except (ValueError, UnicodeError, pd.errors.ParserError) as error:

        st.error(f"Data validation failed: {error}")

        st.stop()

    st.sidebar.success("Both files validated.")

    return invoices, expenses, "uploaded"
