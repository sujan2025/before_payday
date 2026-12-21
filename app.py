from datetime import date

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.upload_interface import load_financial_data
from src.financial_engine import build_forecast
from src.dynamic_simulation import simulate_dynamic


st.set_page_config(
    page_title="Before Payday",
    page_icon="💵",
    layout="wide"
)

st.title("Before Payday")

st.caption(
    "See cash shortages coming before your bills are due."
)

st.warning(
    "Research prototype: payment predictions and risk "
    "estimates use synthetic training data. "
    "Results are illustrative, not validated financial advice."
)

invoices, expenses, source = load_financial_data()

st.sidebar.divider()

st.sidebar.subheader("Forecast Settings")

opening_balance = st.sidebar.number_input(
    "Opening cash balance ($)",
    min_value=0.0,
    max_value=10000000.0,
    value=12000.0,
    step=500.0
)

start_date = st.sidebar.date_input(
    "Forecast start date",
    value=date(2026, 12, 20)
    if source == "sample" else date.today()
)

days = st.sidebar.selectbox(
    "Forecast horizon",
    [15, 30, 60, 90],
    index=1
)

delay = st.sidebar.slider(
    "Stress test payment delay (days)",
    0,
    30,
    0
)

simulations = st.sidebar.select_slider(
    "Monte Carlo simulations",
    options=[1000, 2000, 5000, 10000],
    value=5000
)

st.sidebar.caption(
    "The delay slider affects the stress test only."
)

st.sidebar.divider()

st.sidebar.metric(
    "Invoice records",
    len(invoices)
)

st.sidebar.metric(
    "Expense records",
    len(expenses)
)

if source == "sample":
    st.info("Currently analyzing synthetic sample data.")
else:
    st.success("Currently analyzing your uploaded financial records.")
    st.caption(
        "Uploaded customer records are evaluated using "
        "an illustrative model trained on synthetic data."
    )

st.caption(
    "Opening cash is measured before start-date transactions. "
    "Expenses must represent unpaid obligations."
)

try:

    with st.spinner("Analyzing financial records..."):

        baseline = build_forecast(
            invoices,
            expenses,
            opening_balance=opening_balance,
            start_date=start_date,
            days=days
        )

        stress = build_forecast(
            invoices,
            expenses,
            opening_balance=opening_balance,
            start_date=start_date,
            days=days,
            payment_delay=delay
        )

        daily, balances, summary, predictions = simulate_dynamic(
            invoices,
            expenses,
            opening_balance=opening_balance,
            start_date=start_date,
            days=days,
            simulations=simulations
        )

except (ValueError, OverflowError) as error:

    st.error(f"Analysis failed: {error}")

    st.stop()


st.subheader("Receivables Health")

overdue = predictions[
    predictions["overdue_days"] > 0
]

r1, r2, r3 = st.columns(3)

r1.metric(
    "Overdue receivables",
    "$" + format(overdue["amount"].sum(), ",.2f")
)

r2.metric(
    "Invoices requiring review",
    summary["manual_review_count"]
)

r3.metric(
    "Receivables excluded from simulation",
    "$" + format(summary["manual_review_amount"], ",.2f")
)

if summary["manual_review_count"] > 0:
    st.warning(
        "Some invoices have insufficient payment evidence. "
        "Their amounts are excluded from simulated cash inflows "
        "until manually reviewed."
    )

st.caption(
    "Scheduled and stress forecasts exclude overdue invoices. "
    "The probabilistic forecast includes overdue invoices only "
    "when sufficient feasible payment observations exist. "
    "Overdue expenses are treated as immediately payable."
)

overview, stress_tab, prediction_tab, risk_tab = st.tabs([
    "Overview",
    "Stress Testing",
    "AI Predictions",
    "Risk Analysis"
])


with overview:

    st.subheader("Financial Risk Overview")

    c1, c2 = st.columns(2)

    c1.metric(
        "Cash shortage probability",
        format(summary["shortage_probability"], ".2%")
    )

    c2.metric(
        "Expected closing cash",
        "$" + format(summary["expected_closing_balance"], ",.2f")
    )

    c3, c4 = st.columns(2)

    c3.metric(
        "95th percentile funding gap",
        "$" + format(summary["p95_funding_gap"], ",.2f")
    )

    c4.metric(
        "Expected funding gap",
        "$" + format(summary["expected_funding_gap"], ",.2f")
    )

    worst = daily.loc[
        daily["shortage_probability"].idxmax()
    ]

    if summary["shortage_probability"] > 0:

        st.warning(
            "Highest daily shortage risk: "
            + str(worst["date"].date())
            + " | "
            + format(worst["shortage_probability"], ".2%")
        )

    else:

        st.success(
            "No cash shortages observed in the simulated scenarios."
        )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["p05"],
        mode="lines",
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["p95"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(22,163,74,0.15)",
        name="90% simulated range"
    ))

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["mean_balance"],
        mode="lines",
        name="Expected cash",
        line=dict(color="#16a34a", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=baseline["date"],
        y=baseline["cash_balance"],
        mode="lines",
        name="Scheduled cash",
        line=dict(color="#2563eb", dash="dash")
    ))

    fig.add_hline(
        y=0,
        line_dash="dot",
        line_color="red"
    )

    fig.update_layout(
        title="Cash Balance Forecast",
        yaxis_title="Cash balance ($)",
        legend=dict(orientation="h", y=-0.2),
        height=450,
        margin=dict(l=20, r=20, t=50, b=80)
    )

    st.plotly_chart(fig, width="stretch")


with stress_tab:

    st.subheader("Payment Delay Stress Test")

    st.write(
        f"Scenario: outstanding payments delayed by {delay} days."
    )

    a, b = st.columns(2)

    a.metric(
        "Closing cash",
        "$" + format(stress["cash_balance"].iloc[-1], ",.2f")
    )

    b.metric(
        "Lowest cash balance",
        "$" + format(stress["cash_balance"].min(), ",.2f")
    )

    st.metric(
        "Cash shortage days",
        int(stress["cash_shortage"].sum())
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=baseline["date"],
        y=baseline["cash_balance"],
        name="Scheduled payments"
    ))

    fig.add_trace(go.Scatter(
        x=stress["date"],
        y=stress["cash_balance"],
        name="Delayed payments"
    ))

    fig.add_hline(
        y=0,
        line_color="red",
        line_dash="dot"
    )

    fig.update_layout(
        yaxis_title="Cash balance ($)",
        legend=dict(orientation="h", y=-0.2)
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        stress,
        width="stretch",
        hide_index=True
    )


with prediction_tab:

    st.subheader("Invoice Payment Predictions")

    st.caption(
        "Ridge regression trained on synthetic invoice history."
    )

    st.metric(
        "Outstanding invoices analyzed",
        len(predictions)
    )

    columns = [
        "invoice_id",
        "customer",
        "amount",
        "due_date",
        "predicted_delay",
        "predicted_payment_date",
        "prediction_basis",
        "overdue_days",
        "feasible_observations",
        "manual_review"
    ]

    st.dataframe(
        predictions[columns],
        width="stretch",
        hide_index=True
    )

    st.subheader("Model Benchmark")

    comparison = pd.read_csv(
        "data/processed/model_comparison.csv"
    )

    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True
    )

    st.caption(
        "Benchmark results measure performance on synthetic data, "
        "not real-world predictive accuracy."
    )


with risk_tab:

    st.subheader("Monte Carlo Risk Analysis")

    a, b = st.columns(2)

    a.metric(
        "Simulations",
        f"{simulations:,}"
    )

    b.metric(
        "Maximum simulated funding gap",
        "$" + format(summary["maximum_funding_gap"], ",.2f")
    )

    fig = go.Figure(go.Bar(
        x=daily["date"],
        y=daily["shortage_probability"] * 100,
        marker_color="#dc2626"
    ))

    fig.update_layout(
        title="Daily Cash Shortage Probability",
        yaxis_title="Probability (%)"
    )

    st.plotly_chart(fig, width="stretch")

    st.dataframe(
        daily,
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download risk forecast CSV",
        data=daily.to_csv(index=False).encode("utf-8"),
        file_name="before_payday_risk_report.csv",
        mime="text/csv"
    )


st.divider()

st.caption(
    "Before Payday | Financial Engineering and Data Engineering Prototype"
)
