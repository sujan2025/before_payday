from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from src.forecast import forecast_cash_flow
from src.simulation import simulate_cash_flow

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Before Payday",
    page_icon="💵",
    layout="wide"
)

st.title("Before Payday")

st.caption(
    "AI-powered cash-flow forecasting and financial risk analysis"
)

st.info(
    "Research prototype using synthetic financial data. "
    "Risk estimates are illustrative, not validated business predictions."
)

st.sidebar.header("Financial Settings")

opening_balance = st.sidebar.number_input(
    "Opening cash balance ($)",
    min_value=0,
    max_value=10000000,
    value=12000,
    step=500
)

payment_delay = st.sidebar.slider(
    "Customer payment delay (days)",
    min_value=0,
    max_value=30,
    value=0
)

simulation_count = st.sidebar.select_slider(
    "Monte Carlo simulations",
    options=[1000, 2000, 5000, 10000],
    value=5000
)

st.sidebar.caption(
    "Forecast period: December 20, 2026 to January 19, 2027"
)

@st.cache_data
def run_risk_analysis(balance, count):

    return simulate_cash_flow(
        opening_balance=balance,
        simulations=count
    )


baseline = forecast_cash_flow(
    opening_balance=opening_balance
)

stress = forecast_cash_flow(
    opening_balance=opening_balance,
    payment_delay=payment_delay
)

daily, balances = run_risk_analysis(
    opening_balance,
    simulation_count
)

probability = (balances < 0).any(axis=1).mean()

funding_gaps = np.maximum(
    0,
    -balances.min(axis=1)
)

worst_day = daily.loc[
    daily["shortage_probability"].idxmax()
]

tab1, tab2, tab3, tab4 = st.tabs([
    "Overview",
    "Stress Testing",
    "AI Predictions",
    "Risk Analysis"
])

with tab1:

    st.subheader("Financial Health")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Opening cash",
        f"${opening_balance:,.0f}"
    )

    c2.metric(
        "Expected closing cash",
        f"${balances[:, -1].mean():,.0f}"
    )

    c3.metric(
        "Shortage probability",
        f"{probability:.2%}"
    )

    c4.metric(
        "95th percentile funding gap",
        f"${np.percentile(funding_gaps, 95):,.0f}"
    )

    if probability > 0:

        risk_date = worst_day["date"].strftime("%B %d, %Y")

        st.warning(
            f"Potential cash shortage. "
            f"Highest daily risk occurs on {risk_date}."
        )

    else:

        st.success(
            "No cash shortage observed in the simulated scenarios."
        )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["p95"],
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["p05"],
        fill="tonexty",
        fillcolor="rgba(16,185,129,0.15)",
        line=dict(width=0),
        name="5th to 95th percentile"
    ))

    fig.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["mean_balance"],
        name="Expected cash balance",
        line=dict(color="#10b981", width=3)
    ))

    fig.add_trace(go.Scatter(
        x=baseline["date"],
        y=baseline["cash_balance"],
        name="On-time payment forecast",
        line=dict(color="#64748b", dash="dash")
    ))

    fig.add_hline(
        y=0,
        line_dash="dash",
        line_color="red"
    )

    fig.update_layout(
        title="Projected Cash Balance",
        xaxis_title="Date",
        yaxis_title="Cash balance ($)",
        hovermode="x unified",
        height=450
    )

    st.plotly_chart(fig, use_container_width=True)


with tab2:

    st.subheader("Payment Delay Stress Test")

    st.caption(
        "Change the payment delay in the sidebar "
        "to explore a deterministic scenario."
    )

    a, b, c = st.columns(3)

    a.metric(
        "Closing balance",
        f"${stress.cash_balance.iloc[-1]:,.0f}"
    )

    b.metric(
        "Lowest balance",
        f"${stress.cash_balance.min():,.0f}"
    )

    c.metric(
        "Shortage days",
        int(stress.cash_shortage.sum())
    )

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=baseline["date"],
        y=baseline["cash_balance"],
        name="On-time payments"
    ))

    fig2.add_trace(go.Scatter(
        x=stress["date"],
        y=stress["cash_balance"],
        name="Delayed payments",
        line=dict(color="#f59e0b", width=3)
    ))

    fig2.add_hline(
        y=0,
        line_dash="dash",
        line_color="red"
    )

    fig2.update_layout(
        title="Cash Flow Under Stress",
        yaxis_title="Cash balance ($)",
        height=450
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        stress,
        use_container_width=True,
        hide_index=True
    )


with tab3:

    st.subheader("AI Invoice Payment Predictions")

    predictions = pd.read_csv(
        ROOT / "data/processed/payment_predictions.csv"
    )

    st.dataframe(
        predictions[[
            "invoice_id",
            "customer",
            "amount",
            "due_date",
            "predicted_delay",
            "predicted_payment_date"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Benchmark")

    comparison = pd.read_csv(
        ROOT / "data/processed/model_comparison.csv"
    )

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Models were evaluated on synthetic invoice records. "
        "Lower MAE indicates lower average absolute prediction error."
    )


with tab4:

    st.subheader("Monte Carlo Risk Analysis")

    x, y = st.columns(2)

    x.metric(
        "Simulated scenarios",
        f"{simulation_count:,}"
    )

    y.metric(
        "Expected maximum funding gap",
        f"${funding_gaps.mean():,.2f}"
    )

    fig3 = go.Figure(go.Bar(
        x=daily["date"],
        y=daily["shortage_probability"] * 100,
        marker_color="#ef4444"
    ))

    fig3.update_layout(
        title="Daily Cash Shortage Probability",
        yaxis_title="Probability (%)",
        height=400
    )

    st.plotly_chart(fig3, use_container_width=True)

    st.dataframe(
        daily,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        label="Download Risk Forecast CSV",
        data=daily.to_csv(index=False),
        file_name="before_payday_risk_report.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "Before Payday | Financial engineering and machine learning prototype"
)
