# Before Payday

**See cash shortages coming before your bills are due.**

Before Payday is a financial analytics prototype that helps small businesses anticipate cash flow shortages, evaluate payment uncertainty, and estimate potential funding requirements.

Built for ForgeHacks December 2026.

## The Problem

A profitable business can still experience financial difficulties when customer payments arrive after expenses become due.

Traditional cash flow projections often assume invoices will be paid on their scheduled dates. Before Payday explores how payment uncertainty can affect short-term liquidity and financial planning.

## Key Features

- Interactive financial risk dashboard
- Custom invoice and expense CSV uploads
- Daily cash flow forecasting
- Payment delay estimation using machine learning
- Configurable payment delay stress testing
- Monte Carlo cash shortage simulations
- Funding gap estimation
- Overdue receivables monitoring
- Manual review flags for insufficient payment evidence
- Downloadable financial risk reports
- Input validation and automated testing

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application and financial logic |
| Pandas | Data processing and validation |
| NumPy | Numerical calculations and simulation |
| DuckDB | Sample financial data storage and analysis |
| Scikit-learn | Machine learning and model benchmarking |
| SciPy | Scientific computing |
| Streamlit | Interactive dashboard |
| Plotly | Financial data visualization |
| Joblib | Model persistence |
| unittest | Automated testing |

## System Architecture

```mermaid
flowchart TD
    A[Sample Data or CSV Upload] --> B[Data Validation]
    B --> C[Financial Forecasting Engine]
    B --> D[Payment Delay Model]
    D --> E[Conditional Payment Estimates]
    E --> F[Monte Carlo Simulation]
    C --> G[Stress Testing]
    C --> H[Streamlit Dashboard]
    G --> H
    F --> H
    H --> I[Downloadable Risk Report]
```

The project also includes a DuckDB pipeline for storing and analyzing sample financial records. Uploaded financial records are processed through the dynamic Pandas-based forecasting engine.

## Machine Learning Methodology

The payment delay model was developed using 5,000 synthetic historical invoices representing 50 simulated customers.

The project compares statistical baselines and machine learning models using a chronological train-test split.

### Model Benchmark

| Model | Mean Absolute Error |
|---|---:|
| Ridge Regression | 5.4561 days |
| Customer Median Baseline | 5.5040 days |
| Random Forest | 6.3067 days |
| Global Median Baseline | 7.0518 days |

Ridge Regression was selected because it achieved the lowest observed mean absolute error.

The improvement over the customer median baseline is modest, approximately 0.87%. These results demonstrate model benchmarking on synthetic data rather than established real-world predictive performance.

## Financial Risk Methodology

Daily cash balances are calculated using:

    Closing Cash = Opening Cash + Cash Inflows - Cash Outflows

The simulation samples feasible payment dates using model estimates and historical prediction residuals.

Each simulated cash flow path is evaluated for:

- Negative cash balances
- Minimum cash balance
- Closing cash balance
- Maximum funding requirement

The dashboard reports the proportion of simulated paths experiencing a shortage, expected funding requirements, and the 95th percentile funding gap.

Invoices with insufficient feasible payment observations are flagged for manual review and excluded from simulated cash inflows.

Scheduled and stress forecasts exclude overdue invoices. Overdue expenses are treated as immediately payable.

## Demonstration Results

### Standard Sample Scenario

Opening cash: $12,000

Forecast horizon: 30 days

Simulations: 5,000

| Metric | Result |
|---|---:|
| Simulated cash shortage probability | 15.90% |
| Expected closing balance | $16,836.90 |
| Expected funding gap | $729.78 |
| 95th percentile funding gap | $5,000.00 |
| Maximum simulated funding gap | $5,600.00 |

### Overdue Receivables Scenario

This scenario includes an unpaid $15,000 invoice that is 80 days overdue.

| Metric | Result |
|---|---:|
| Overdue receivables | $15,000 |
| Invoices requiring manual review | 1 |
| Receivables excluded from simulation | $15,000 |
| Simulated cash shortage probability | 99.80% |
| Expected closing balance | -$946.40 |
| Expected funding gap | $12,507.20 |
| 95th percentile funding gap | $16,000 |

Both scenarios use synthetic financial records and are intended for demonstration purposes.

## Installation

The project was developed using Python 3.13.

Clone the repository:

```bash
git clone https://github.com/sujan2025/before_payday.git
cd before_payday
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

Open http://localhost:8501 in your browser.

No external AI API keys or paid services are required.

## CSV Input Format

### Invoices

```csv
invoice_id,customer,issue_date,due_date,amount,status
INV001,Customer A,2026-12-01,2026-12-27,12000,unpaid
```

### Expenses

```csv
expense_id,category,due_date,amount
EXP001,Rent,2026-12-25,4000
```

Dates must use YYYY-MM-DD format.

Invoice status must be paid or unpaid. Amounts must be positive. Expenses should represent unpaid obligations.

Sample datasets and test scenarios are included in the repository.

## Project Structure

```text
before_payday/
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   ├── processed/
│   └── test/
├── models/
├── src/
│   ├── data_pipeline.py
│   ├── database.py
│   ├── financial_engine.py
│   ├── generate_history.py
│   ├── train_model.py
│   ├── compare_models.py
│   ├── dynamic_predict.py
│   ├── dynamic_simulation.py
│   ├── payment_uncertainty.py
│   ├── upload.py
│   └── upload_interface.py
└── tests/
    ├── test_dynamic.py
    ├── test_forecast.py
    └── test_upload.py
```

## Automated Testing

Run the test suite:

```bash
python -m unittest discover -s tests -v
```

Latest development test results:

| Test Category | Passed |
|---|---:|
| Dynamic financial engine | 10/10 |
| Cash flow forecasting | 4/4 |
| CSV validation | 11/11 |
| Total | 25/25 |

Tests cover cash conservation, delayed payments, funding gaps, reproducibility, overdue invoices, invalid input, and exclusion of paid invoices.

## Limitations

- The model is trained and evaluated on synthetic data.
- Real-world predictive accuracy has not been established.
- Simulation probabilities are conditional on model assumptions.
- Prediction residuals are sampled independently.
- Customer default and permanent nonpayment are not explicitly modeled.
- Partial payments and multiple currencies are not supported.
- The model evaluation dataset is also used for residual estimation.
- The 95th percentile funding gap is not a guarantee against future losses.

Before Payday is a research and educational prototype, not a production financial advisory system.

## Future Improvements

- Validate payment predictions using anonymized real-world records.
- Introduce customer default and nonpayment modeling.
- Evaluate probability calibration on independent datasets.
- Integrate accounting platforms.
- Support partial payments and recurring expenses.
- Improve customer-specific payment uncertainty estimation.

## Author

Sujan Sapkota

Graduate Student | Business Analytics

Developed as an individual hackathon project combining financial analytics, machine learning, data engineering, and risk simulation.
