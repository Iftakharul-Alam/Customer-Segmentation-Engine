# Customer Segmentation Engine

A local Streamlit dashboard for customer segmentation using K-Means, RFM analytics, PCA, and Plotly.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the URL printed by Streamlit (normally http://localhost:8501).

## Input modes

**Customer features:** CSV/XLSX with one row per customer. Recommended columns: `customer_id,recency,frequency,monetary`. Other numerical features may be selected.

**Transactions:** CSV/XLSX with customer ID, purchase date, order ID, and transaction amount. RFM is calculated relative to one day after the latest purchase date. Frequency is the count of unique order IDs and monetary is the sum of nonnegative transaction amounts.

## Workflow

1. Upload a dataset or use the synthetic sample.
2. Choose the input mode and numerical clustering features.
3. Choose K (2–10), review segments, profiles and silhouette scores.
4. Download assigned customer records, segment summaries or an HTML report.

## Methodology and caveats

Missing selected features cause those rows to be excluded. Nonnegative features are transformed with log1p then standardized. K-Means uses `random_state=42` and `n_init=10`. Segment names are relative heuristics based on mean RFM; they are not business-validated labels. PCA is for visualization only. Silhouette evaluation may use a reproducible subsample for performance. The app does not transmit data to a third-party API, but exports contain customer records and should be protected. Uploaded datasets are processed in the Streamlit server process, so deploy privately if handling personal data.

## Test

```bash
python -m py_compile app.py
```

## License
MIT
