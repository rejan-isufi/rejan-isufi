# Data Science & AI learning portfolio

Five AI-assisted starter projects for hands-on learning. Source code has been published, but end-to-end execution and real-world validation are pending. Synthetic demo data is explicitly labeled in the applications. No claimed client work or measured production results.

## Setup (macOS, Python 3.11 or 3.12)

Clone the repository and run these commands from its root:

```bash
git clone https://github.com/rejan-isufi/rejan-isufi.git
cd rejan-isufi
python3 -m venv projects/.venv
source projects/.venv/bin/activate
python -m pip install -r projects/requirements.txt
```

Run one project at a time. Stop Streamlit with Ctrl+C.

## 1. Retail sales dashboard

[Source](retail-sales-dashboard/app.py)

```bash
streamlit run projects/retail-sales-dashboard/app.py
```

Use synthetic demo data or upload the [UCI Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online-retail). Expected columns: InvoiceNo, InvoiceDate, Description, Quantity, UnitPrice, Country.

Workflow: validate and clean columns, calculate positive sales revenue, filter by country, aggregate monthly sales and top products, display Plotly charts, export filtered CSV. Returns are excluded; this is not net revenue or profit. Improve by adding a date filter, separate returns analysis, SQL storage and a written business analysis.

## 2. Customer churn prediction

[Source](customer-churn-prediction/app.py)

```bash
streamlit run projects/customer-churn-prediction/app.py
```

Use demo data or download the IBM Telco Customer Churn CSV from the [IBM project](https://github.com/IBM/telco-customer-churn-on-icp4d). Workflow: validate fields, convert numeric values, stratified train/test split, train-only preprocessing and cross-validation, select logistic regression or random forest, evaluate on held-out test records, predict churn from user inputs. Check class imbalance, calibration and model limitations before any real use. Improve by comparing additional features and documenting the results on real data.

## 3. Automated weather data pipeline

[Source](automated-weather-data-pipeline/app.py)

```bash
python projects/automated-weather-data-pipeline/app.py
python projects/automated-weather-data-pipeline/app.py --report-only
```

Extract hourly Tirana forecasts from [Open-Meteo](https://open-meteo.com/en/docs), normalize timestamps and numeric fields, validate humidity and wind, then upsert records into SQLite using SQLAlchemy. The default stores the latest forecast per timestamp in weather.db (not historical observations or forecast revisions). For PostgreSQL, create a database and set DATABASE_URL locally to a postgresql+psycopg connection URI before running. Never commit credentials. To schedule, configure cron with the absolute path to the virtual environment Python and project script and set its working directory to the repository root. No schedule is installed by this project. Improve by adding logs, retry/backoff, database tests and a dashboard.

## 4. AI document assistant

[Source](ai-document-assistant/app.py)

Install [Ollama](https://ollama.com/) separately, start it, and run:

```bash
ollama pull qwen2.5:3b-instruct
ollama pull nomic-embed-text
streamlit run projects/ai-document-assistant/app.py
```

Upload a text-based PDF (up to 15 MB). Extract text with page numbers, create overlapping chunks, embed with a local model, retrieve four relevant chunks via cosine similarity, prompt the local language model and inspect the retrieved excerpts. Indexing is capped at 200 chunks; scanned PDFs are unsupported. Answers can be incorrect and citations must be checked. Improve by testing retrieval, adding explicit insufficient-evidence checks and evaluating known questions.

## 5. Sales demand forecasting

[Source](sales-demand-forecasting/app.py)

```bash
streamlit run projects/sales-demand-forecasting/app.py
```

Use synthetic daily sales or a CSV with date and sales columns (optional store/item). Example real dataset: [Kaggle Store Item Demand Forecasting](https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data). Select a store/item when present; provide at least 100 consecutive daily records. Construct weekday/month and lag features, hold out the final 30 days, train a random forest on past data, recursively forecast without future actual values, compare MAE and RMSE with a weekly seasonal baseline, then refit and forecast future dates. Improve using rolling-origin validation and uncertainty intervals.

## Learning checklist

For each project, run the demo, read each function, replace demo data with an allowed real dataset, write tests, investigate errors, record actual results and make independent improvements. Do not present generated code as independently authored or demo metrics as production performance.
