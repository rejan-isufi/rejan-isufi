"""Retail dashboard. Run: streamlit run projects/retail-sales-dashboard/app.py
Upload the UCI Online Retail Excel/CSV, or use the clearly labeled synthetic demo.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Retail sales dashboard", layout="wide")
st.title("Retail sales dashboard")
upload = st.file_uploader("Online Retail CSV or Excel", type=["csv", "xlsx"])
@st.cache_data
def demo():
    rng = np.random.default_rng(42)
    n = 1500
    return pd.DataFrame({"InvoiceNo": range(n),
        "InvoiceDate": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
        "Description": rng.choice(["Shirts", "Shoes", "Bags", "Jackets"], n),
        "Quantity": rng.integers(1, 6, n),
        "UnitPrice": rng.uniform(5, 80, n).round(2),
        "Country": rng.choice(["Albania", "Italy", "Germany"], n)})
try:
    raw = (pd.read_excel(upload) if upload.name.endswith(".xlsx") else pd.read_csv(upload)) if upload else demo()
    required = ["InvoiceNo", "InvoiceDate", "Description", "Quantity", "UnitPrice", "Country"]
    if not set(required).issubset(raw.columns):
        st.error("Required columns: " + ", ".join(required))
        st.stop()
    df = raw[required].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    for c in ["Quantity", "UnitPrice"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=required)
    df = df[(df.Quantity > 0) & (df.UnitPrice > 0)]
except Exception as exc:
    st.error(str(exc))
    st.stop()
st.caption("Uploaded data" if upload else "Synthetic demonstration data; not actual company sales.")
st.caption("Positive sales only; returns excluded. Currency is as supplied in the dataset.")
countries = st.sidebar.multiselect("Countries", sorted(df.Country.unique()))
if countries:
    df = df[df.Country.isin(countries)]
df["Revenue"] = df.Quantity * df.UnitPrice
orders = df.InvoiceNo.nunique()
a,b,c = st.columns(3)
a.metric("Gross sales", f"{df.Revenue.sum():,.2f}")
b.metric("Orders", int(orders))
c.metric("Average order", f"{df.Revenue.sum()/max(orders,1):,.2f}")
monthly = df.assign(Month=df.InvoiceDate.dt.to_period("M").astype(str)).groupby("Month", as_index=False).Revenue.sum()
top = df.groupby("Description").Revenue.sum().nlargest(10).reset_index()
st.plotly_chart(px.line(monthly, x="Month", y="Revenue", markers=True), use_container_width=True)
st.plotly_chart(px.bar(top, x="Revenue", y="Description", orientation="h"), use_container_width=True)
st.dataframe(df.head(200))
st.download_button("Download filtered data", df.to_csv(index=False), "filtered_sales.csv", "text/csv")
