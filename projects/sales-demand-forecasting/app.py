"""Daily sales forecasting using recursive lag features and chronological holdout.
Run: streamlit run projects/sales-demand-forecasting/app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.title("Sales demand forecasting")
upload=st.file_uploader("CSV with date and sales; optional store and item columns",type="csv")
@st.cache_data
def demo():
    rng=np.random.default_rng(42)
    dates=pd.date_range("2024-01-01",periods=730)
    t=np.arange(len(dates))
    return pd.DataFrame({"date":dates,"sales":np.maximum(0,80+.04*t+15*np.sin(2*np.pi*t/7)+rng.normal(0,5,len(t))).round()})
df=pd.read_csv(upload) if upload else demo()
st.caption("Uploaded sales data" if upload else "Synthetic demo; no claim of real-world forecast accuracy.")
if not {"date","sales"}.issubset(df.columns):
    st.error("Required columns: date, sales")
    st.stop()
for col in ["store","item"]:
    if col in df:
        choice=st.selectbox(col,sorted(df[col].dropna().unique()))
        df=df[df[col]==choice]
df["date"]=pd.to_datetime(df.date,errors="coerce")
df["sales"]=pd.to_numeric(df.sales,errors="coerce")
s=df.dropna(subset=["date","sales"]).groupby("date").sales.sum().sort_index().asfreq("D")
if s.isna().any() or len(s)<100 or (s<0).any():
    st.error("Provide at least 100 consecutive daily records with nonnegative sales. Missing days must be resolved explicitly.")
    st.stop()
def features(day,history):
    return [day.dayofweek,day.month,history[-1],history[-7],float(np.mean(history[-7:]))]
def fit(series):
    values=series.tolist()
    X=[features(series.index[i],values[:i]) for i in range(7,len(series))]
    return RandomForestRegressor(n_estimators=100,random_state=42,min_samples_leaf=3).fit(X,values[7:])
def forecast(model,series,dates):
    history=series.tolist()
    pred=[]
    for day in dates:
        y=float(model.predict([features(day,history)])[0])
        pred.append(y)
        history.append(y)
    return pred
train,test=s.iloc[:-30],s.iloc[-30:]
model=fit(train)
pred=forecast(model,train,test.index)
baseline=[train.iloc[-7+(i%7)] for i in range(len(test))]
a,b,c=st.columns(3)
a.metric("Holdout MAE",f"{mean_absolute_error(test,pred):.2f}")
b.metric("Holdout RMSE",f"{np.sqrt(mean_squared_error(test,pred)):.2f}")
c.metric("Weekly baseline MAE",f"{mean_absolute_error(test,baseline):.2f}")
st.plotly_chart(px.line(pd.DataFrame({"Actual":test,"Forecast":pred,"Baseline":baseline})),use_container_width=True)
horizon=st.slider("Future forecast days",7,30,14)
future=pd.date_range(s.index[-1]+pd.Timedelta(days=1),periods=horizon)
result=pd.DataFrame({"date":future,"forecast":forecast(fit(s),s,future)})
st.plotly_chart(px.line(result,x="date",y="forecast",markers=True),use_container_width=True)
st.download_button("Download forecast",result.to_csv(index=False),"forecast.csv","text/csv")
