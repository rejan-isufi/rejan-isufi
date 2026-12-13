"""ETL pipeline for Tirana forecasts. Run python projects/automated-weather-data-pipeline/app.py
Optional DATABASE_URL uses PostgreSQL (postgresql+psycopg://...); default is local SQLite.
Schedule via cron or another scheduler. Forecasts are not observed weather.
"""
import argparse
import os
from datetime import datetime, timezone
import pandas as pd
import requests
from sqlalchemy import create_engine, text

URL = "https://api.open-meteo.com/v1/forecast"
def extract():
    r = requests.get(URL,params={"latitude":41.3275,"longitude":19.8187,
        "hourly":"temperature_2m,relative_humidity_2m,wind_speed_10m","timezone":"GMT","forecast_days":2},timeout=30)
    r.raise_for_status()
    return r.json()["hourly"]
def transform(hourly):
    df = pd.DataFrame(hourly).rename(columns={"time":"forecast_time","temperature_2m":"temperature_c",
        "relative_humidity_2m":"humidity_pct","wind_speed_10m":"wind_kmh"})
    df["forecast_time"] = pd.to_datetime(df.forecast_time,utc=True,errors="coerce").dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df = df.dropna().drop_duplicates("forecast_time")
    df = df[df.humidity_pct.between(0,100) & (df.wind_kmh>=0)].copy()
    df["fetched_at"] = datetime.now(timezone.utc).isoformat()
    return df
def load(df,engine):
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS forecasts (forecast_time TEXT PRIMARY KEY, temperature_c REAL, humidity_pct REAL, wind_kmh REAL, fetched_at TEXT NOT NULL)"))
        stmt = text("INSERT INTO forecasts (forecast_time,temperature_c,humidity_pct,wind_kmh,fetched_at) VALUES (:forecast_time,:temperature_c,:humidity_pct,:wind_kmh,:fetched_at) ON CONFLICT (forecast_time) DO UPDATE SET temperature_c=excluded.temperature_c, humidity_pct=excluded.humidity_pct, wind_kmh=excluded.wind_kmh, fetched_at=excluded.fetched_at")
        if not df.empty:
            conn.execute(stmt,df.to_dict("records"))
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--report-only",action="store_true")
    args = p.parse_args()
    engine = create_engine(os.getenv("DATABASE_URL","sqlite:///weather.db"))
    if not args.report_only:
        df = transform(extract())
        load(df,engine)
        print(f"Upserted {len(df)} forecast records.")
    with engine.connect() as conn:
        print(pd.read_sql(text("SELECT * FROM forecasts ORDER BY forecast_time LIMIT 12"),conn).to_string(index=False))
if __name__ == "__main__":
    main()
