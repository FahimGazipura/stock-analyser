# utils/data_fetcher.py

import yfinance as yf
import pandas as pd
import sqlite3
import os
from datetime import datetime
from typing import Optional

# Database path (adjust if needed)
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "stock_data.db")

# Create connection (reuse across calls)
def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

conn = get_db_connection()

# Create tables if not exist
def init_db():
    cursor = conn.cursor()
    
    # Daily table - safe
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_prices (
            ticker TEXT,
            date TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (ticker, date)
        )
    """)
    
    # Intraday table - FORCE recreate every time to ensure 'ticker' column
    cursor.execute("DROP TABLE IF EXISTS intraday_prices")
    cursor.execute("""
        CREATE TABLE intraday_prices (
            ticker TEXT,
            timestamp TEXT,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            PRIMARY KEY (ticker, timestamp)
        )
    """)
    
    conn.commit()

# Fetch and cache daily data
def fetch_and_store_daily(ticker: str) -> pd.DataFrame:
    ticker_upper = ticker.upper()
    yf_ticker = yf.Ticker(ticker_upper)

    # Fetch max history
    hist = yf_ticker.history(period="max", interval="1d")
    if hist.empty:
        return pd.DataFrame()

    hist = hist.reset_index()
    hist["Date"] = hist["Date"].dt.strftime("%Y-%m-%d")
    hist = hist.rename(columns={
        "Date": "date",
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume"
    })
    hist["ticker"] = ticker_upper
    hist = hist[["ticker", "date", "open", "high", "low", "close", "volume"]]

    # Store in DB
    hist.to_sql("daily_prices", conn, if_exists="replace", index=False)

    return hist

# Query daily data
def query_daily_data(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    query = """
    SELECT * FROM daily_prices
    WHERE ticker = ? AND date BETWEEN ? AND ?
    ORDER BY date
    """
    df = pd.read_sql(query, conn, params=(ticker.upper(), start_date, end_date))
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df

# Fetch and store intraday 1min data (last 7 days max for yfinance)
def fetch_and_store_intraday(ticker: str) -> pd.DataFrame:
    ticker_upper = ticker.upper()
    try:
        data = yf.download(tickers=ticker_upper, period="7d", interval="1m", progress=False)
        if data.empty:
            return pd.DataFrame()

        data = data.reset_index()
        data = data.rename(columns={
            "Datetime": "timestamp",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume"
        })
        data["ticker"] = ticker_upper
        data["timestamp"] = data["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        data = data[["ticker", "timestamp", "open", "high", "low", "close", "volume"]]

        # Replace or insert into DB
        data.to_sql("intraday_prices", conn, if_exists="replace", index=False)

        return data
    except Exception as e:
        print(f"Error fetching intraday for {ticker}: {e}")
        return pd.DataFrame()

# Query intraday data
def query_intraday_data(ticker: str, start_timestamp: str, end_timestamp: str) -> pd.DataFrame:
    # Force recreate table before query
    init_db()  # This guarantees 'ticker' column exists

    query = """
    SELECT * FROM intraday_prices
    WHERE ticker = ? AND timestamp BETWEEN ? AND ?
    ORDER BY timestamp
    """
    try:
        df = pd.read_sql(query, conn, params=(ticker.upper(), start_timestamp, end_timestamp))
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    except Exception as e:
        print(f"Query error (table recreated): {e}")
        # If still error, recreate and try once more
        init_db()
        df = pd.read_sql(query, conn, params=(ticker.upper(), start_timestamp, end_timestamp))
        if not df.empty:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        return df
    

# Update a single ticker (daily + intraday)
def update_ticker(ticker: str):
    fetch_and_store_daily(ticker)
    fetch_and_store_intraday(ticker)

# Get all tickers from DB
def get_all_tickers() -> list:
    try:
        df = pd.read_sql("SELECT DISTINCT ticker FROM daily_prices", conn)
        return df["ticker"].tolist()
    except:
        return []

# Remove ticker
def remove_ticker(ticker: str):
    cursor = conn.cursor()
    cursor.execute("DELETE FROM daily_prices WHERE ticker = ?", (ticker.upper(),))
    cursor.execute("DELETE FROM intraday_prices WHERE ticker = ?", (ticker.upper(),))
    conn.commit()

# Close connection on shutdown (optional)
def close_connection():
    conn.close()

init_db()
