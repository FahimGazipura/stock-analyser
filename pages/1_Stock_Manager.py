# pages/1_Stock_Manager.py

import streamlit as st
import pandas as pd
from utils.data_fetcher import update_ticker, get_all_tickers, remove_ticker, get_db_connection

st.set_page_config(page_title="Stock Manager", layout="wide")
st.title("📋 Stock Manager")
st.markdown("Add, remove, and update your watchlist tickers. All data fetched via yfinance.")

# Initialize connection
conn = get_db_connection()
cursor = conn.cursor()

# --- Add New Ticker ---
st.subheader("➕ Add New NSE Ticker")
col1, col2 = st.columns([3, 1])
with col1:
    new_ticker = st.text_input("Enter ticker (e.g., RELIANCE.NS, TCS.NS)", placeholder="RELIANCE.NS").upper().strip()
with col2:
    st.markdown("<br>", unsafe_allow_html=True)  # Align button
    add_button = st.button("Add & Update")

if add_button:
    if new_ticker:
        if new_ticker.endswith(".NS") or new_ticker.endswith(".BO"):
            with st.spinner(f"Fetching and updating {new_ticker}..."):
                update_ticker(new_ticker)
            st.success(f"✅ {new_ticker} added and updated successfully!")
            st.rerun()
        else:
            st.error("Please include .NS for NSE stocks (e.g., RELIANCE.NS)")
    else:
        st.warning("Enter a valid ticker.")

# --- Current Watchlist ---
st.subheader("📋 Current Watchlist")
tickers = get_all_tickers()

if tickers:
    st.write(" | ".join(sorted(tickers)))
else:
    st.info("No tickers in watchlist yet. Add one above!")

# --- Remove Ticker ---
if tickers:
    st.subheader("➖ Remove Ticker")
    ticker_to_remove = st.selectbox("Select ticker to remove", sorted(tickers), key="remove_select")
    if st.button("Remove Ticker"):
        remove_ticker(ticker_to_remove)
        st.success(f"🗑️ {ticker_to_remove} removed!")
        st.rerun()

# --- Update All Tickers ---
st.subheader("🔄 Update All Tickers")
if st.button("Update All Tickers Now"):
    if tickers:
        with st.spinner("Updating all tickers... This may take a minute."):
            for t in tickers:
                update_ticker(t)
        st.success("🎉 All tickers updated successfully!")
        st.rerun()
    else:
        st.info("No tickers to update.")

# --- Database Stats ---
st.subheader("📊 Database Statistics")
try:
    cursor.execute("SELECT COUNT(*) FROM daily_prices")
    daily_rows = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(DISTINCT ticker) FROM daily_prices")
    unique_tickers = cursor.fetchone()[0]
    cursor.execute("SELECT COUNT(*) FROM intraday_prices")
    intraday_rows = cursor.fetchone()[0]

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Tickers", len(tickers))
    col2.metric("Unique Tickers with Data", unique_tickers)
    col3.metric("Daily Rows", f"{daily_rows:,}")
    st.metric("Intraday 1min Rows", f"{intraday_rows:,}")
except Exception as e:
    st.error(f"Error reading database: {e}")

# --- Optional Auto Refresh ---
st.markdown("---")
st.subheader("🔄 Auto Refresh (Live Mode)")
auto_refresh = st.checkbox("Enable Auto Refresh (every 60 seconds)", value=False)

if auto_refresh:
    st.info("Auto refresh enabled — page will update every minute.")
    import time
    time.sleep(60)
    st.rerun()

st.caption("Data powered by yfinance | Updates best after market hours for intraday")