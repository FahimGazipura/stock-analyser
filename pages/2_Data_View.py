# pages/2_Data_View.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_fetcher import query_daily_data, get_all_tickers

st.set_page_config(page_title="Data View", layout="wide")
st.title("📊 Quick Data View")
st.markdown("View historical daily OHLCV data and interactive candlestick charts for any ticker.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers in database. Add them in Stock Manager first.")
    st.stop()

# --- Selection ---
col1, col2, col3 = st.columns([2, 2, 3])
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="data_view_ticker")
with col2:
    period = st.selectbox("Time Period", 
                          ["1 Year", "2 Years", "3 Years", "5 Years", "Max"], 
                          index=0)
with col3:
    st.markdown("<br>", unsafe_allow_html=True)  # Spacer
    if st.button("Refresh Data"):
        st.success(f"Data for {ticker} will refresh on next load.")

# Map period to days
period_map = {
    "1 Year": 365,
    "2 Years": 730,
    "3 Years": 1095,
    "5 Years": 1825,
    "Max": 10000  # Large number for full history
}
days = period_map[period]

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(days=days)).strftime("%Y-%m-%d")

df = query_daily_data(ticker, f"{start_date}T00:00:00", f"{end_date}T23:59:59")

if df.empty:
    st.warning("No data available for this ticker and period.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")

# --- Stats ---
st.subheader("📈 Basic Statistics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Current Price", f"₹{df['close'].iloc[-1]:.2f}")
col2.metric("52W High", f"₹{df['high'].max():.2f}")
col3.metric("52W Low", f"₹{df['low'].min():.2f}")
col4.metric("Avg Volume", f"{df['volume'].mean():,.0f}")

# --- Data Table ---
st.subheader("📋 OHLCV Data Table")
display_df = df.copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
display_df = display_df[["date", "open", "high", "low", "close", "volume"]]
display_df["open"] = display_df["open"].round(2)
display_df["high"] = display_df["high"].round(2)
display_df["low"] = display_df["low"].round(2)
display_df["close"] = display_df["close"].round(2)
display_df["volume"] = display_df["volume"].astype(int)

st.dataframe(display_df.tail(100), use_container_width=True, height=400)

# --- Interactive Candlestick Chart ---
st.subheader("🕯️ Candlestick Chart with Volume")

fig = go.Figure()

# Candlesticks
fig.add_trace(go.Candlestick(
    x=df["date"],
    open=df["open"],
    high=df["high"],
    low=df["low"],
    close=df["close"],
    name="Price"
))

# Volume bars
fig.add_trace(go.Bar(
    x=df["date"],
    y=df["volume"],
    name="Volume",
    yaxis="y2",
    opacity=0.3,
    marker_color="rgba(100, 150, 255, 0.5)"
))

# Layout with dual y-axis
fig.update_layout(
    title=f"{ticker} – Daily Chart ({period})",
    xaxis_title="Date",
    yaxis_title="Price (₹)",
    yaxis2=dict(
        title="Volume",
        overlaying="y",
        side="right",
        showgrid=False
    ),
    legend=dict(x=0, y=1.1, orientation="h"),
    height=600,
    xaxis_rangeslider_visible=False
)

st.plotly_chart(fig, use_container_width=True)

st.caption("Data from yfinance | Use Stock Manager to update tickers")