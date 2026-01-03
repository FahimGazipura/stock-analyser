# pages/7_Intraday_Trader.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_fetcher import query_intraday_data, update_ticker, get_all_tickers

st.set_page_config(page_title="Intraday Trader", layout="wide")
st.title("⚡ Intraday Trader – Live 1min Chart")
st.markdown("Real-time 1-minute monitoring with candlesticks, VWAP, EMA, RSI, and volume.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Auto Refresh ---
auto_refresh = st.checkbox("🔄 Enable Live Auto Update (60 seconds)", value=True, key="intra_refresh7")

if auto_refresh:
    st.info("Live mode ON — chart updates every minute.")

# --- Select Ticker ---
ticker = st.selectbox("Select Stock to Watch Live", sorted(tickers), key="intra_ticker7")

# --- Refresh Button & Auto Update ---
if st.button("🔄 Manual Refresh Now") or auto_refresh:
    with st.spinner(f"Updating latest 1min data for {ticker}..."):
        update_ticker(ticker)
    st.success(f"{ticker} refreshed!")

# --- Load Today's Intraday Data ---
today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
df = query_intraday_data(ticker, f"{today_str} 00:00:00", f"{today_str} 23:59:59")

if df.empty:
    st.warning(f"No intraday data yet for {ticker} today.")
    st.info("Market opens at 9:15 AM IST. Data appears during/after trading hours.")
    if auto_refresh:
        import time
        time.sleep(60)
        st.rerun()
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["ist"] = df["timestamp"].dt.tz_localize('UTC').dt.tz_convert('Asia/Kolkata')
df = df.sort_values("ist")

# --- Indicators ---
df["vwap"] = ((df["high"] + df["low"] + df["close"])/3 * df["volume"]).cumsum() / df["volume"].cumsum()
df["ema_fast"] = df["close"].ewm(span=9).mean()
df["ema_slow"] = df["close"].ewm(span=21).mean()

# RSI
delta = df["close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = -delta.clip(upper=0).rolling(14).mean()
rs = gain / loss
df["rsi"] = 100 - (100 / (1 + rs))

# Simple Momentum Signal
df["signal"] = 0
df.loc[(df["ema_fast"] > df["ema_slow"]) & (df["rsi"] < 70), "signal"] = 1   # Bullish
df.loc[(df["ema_fast"] < df["ema_slow"]) & (df["rsi"] > 30), "signal"] = -1  # Bearish

# --- Current Stats ---
latest = df.iloc[-1]
st.subheader("🔴 Current Market Snapshot")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    st.metric("Time (IST)", latest["ist"].strftime("%H:%M:%S"))
with col2:
    st.metric("Price", f"₹{latest['close']:.2f}")
with col3:
    st.metric("VWAP", f"₹{latest['vwap']:.2f}")
with col4:
    st.metric("RSI", f"{latest['rsi']:.1f}")
with col5:
    sig = latest["signal"]
    if sig == 1:
        st.success("🟢 Bullish")
    elif sig == -1:
        st.error("🔴 Bearish")
    else:
        st.info("⚪ Neutral")

# --- Live Candlestick + Volume Chart ---
st.subheader("Live 1min Candlestick Chart")
fig = go.Figure()

# Candlesticks
fig.add_trace(go.Candlestick(
    x=df["ist"],
    open=df["open"],
    high=df["high"],
    low=df["low"],
    close=df["close"],
    name="Price"
))

# VWAP
fig.add_trace(go.Scatter(x=df["ist"], y=df["vwap"], name="VWAP", line=dict(color="purple", width=2)))

# EMA
fig.add_trace(go.Scatter(x=df["ist"], y=df["ema_fast"], name="EMA 9", line=dict(color="orange", dash="dot")))
fig.add_trace(go.Scatter(x=df["ist"], y=df["ema_slow"], name="EMA 21", line=dict(color="blue", dash="dot")))

# Buy/Sell Markers
buys = df[df["signal"] == 1]
sells = df[df["signal"] == -1]
fig.add_trace(go.Scatter(x=buys["ist"], y=buys["low"]*0.995, mode="markers",
                         marker=dict(symbol="triangle-up", size=14, color="lime"), name="Bullish Signal"))
fig.add_trace(go.Scatter(x=sells["ist"], y=sells["high"]*1.005, mode="markers",
                         marker=dict(symbol="triangle-down", size=14, color="red"), name="Bearish Signal"))

# Volume
fig.add_trace(go.Bar(x=df["ist"], y=df["volume"], name="Volume", yaxis="y2", opacity=0.3, marker_color="gray"))

fig.update_layout(
    title=f"{ticker} – Live Intraday",
    height=650,
    xaxis_title="Time (IST)",
    yaxis_title="Price (₹)",
    yaxis2=dict(title="Volume", overlaying="y", side="right"),
    xaxis_range=[f"{today_str} 09:15", f"{today_str} 15:30"],
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

st.plotly_chart(fig, use_container_width=True)

# --- Data Table ---
st.subheader("Latest 1min Bars")
display = df.tail(50)[["ist", "open", "high", "low", "close", "volume", "vwap", "rsi"]].copy()
display["ist"] = display["ist"].dt.strftime("%H:%M")
display = display.round(2)
st.dataframe(display, use_container_width=True, height=400)

if auto_refresh:
    st.caption("🔄 Live update active — chart refreshes every 60 seconds. Keep this tab open during market hours!")
    import time
    time.sleep(60)
    st.rerun()