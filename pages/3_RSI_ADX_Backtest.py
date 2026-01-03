# pages/3_RSI_ADX_Backtest.py

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from utils.data_fetcher import query_daily_data, get_all_tickers
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="RSI + ADX Backtest", layout="wide")
st.title("⚡ RSI + ADX Backtest Strategy")
st.markdown("Classic momentum strategy: Buy when RSI < 30 and ADX > 25 (strong trend), exit when RSI > 70.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Parameters ---
col1, col2, col3 = st.columns(3)
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="rsi_adx_ticker")
with col2:
    rsi_low = st.slider("RSI Buy Level", 20, 40, 30, key="rsi_low")
    rsi_high = st.slider("RSI Sell Level", 60, 80, 70, key="rsi_high")
with col3:
    adx_threshold = st.slider("ADX Minimum (Trend Strength)", 15, 40, 25, key="adx_min")
    lookback_years = st.slider("Backtest Period (Years)", 1, 10, 5, key="rsi_adx_years")

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")
start_str = f"{start_date}T00:00:00"
end_str = f"{end_date}T23:59:59"

df = query_daily_data(ticker, start_str, end_str)
if df.empty or len(df) < 200:
    st.warning("Not enough data for reliable backtest.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])

# --- Add RSI & ADX ---
def add_rsi_adx(df):
    df = df.copy()

    # RSI
    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))

    # ADX (simplified)
    high = df["high"]
    low = df["low"]
    close = df["close"]
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()
    plus_di = 100 * (plus_dm.rolling(14).mean() / atr)
    minus_di = 100 * (minus_dm.rolling(14).mean() / atr)
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    df["adx"] = dx.rolling(14).mean()

    return df

df = add_rsi_adx(df)

# --- Generate Signals ---
df["signal"] = 0
buy_condition = (df["rsi"] < rsi_low) & (df["adx"] > adx_threshold)
sell_condition = (df["rsi"] > rsi_high)

df.loc[buy_condition, "signal"] = 1   # BUY
df.loc[sell_condition, "signal"] = -1 # SELL/EXIT

# --- Run Backtest ---
results = simple_backtest(
    df,
    signal_col="signal",
    price_col="close",
    initial_capital=100000,
    position_type="long_only"
)

# --- Display Results ---
st.subheader("Backtest Results")
display_backtest_results(results)

# --- Chart with Signals ---
st.subheader("Price Chart with RSI & ADX Signals")
fig = go.Figure()

# Price
fig.add_trace(go.Scatter(x=df["date"], y=df["close"], name="Close Price", line=dict(color="blue")))

# Buy/Sell markers
buys = df[df["signal"] == 1]
sells = df[df["signal"] == -1]
fig.add_trace(go.Scatter(x=buys["date"], y=buys["low"]*0.995, mode="markers",
                         marker=dict(symbol="triangle-up", size=12, color="green"), name="BUY"))
fig.add_trace(go.Scatter(x=sells["date"], y=sells["high"]*1.005, mode="markers",
                         marker=dict(symbol="triangle-down", size=12, color="red"), name="SELL"))

# RSI subplot
fig.add_trace(go.Scatter(x=df["date"], y=df["rsi"], name="RSI", yaxis="y2", line=dict(color="purple")))
fig.add_hline(y=rsi_low, line_dash="dash", line_color="green", annotation_text=f"RSI Buy ({rsi_low})", yref="y2")
fig.add_hline(y=rsi_high, line_dash="dash", line_color="red", annotation_text=f"RSI Sell ({rsi_high})", yref="y2")

# ADX subplot
fig.add_trace(go.Scatter(x=df["date"], y=df["adx"], name="ADX", yaxis="y3", line=dict(color="orange")))
fig.add_hline(y=adx_threshold, line_dash="dash", line_color="orange", annotation_text=f"ADX > {adx_threshold}", yref="y3")

fig.update_layout(
    title=f"{ticker} – RSI + ADX Strategy Backtest",
    height=700,
    yaxis=dict(title="Price"),
    yaxis2=dict(title="RSI", overlaying="y", side="right", position=0.15),
    yaxis3=dict(title="ADX", overlaying="y", side="right", position=0.05, showgrid=False),
    legend=dict(x=0, y=1.1, orientation="h")
)

st.plotly_chart(fig, use_container_width=True)

st.caption("Strategy: Buy when RSI oversold + strong trend (ADX). Sell when RSI overbought. Long only.")