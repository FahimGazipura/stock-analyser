# pages/10_Swing_Trader.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from utils.data_fetcher import query_daily_data, get_all_tickers
from utils.features import add_technical_features
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="Swing Trader", layout="wide")
st.title("📈 Swing Trader – Multi-Day Long Opportunities")
st.markdown("ML-powered swing trading strategy. Hold positions 3–15 days. Buy on strong signals, exit on target or reversal.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Selection ---
col1, col2 = st.columns(2)
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="swing_ticker")
with col2:
    lookback_years = st.slider("Analysis Period (Years)", 1, 10, 5, key="swing_years")

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")

df = query_daily_data(ticker, f"{start_date}T00:00:00", f"{end_date}T23:59:59")
if df.empty or len(df) < 200:
    st.warning("Not enough data for swing analysis.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Add features
df_feat = add_technical_features(df)

# Target: +5% gain in next 15 trading days
df_feat["target"] = (df_feat["close"].shift(-15) > df_feat["close"] * 1.05).astype(int)

# Drop NaN
df_ml = df_feat.dropna().reset_index(drop=True)

if len(df_ml) < 100:
    st.warning("Not enough clean data.")
    st.stop()

# Features
feature_cols = ["ret_1", "ret_5", "ema_20", "ema_50", "ema_200", "rsi", "adx", "vol_ratio"]

X = df_ml[feature_cols]
y = df_ml["target"]

# Train model
with st.spinner("Training swing ML model..."):
    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42
    )
    model.fit(X, y)

df_ml["ml_prob"] = model.predict_proba(X)[:, 1]

# Swing Buy Signal
df_ml["signal"] = "HOLD"
buy_cond = (
    (df_ml["close"] > df_ml["ema_50"]) &
    (df_ml["close"] > df_ml["ema_200"]) &
    (df_ml["rsi"] > 50) & (df_ml["rsi"] < 70) &
    (df_ml["adx"] > 20) &
    (df_ml["ml_prob"] > 0.65)
)
df_ml.loc[buy_cond, "signal"] = "BUY"

# Exit: RSI overbought or price below EMA50
exit_cond = (df_ml["rsi"] > 75) | (df_ml["close"] < df_ml["ema_50"])
df_ml.loc[exit_cond, "signal"] = "EXIT"

# --- Current Swing Signal ---
latest = df_ml.iloc[-1]
st.subheader("Current Swing Signal")
col1, col2, col3, col4 = st.columns(4)
with col1:
    if latest["signal"] == "BUY":
        st.success("🟢 **SWING BUY**")
    elif latest["signal"] == "EXIT":
        st.error("🔴 **EXIT POSITION**")
    else:
        st.info("⚪ **HOLD / WAIT**")
with col2:
    st.metric("Date", latest["date"].strftime("%b %d, %Y"))
with col3:
    st.metric("Price", f"₹{latest['close']:.2f}")
with col4:
    st.metric("ML Up Probability", f"{latest['ml_prob']:.1%}")

# --- Chart with Swing Signals ---
st.subheader("Daily Chart with Swing Buy Signals")
fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df_ml["date"],
    open=df_ml["open"],
    high=df_ml["high"],
    low=df_ml["low"],
    close=df_ml["close"],
    name="Price"
))

fig.add_trace(go.Scatter(x=df_ml["date"], y=df_ml["ema_50"], name="EMA 50", line=dict(color="orange")))
fig.add_trace(go.Scatter(x=df_ml["date"], y=df_ml["ema_200"], name="EMA 200", line=dict(color="blue")))

buys = df_ml[df_ml["signal"] == "BUY"]
exits = df_ml[df_ml["signal"] == "EXIT"]
fig.add_trace(go.Scatter(x=buys["date"], y=buys["low"]*0.995, mode="markers",
                         marker=dict(symbol="triangle-up", size=16, color="lime"), name="SWING BUY"))
fig.add_trace(go.Scatter(x=exits["date"], y=exits["high"]*1.005, mode="markers",
                         marker=dict(symbol="triangle-down", size=16, color="red"), name="EXIT"))

fig.update_layout(height=600, title=f"{ticker} – Swing Trading Signals")
st.plotly_chart(fig, use_container_width=True)

# --- Backtest ---
st.subheader("Backtest: ₹1,00,000 Capital (Swing Long)")
df_back = df_ml.copy()
df_back["signal_num"] = 0
df_back.loc[df_back["signal"] == "BUY", "signal_num"] = 1
df_back.loc[df_back["signal"] == "EXIT", "signal_num"] = -1

results = simple_backtest(df_back, signal_col="signal_num", price_col="close", initial_capital=100000)
display_backtest_results(results)

st.caption("Strategy: Buy on ML high probability + trend alignment. Hold 3–15 days. Exit on overbought or trend break.")