# pages/9_Pro_Buyer_ML.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from utils.data_fetcher import query_intraday_data, update_ticker, get_all_tickers
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="Pro Buyer ML", layout="wide")
st.title("⚡ Pro Intraday Buyer – ML Enhanced")
st.markdown("ML model predicts high-probability long entries. Buy on strong signal, exit on reversal danger.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Auto Refresh ---
auto_refresh = st.checkbox("🔄 Enable Live Auto Update (60 seconds)", value=True, key="pro_buyer_refresh")

if auto_refresh:
    st.info("Live mode ON — updating selected stock every minute.")

# --- Select Ticker ---
ticker = st.selectbox("Select Stock", sorted(tickers), key="pro_buyer_ticker")

# --- Refresh Logic ---
if st.button("🔄 Manual Refresh Now") or auto_refresh:
    with st.spinner(f"Fetching latest 1min data for {ticker}..."):
        update_ticker(ticker)
    st.success(f"{ticker} updated!")

# --- Load Today's Data ---
today_str = pd.Timestamp.today().strftime("%Y-%m-%d")
df = query_intraday_data(ticker, f"{today_str} 00:00:00", f"{today_str} 23:59:59")

if df.empty:
    st.warning("No intraday data yet today.")
    st.info("Data appears after 9:15 AM IST.")
    st.stop()

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["ist"] = df["timestamp"].dt.tz_localize('UTC').dt.tz_convert('Asia/Kolkata')
df = df.sort_values("ist").reset_index(drop=True)

# --- Indicators ---
# VWAP
typical_price = (df["high"] + df["low"] + df["close"]) / 3
df["vwap"] = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum()

# EMA
df["ema_fast"] = df["close"].ewm(span=9).mean()
df["ema_slow"] = df["close"].ewm(span=21).mean()

# RSI
delta = df["close"].diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = -delta.clip(upper=0).rolling(14).mean()
rs = gain / loss
df["rsi"] = 100 - (100 / (1 + rs))

# Volume breakout
df["vol_avg"] = df["volume"].rolling(20).mean()
df["vol_break"] = df["volume"] > df["vol_avg"] * 2

# ORB (9:15–9:30)
orb_mask = (df["ist"].dt.hour == 9) & (df["ist"].dt.minute >= 15) & (df["ist"].dt.minute < 30)
orb_data = df[orb_mask]
df["orb_high"] = orb_data["high"].max() if not orb_data.empty else np.nan
df["orb_low"] = orb_data["low"].min() if not orb_data.empty else np.nan

# Target for ML: +0.5% in next 20 minutes
df["target"] = (df["close"].shift(-20) > df["close"] * 1.005).astype(int)

# --- ML Model ---
df_ml = df.dropna().reset_index(drop=True)

if len(df_ml) < 100:
    st.warning("Not enough data for ML training.")
    st.stop()

features = ["rsi", "ema_fast", "ema_slow", "vwap", "vol_break"]
X = df_ml[features]
y = df_ml["target"]

pos_count = y.sum()
if pos_count < 5:
    st.info("Few strong moves — using rule-based signals.")
    df_ml["ml_prob"] = 0.5
else:
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    model = RandomForestClassifier(n_estimators=300, random_state=42)
    model.fit(X_res, y_res)
    df_ml["ml_prob"] = model.predict_proba(X)[:, 1]

df["ml_prob"] = df_ml["ml_prob"]

# --- Final Signals ---
df["signal"] = 0

# BUY: High ML prob + ORB breakout + above VWAP + volume + RSI ok
buy_cond = (
    (df["ml_prob"] > 0.7) &
    (df["close"] > df["orb_high"]) &
    (df["close"] > df["vwap"]) &
    df["vol_break"] &
    (df["rsi"] > 50) & (df["rsi"] < 70)
)
df.loc[buy_cond, "signal"] = 1

# EXIT on Danger
danger_cond = (
    (df["close"] < df["vwap"]) |
    (df["rsi"] < 45) |
    (df["ema_fast"] < df["ema_slow"])
)
df.loc[danger_cond, "signal"] = -1

# --- Current Signal ---
latest = df.iloc[-1]
st.subheader("🔴 LIVE BUYER SIGNAL")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    sig = latest["signal"]
    if sig == 1:
        st.success("🟢 **BUY ENTRY**")
    elif sig == -1:
        st.error("🔴 **EXIT NOW**")
    else:
        st.info("⚪ **HOLD**")
with col2:
    st.metric("Time (IST)", latest["ist"].strftime("%H:%M"))
with col3:
    st.metric("Price", f"₹{latest['close']:.2f}")
with col4:
    st.metric("ML Confidence", f"{latest['ml_prob']:.1%}")
with col5:
    st.metric("RSI", f"{latest['rsi']:.1f}")

# --- Live Chart ---
st.subheader("Live 1min Chart – ML Buyer Signals")
fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df["ist"],
    open=df["open"],
    high=df["high"],
    low=df["low"],
    close=df["close"],
    name="Price"
))

fig.add_trace(go.Scatter(x=df["ist"], y=df["vwap"], name="VWAP", line=dict(color="purple", width=3)))
fig.add_trace(go.Scatter(x=df["ist"], y=df["ema_fast"], name="EMA 9", line=dict(color="orange", dash="dot")))
fig.add_trace(go.Scatter(x=df["ist"], y=df["ema_slow"], name="EMA 21", line=dict(color="blue", dash="dot")))

if not np.isnan(df["orb_high"].iloc[0]):
    fig.add_hline(y=df["orb_high"].iloc[0], line_dash="dash", line_color="lime", annotation_text="ORB High")
    fig.add_hline(y=df["orb_low"].iloc[0], line_dash="dash", line_color="red", annotation_text="ORB Low")

# Signals
buys = df[df["signal"] == 1]
exits = df[df["signal"] == -1]
fig.add_trace(go.Scatter(x=buys["ist"], y=buys["low"]*0.995, mode="markers",
                         marker=dict(symbol="triangle-up", size=16, color="lime"), name="BUY ENTRY"))
fig.add_trace(go.Scatter(x=exits["ist"], y=exits["high"]*1.005, mode="markers",
                         marker=dict(symbol="triangle-down", size=16, color="red"), name="EXIT"))

fig.update_layout(
    title=f"{ticker} – Pro ML Buyer Live",
    height=650,
    xaxis_range=[f"{today_str} 09:15", f"{today_str} 15:30"]
)

st.plotly_chart(fig, use_container_width=True)

# --- Backtest ---
st.subheader("Backtest: ₹1,00,000 Capital (ML Buyer + Exit)")
results = simple_backtest(df, signal_col="signal", price_col="close", initial_capital=100000)
display_backtest_results(results)

# --- Auto Refresh at End ---
if auto_refresh:
    st.caption("🔄 Live update active — ML signals & chart refresh every 60 seconds")
    import time
    time.sleep(60)
    st.rerun()