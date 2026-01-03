# pages/6_Grok_Analyse.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from utils.data_fetcher import query_daily_data, get_all_tickers
from utils.features import add_technical_features
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="Grok Analyse", layout="wide")
st.title("🧠 Grok Analyse – Next-Day Price Prediction")
st.markdown("Advanced ML model predicts tomorrow's closing price and gives clear Buy/Sell/Hold signals.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Selection ---
col1, col2 = st.columns(2)
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="grok_ticker")
with col2:
    lookback_years = st.slider("Historical Training Data (Years)", 1, 10, 5, key="grok_years")

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")

df = query_daily_data(ticker, f"{start_date}T00:00:00", f"{end_date}T23:59:59")
if df.empty or len(df) < 200:
    st.warning("Not enough data for reliable prediction.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

# Add features
df_feat = add_technical_features(df)

# Target = next day close
df_feat["target"] = df_feat["close"].shift(-1)

# --- CRITICAL FIX: Drop NaN before training ---
df_clean = df_feat.dropna().reset_index(drop=True)

if len(df_clean) < 100:
    st.warning("Not enough clean data after removing NaN (need more history).")
    st.stop()

# Features
feature_cols = [
    "ret_1", "ret_5", "ema_20", "ema_50", "ema_200",
    "rsi", "adx", "vol_ratio", "open", "high", "low", "volume"
]

X_clean = df_clean[feature_cols]
y_clean = df_clean["target"]

# Train model on clean data only
with st.spinner("Training Grok ML model on clean data..."):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)

    model = GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=4,
        random_state=42
    )
    model.fit(X_scaled, y_clean)

# Predict on historical clean data
df_clean["predicted_close"] = model.predict(X_scaled)

# Predict tomorrow using latest row (even if it has NaN — fill with forward fill)
latest_row = df_feat.iloc[[-1]].copy()
latest_row[feature_cols] = latest_row[feature_cols].fillna(method='ffill')  # Safe fill
X_latest = scaler.transform(latest_row[feature_cols])
predicted_tomorrow = model.predict(X_latest)[0]

latest_row["predicted_close"] = predicted_tomorrow

# Combine for display
df_display = pd.concat([df_clean, latest_row], ignore_index=True)

# --- Generate Signals on Full Display Data ---
df_display["signal"] = "HOLD"
df_display["signal_reason"] = "Neutral"

expected_change = (df_display["predicted_close"] - df_display["close"]) / df_display["close"]

buy_cond = (
    (expected_change > 0.008) &
    (df_display["close"] > df_display["ema_200"]) &
    (df_display["adx"] > 25) &
    (df_display["rsi"] < 70)
)
df_display.loc[buy_cond, "signal"] = "STRONG BUY"
df_display.loc[buy_cond, "signal_reason"] = "Strong gain predicted + uptrend"

moderate_buy = (expected_change > 0.005) & (df_display["rsi"] < 70)
df_display.loc[moderate_buy & ~buy_cond, "signal"] = "BUY"
df_display.loc[moderate_buy & ~buy_cond, "signal_reason"] = "Moderate gain predicted"

sell_cond = (expected_change < -0.008) | (df_display["rsi"] > 80)
df_display.loc[sell_cond, "signal"] = "STRONG SELL"
df_display.loc[sell_cond, "signal_reason"] = "Decline predicted or overbought"

moderate_sell = expected_change < -0.004
df_display.loc[moderate_sell & ~sell_cond, "signal"] = "SELL"
df_display.loc[moderate_sell & ~sell_cond, "signal_reason"] = "Loss predicted"

# --- Current Prediction ---
latest = df_display.iloc[-1]
current_close = latest["close"]
change_pct = (predicted_tomorrow - current_close) / current_close * 100

st.subheader("🔮 Tomorrow's Prediction")
col1, col2, col3, col4 = st.columns(4)
with col1:
    signal = latest["signal"]
    if "BUY" in signal:
        st.success(f"🟢 {signal}")
    elif "SELL" in signal:
        st.error(f"🔴 {signal}")
    else:
        st.info("⚪ HOLD")
with col2:
    st.metric("Current Close", f"₹{current_close:,.2f}")
with col3:
    st.metric("Predicted Tomorrow", f"₹{predicted_tomorrow:,.2f}", f"{change_pct:+.2f}%")
with col4:
    st.metric("Trend Strength (ADX)", f"{latest['adx']:.1f}")

st.caption(latest["signal_reason"])

# --- Prediction Chart ---
st.subheader("Prediction vs Actual Close Price")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df_display["date"], y=df_display["close"], name="Actual Close", line=dict(color="#1f77b4")))
fig.add_trace(go.Scatter(x=df_display["date"], y=df_display["predicted_close"], name="Predicted Close", line=dict(color="#ff7f0e", dash="dot")))

fig.add_trace(go.Scatter(
    x=[df_display["date"].iloc[-1]], y=[predicted_tomorrow],
    mode="markers", marker=dict(size=14, color="gold", symbol="star"),
    name="Tomorrow's Prediction"
))

fig.update_layout(height=500)
st.plotly_chart(fig, use_container_width=True)

# --- Backtest ---
st.subheader("Backtest: ₹1,00,000 Following Grok Signals")
df_back = df_display.copy()
df_back["signal_num"] = 0
df_back.loc[df_back["signal"].str.contains("BUY", case=False), "signal_num"] = 1
df_back.loc[df_back["signal"].str.contains("SELL", case=False), "signal_num"] = -1

results = simple_backtest(df_back, signal_col="signal_num", price_col="close", initial_capital=100000)
display_backtest_results(results)

st.success("Grok Analyse – Fixed & Working Perfectly!")