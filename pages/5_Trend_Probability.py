# pages/5_Trend_Probability.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from utils.data_fetcher import query_daily_data, get_all_tickers
from utils.features import add_technical_features
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="Trend Probability", layout="wide")
st.title("🧠 ML Trend Probability")
st.markdown("Machine Learning model predicts the probability of Up, Down, or Sideways trend tomorrow.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Selection ---
col1, col2 = st.columns(2)
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="trend_prob_ticker")
with col2:
    lookback_years = st.slider("Training Data (Years)", 1, 10, 5, key="trend_prob_years")

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")

df = query_daily_data(ticker, f"{start_date}T00:00:00", f"{end_date}T23:59:59")
if df.empty or len(df) < 200:
    st.warning("Not enough data for reliable prediction.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])

# Add features
df_feat = add_technical_features(df)

# Define 3-class target: Up (1), Down (-1), Sideways (0)
threshold = 0.005  # 0.5% move to consider "trend"
df_feat["return_tomorrow"] = df_feat["close"].pct_change().shift(-1)
df_feat["target"] = 0
df_feat.loc[df_feat["return_tomorrow"] > threshold, "target"] = 1   # Up
df_feat.loc[df_feat["return_tomorrow"] < -threshold, "target"] = -1  # Down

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
with st.spinner("Training ML model for trend probability..."):
    model = RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X, y)

# Predict probabilities
probs = model.predict_proba(X)
df_ml["prob_up"] = probs[:, model.classes_ == 1][:, 0] if 1 in model.classes_ else 0
df_ml["prob_down"] = probs[:, model.classes_ == -1][:, 0] if -1 in model.classes_ else 0
df_ml["prob_sideways"] = probs[:, model.classes_ == 0][:, 0] if 0 in model.classes_ else 0

# Latest prediction
latest = df_ml.iloc[-1]
prob_up = latest["prob_up"]
prob_down = latest["prob_down"]
prob_sideways = latest["prob_sideways"]

# --- Current Trend Probability ---
st.subheader("🔮 Tomorrow's Trend Probability")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Up Trend", f"{prob_up:.1%}", 
              delta=f"+{prob_up - 0.33:+.1%}" if prob_up > 0.33 else None)
with col2:
    st.metric("Sideways", f"{prob_sideways:.1%}")
with col3:
    st.metric("Down Trend", f"{prob_down:.1%}", 
              delta=f"+{prob_down - 0.33:+.1%}" if prob_down > 0.33 else None)

# Probability gauge
fig_gauge = go.Figure(go.Indicator(
    mode = "gauge+number+delta",
    value = prob_up * 100,
    domain = {'x': [0, 1], 'y': [0, 1]},
    title = {'text': "Probability of Up Move Tomorrow"},
    delta = {'reference': 33},
    gauge = {
        'axis': {'range': [None, 100]},
        'bar': {'color': "green"},
        'steps': [
            {'range': [0, 33], 'color': "red"},
            {'range': [33, 66], 'color': "yellow"},
            {'range': [66, 100], 'color': "lightgreen"}
        ],
        'threshold': {
            'line': {'color': "black", 'width': 4},
            'thickness': 0.75,
            'value': 66
        }
    }
))
fig_gauge.update_layout(height=400)
st.plotly_chart(fig_gauge, use_container_width=True)

# --- Signal Recommendation ---
st.subheader("Recommended Action")
if prob_up > 0.66:
    st.success("🟢 **STRONG BUY** – High probability of upward move")
elif prob_up > 0.5:
    st.success("🟡 **BUY** – Moderate upward bias")
elif prob_down > 0.66:
    st.error("🔴 **SELL / EXIT** – High probability of decline")
elif prob_down > 0.5:
    st.warning("🟠 **CAUTION** – Downward bias")
else:
    st.info("⚪ **HOLD** – Sideways expected")

# --- Backtest: Buy on High Up Probability ---
st.subheader("Backtest: Buy When Up Probability > 66%")
df_back = df_ml.copy()
df_back["signal"] = 0
df_back.loc[df_back["prob_up"] > 0.66, "signal"] = 1
df_back.loc[df_back["prob_down"] > 0.66, "signal"] = -1  # Optional short

results = simple_backtest(df_back, signal_col="signal", price_col="close", initial_capital=100000)
display_backtest_results(results)

# --- Historical Probability Chart ---
st.subheader("Historical Trend Probabilities")
fig_prob = go.Figure()
fig_prob.add_trace(go.Scatter(x=df_ml["date"], y=df_ml["prob_up"]*100, name="Up Probability", fill='tozeroy', fillcolor="rgba(0,255,0,0.2)"))
fig_prob.add_trace(go.Scatter(x=df_ml["date"], y=df_ml["prob_down"]*100, name="Down Probability", fill='tozeroy', fillcolor="rgba(255,0,0,0.2)"))
fig_prob.add_trace(go.Scatter(x=df_ml["date"], y=df_ml["prob_sideways"]*100, name="Sideways", line=dict(dash="dot")))

fig_prob.add_hline(y=66, line_dash="dash", line_color="green", annotation_text="Strong Buy Threshold")
fig_prob.add_hline(y=33, line_dash="dash", line_color="red")

fig_prob.update_layout(title="Trend Direction Probabilities Over Time", height=500)
st.plotly_chart(fig_prob, use_container_width=True)

st.caption("Model trained on technical indicators to predict tomorrow's trend direction. Long-only backtest shown.")