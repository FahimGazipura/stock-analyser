# pages/4_ML_RandomForest.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from utils.data_fetcher import query_daily_data, get_all_tickers
from utils.features import add_technical_features
from utils.backtest import simple_backtest, display_backtest_results

st.set_page_config(page_title="ML Random Forest", layout="wide")
st.title("🤖 ML Strategy (Random Forest)")
st.markdown("Random Forest model predicts next-day price direction. Buy on high confidence, hold or exit on low.")

# Get tickers
tickers = get_all_tickers()
if not tickers:
    st.info("No tickers found. Add them in Stock Manager.")
    st.stop()

# --- Parameters ---
col1, col2 = st.columns(2)
with col1:
    ticker = st.selectbox("Select Ticker", sorted(tickers), key="rf_ticker")
with col2:
    lookback_years = st.slider("Training Data (Years)", 1, 10, 5, key="rf_years")
    prob_threshold = st.slider("Buy Probability Threshold", 0.5, 0.9, 0.7, step=0.05, key="rf_threshold")

# Fetch data
end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
start_date = (pd.Timestamp.today() - pd.DateOffset(years=lookback_years)).strftime("%Y-%m-%d")

df = query_daily_data(ticker, f"{start_date}T00:00:00", f"{end_date}T23:59:59")
if df.empty or len(df) < 200:
    st.warning("Not enough data for ML training.")
    st.stop()

df["date"] = pd.to_datetime(df["date"])

# Add features
df_feat = add_technical_features(df)

# Target: Next day up = 1, down/flat = 0
df_feat["target"] = (df_feat["close"].shift(-1) > df_feat["close"]).astype(int)

# Drop rows with NaN (from indicators)
df_ml = df_feat.dropna().reset_index(drop=True)

if len(df_ml) < 100:
    st.warning("Not enough clean data after feature engineering.")
    st.stop()

# Features for model
feature_cols = ["ret_1", "ret_5", "ema_20", "ema_50", "ema_200", "rsi", "adx", "vol_ratio"]

X = df_ml[feature_cols]
y = df_ml["target"]

# Train-test split
split_idx = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# Train Random Forest
with st.spinner("Training Random Forest model..."):
    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

# Predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
train_prob = model.predict_proba(X_train)[:, 1]
test_prob = model.predict_proba(X_test)[:, 1]

df_ml.loc[:split_idx-1, "ml_prob"] = train_prob
df_ml.loc[split_idx:, "ml_prob"] = test_prob

# Model Performance
st.subheader("Model Performance")
acc = accuracy_score(y_test, test_pred)
report = classification_report(y_test, test_pred, output_dict=True)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Overall Accuracy", f"{acc:.1%}")
col2.metric("Precision (Up)", f"{report['1']['precision']:.1%}")
col3.metric("Recall (Up)", f"{report['1']['recall']:.1%}")
col4.metric("Up Moves Detected", f"{report['1']['support']}/{len(y_test)}")

# Feature Importance
st.subheader("Feature Importance")
importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
st.bar_chart(importance)

# Generate Signals for Backtest
df_ml["signal"] = 0
df_ml.loc[df_ml["ml_prob"] > prob_threshold, "signal"] = 1   # BUY
df_ml.loc[df_ml["ml_prob"] < (1 - prob_threshold), "signal"] = -1  # Optional: short, but we're long-only

# Run Backtest (Long Only)
results = simple_backtest(
    df_ml,
    signal_col="signal",
    price_col="close",
    initial_capital=100000
)

display_backtest_results(results)

# --- Chart with Buy Signals ---
st.subheader("Price Chart with ML Buy Signals")
fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df_ml["date"],
    open=df_ml["open"],
    high=df_ml["high"],
    low=df_ml["low"],
    close=df_ml["close"],
    name="Price"
))

# Buy markers
buys = df_ml[df_ml["signal"] == 1]
fig.add_trace(go.Scatter(
    x=buys["date"],
    y=buys["low"] * 0.995,
    mode="markers",
    marker=dict(symbol="triangle-up", size=14, color="lime"),
    name="BUY Signal"
))

# Probability area
fig.add_trace(go.Scatter(
    x=df_ml["date"],
    y=df_ml["ml_prob"] * df_ml["close"].max(),
    fill="tozeroy",
    fillcolor="rgba(0,255,0,0.1)",
    line=dict(color="rgba(0,255,0,0)"),
    name="Up Probability"
))

fig.update_layout(
    title=f"{ticker} – Random Forest Buy Signals (Threshold: {prob_threshold})",
    height=600,
    yaxis_title="Price",
    xaxis_rangeslider_visible=False
)

st.plotly_chart(fig, use_container_width=True)

st.caption("Strategy: Buy when model predicts high chance of up move. Long only. Adjust threshold for more/fewer trades.")