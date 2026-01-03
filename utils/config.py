# utils/config.py

import os

# Database
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "stock_data.db")

# yfinance settings
YFINANCE_DAILY_PERIOD = "max"
YFINANCE_INTRADAY_PERIOD = "7d"  # Max for 1min data
YFINANCE_INTRADAY_INTERVAL = "1m"

# App settings
APP_TITLE = "Fahim's Stock Analyser"
APP_ICON = "📈"
SIDEBAR_TITLE = "🚀 Stock Analyser Pro"
SIDEBAR_INFO = "ML + Technical + Intraday Tools"

# Backtest defaults
DEFAULT_CAPITAL = 100000
RISK_PER_TRADE = 0.01  # 1%

# ML thresholds
ML_BUY_PROB_THRESHOLD = 0.65
ML_SELL_PROB_THRESHOLD = 0.35