# app.py
import streamlit as st
from utils.config import APP_TITLE, APP_ICON, SIDEBAR_TITLE, SIDEBAR_INFO

# Set page config (must be first Streamlit command)
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better look
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        text-align: center;
        color: #1e3d59;
        margin-bottom: 1rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar branding
with st.sidebar:
    st.title(SIDEBAR_TITLE)
    st.markdown(SIDEBAR_INFO)
    st.markdown("---")
    st.markdown("### 📊 Pages")
    st.info("Navigate using the menu above ↑")

# Main header
st.markdown(f"<h1 class='main-header'>{APP_TITLE}</h1>", unsafe_allow_html=True)
st.markdown("### Advanced Stock Analysis Dashboard with ML, Intraday & Swing Tools")

st.markdown("""
Welcome to your personal trading powerhouse!

**Features:**
- Real-time & historical data (yfinance)
- ML-powered predictions (Grok Analyse)
- Live intraday monitoring with buy/sell signals
- Backtesting engine
- Multi-page professional interface

**Select a page from the sidebar to begin.**
""")

st.markdown("---")
st.caption("Built by Fahim | Data from Yahoo Finance | Not financial advice")