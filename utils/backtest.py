# utils/backtest.py

import pandas as pd
import numpy as np

def simple_backtest(df: pd.DataFrame, 
                    signal_col: str = "signal", 
                    price_col: str = "close", 
                    initial_capital: float = 100000,
                    position_type: str = "long_only") -> dict:
    """
    Simple backtest engine for long-only or long/short strategies.
    
    Parameters:
    - df: DataFrame with date index or 'date' column, price, and signal column
    - signal_col: Column with signals ('BUY'=1, 'SELL'=-1, 'HOLD'=0 or string)
    - price_col: Column with price to trade on
    - initial_capital: Starting capital
    - position_type: 'long_only' (buy & hold till sell/EOD) or 'long_short'
    
    Returns:
    - dict with results: final_equity, total_return, trades, equity_curve
    """
    df = df.copy()
    df = df.sort_values("date" if "date" in df.columns else df.index.name)
    df = df.reset_index(drop=True)

    cash = initial_capital
    position = 0  # shares held
    equity = []
    trades = []
    current_position = None  # 'long' or 'short' or None

    for i, row in df.iterrows():
        price = row[price_col]
        sig = row[signal_col]
        date = row["date"] if "date" in row else i

        # Record equity
        if current_position == "long":
            current_value = cash + position * price
        elif current_position == "short":
            current_value = cash + position * (2 * entry_price - price)  # placeholder if short
        else:
            current_value = cash
        equity.append({"date": date, "equity": current_value})

        # BUY logic
        if sig in [1, "BUY"] and position == 0:
            qty = int(cash // price)
            if qty > 0:
                position = qty
                cash -= qty * price
                current_position = "long"
                entry_price = price
                trades.append({
                    "date": date,
                    "action": "BUY",
                    "price": round(price, 2),
                    "qty": qty,
                    "value": round(qty * price, 2)
                })

        # SELL / EXIT logic
        elif sig in [-1, "SELL", "EXIT"] and position > 0:
            cash += position * price
            trades.append({
                "date": date,
                "action": "SELL",
                "price": round(price, 2),
                "qty": position,
                "value": round(position * price, 2)
            })
            position = 0
            current_position = None

    # Final forced exit at EOD if still in position
    if position > 0:
        final_price = df.iloc[-1][price_col]
        cash += position * final_price
        trades.append({
            "date": df.iloc[-1]["date"] if "date" in df.columns else "EOD",
            "action": "SELL (EOD)",
            "price": round(final_price, 2),
            "qty": position,
            "value": round(position * final_price, 2)
        })

    final_equity = cash
    total_return = (final_equity - initial_capital) / initial_capital * 100

    equity_df = pd.DataFrame(equity)

    return {
        "final_equity": final_equity,
        "total_return_pct": round(total_return, 2),
        "num_trades": len(trades),
        "trades": trades,
        "equity_curve": equity_df,
        "initial_capital": initial_capital
    }


def plot_equity_curve(equity_curve: pd.DataFrame, title: str = "Equity Curve"):
    """
    Helper to plot equity curve using Streamlit.
    """
    import streamlit as st
    st.subheader("Equity Curve")
    st.line_chart(equity_curve.set_index("date")["equity"])


def display_backtest_results(results: dict):
    """
    Display backtest results in Streamlit.
    """
    import streamlit as st

    col1, col2, col3 = st.columns(3)
    col1.metric("Final Capital", f"₹{results['final_equity']:,.0f}")
    col2.metric("Total Return", f"{results['total_return_pct']:+.2f}%")
    col3.metric("Number of Trades", results['num_trades'])

    plot_equity_curve(results["equity_curve"])

    st.subheader("Trade Log")
    if results["trades"]:
        trades_df = pd.DataFrame(results["trades"])
        st.dataframe(trades_df, use_container_width=True)
    else:
        st.info("No trades executed.")