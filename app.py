import streamlit as st
st.title("🔥 NEW APP RUNNING SUCCESSFULLY")
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import yfinance as yf

st.set_page_config(page_title="Portfolio Analyzer Pro", layout="wide")

st.title("📊 Portfolio Optimization Dashboard (Hybrid Pro)")
st.markdown("Analyze and optimize portfolios using dataset or real-time market data")

RF_RATE = 0.065
TRADING_DAYS = 252

# -------------------------------
# MODE SELECTION
# -------------------------------

st.sidebar.header("⚙️ Configuration")

mode = st.sidebar.radio(
    "Select Data Source",
    ["📂 Dataset", "🌐 Live Market"]
)

# -------------------------------
# LOAD DATA
# -------------------------------

if mode == "📂 Dataset":
    prices = pd.read_csv("cleaned_stock_prices.csv")
    prices['Date'] = pd.to_datetime(prices['Date'], dayfirst=True)
    prices.set_index('Date', inplace=True)

    selected_stocks = st.sidebar.multiselect("Select Stocks", prices.columns)

else:
    user_input = st.sidebar.text_input("Enter NSE Stocks", placeholder="RELIANCE, TCS")

    if user_input:
        selected_stocks = [s.strip().upper() + ".NS" for s in user_input.split(",")]
        data = yf.download(selected_stocks, start="2023-01-01", progress=False)

        if data.empty:
            st.error("❌ Invalid stocks")
            st.stop()

        prices = data['Close']
    else:
        selected_stocks = []

# -------------------------------
# MAIN LOGIC
# -------------------------------

if selected_stocks:

    returns = prices[selected_stocks].pct_change().dropna()

    ann_return = returns.mean() * TRADING_DAYS
    cov_matrix = returns.cov() * TRADING_DAYS

    # -------------------------------
    # WEIGHTS
    # -------------------------------

    st.sidebar.subheader("📌 Weights")

    weights = []
    for stock in selected_stocks:
        w = st.sidebar.number_input(stock, 0.0, 1.0, 1.0/len(selected_stocks), step=0.01)
        weights.append(w)

    weights = np.array(weights)

    if np.sum(weights) == 0:
        st.warning("⚠️ Assign weights")
        st.stop()

    weights = weights / np.sum(weights)

    # -------------------------------
    # FUNCTIONS
    # -------------------------------

    def portfolio_performance(w):
        ret = w @ ann_return.values
        risk = np.sqrt(w @ cov_matrix.values @ w)
        sharpe = (ret - RF_RATE) / risk
        return ret, risk, sharpe

    ret, risk, sharpe = portfolio_performance(weights)

    # -------------------------------
    # RISK CATEGORY
    # -------------------------------

    if risk < 0.15:
        risk_level = "🟢 Low Risk"
    elif risk < 0.25:
        risk_level = "🟡 Moderate Risk"
    else:
        risk_level = "🔴 High Risk"

    # -------------------------------
    # OPTIMIZATION
    # -------------------------------

    n = len(selected_stocks)
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1})
    bounds = tuple((0, 1) for _ in range(n))
    w0 = np.array([1/n]*n)

    result = minimize(
        fun=lambda w: -portfolio_performance(w)[2],
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints
    )

    opt_weights = result.x
    opt_ret, opt_risk, opt_sharpe = portfolio_performance(opt_weights)

    # -------------------------------
    # OUTPUT
    # -------------------------------

    st.subheader("📊 Your Portfolio")

    c1, c2, c3 = st.columns(3)
    c1.metric("Return", f"{ret*100:.2f}%")
    c2.metric("Risk", f"{risk*100:.2f}%")
    c3.metric("Sharpe", f"{sharpe:.2f}")

    st.write(f"### Risk Category: {risk_level}")

    st.subheader("🏆 Optimized Portfolio")

    c1, c2, c3 = st.columns(3)
    c1.metric("Return", f"{opt_ret*100:.2f}%")
    c2.metric("Risk", f"{opt_risk*100:.2f}%")
    c3.metric("Sharpe", f"{opt_sharpe:.2f}")

    # -------------------------------
    # ALLOCATION TABLE
    # -------------------------------

    opt_df = pd.DataFrame({
        "Stock": selected_stocks,
        "Optimal Weight (%)": opt_weights * 100
    }).round(2)

    st.subheader("📌 Optimal Allocation")
    st.dataframe(opt_df)

    # -------------------------------
    # DOWNLOAD BUTTON
    # -------------------------------

    csv = opt_df.to_csv(index=False).encode('utf-8')

    st.download_button(
        label="📥 Download Allocation",
        data=csv,
        file_name="optimized_portfolio.csv",
        mime="text/csv"
    )

    # -------------------------------
    # PIE CHART
    # -------------------------------

    fig, ax = plt.subplots()
    ax.pie(opt_weights, labels=selected_stocks, autopct='%1.1f%%')
    st.pyplot(fig)

    # -------------------------------
    # PRICE CHART
    # -------------------------------

    st.subheader("📈 Price Trends")
    st.line_chart(prices[selected_stocks])

    # -------------------------------
    # INSIGHT
    # -------------------------------

    st.subheader("📌 Insight")

    if sharpe < opt_sharpe:
        st.warning("⚠️ Your portfolio is not optimal. Consider rebalancing.")
    else:
        st.success("✅ Your portfolio is efficient.")

else:
    st.info("👈 Select or enter stocks to begin")