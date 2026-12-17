import numpy as np
import pandas as pd
import scipy.stats as stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(page_title="Monte Carlo Simulator", layout="wide")

st.title("Monte Carlo Simulation for a Cafe to Decide How Many Croissants to Sell")
st.caption("The following dashboard presents the classic news-vendor problem in which a vendor must decide how many units to order when demand is stochastic. in addition, an extension to the problem is provided if the cafe offers a reduced price on croissants after several days when it is less fresh. The dashboard allows users to explore the impact to the simulation results if parameters change.")

## side paramter sliders
st.sidebar.header("ADJUSTABLE MODEL PARAMETERS")
st.sidebar.header("Croissant Demand Distribution")
st.sidebar.caption("Assumed Normal Demand")
MU = st.sidebar.number_input("Mean Weekly Demand (μ)", min_value=0.0, value=50.0, step=1.0)
SIGMA = st.sidebar.number_input("Weekly Demand Std Dev (σ)", min_value=0.1, value=4.0, step=0.5)
SEED=123

st.sidebar.header("Croissant Price & Cost")
p = st.sidebar.number_input("Selling Price per Croissant, p [$]", min_value=0.01, value=6.00, step=0.25, format="%.2f")
c = st.sidebar.number_input("Purchase/Production Cost per Croissant, c [$]", min_value=0.0, value=3.00, step=0.25, format="%.2f")
s = st.sidebar.number_input("Crossaint Salvage Value per unit after week, s, [$]", min_value=0.0, value=0.50, step=0.25, format="%.2f")

st.sidebar.header("Additional Parameter if Offering Clearance Price")
full_price_days = st.sidebar.slider("No. of Full-Price Days (max 7)", min_value=1, max_value=7, value=5)
clearance_days = 7 - full_price_days
st.sidebar.caption(f"Clearance window: {clearance_days} day(s) out of 7.")
clearance_price_frac = st.sidebar.slider(
    "Clearance Price Received (as % of full price)",
    min_value=0, max_value=100, value=50, step=5,
    help="E.g. 50% means customers pay half price during the clearance window.",
) / 100.0

st.sidebar.header("Simulation Settings")
Q_view = st.sidebar.number_input(
    "Order Quantity to Inspect (Q)", min_value=0, max_value=500, value=50, step=1,
    help="Order quantity used for the single-point metrics shown below each chart.",
)
n_sim = st.sidebar.number_input("Number of Simulation Replications (n)", min_value=100, max_value=200000, value=5000, step=500)
Q_max = st.sidebar.number_input("Max Order Quantity for Sweep Chart", min_value=10, max_value=1000, value=100, step=10)

## generating random numbers for demand
rng = np.random.default_rng(int(SEED))
samples = rng.normal(MU, SIGMA, int(n_sim))
Q_values = np.arange(0, int(Q_max) + 1)

## decompose normal demand into two periods for the cafe-croissant extension
full_frac = full_price_days/7
clearance_frac = clearance_days/7
samples1 = samples * full_frac   
samples2 = samples * clearance_frac  

## functions for calculating profit for classic and extension models based on input params
def profit_classic(Q, D, p, c, s):
    pi = p * np.minimum(Q, D) + s * np.maximum(Q - D, 0) - c * Q
    return pi


def profit_extension(Q, D1, D2, p, c, s, r):
    pi = (p * np.minimum(Q, D1) + r * p * np.minimum(np.maximum(Q - D1, 0), D2) - c * Q + s * np.maximum(Q - D1 - D2, 0))
    return pi


def grid_search(Q_values, profit_fn, *args):
    expected = np.zeros(len(Q_values))
    sigma = np.zeros(len(Q_values))
    stockout = np.zeros(len(Q_values))
    loss = np.zeros(len(Q_values))
    for i, Qi in enumerate(Q_values):
        pi = profit_fn(Qi, *args)
        expected[i] = pi.mean()
        sigma[i] = pi.std()
        loss[i] = np.mean(pi < 0)
    return expected, sigma, stockout, loss


## running simulations for classic problem
exp_classic, sig_classic, stockout_classic, loss_classic = grid_search(Q_values, profit_classic, samples, p, c, s)
stockout_classic = np.array([np.mean(samples > Qi) for Qi in Q_values])
Q_star_classic = int(Q_values[np.argmax(exp_classic)])

## running simulations for problem extension (clearance pricing)
exp_ext, sig_ext, stockout_ext, loss_ext = grid_search(Q_values, profit_extension, samples1, samples2, p, c, s, clearance_price_frac)
stockout_ext = np.array([np.mean(samples1 + samples2 > Qi) for Qi in Q_values])
Q_star_ext = int(Q_values[np.argmax(exp_ext)])

## analytical solution for classic problem to find Q optimal
critical_ratio = (p - c) / (p - s) if p != s else np.nan
exact_Q_star = round(stats.norm.ppf(critical_ratio, MU, SIGMA)) if 0 < critical_ratio < 1 else None

## note gemini ai code below was suused ed to help correct conflicting plot annotation
def add_staggered_annotations(fig, points, y_axis="y"):
    if not points:
        return
    x_range = max(p[0] for p in points) - min(p[0] for p in points) or 1
    sorted_points = sorted(points, key=lambda t: t[1])
    placed = []
    for x, y, text, color in sorted_points:
        row = 0
        for px in placed:
            if abs(x - px) / x_range < 0.08:
                row += 1
        placed.append(x)
        fig.add_annotation(
            x=x, y=y, text=text, showarrow=True, arrowhead=2,
            font=dict(color=color, size=11), yshift=20 + row * 22,
            yref=y_axis,
        )


def build_figure(Q_values, expected, sigma, stockout, loss, Q_star, title):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=Q_values, y=expected, name="Expected Profit ($)", line=dict(color="blue", width=2.5)), secondary_y=False)
    fig.add_trace(go.Scatter(x=Q_values, y=sigma, name="Profit Std Dev ($)", line=dict(color="orange", width=2, dash="dashdot")), secondary_y=False)
    fig.add_trace(go.Scatter(x=Q_values, y=stockout * 100, name="Stockout Probability (%)", line=dict(color="purple", width=2, dash="dot")), secondary_y=True)
    fig.add_trace(go.Scatter(x=Q_values, y=loss * 100, name="Loss Probability (%)", line=dict(color="crimson", width=2, dash="dash")), secondary_y=True)
    fig.add_vline(x=Q_star, line=dict(color="red", dash="dot", width=1.5))
    fig.add_annotation(x=Q_star, y=1.05, yref="paper", showarrow=False, text=f"Q*={Q_star}", font=dict(color="red", size=12))
    fig.update_layout(
        title=dict(text=title, y=0.97),
        legend=dict(orientation="h", yanchor="bottom", y=1.10, xanchor="center", x=0.5),
        margin=dict(t=130),
        height=460,
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Order Quantity (Q)")
    fig.update_yaxes(title_text="Financial Metrics ($)", secondary_y=False)
    fig.update_yaxes(title_text="Probability (%)", secondary_y=True, range=[0, 100])
    return fig


def build_histogram_figure(demand, title, xaxis_title="Demand"):
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=demand, nbinsx=30, marker_color="lightpink", marker_line=dict(color="white", width=1)))
    fig.add_annotation(
        x=0.02, y=0.95, xref="paper", yref="paper", showarrow=False, align="left",
        text=f"Mean: {demand.mean():.1f}<br>Std Dev: {demand.std():.1f}",
        bordercolor="black", borderwidth=1, bgcolor="white",
    )
    fig.update_layout(title=title, xaxis_title=xaxis_title, yaxis_title="Counts", height=350, margin=dict(t=60))
    return fig


## tabs
tab1, tab2, tab3 = st.tabs(["Demand Distribution", "Classic Problem Model", "Price Change Extension"])

with tab1:
    st.subheader("Simulated Weekly Demand and Decomposition")
    st.write(f"Overall weekly demand is assumed Normal(μ, σ). For the cafe-croissant extension, demand is pro-rated assuming each day has equal demand. The full-price window covers {full_price_days} of 7 days.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(build_histogram_figure(samples, "Overall Demand", "d_i"), use_container_width=True)
    with col2:
        st.plotly_chart(build_histogram_figure(samples1, f"Days 1-{full_price_days} Demand", "d_i,1"), use_container_width=True)
    with col3:
        if full_price_days <7:
            st.plotly_chart(build_histogram_figure(samples2, f"Days {full_price_days+1}-7 Demand", "d_i,2"), use_container_width=True)
        else: 
            pass

with tab2:
    st.subheader("Classic Problem Model")
    st.write("Profit is calculated as:$\\pi(Q,d) = p\\cdot\\min(Q,d) + s\\cdot\\max(Q-d,0) - c\\cdot Q$")
    fig_classic = build_figure(Q_values, exp_classic, sig_classic, stockout_classic, loss_classic, Q_star_classic, "Model Results vs Q (Classic Problem)")
    st.plotly_chart(fig_classic, use_container_width=True)
    st.divider()
    st.write(f"**Metrics at a chosen Q = {Q_view}:**")
    pi_view = profit_classic(Q_view, samples, p, c, s)
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Expected Profit", f"${pi_view.mean():.2f}")
    v2.metric("Profit Std Dev", f"${pi_view.std():.2f}")
    v3.metric("Stockout Probability", f"{np.mean(samples > Q_view)*100:.1f}%")
    v4.metric("Loss Probability", f"{np.mean(pi_view < 0)*100:.1f}%")

with tab3:
    st.subheader("Cafe-Croissant Extension (Clearance Pricing)")
    st.write("ExpectedProfit is calculated as:$E[\\pi] = p\\cdot\\min(Q,d_{i,1}) + r\\cdot p\\cdot\\min(\\max(Q-d_{i,1},0),d_{i,2}) - c\\cdot Q + s\\cdot\\max(Q-d_{i,1}-d_{i,2},0)$")
    fig_ext = build_figure(Q_values, exp_ext, sig_ext, stockout_ext, loss_ext, Q_star_ext, "Model Results vs Q (Cafe-Croissant Problem Extension)")
    st.plotly_chart(fig_ext, use_container_width=True)

    st.divider()
    st.write(f"**Metrics at a chosen Q = {Q_view}:**")
    pi_ext_view = profit_extension(Q_view, samples1, samples2, p, c, s, clearance_price_frac)
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Expected Profit", f"${pi_ext_view.mean():.2f}")
    v2.metric("Profit Std Dev", f"${pi_ext_view.std():.2f}")
    v3.metric("Stockout Probability", f"{np.mean(samples1+samples2 > Q_view)*100:.1f}%")
    v4.metric("Loss Probability", f"{np.mean(pi_ext_view < 0)*100:.1f}%")

with st.expander("Download simulated results as CSV"):
    demand_df = pd.DataFrame({"demand_overall": samples, "demand_full_price": samples1, "demand_clearance": samples2})
    results_df = pd.DataFrame(
        {
            "Q": Q_values,
            "expected_profit_classic": exp_classic,
            "profit_std_classic": sig_classic,
            "stockout_prob_classic": stockout_classic,
            "loss_prob_classic": loss_classic,
            "expected_profit_extension": exp_ext,
            "profit_std_extension": sig_ext,
            "stockout_prob_extension": stockout_ext,
            "loss_prob_extension": loss_ext,
        }
    )
    st.download_button("Download  Results (CSV)", results_df.to_csv(index=False), file_name="simulation_results.csv")

st.caption("References: Durbin, H. 'Monte Carlo Simulation for a Cafe to Decide How Many Croissants to Sell', Georgia Institute of Technology")