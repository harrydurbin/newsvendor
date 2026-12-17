import numpy as np
import pandas as pd
import scipy.stats as stats
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Croissant Monte Carlo Simulator | Harry's",
    page_icon="🥐",
    layout="wide",
)

# --- Custom CSS to match Harry's website style ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400..900&display=swap');

    /* Main app dark radial background */
    .stApp {
        background: radial-gradient(circle at top, rgba(255, 255, 255, 0.06), rgba(17, 17, 17, 0.98)) #111111;
        color: #f4f4f4;
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    /* Headings in Orbitron */
    h1, h2, h3, .stTabs [data-baseweb="tab"] {
        font-family: 'Orbitron', sans-serif !important;
        letter-spacing: 0.04em;
    }

    h1 {
        color: #ffffff !important;
        text-shadow: 0 2px 12px rgba(0, 0, 0, 0.75);
    }

    h2, h3 {
        color: #ffd700 !important;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: rgba(12, 12, 12, 0.96);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    section[data-testid="stSidebar"] h2 {
        font-size: 0.95rem !important;
        color: #ffd700 !important;
        margin-top: 1rem;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
        padding: 1rem 1.25rem;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.25);
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    div[data-testid="stMetric"]:hover {
        border-color: rgba(255, 215, 0, 0.6);
        transform: translateY(-2px);
    }

    div[data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif;
        color: #ffd700;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.75rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }

    .stTabs [data-baseweb="tab"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 999px;
        padding: 0.5rem 1.2rem;
        color: #d3d3d3;
    }

    .stTabs [aria-selected="true"] {
        background: #ffd700 !important;
        color: #111111 !important;
        font-weight: 700;
        border-color: #ffd700 !important;
    }

    /* Primary & Download Buttons (matching .primary-btn) */
    .stDownloadButton > button, .stButton > button {
        border-radius: 999px !important;
        border: none !important;
        background: #ffd700 !important;
        color: #111111 !important;
        font-family: 'Orbitron', sans-serif !important;
        font-weight: 700 !important;
        padding: 0.65rem 1.4rem !important;
        transition: transform 0.2s ease, box-shadow 0.2s ease !important;
    }

    .stDownloadButton > button:hover, .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 28px rgba(255, 215, 0, 0.25) !important;
    }

    /* Expander container */
    div[data-testid="stExpander"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.12);
        border-radius: 18px;
    }

    /* Subtle back-to-site pill link */
    .back-link {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        color: #ffffff !important;
        text-decoration: none !important;
        padding: 0.55rem 1.1rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        font-family: 'Orbitron', sans-serif;
        font-size: 0.85rem;
        font-weight: 700;
        margin-bottom: 1rem;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
    }

    .back-link:hover {
        border-color: #ffd700;
        box-shadow: 0 0 14px rgba(255, 215, 0, 0.25);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Optional: Replace '#' with your live website URL
st.markdown('<a href="#" class="back-link">← Back to Harry\'s</a>', unsafe_allow_html=True)

st.title("Monte Carlo Simulation: Cafe Croissant Inventory")
st.caption(
    "This dashboard models the classic newsvendor problem in which a vendor decides how many units "
    "to order under stochastic demand, plus an extension where the cafe offers a reduced clearance "
    "price after several days. Adjust the parameters in the sidebar to explore the simulation results."
)

# --- Sidebar Parameter Controls ---
st.sidebar.header("ADJUSTABLE MODEL PARAMETERS")
st.sidebar.header("Croissant Demand Distribution")
st.sidebar.caption("Assumed Normal Demand")
MU = st.sidebar.number_input("Mean Weekly Demand (μ)", min_value=0.0, value=50.0, step=1.0)
SIGMA = st.sidebar.number_input("Weekly Demand Std Dev (σ)", min_value=0.1, value=4.0, step=0.5)
SEED = 123

st.sidebar.header("Croissant Price & Cost")
p = st.sidebar.number_input("Selling Price per Croissant, p [$]", min_value=0.01, value=6.00, step=0.25, format="%.2f")
c = st.sidebar.number_input("Purchase/Production Cost per Croissant, c [$]", min_value=0.0, value=3.00, step=0.25, format="%.2f")
s = st.sidebar.number_input("Croissant Salvage Value per unit after week, s [$]", min_value=0.0, value=0.50, step=0.25, format="%.2f")

st.sidebar.header("Clearance Price Parameters")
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

# --- Simulation Calculations ---
rng = np.random.default_rng(int(SEED))
samples = rng.normal(MU, SIGMA, int(n_sim))
Q_values = np.arange(0, int(Q_max) + 1)

full_frac = full_price_days / 7
clearance_frac = clearance_days / 7
samples1 = samples * full_frac
samples2 = samples * clearance_frac


def profit_classic(Q, D, p, c, s):
    return p * np.minimum(Q, D) + s * np.maximum(Q - D, 0) - c * Q


def profit_extension(Q, D1, D2, p, c, s, r):
    return (
        p * np.minimum(Q, D1)
        + r * p * np.minimum(np.maximum(Q - D1, 0), D2)
        - c * Q
        + s * np.maximum(Q - D1 - D2, 0)
    )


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


exp_classic, sig_classic, stockout_classic, loss_classic = grid_search(
    Q_values, profit_classic, samples, p, c, s
)
stockout_classic = np.array([np.mean(samples > Qi) for Qi in Q_values])
Q_star_classic = int(Q_values[np.argmax(exp_classic)])

exp_ext, sig_ext, stockout_ext, loss_ext = grid_search(
    Q_values, profit_extension, samples1, samples2, p, c, s, clearance_price_frac
)
stockout_ext = np.array([np.mean(samples1 + samples2 > Qi) for Qi in Q_values])
Q_star_ext = int(Q_values[np.argmax(exp_ext)])

critical_ratio = (p - c) / (p - s) if p != s else np.nan
exact_Q_star = round(stats.norm.ppf(critical_ratio, MU, SIGMA)) if 0 < critical_ratio < 1 else None


# --- Dark-Theme Plotly Builders ---
PLOT_FONT = dict(family="Segoe UI, sans-serif", color="#f4f4f4")
TITLE_FONT = dict(family="Orbitron, sans-serif", color="#ffffff", size=16)
GRID_COLOR = "rgba(255, 255, 255, 0.1)"


def build_figure(Q_values, expected, sigma, stockout, loss, Q_star, title):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(x=Q_values, y=expected, name="Expected Profit ($)", line=dict(color="#ffd700", width=3)),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=Q_values, y=sigma, name="Profit Std Dev ($)", line=dict(color="#00e5ff", width=2, dash="dashdot")),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(x=Q_values, y=stockout * 100, name="Stockout Probability (%)", line=dict(color="#b388ff", width=2, dash="dot")),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(x=Q_values, y=loss * 100, name="Loss Probability (%)", line=dict(color="#ff5252", width=2, dash="dash")),
        secondary_y=True,
    )
    fig.add_vline(x=Q_star, line=dict(color="#ffffff", dash="dot", width=1.5))
    fig.add_annotation(
        x=Q_star, y=1.05, yref="paper", showarrow=False,
        text=f"Q* = {Q_star}",
        font=dict(family="Orbitron, sans-serif", color="#ffd700", size=12),
    )
    fig.update_layout(
        title=dict(text=title, y=0.97, font=TITLE_FONT),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font=PLOT_FONT,
        legend=dict(orientation="h", yanchor="bottom", y=1.10, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"),
        margin=dict(t=130, l=50, r=50, b=50),
        height=460,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#1a1a1a", bordercolor="#ffd700", font=dict(color="#f4f4f4")),
    )
    fig.update_xaxes(title_text="Order Quantity (Q)", gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title_text="Financial Metrics ($)", secondary_y=False, gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(title_text="Probability (%)", secondary_y=True, range=[0, 100], showgrid=False)
    return fig


def build_histogram_figure(demand, title, xaxis_title="Demand"):
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=demand,
            nbinsx=30,
            marker_color="rgba(255, 215, 0, 0.72)",
            marker_line=dict(color="#111111", width=1),
        )
    )
    fig.add_annotation(
        x=0.03, y=0.95, xref="paper", yref="paper", showarrow=False, align="left",
        text=f"Mean: {demand.mean():.1f}<br>Std Dev: {demand.std():.1f}",
        bordercolor="#ffd700", borderwidth=1, bgcolor="rgba(17, 17, 17, 0.85)",
        font=dict(color="#f4f4f4", size=11),
    )
    fig.update_layout(
        title=dict(text=title, font=dict(family="Orbitron, sans-serif", color="#ffffff", size=14)),
        xaxis_title=xaxis_title,
        yaxis_title="Counts",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.03)",
        font=PLOT_FONT,
        height=350,
        margin=dict(t=60, l=40, r=20, b=40),
    )
    fig.update_xaxes(gridcolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR)
    return fig


# --- Tabs ---
tab1, tab2, tab3 = st.tabs(["Demand Distribution", "Classic Problem Model", "Price Change Extension"])

with tab1:
    st.subheader("Simulated Weekly Demand & Decomposition")
    st.write(
        f"Overall weekly demand is assumed Normal(μ, σ). For the cafe-croissant extension, "
        f"demand is pro-rated assuming each day has equal demand. The full-price window covers {full_price_days} of 7 days."
    )
    col1, col2, col3 = st.columns(3)
    with col1:
        st.plotly_chart(build_histogram_figure(samples, "Overall Demand", "d_i"), use_container_width=True)
    with col2:
        st.plotly_chart(build_histogram_figure(samples1, f"Days 1–{full_price_days} Demand", "d_i,1"), use_container_width=True)
    with col3:
        if full_price_days < 7:
            st.plotly_chart(build_histogram_figure(samples2, f"Days {full_price_days+1}–7 Demand", "d_i,2"), use_container_width=True)

with tab2:
    st.subheader("Classic Problem Model")
    st.latex(r"\pi(Q, d) = p \cdot \min(Q, d) + s \cdot \max(Q - d, 0) - c \cdot Q")
    fig_classic = build_figure(
        Q_values, exp_classic, sig_classic, stockout_classic, loss_classic, Q_star_classic,
        "Model Results vs Q (Classic Problem)"
    )
    st.plotly_chart(fig_classic, use_container_width=True)
    st.divider()
    st.write(f"**Metrics at Q = {Q_view}:**")
    pi_view = profit_classic(Q_view, samples, p, c, s)
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Expected Profit", f"${pi_view.mean():.2f}")
    v2.metric("Profit Std Dev", f"${pi_view.std():.2f}")
    v3.metric("Stockout Probability", f"{np.mean(samples > Q_view) * 100:.1f}%")
    v4.metric("Loss Probability", f"{np.mean(pi_view < 0) * 100:.1f}%")

with tab3:
    st.subheader("Cafe-Croissant Extension (Clearance Pricing)")
    st.latex(
        r"E[\pi] = p \cdot \min(Q, d_{i,1}) + r \cdot p \cdot \min(\max(Q - d_{i,1}, 0), d_{i,2}) "
        r"- c \cdot Q + s \cdot \max(Q - d_{i,1} - d_{i,2}, 0)"
    )
    fig_ext = build_figure(
        Q_values, exp_ext, sig_ext, stockout_ext, loss_ext, Q_star_ext,
        "Model Results vs Q (Clearance Pricing Extension)"
    )
    st.plotly_chart(fig_ext, use_container_width=True)
    st.divider()
    st.write(f"**Metrics at Q = {Q_view}:**")
    pi_ext_view = profit_extension(Q_view, samples1, samples2, p, c, s, clearance_price_frac)
    v1, v2, v3, v4 = st.columns(4)
    v1.metric("Expected Profit", f"${pi_ext_view.mean():.2f}")
    v2.metric("Profit Std Dev", f"${pi_ext_view.std():.2f}")
    v3.metric("Stockout Probability", f"{np.mean(samples1 + samples2 > Q_view) * 100:.1f}%")
    v4.metric("Loss Probability", f"{np.mean(pi_ext_view < 0) * 100:.1f}%")

with st.expander("Download simulated results as CSV"):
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
    st.download_button("Download Results (CSV)", results_df.to_csv(index=False), file_name="simulation_results.csv")

st.caption("References: Durbin, H. 'Monte Carlo Simulation for a Cafe to Decide How Many Croissants to Sell', Georgia Institute of Technology")