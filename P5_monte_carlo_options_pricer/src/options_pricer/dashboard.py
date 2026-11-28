"""Interactive, model-driven Dash dashboard for the options research project.

All figures are Plotly objects generated from the pricing/simulation models.
No static PNG charts are used in this dashboard.
"""
from __future__ import annotations

import argparse
import math
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State

from .models import OptionContract
from .black_scholes import black_scholes_price
from .monte_carlo import monte_carlo_price
from .validation import validate
from .asian import asian_arithmetic_mc
from .hedging import simulate_delta_hedge


COLORS = {
    "blue": "#2563eb",
    "orange": "#ea580c",
    "green": "#059669",
    "red": "#dc2626",
    "slate": "#64748b",
    "light": "#dbeafe",
}


def _layout(fig, title):
    fig.update_layout(
        title=dict(
            text=title,
            x=0.02,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(family="Arial, sans-serif", size=16, color="#0f172a"),
            pad=dict(b=8),
        ),
        template="plotly_white",
        # Reserve a dedicated header band so the title and horizontal legend
        # never compete for the same pixels in compact dashboard columns.
        margin=dict(l=60, r=30, t=112, b=58),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.035,
            x=0.0,
            xanchor="left",
            font=dict(size=10),
            bgcolor="rgba(255,255,255,0.85)",
        ),
        font=dict(family="Arial, sans-serif", size=12, color="#334155"),
        autosize=True,
    )
    return fig


def build_dashboard_figures(spot, strike, rate, volatility, maturity,
                            paths, fixings, hedge_paths, seed):
    """Run the actual numerical models and return six interactive Plotly figures."""
    contract = OptionContract(
        spot=float(spot), strike=float(strike), rate=float(rate),
        volatility=float(volatility), maturity=float(maturity),
        option_type="call",
    )
    analytic = black_scholes_price(contract)

    # 1) Convergence and confidence intervals at increasing path counts.
    max_paths = max(2_000, int(paths))
    sizes = np.unique(np.maximum(2, (np.geomspace(
        min(1_000, max_paths), max_paths, 22
    ).astype(int) // 2) * 2))
    estimates, lower, upper, errors = [], [], [], []
    for n in sizes:
        result = monte_carlo_price(
            contract, paths=int(n), seed=int(seed), antithetic=True
        )
        estimates.append(result.price)
        lower.append(result.ci_lower)
        upper.append(result.ci_upper)
        errors.append(result.standard_error)

    final_mc = monte_carlo_price(
        contract, paths=max_paths, seed=int(seed), antithetic=True
    )
    report = validate(analytic, final_mc)

    fig_convergence = go.Figure()
    fig_convergence.add_trace(go.Scatter(
        x=sizes, y=upper, mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip"
    ))
    fig_convergence.add_trace(go.Scatter(
        x=sizes, y=lower, mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(37,99,235,0.16)",
        name="95% Monte Carlo interval"
    ))
    fig_convergence.add_trace(go.Scatter(
        x=sizes, y=estimates, mode="lines+markers",
        line=dict(color=COLORS["blue"], width=2),
        marker=dict(size=5), name="Monte Carlo estimate"
    ))
    fig_convergence.add_hline(
        y=analytic, line_dash="dash", line_color=COLORS["orange"],
        annotation_text=f"Black–Scholes = {analytic:.5f}"
    )
    fig_convergence.update_xaxes(type="log", title="Simulated paths")
    fig_convergence.update_yaxes(title="Option price")
    _layout(fig_convergence, "Monte Carlo estimate converges to Black–Scholes")

    # 2) Measured standard error vs theoretical 1/sqrt(N) scaling.
    fig_error = go.Figure()
    fig_error.add_trace(go.Scatter(
        x=sizes, y=errors, mode="lines+markers",
        name="Measured standard error",
        line=dict(color=COLORS["blue"], width=2)
    ))
    reference = errors[-1] * np.sqrt(sizes[-1] / sizes)
    fig_error.add_trace(go.Scatter(
        x=sizes, y=reference, mode="lines",
        name="1/√N reference", line=dict(color=COLORS["slate"], dash="dot")
    ))
    fig_error.update_xaxes(type="log", title="Simulated paths")
    fig_error.update_yaxes(type="log", title="Standard error")
    _layout(fig_error, "Monte Carlo sampling error")

    # 3) 40-case validation heatmap.
    ratios = [0.8, 0.9, 1.0, 1.1, 1.2]
    maturities = [0.25, 0.5, 1.0, 2.0]
    z_matrix, row_labels = [], []
    for opt in ("call", "put"):
        for ratio in ratios:
            row_labels.append(f"{opt} · K/S={ratio:.1f}")
            row = []
            for j, tenor in enumerate(maturities):
                c = OptionContract(
                    float(spot), float(spot)*ratio, float(rate),
                    float(volatility), tenor, option_type=opt
                )
                bs = black_scholes_price(c)
                n_case = max(2_000, min(max_paths, 30_000))
                n_case -= n_case % 2
                mc = monte_carlo_price(c, n_case, int(seed)+j+int(ratio*100), antithetic=True)
                row.append(validate(bs, mc).z_score)
            z_matrix.append(row)
    fig_heat = go.Figure(data=go.Heatmap(
        z=z_matrix, x=["0.25y", "0.5y", "1y", "2y"], y=row_labels,
        zmin=-3, zmax=3, zmid=0, colorscale="RdBu_r",
        colorbar=dict(title="z-score"),
        text=[[f"{v:+.2f}" for v in row] for row in z_matrix],
        texttemplate="%{text}", hovertemplate="%{y}<br>Maturity: %{x}<br>z: %{z:.3f}<extra></extra>"
    ))
    _layout(fig_heat, "Analytical vs simulation agreement across 40 cases")
    fig_heat.update_layout(height=480)

    # 4) Terminal price distribution with mean, median and strike.
    rng = np.random.default_rng(int(seed))
    sample_n = min(max_paths, 250_000)
    z = rng.standard_normal(sample_n)
    terminal = float(spot) * np.exp(
        (float(rate)-0.5*float(volatility)**2)*float(maturity)
        + float(volatility)*math.sqrt(float(maturity))*z
    )
    fig_terminal = go.Figure()
    fig_terminal.add_trace(go.Histogram(
        x=terminal, nbinsx=75, name="Terminal stock prices",
        marker_color=COLORS["green"], opacity=0.78
    ))
    fig_terminal.add_vline(x=float(strike), line_dash="dash",
                           line_color=COLORS["orange"],
                           annotation_text="Strike")
    fig_terminal.add_vline(x=float(np.mean(terminal)), line_dash="dot",
                           line_color=COLORS["blue"], annotation_text="Mean")
    fig_terminal.add_vline(x=float(np.median(terminal)), line_dash="dash",
                           line_color=COLORS["slate"], annotation_text="Median")
    fig_terminal.update_layout(barmode="overlay")
    fig_terminal.update_xaxes(title="Stock price at expiry")
    fig_terminal.update_yaxes(title="Simulated observations")
    _layout(fig_terminal, "Risk-neutral terminal stock-price distribution")

    # 5) Arithmetic Asian option with geometric control variate.
    asian_contract = contract
    asian = asian_arithmetic_mc(
        asian_contract, paths=min(max_paths, 100_000),
        fixings=int(fixings), seed=int(seed)+11
    )
    fig_asian = go.Figure()
    labels = ["Geometric average\n(simulated)", "Arithmetic average\n(plain MC)",
              "Arithmetic average\n(control variate)"]
    values = [asian.geometric_sim_price, asian.arithmetic_plain_price,
              asian.arithmetic_price]
    ses = [asian.geometric_sim_se, asian.arithmetic_plain_se, asian.standard_error]
    fig_asian.add_trace(go.Bar(
        x=labels, y=values, marker_color=[COLORS["slate"], COLORS["orange"], COLORS["green"]],
        error_y=dict(type="data", array=[1.96*v for v in ses], visible=True),
        name="Estimate", hovertemplate="%{x}<br>Price: %{y:.5f}<extra></extra>"
    ))
    fig_asian.add_hline(y=asian.geometric_control_price, line_dash="dash",
                        line_color=COLORS["blue"],
                        annotation_text=f"Exact geometric control = {asian.geometric_control_price:.4f}")
    fig_asian.update_yaxes(title="Asian option price")
    _layout(fig_asian, f"Asian option pricing · {fixings} fixing dates")

    # 6) Discrete delta hedge: risk vs rebalance frequency and P&L distributions.
    frequencies = [4, 13, 52, 252]
    hedge_stats, pnl_by_frequency = [], {}
    hedge_n = min(int(hedge_paths), 20_000)
    for freq in frequencies:
        h = simulate_delta_hedge(
            contract, paths=hedge_n, rebalances=freq,
            seed=int(seed)+21, transaction_cost_bps=0
        )
        hc = simulate_delta_hedge(
            contract, paths=hedge_n, rebalances=freq,
            seed=int(seed)+21, transaction_cost_bps=10
        )
        hedge_stats.append((freq, h.pnl_std, h.mean_pnl, hc.mean_pnl, hc.pnl_std))
        pnl_by_frequency[freq] = hc.pnl

    fig_hedge = make_subplots(specs=[[{"secondary_y": True}]])
    fig_hedge.add_trace(go.Scatter(
        x=[x[0] for x in hedge_stats], y=[x[1] for x in hedge_stats],
        mode="lines+markers", name="Hedged P&L standard deviation",
        line=dict(color=COLORS["blue"], width=3)
    ), secondary_y=False)
    fig_hedge.add_trace(go.Scatter(
        x=[x[0] for x in hedge_stats], y=[x[3] for x in hedge_stats],
        mode="lines+markers", name="Mean P&L with 10 bps costs",
        line=dict(color=COLORS["orange"], width=2)
    ), secondary_y=True)
    fig_hedge.update_xaxes(type="log", title="Rebalances over option life",
                           tickvals=frequencies, ticktext=[str(x) for x in frequencies])
    fig_hedge.update_yaxes(title="P&L standard deviation", secondary_y=False)
    fig_hedge.update_yaxes(title="Mean P&L after costs", secondary_y=True)
    _layout(fig_hedge, "Delta-hedging risk and transaction-cost drag")

    fig_pnl = go.Figure()
    for freq, color in [(4, COLORS["orange"]), (252, COLORS["blue"])]:
        fig_pnl.add_trace(go.Histogram(
            x=pnl_by_frequency[freq], nbinsx=70, opacity=0.55,
            name=f"{freq} rebalances · std {np.std(pnl_by_frequency[freq], ddof=1):.3f}",
            marker_color=color
        ))
    fig_pnl.update_layout(barmode="overlay")
    fig_pnl.update_xaxes(title="Terminal hedging P&L")
    fig_pnl.update_yaxes(title="Paths")
    _layout(fig_pnl, "Hedging P&L distributions (10 bps per trade)")

    summary = (
        f"Black–Scholes: {analytic:.6f} | Monte Carlo: {final_mc.price:.6f} "
        f"± {1.96*final_mc.standard_error:.6f} (95% CI) | "
        f"z-score: {report.z_score:+.3f} | "
        f"Asian CV: {asian.arithmetic_price:.6f} ± {1.96*asian.standard_error:.6f}"
    )
    return fig_convergence, fig_error, fig_heat, fig_terminal, fig_asian, fig_hedge, fig_pnl, summary


def create_app():
    app = Dash(__name__)
    app.title = "Quant Options Research Lab"

    input_style = {
        "width": "100%", "height": "44px", "minHeight": "44px",
        "padding": "8px 12px", "border": "1px solid #cbd5e1",
        "borderRadius": "7px", "boxSizing": "border-box",
        "fontSize": "15px", "lineHeight": "24px", "color": "#0f172a",
        "backgroundColor": "#ffffff", "display": "block",
        "WebkitAppearance": "none", "appearance": "textfield",
        "overflow": "visible"
    }
    field = lambda label, component: html.Div([
        html.Label(label, style={
            "fontWeight": "600", "fontSize": "13px",
            "lineHeight": "18px", "display": "block", "marginBottom": "6px",
            "color": "#0f172a"
        }),
        component
    ], style={
        "minWidth": "160px", "flex": "1 1 160px",
        "boxSizing": "border-box", "minHeight": "68px"
    })

    app.layout = html.Div([
        html.Div([
            html.H1("Quantitative Options Research Lab",
                    style={"marginBottom": "4px", "fontSize": "28px"}),
            html.Div("Model-driven interactive simulation · Black–Scholes · Monte Carlo · Asian options · Delta hedging",
                     style={"color": "#64748b"})
        ], style={"marginBottom": "20px"}),
        html.Div([
            field("Spot price", dcc.Input(id="spot", className="model-number-input", type="number", value=100, min=0.01, style=input_style)),
            field("Strike", dcc.Input(id="strike", className="model-number-input", type="number", value=100, min=0.01, style=input_style)),
            field("Risk-free rate", dcc.Input(id="rate", className="model-number-input", type="number", value=0.05, step=0.005, style=input_style)),
            field("Volatility", dcc.Input(id="vol", className="model-number-input", type="number", value=0.20, min=0, step=0.01, style=input_style)),
            field("Maturity (years)", dcc.Input(id="maturity", className="model-number-input", type="number", value=1, min=0.01, step=0.25, style=input_style)),
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "marginBottom": "12px"}),
        html.Div([
            field("European MC paths", dcc.Dropdown(id="paths", value=100000, clearable=False,
                options=[{"label": f"{n:,}", "value": n} for n in [10000, 25000, 50000, 100000, 250000, 500000, 1000000]])),
            field("Asian fixings", dcc.Dropdown(id="fixings", value=52, clearable=False,
                options=[{"label": str(n), "value": n} for n in [12, 26, 52, 104, 252]])),
            field("Hedge paths", dcc.Dropdown(id="hedge_paths", value=3000, clearable=False,
                options=[{"label": f"{n:,}", "value": n} for n in [1000, 3000, 5000, 10000, 20000]])),
            field("Random seed", dcc.Input(id="seed", className="model-number-input", type="number", value=42, step=1, style=input_style)),
            html.Button("Run model", id="run", n_clicks=0,
                style={"padding": "10px 22px", "background": "#1d4ed8", "color": "white",
                       "border": "0", "borderRadius": "7px", "fontWeight": "700",
                       "cursor": "pointer", "alignSelf": "end"})
        ], style={"display": "flex", "gap": "12px", "flexWrap": "wrap", "alignItems": "end"}),
        html.Div(id="summary", style={
            "margin": "18px 0", "padding": "14px", "background": "#eff6ff",
            "borderRadius": "8px", "fontWeight": "600", "color": "#1e3a8a"
        }),
        html.Div([
            dcc.Graph(id="convergence", config={"displaylogo": False}),
            dcc.Graph(id="error", config={"displaylogo": False}),
            dcc.Graph(id="heatmap", config={"displaylogo": False}),
            dcc.Graph(id="terminal", config={"displaylogo": False}),
            dcc.Graph(id="asian", config={"displaylogo": False}),
            dcc.Graph(id="hedge", config={"displaylogo": False}),
            dcc.Graph(id="pnl", config={"displaylogo": False}),
        ], style={
            "display": "grid",
            "gridTemplateColumns": "repeat(auto-fit, minmax(min(100%, 520px), 1fr))",
            "gap": "18px",
            "alignItems": "start",
            "minWidth": "0",
        }),
        html.Footer("Educational model assumptions only. Monte Carlo confidence intervals quantify sampling error, not model risk.",
                    style={"color": "#64748b", "fontSize": "12px", "padding": "18px 0"})
    ], style={"maxWidth": "1600px", "margin": "0 auto", "padding": "24px",
              "fontFamily": "Arial, sans-serif", "background": "#f8fafc"})

    @app.callback(
        Output("convergence", "figure"), Output("error", "figure"),
        Output("heatmap", "figure"), Output("terminal", "figure"),
        Output("asian", "figure"), Output("hedge", "figure"),
        Output("pnl", "figure"), Output("summary", "children"),
        Input("run", "n_clicks"),
        State("spot", "value"), State("strike", "value"), State("rate", "value"),
        State("vol", "value"), State("maturity", "value"), State("paths", "value"),
        State("fixings", "value"), State("hedge_paths", "value"), State("seed", "value")
    )
    def update(_clicks, spot, strike, rate, vol, maturity, paths, fixings, hedge_paths, seed):
        values = [spot, strike, rate, vol, maturity, paths, fixings, hedge_paths, seed]
        if any(v is None for v in values):
            raise ValueError("All model inputs must have values.")
        return build_dashboard_figures(*values)

    return app


def main():
    parser = argparse.ArgumentParser(description="Launch the interactive options research dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    app = create_app()
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
