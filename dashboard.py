"""
dashboard.py
------------
Interactive Plotly Dash application for flight satisfaction analytics.
Run: python src/dashboard.py
Open: http://localhost:8050
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import logging

try:
    import dash
    from dash import dcc, html, Input, Output, callback
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    print("Install dash: pip install dash")

logger = logging.getLogger(__name__)

SERVICE_COLS = [
    "inflight_wifi_service", "food_and_drink", "seat_comfort",
    "inflight_entertainment", "on-board_service", "leg_room_service",
    "baggage_handling", "checkin_service", "inflight_service", "cleanliness",
    "online_boarding", "ease_of_online_booking",
]

COLORS = {
    "satisfied": "#4ecdc4",
    "dissatisfied": "#e63946",
    "neutral": "#f4a261",
    "bg": "#0f1117",
    "card": "#1a1d2e",
    "border": "#2d3250",
}


def load_data(path: str = "data/raw/train.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df["is_satisfied"] = (df["satisfaction"] == "satisfied").astype(int)
    df["delay_bucket"] = pd.cut(
        df["departure_delay_in_minutes"],
        bins=[-1, 0, 15, 45, 120, 9999],
        labels=["No Delay", "1–15 min", "16–45 min", "46–120 min", ">2 hrs"],
    )
    return df


def build_app(df: pd.DataFrame) -> "dash.Dash":
    app = dash.Dash(
        __name__,
        title="Flight Satisfaction Analytics",
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )

    classes     = sorted(df["class"].dropna().unique().tolist()) if "class" in df.columns else []
    age_min, age_max = int(df["age"].min()), int(df["age"].max())

    # ── Layout ────────────────────────────────────────────────────────────────
    app.layout = html.Div(style={"backgroundColor": COLORS["bg"], "minHeight": "100vh",
                                  "padding": "24px", "fontFamily": "Segoe UI, sans-serif"},
        children=[
            # Header
            html.H1("✈️ Flight Satisfaction Analytics Dashboard",
                    style={"color": COLORS["satisfied"], "borderBottom": f"2px solid {COLORS['satisfied']}",
                           "paddingBottom": "12px"}),

            # Filters
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr",
                             "gap": "16px", "margin": "16px 0"},
                children=[
                    html.Div([
                        html.Label("Cabin Class", style={"color": "#a0a0a0"}),
                        dcc.Checklist(
                            id="filter-class",
                            options=[{"label": f"  {c}", "value": c} for c in classes],
                            value=classes,
                            inline=True,
                            style={"color": "#e8e8e8"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Age Range", style={"color": "#a0a0a0"}),
                        dcc.RangeSlider(
                            id="filter-age", min=age_min, max=age_max,
                            value=[age_min, age_max],
                            marks={age_min: str(age_min), age_max: str(age_max)},
                            tooltip={"always_visible": False, "placement": "bottom"},
                        ),
                    ]),
                    html.Div([
                        html.Label("Customer Type", style={"color": "#a0a0a0"}),
                        dcc.Dropdown(
                            id="filter-customer",
                            options=[{"label": c, "value": c}
                                     for c in df["customer_type"].unique() if pd.notna(c)],
                            value=None, placeholder="All customers",
                            style={"backgroundColor": COLORS["card"], "color": "#333"},
                        ),
                    ]),
                ]
            ),

            # KPI Row
            html.Div(id="kpi-row", style={"display": "grid",
                                            "gridTemplateColumns": "repeat(4, 1fr)",
                                            "gap": "16px", "margin": "16px 0"}),

            # Charts row 1
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px"},
                children=[
                    dcc.Graph(id="chart-satisfaction-class"),
                    dcc.Graph(id="chart-service-radar"),
                ]),

            # Charts row 2
            html.Div(style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "16px",
                             "marginTop": "16px"},
                children=[
                    dcc.Graph(id="chart-delay-impact"),
                    dcc.Graph(id="chart-age-distribution"),
                ]),
        ]
    )

    # ── Callbacks ─────────────────────────────────────────────────────────────
    @app.callback(
        Output("kpi-row", "children"),
        Output("chart-satisfaction-class", "figure"),
        Output("chart-service-radar", "figure"),
        Output("chart-delay-impact", "figure"),
        Output("chart-age-distribution", "figure"),
        Input("filter-class", "value"),
        Input("filter-age", "value"),
        Input("filter-customer", "value"),
    )
    def update_all(selected_classes, age_range, customer_type):
        filtered = df.copy()
        if selected_classes:
            filtered = filtered[filtered["class"].isin(selected_classes)]
        if age_range:
            filtered = filtered[filtered["age"].between(*age_range)]
        if customer_type:
            filtered = filtered[filtered["customer_type"] == customer_type]

        # KPIs
        sat_pct    = filtered["is_satisfied"].mean() * 100 if len(filtered) else 0
        avg_rating = filtered[[c for c in SERVICE_COLS if c in filtered.columns]].mean().mean()
        avg_delay  = filtered["departure_delay_in_minutes"].mean() if len(filtered) else 0
        n_total    = len(filtered)

        kpi_cards = [
            kpi_card("Total Records", f"{n_total:,}"),
            kpi_card("Satisfaction Rate", f"{sat_pct:.1f}%",
                     color=COLORS["satisfied"] if sat_pct >= 50 else COLORS["dissatisfied"]),
            kpi_card("Avg Service Rating", f"{avg_rating:.2f} / 5.0"),
            kpi_card("Avg Departure Delay", f"{avg_delay:.1f} min",
                     color=COLORS["dissatisfied"] if avg_delay > 20 else COLORS["satisfied"]),
        ]

        # Chart 1: Satisfaction by class
        class_sat = (
            filtered.groupby(["class", "satisfaction"]).size()
            .reset_index(name="count")
        )
        fig1 = px.bar(class_sat, x="class", y="count", color="satisfaction",
                      barmode="group",
                      color_discrete_map={"satisfied": COLORS["satisfied"],
                                          "neutral or dissatisfied": COLORS["dissatisfied"]},
                      template="plotly_dark",
                      title="Satisfaction Count by Cabin Class")
        fig1.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
                           legend_title="")

        # Chart 2: Service radar
        service_cols = [c for c in SERVICE_COLS if c in filtered.columns]
        avg_by_sat = filtered.groupby("is_satisfied")[service_cols].mean()
        short_names = [c.replace("_", " ").replace("inflight ", "").title()
                       for c in service_cols]

        fig2 = go.Figure()
        for label, color, key in [("Satisfied", COLORS["satisfied"], 1),
                                   ("Dissatisfied", COLORS["dissatisfied"], 0)]:
            if key in avg_by_sat.index:
                vals = avg_by_sat.loc[key].tolist()
                fig2.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=short_names + [short_names[0]],
                    fill="toself", name=label,
                    line_color=color, fillcolor=color,
                    opacity=0.3,
                ))
        fig2.update_layout(
            polar=dict(bgcolor=COLORS["card"],
                       radialaxis=dict(visible=True, range=[0, 5], color="#a0a0a0")),
            paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
            template="plotly_dark",
            title="Service Ratings: Satisfied vs Dissatisfied",
        )

        # Chart 3: Delay impact
        delay_sat = (
            filtered.groupby("delay_bucket")["is_satisfied"]
            .mean().mul(100).reset_index()
        )
        fig3 = px.bar(delay_sat, x="delay_bucket", y="is_satisfied",
                      title="Satisfaction Rate by Departure Delay",
                      labels={"is_satisfied": "% Satisfied", "delay_bucket": "Delay Bucket"},
                      color="is_satisfied",
                      color_continuous_scale=["#e63946", "#f4a261", "#4ecdc4"],
                      template="plotly_dark")
        fig3.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
                           coloraxis_showscale=False)

        # Chart 4: Age distribution by satisfaction
        fig4 = px.histogram(filtered, x="age", color="satisfaction", nbins=30, opacity=0.75,
                             barmode="overlay",
                             color_discrete_map={"satisfied": COLORS["satisfied"],
                                                 "neutral or dissatisfied": COLORS["dissatisfied"]},
                             title="Age Distribution by Satisfaction",
                             template="plotly_dark")
        fig4.update_layout(paper_bgcolor=COLORS["card"], plot_bgcolor=COLORS["card"],
                           legend_title="")

        return kpi_cards, fig1, fig2, fig3, fig4

    return app


def kpi_card(label: str, value: str, color: str = "#4ecdc4"):
    return html.Div(style={
        "backgroundColor": COLORS["card"], "borderRadius": "8px",
        "padding": "20px", "borderLeft": f"4px solid {color}",
    }, children=[
        html.Div(value, style={"fontSize": "2rem", "fontWeight": "bold", "color": color}),
        html.Div(label, style={"color": "#a0a0a0", "fontSize": "0.85rem", "marginTop": "4px"}),
    ])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/train.csv")
    parser.add_argument("--port", type=int, default=8050)
    args = parser.parse_args()

    if not DASH_AVAILABLE:
        print("Please install: pip install dash")
        exit(1)

    df = load_data(args.data)
    app = build_app(df)
    app.run(debug=False, port=args.port)
    logger.info(f"Dashboard running at http://localhost:{args.port}")
