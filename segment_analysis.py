"""
segment_analysis.py
-------------------
BI segmentation and cohort analysis for airline passenger satisfaction.
Generates an actionable HTML report for business stakeholders.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)

SERVICE_COLS = [
    "inflight_wifi_service", "departure/arrival_time_convenient",
    "ease_of_online_booking", "gate_location", "food_and_drink",
    "online_boarding", "seat_comfort", "inflight_entertainment",
    "on-board_service", "leg_room_service", "baggage_handling",
    "checkin_service", "inflight_service", "cleanliness",
]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df["is_satisfied"] = (df["satisfaction"] == "satisfied").astype(int)
    return df


def satisfaction_by_segment(df: pd.DataFrame) -> pd.DataFrame:
    """Satisfaction rates across key business segments."""
    segments = []

    for col in ["class", "customer_type", "type_of_travel", "gender"]:
        if col not in df.columns:
            continue
        grp = (
            df.groupby(col)["is_satisfied"]
            .agg(["mean", "count"])
            .reset_index()
            .rename(columns={"mean": "sat_rate", "count": "n", col: "segment_value"})
        )
        grp["segment_dim"] = col
        grp["sat_rate"] = grp["sat_rate"] * 100
        segments.append(grp)

    return pd.concat(segments, ignore_index=True)


def service_correlation(df: pd.DataFrame) -> pd.Series:
    """Point-biserial correlation of each service rating with satisfaction."""
    cols = [c for c in SERVICE_COLS if c in df.columns]
    return df[cols].corrwith(df["is_satisfied"]).sort_values(ascending=False)


def revenue_at_risk(df: pd.DataFrame, avg_ticket_price: float = 380.0) -> pd.DataFrame:
    """
    Estimate annual revenue at risk from dissatisfied customers by segment.
    Assumes 15% of dissatisfied passengers churn (do not rebook).
    """
    CHURN_RATE = 0.15
    REBOOKING_FREQ = 2.5  # avg trips per year per loyal customer

    risk = (
        df[df["is_satisfied"] == 0]
        .groupby("class")
        .size()
        .reset_index(name="dissatisfied_count")
    )
    risk["at_risk_passengers"] = (risk["dissatisfied_count"] * CHURN_RATE).round(0)
    risk["annual_revenue_at_risk"] = (
        risk["at_risk_passengers"] * avg_ticket_price * REBOOKING_FREQ
    ).round(0)
    risk["annual_revenue_at_risk_fmt"] = risk["annual_revenue_at_risk"].apply(
        lambda x: f"${x:,.0f}"
    )
    return risk


def action_priority_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score service dimensions on:
      - Impact: correlation with satisfaction
      - Gap: difference between satisfied and dissatisfied avg rating
      - Ease: proxy (higher variance = harder to fix)
    Returns a prioritized action list.
    """
    cols = [c for c in SERVICE_COLS if c in df.columns]

    corr  = df[cols].corrwith(df["is_satisfied"])
    gap   = df.groupby("is_satisfied")[cols].mean().diff().iloc[-1]
    ease  = 1 / (df[cols].std() + 0.1)  # lower std = more consistent = easier to fix
    ease  = (ease - ease.min()) / (ease.max() - ease.min())  # normalize 0-1

    matrix = pd.DataFrame({
        "service_dimension": cols,
        "correlation_with_satisfaction": corr.values.round(3),
        "rating_gap_satisfied_vs_not":   gap.values.round(3),
        "ease_of_improvement":           ease.values.round(3),
    })
    matrix["priority_score"] = (
        matrix["correlation_with_satisfaction"] * 0.5 +
        matrix["rating_gap_satisfied_vs_not"]   * 0.3 +
        matrix["ease_of_improvement"]           * 0.2
    ).round(3)
    return matrix.sort_values("priority_score", ascending=False).reset_index(drop=True)


def build_html_report(df: pd.DataFrame, output_path: str = "reports/segment_report.html"):
    """Build a self-contained interactive HTML BI report using Plotly."""

    seg_df   = satisfaction_by_segment(df)
    corr     = service_correlation(df)
    risk_df  = revenue_at_risk(df)
    priority = action_priority_matrix(df)

    figs = []

    # --- Fig 1: Satisfaction by segment ---
    fig1 = px.bar(
        seg_df, x="segment_value", y="sat_rate", color="segment_dim",
        facet_col="segment_dim", facet_col_wrap=2,
        title="Satisfaction Rate by Business Segment",
        labels={"sat_rate": "% Satisfied", "segment_value": ""},
        color_discrete_sequence=px.colors.qualitative.Set2,
        template="plotly_dark",
    )
    fig1.update_yaxes(ticksuffix="%")
    figs.append(fig1)

    # --- Fig 2: Service correlation bar ---
    corr_df = corr.reset_index()
    corr_df.columns = ["service", "correlation"]
    fig2 = px.bar(
        corr_df, x="correlation", y="service", orientation="h",
        title="Service Ratings: Correlation with Passenger Satisfaction",
        labels={"correlation": "Correlation with Satisfaction", "service": ""},
        color="correlation",
        color_continuous_scale=["#e63946", "#ffffff", "#4ecdc4"],
        template="plotly_dark",
    )
    figs.append(fig2)

    # --- Fig 3: Revenue at risk ---
    fig3 = px.bar(
        risk_df, x="class", y="annual_revenue_at_risk",
        title="Estimated Annual Revenue at Risk by Class (Churn from Dissatisfaction)",
        labels={"annual_revenue_at_risk": "Revenue at Risk ($)", "class": "Cabin Class"},
        color="class",
        color_discrete_sequence=["#e63946", "#f4a261", "#4ecdc4"],
        text="annual_revenue_at_risk_fmt",
        template="plotly_dark",
    )
    fig3.update_traces(textposition="outside")
    figs.append(fig3)

    # --- Fig 4: Action priority scatter ---
    fig4 = px.scatter(
        priority, x="ease_of_improvement", y="correlation_with_satisfaction",
        size="rating_gap_satisfied_vs_not", text="service_dimension",
        title="Action Priority Matrix: Impact vs. Ease of Improvement",
        labels={
            "ease_of_improvement": "Ease of Improvement →",
            "correlation_with_satisfaction": "Impact on Satisfaction →",
        },
        color="priority_score",
        color_continuous_scale="teal",
        template="plotly_dark",
    )
    fig4.update_traces(textposition="top center", textfont_size=9)
    figs.append(fig4)

    # --- Assemble HTML ---
    html_parts = ["""
    <html><head>
    <title>Flight Satisfaction BI Report</title>
    <style>
        body { background: #0f1117; color: #e8e8e8; font-family: 'Segoe UI', sans-serif; margin: 0; padding: 24px; }
        h1   { color: #4ecdc4; font-size: 2rem; border-bottom: 2px solid #4ecdc4; padding-bottom: 8px; }
        h2   { color: #a8dadc; margin-top: 2rem; }
        .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 24px 0; }
        .kpi { background: #1a1d2e; border-radius: 8px; padding: 20px; border-left: 4px solid #4ecdc4; }
        .kpi .val { font-size: 2rem; font-weight: bold; color: #4ecdc4; }
        .kpi .lbl { color: #a0a0a0; font-size: 0.85rem; margin-top: 4px; }
        table { width: 100%; border-collapse: collapse; margin: 1rem 0; }
        th { background: #1a1d2e; color: #4ecdc4; padding: 10px; text-align: left; }
        td { padding: 8px 10px; border-bottom: 1px solid #2d3250; }
        tr:hover td { background: #1a1d2e; }
    </style>
    </head><body>
    <h1>✈️ Flight Satisfaction BI Report</h1>
    """]

    # KPIs
    total   = len(df)
    sat_pct = df["is_satisfied"].mean() * 100
    avg_del = df["departure_delay_in_minutes"].mean()
    biz_sat = df[df["class"] == "Business"]["is_satisfied"].mean() * 100 if "class" in df.columns else 0
    html_parts.append(f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="val">{total:,}</div><div class="lbl">Total Passengers</div></div>
      <div class="kpi"><div class="val">{sat_pct:.1f}%</div><div class="lbl">Overall Satisfaction</div></div>
      <div class="kpi"><div class="val">{avg_del:.1f} min</div><div class="lbl">Avg Departure Delay</div></div>
      <div class="kpi"><div class="val">{biz_sat:.1f}%</div><div class="lbl">Business Class Satisfaction</div></div>
    </div>
    """)

    for fig in figs:
        html_parts.append(fig.to_html(full_html=False, include_plotlyjs="cdn"))

    # Priority table
    html_parts.append("<h2>🎯 Service Improvement Priority Ranking</h2>")
    html_parts.append(priority.to_html(index=False, classes="", border=0))

    html_parts.append("</body></html>")

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(html_parts))

    logger.info(f"BI report saved to {output_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",   default="data/raw/train.csv")
    parser.add_argument("--output", default="reports/segment_report.html")
    args = parser.parse_args()

    df = load(args.data)
    build_html_report(df, args.output)
