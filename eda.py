"""
eda.py
------
Exploratory Data Analysis for airline passenger satisfaction dataset.
Generates publication-quality charts and surfaces BI insights.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Styling ───────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#0f1117",
    "axes.facecolor":    "#0f1117",
    "axes.edgecolor":    "#2d3250",
    "text.color":        "#e8e8e8",
    "axes.labelcolor":   "#e8e8e8",
    "xtick.color":       "#a0a0a0",
    "ytick.color":       "#a0a0a0",
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "grid.color":        "#2d3250",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
})

PALETTE = {"satisfied": "#4ecdc4", "neutral or dissatisfied": "#e63946"}
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data(path: str = "data/raw/train.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    df = df.dropna()
    logger.info(f"Loaded {len(df):,} rows. Satisfaction breakdown:")
    logger.info(df["satisfaction"].value_counts(normalize=True).mul(100).round(1).to_string())
    return df


def summary_stats(df: pd.DataFrame) -> dict:
    stats = {
        "total_passengers": len(df),
        "satisfied_pct":    (df["satisfaction"] == "satisfied").mean() * 100,
        "avg_age":          df["age"].mean(),
        "avg_flight_distance": df["flight_distance"].mean(),
        "avg_departure_delay": df["departure_delay_in_minutes"].mean(),
        "business_class_pct": (df["class"] == "Business").mean() * 100,
    }
    for k, v in stats.items():
        logger.info(f"  {k}: {v:.1f}")
    return stats


# ── Individual Plot Functions ─────────────────────────────────────────────────
def plot_satisfaction_by_class(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Satisfaction by Passenger Class & Type", fontsize=16, y=1.02)

    # By class
    class_sat = df.groupby(["class", "satisfaction"]).size().unstack().fillna(0)
    class_sat_pct = class_sat.div(class_sat.sum(axis=1), axis=0) * 100
    class_sat_pct.plot(kind="bar", ax=axes[0],
                       color=[PALETTE["satisfied"], PALETTE["neutral or dissatisfied"]],
                       edgecolor="none", width=0.6)
    axes[0].set_title("Satisfaction % by Flight Class")
    axes[0].set_xlabel("")
    axes[0].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[0].legend(["Satisfied", "Neutral/Dissatisfied"], loc="upper left")
    axes[0].tick_params(axis="x", rotation=0)

    # By customer type
    ctype_sat = df.groupby(["customer_type", "satisfaction"]).size().unstack().fillna(0)
    ctype_sat_pct = ctype_sat.div(ctype_sat.sum(axis=1), axis=0) * 100
    ctype_sat_pct.plot(kind="bar", ax=axes[1],
                       color=[PALETTE["satisfied"], PALETTE["neutral or dissatisfied"]],
                       edgecolor="none", width=0.5)
    axes[1].set_title("Satisfaction % by Customer Type")
    axes[1].set_xlabel("")
    axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    path = OUTPUT_DIR / "satisfaction_by_class_type.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    logger.info(f"Saved: {path}")


def plot_service_heatmap(df: pd.DataFrame):
    SERVICE_COLS = [
        "inflight_wifi_service", "departure/arrival_time_convenient",
        "ease_of_online_booking", "gate_location", "food_and_drink",
        "online_boarding", "seat_comfort", "inflight_entertainment",
        "on-board_service", "leg_room_service", "baggage_handling",
        "checkin_service", "inflight_service", "cleanliness",
    ]
    service_cols = [c for c in SERVICE_COLS if c in df.columns]

    satisfied   = df[df["satisfaction"] == "satisfied"][service_cols].mean()
    dissatisfied = df[df["satisfaction"] != "satisfied"][service_cols].mean()
    delta = (satisfied - dissatisfied).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#4ecdc4" if v > 0 else "#e63946" for v in delta]
    bars = ax.barh(delta.index[::-1], delta.values[::-1], color=colors[::-1], edgecolor="none")
    ax.axvline(0, color="white", lw=0.8)
    ax.set_title("Service Rating Gap: Satisfied vs Dissatisfied Passengers\n"
                 "(Positive = higher rating among satisfied)", fontsize=13)
    ax.set_xlabel("Mean Rating Difference")
    ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    path = OUTPUT_DIR / "service_gap_heatmap.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    logger.info(f"Saved: {path}")


def plot_delay_impact(df: pd.DataFrame):
    df_copy = df.copy()
    df_copy["delay_bucket"] = pd.cut(
        df_copy["departure_delay_in_minutes"],
        bins=[-1, 0, 15, 45, 120, 1500],
        labels=["No delay", "1–15 min", "16–45 min", "46–120 min", ">2 hrs"],
    )

    sat_by_delay = (
        df_copy.groupby("delay_bucket")["satisfaction"]
        .apply(lambda x: (x == "satisfied").mean() * 100)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(sat_by_delay["delay_bucket"].astype(str),
                  sat_by_delay["satisfaction"],
                  color="#4ecdc4", edgecolor="none", width=0.6)
    ax.set_title("Satisfaction Rate by Departure Delay Bucket", fontsize=14)
    ax.set_xlabel("Departure Delay")
    ax.set_ylabel("% Satisfied")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.set_ylim(0, 80)

    for bar, val in zip(bars, sat_by_delay["satisfaction"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=10)

    plt.tight_layout()
    path = OUTPUT_DIR / "delay_impact.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    logger.info(f"Saved: {path}")


def plot_age_satisfaction(df: pd.DataFrame):
    df_copy = df.copy()
    df_copy["age_group"] = pd.cut(df_copy["age"],
                                   bins=[0, 25, 35, 45, 60, 100],
                                   labels=["<25", "25–35", "36–45", "46–60", "60+"])

    sat_by_age = (
        df_copy.groupby(["age_group", "class"])["satisfaction"]
        .apply(lambda x: (x == "satisfied").mean() * 100)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    classes = sat_by_age["class"].unique()
    colors  = ["#4ecdc4", "#457b9d", "#f4a261"]

    x = np.arange(len(sat_by_age["age_group"].unique()))
    width = 0.25

    for i, cls in enumerate(classes):
        subset = sat_by_age[sat_by_age["class"] == cls]
        ax.bar(x + i * width, subset["satisfaction"], width,
               label=cls, color=colors[i], edgecolor="none")

    ax.set_xticks(x + width)
    ax.set_xticklabels(sat_by_age["age_group"].unique())
    ax.set_title("Satisfaction Rate by Age Group & Class", fontsize=14)
    ax.set_ylabel("% Satisfied")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(title="Class")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = OUTPUT_DIR / "age_class_satisfaction.png"
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#0f1117")
    plt.close()
    logger.info(f"Saved: {path}")


def run_full_eda(data_path: str = "data/raw/train.csv"):
    logger.info("Running full EDA pipeline ...")
    df = load_data(data_path)
    summary_stats(df)
    plot_satisfaction_by_class(df)
    plot_service_heatmap(df)
    plot_delay_impact(df)
    plot_age_satisfaction(df)
    logger.info(f"All EDA plots saved to {OUTPUT_DIR}/")
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/train.csv")
    args = parser.parse_args()
    run_full_eda(args.data)
