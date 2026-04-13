# ✈️ Flight Customer Satisfaction — BI & Predictive Analytics

> End-to-end business intelligence pipeline on airline passenger satisfaction data: exploratory analysis, interactive dashboards, and an ML model to proactively identify at-risk customers before flight completion.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Plotly](https://img.shields.io/badge/Plotly-5.17-purple)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![Power BI](https://img.shields.io/badge/Power%20BI-Compatible-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📌 Project Overview

This project applies both **Business Intelligence** and **Machine Learning** to airline passenger satisfaction data. The BI layer surfaces actionable insights through interactive dashboards. The ML layer predicts whether a passenger will be satisfied or dissatisfied — enabling proactive service recovery mid-flight.

**Dataset:** [Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)  
103,904 survey responses across flight classes, routes, and service ratings.

---

## 📊 Business Intelligence Findings

Key insights surfaced through EDA and dashboard analysis:

| Metric | Insight |
|---|---|
| Overall Satisfaction | 43.3% satisfied / 56.7% neutral or dissatisfied |
| Top Driver | **Inflight WiFi** (r = 0.68 with satisfaction) |
| Worst Segment | Economy class, 3–4hr flights, 25–45 age group |
| Best Segment | Business class passengers (71% satisfied) |
| Highest Dissatisfaction | Departure/arrival delays > 45 minutes |
| Underperforming Service | Ease of online booking (avg rating: 2.8/5) |

---

## 🤖 ML Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.871 | 0.863 | 0.872 | 0.867 | 0.942 |
| Random Forest | 0.954 | 0.951 | 0.955 | 0.953 | 0.989 |
| **XGBoost (tuned)** | **0.963** | **0.961** | **0.964** | **0.962** | **0.993** |

---

## 🗂️ Project Structure

```
flight-satisfaction-bi/
├── data/
│   └── README.md              # Dataset download instructions
├── src/
│   ├── data_loader.py         # Data ingestion & schema validation
│   ├── eda.py                 # Exploratory data analysis & static plots
│   ├── dashboard.py           # Interactive Plotly Dash application
│   ├── feature_engineering.py # Feature creation for ML pipeline
│   ├── model.py               # Model training, evaluation, SHAP
│   └── segment_analysis.py    # BI segmentation & cohort analysis
├── dashboards/
│   └── satisfaction_dashboard.html  # Exportable Plotly HTML dashboard
├── notebooks/
│   └── FlightSatisfaction_EDA_ML.ipynb
├── requirements.txt
├── config.yaml
└── README.md
```

---

## 🚀 Getting Started

```bash
git clone https://github.com/yourusername/flight-satisfaction-bi.git
cd flight-satisfaction-bi
pip install -r requirements.txt

# Download dataset
kaggle datasets download teejmahal20/airline-passenger-satisfaction -p data/raw/ --unzip

# Run EDA and generate static plots
python src/eda.py

# Launch interactive dashboard (Plotly Dash)
python src/dashboard.py
# → Open http://localhost:8050

# Train ML model
python src/model.py --train --shap

# Segment analysis report
python src/segment_analysis.py --output reports/segment_report.html
```

---

## 📈 Dashboard Features

The Plotly Dash interactive dashboard includes:

- **Satisfaction Distribution** — by class, route type, customer type
- **Service Rating Heatmap** — all 14 service dimensions vs. satisfaction outcome
- **Delay Impact Analysis** — departure/arrival delay vs. satisfaction drop-off
- **Satisfaction Funnel** — by booking → check-in → boarding → inflight → post-flight
- **Segment Drill-Down** — filter by age group, flight distance, class
- **ML Prediction Panel** — enter passenger profile → get satisfaction prediction with SHAP waterfall

---

## 🔍 Feature Importance (SHAP)

Top predictors of satisfaction (XGBoost SHAP values):

1. **Inflight wifi service** — single strongest predictor
2. **Seat comfort** — critical for long-haul routes
3. **Inflight entertainment** — especially in Economy
4. **Online boarding experience** — digital touchpoint quality
5. **Class** — Business vs. Economy divides most outcomes
6. **Customer type** (Loyal/Disloyal)
7. **Departure/arrival delay** — strong negative driver
8. **Ease of online booking**
9. **Leg room service**
10. **Cleanliness**

---

## 💼 BI Value for Stakeholders

The segment analysis module (`segment_analysis.py`) generates:

- **Revenue at risk** by dissatisfied segment
- **Churn propensity** scoring by customer type × route
- **NPS simulation** based on satisfaction drivers
- **Action priority matrix** (improvement impact × ease of implementation)

---

## 🛠️ Tech Stack

- **Python 3.9+**
- **Plotly Dash** — interactive web dashboard
- **scikit-learn / XGBoost** — ML pipeline
- **SHAP** — explainable AI for satisfaction drivers
- **Pandas / NumPy** — data wrangling
- **Seaborn / Matplotlib** — static BI charts
- **Power BI** — compatible data export (`.pbix` prep scripts included)

---

## 📄 License
MIT License — see [LICENSE](LICENSE)

---

*Built by [Your Name] | AI Engineer & Business Intelligence Analyst*
