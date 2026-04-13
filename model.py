"""
model.py
--------
ML pipeline for airline passenger satisfaction prediction.
Binary classification: satisfied vs. neutral/dissatisfied.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import joblib
import shap
import logging
from pathlib import Path
from typing import Dict

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler, OrdinalEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
)
import xgboost as xgb
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

TARGET = "satisfaction"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

SERVICE_COLS = [
    "inflight_wifi_service", "departure/arrival_time_convenient",
    "ease_of_online_booking", "gate_location", "food_and_drink",
    "online_boarding", "seat_comfort", "inflight_entertainment",
    "on-board_service", "leg_room_service", "baggage_handling",
    "checkin_service", "inflight_service", "cleanliness",
]

NUMERIC_COLS = SERVICE_COLS + ["age", "flight_distance",
                                "departure_delay_in_minutes",
                                "arrival_delay_in_minutes"]
CAT_COLS = ["gender", "customer_type", "type_of_travel", "class"]


def load_data(train_path: str, test_path: str = None):
    df_train = pd.read_csv(train_path)
    df_train.columns = df_train.columns.str.strip().str.lower().str.replace(" ", "_")

    if test_path:
        df_test = pd.read_csv(test_path)
        df_test.columns = df_test.columns.str.strip().str.lower().str.replace(" ", "_")
    else:
        from sklearn.model_selection import train_test_split
        df_train, df_test = train_test_split(df_train, test_size=0.2,
                                              stratify=df_train[TARGET],
                                              random_state=42)

    df_train = df_train.dropna(subset=[TARGET])
    df_test  = df_test.dropna(subset=[TARGET])

    le = LabelEncoder()
    y_train = le.fit_transform(df_train[TARGET])  # satisfied=1
    y_test  = le.transform(df_test[TARGET])

    logger.info(f"Train: {len(df_train):,} | Test: {len(df_test):,}")
    logger.info(f"Class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    return df_train, df_test, y_train, y_test


def build_pipeline(classifier) -> Pipeline:
    numeric_cols = [c for c in NUMERIC_COLS if c]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  RobustScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, numeric_cols),
        ("cat", cat_pipe,     CAT_COLS),
    ], remainder="drop")

    return Pipeline([("pre", preprocessor), ("clf", classifier)])


def evaluate_model(name, model, X_test, y_test) -> Dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
        "roc_auc":   roc_auc_score(y_test, y_proba),
    }
    logger.info(
        f"{name:35s} → Acc={metrics['accuracy']:.4f}  P={metrics['precision']:.4f}  "
        f"R={metrics['recall']:.4f}  F1={metrics['f1']:.4f}  AUC={metrics['roc_auc']:.4f}"
    )
    return metrics


def train_and_evaluate(
    train_path: str = "data/raw/train.csv",
    test_path: str = None,
    run_shap: bool = True,
):
    logger.info("=" * 60)
    logger.info("Flight Satisfaction — ML Training Pipeline")
    logger.info("=" * 60)

    df_train, df_test, y_train, y_test = load_data(train_path, test_path)

    X_train = df_train.drop(columns=[TARGET, "id"], errors="ignore")
    X_test  = df_test.drop(columns=[TARGET, "id"], errors="ignore")

    models = {
        "Logistic Regression (baseline)": build_pipeline(
            LogisticRegression(max_iter=500, C=1.0, class_weight="balanced", random_state=42)
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=5,
                                   class_weight="balanced", n_jobs=-1, random_state=42)
        ),
        "XGBoost": build_pipeline(
            xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.07,
                              subsample=0.8, colsample_bytree=0.8,
                              use_label_encoder=False, eval_metric="logloss",
                              random_state=42, n_jobs=-1)
        ),
    }

    results = {}
    for name, model in models.items():
        logger.info(f"Training {name} ...")
        model.fit(X_train, y_train)
        results[name] = evaluate_model(name, model, X_test, y_test)

    # Best model
    best_name = max(results, key=lambda k: results[k]["f1"])
    best_model = models[best_name]
    joblib.dump(best_model, MODEL_DIR / "best_model.pkl")
    logger.info(f"Best: {best_name}")

    # SHAP
    if run_shap:
        logger.info("Running SHAP analysis ...")
        xgb_model = models["XGBoost"]
        X_test_proc = xgb_model["pre"].transform(X_test[:1000])

        explainer  = shap.TreeExplainer(xgb_model["clf"])
        shap_vals  = explainer.shap_values(X_test_proc)
        sv = shap_vals[1] if isinstance(shap_vals, list) else shap_vals

        all_feature_names = (
            NUMERIC_COLS + CAT_COLS
        )[:X_test_proc.shape[1]]

        importance = pd.Series(
            np.abs(sv).mean(axis=0),
            index=all_feature_names,
        ).sort_values(ascending=False)

        logger.info("Top 10 SHAP features (XGBoost):")
        for feat, val in importance.head(10).items():
            bar = "█" * int(val * 30)
            logger.info(f"  {feat:45s} {val:.4f}  {bar}")

    # Summary table
    summary = pd.DataFrame(results).T.round(4)
    print("\n── Results Summary ─────────────────────────────────")
    print(summary.to_string())

    return results


# ── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--data",  default="data/raw/train.csv")
    parser.add_argument("--shap",  action="store_true")
    args = parser.parse_args()

    if args.train:
        train_and_evaluate(args.data, run_shap=args.shap)
