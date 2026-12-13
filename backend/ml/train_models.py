"""
GrowthPulse AI — B2B/SaaS Lead Scoring Dataset Generator + ML Training Pipeline.

Generates a 2,500-lead dataset (`backend/data/marketing_leads_dataset.csv`),
trains two scikit-learn pipelines:
  1. Lead Conversion Classifier (GradientBoostingClassifier)
  2. Expected Deal Value Regressor (RandomForestRegressor)
and saves model artifacts + evaluation metrics to `backend/models/`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

NUMERIC_FEATURES = [
    "website_visits",
    "email_opens",
    "email_clicks",
    "pricing_page_views",
    "demo_requested",
    "days_since_last_touch",
    "budget_fit_score",
    "decision_maker_role",
    "social_engagement_score",
]

CATEGORICAL_FEATURES = ["industry", "company_size", "lead_source"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def generate_dataset(n_samples: int = 2500, seed: int = 108) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    industries = rng.choice(
        ["SaaS & Cloud", "FinTech", "E-Commerce", "EdTech", "Healthcare Tech", "Manufacturing"],
        size=n_samples,
        p=[0.26, 0.20, 0.20, 0.14, 0.11, 0.09],
    )
    company_sizes = rng.choice(
        ["Startup (1-50)", "Mid-Market (51-500)", "Enterprise (500+)"],
        size=n_samples,
        p=[0.42, 0.36, 0.22],
    )
    lead_sources = rng.choice(
        ["Organic Search", "LinkedIn Ads", "Webinar", "Product Trial", "Cold Outbound", "Referral"],
        size=n_samples,
        p=[0.22, 0.20, 0.16, 0.18, 0.14, 0.10],
    )

    intent = rng.normal(0.0, 1.0, size=n_samples)
    engagement = rng.normal(0.0, 1.0, size=n_samples)

    website_visits = np.clip(np.round(5.5 + 3.2 * engagement + 1.5 * intent + rng.normal(0, 2.2, n_samples)), 1, 30).astype(int)
    email_opens = np.clip(np.round(4.0 + 2.4 * engagement + rng.normal(0, 1.8, n_samples)), 0, 20).astype(int)
    email_clicks = np.clip(np.round(0.45 * email_opens + 0.9 * intent + rng.normal(0, 0.9, n_samples)), 0, 14).astype(int)
    pricing_views = np.clip(np.round(1.6 + 1.5 * intent + 0.5 * engagement + rng.normal(0, 1.0, n_samples)), 0, 10).astype(int)
    demo_requested = (intent + 0.4 * engagement + rng.normal(0, 0.7, n_samples) > 0.65).astype(int)
    days_since_touch = np.clip(np.round(12 - 5.0 * engagement - 2.5 * intent + rng.normal(0, 5.5, n_samples)), 0, 45).astype(int)
    budget_fit = np.clip(62 + 14.0 * intent + rng.normal(0, 11.0, n_samples), 15, 99)
    decision_maker = (0.35 * intent + rng.normal(0, 0.85, n_samples) > 0.10).astype(int)
    social_score = np.clip(50 + 16.0 * engagement + rng.normal(0, 13.0, n_samples), 10, 99)

    source_boost = np.select(
        [
            lead_sources == "Product Trial",
            lead_sources == "Referral",
            lead_sources == "Webinar",
            lead_sources == "LinkedIn Ads",
            lead_sources == "Organic Search",
        ],
        [0.65, 0.75, 0.35, 0.25, 0.20],
        default=-0.35,
    )

    latent_conv = (
        0.16 * (website_visits - 5.0)
        + 0.14 * (email_opens - 3.5)
        + 0.28 * email_clicks
        + 0.42 * (pricing_views - 1.2)
        + 1.45 * demo_requested
        - 0.085 * (days_since_touch - 10.0)
        + 0.048 * (budget_fit - 60.0)
        + 0.72 * decision_maker
        + 0.022 * (social_score - 50.0)
        + source_boost
        - 1.05
        + rng.normal(0, 0.85, n_samples)
    )
    conv_prob = 1.0 / (1.0 + np.exp(-latent_conv))
    converted = (conv_prob >= 0.50).astype(int)

    size_base = np.select(
        [
            company_sizes == "Enterprise (500+)",
            company_sizes == "Mid-Market (51-500)",
        ],
        [24000.0, 9500.0],
        default=3200.0,
    )
    expected_deal_value = np.clip(
        size_base
        + 120.0 * budget_fit
        + 3200.0 * demo_requested
        + 1900.0 * decision_maker
        + 450.0 * pricing_views
        + rng.normal(0, 1650.0, n_samples),
        1200.0,
        55000.0,
    )

    df = pd.DataFrame(
        {
            "lead_id": [f"LD-{2001 + i}" for i in range(n_samples)],
            "industry": industries,
            "company_size": company_sizes,
            "lead_source": lead_sources,
            "website_visits": website_visits,
            "email_opens": email_opens,
            "email_clicks": email_clicks,
            "pricing_page_views": pricing_views,
            "demo_requested": demo_requested,
            "days_since_last_touch": days_since_touch,
            "budget_fit_score": np.round(budget_fit, 1),
            "decision_maker_role": decision_maker,
            "social_engagement_score": np.round(social_score, 1),
            "converted": converted,
            "expected_deal_value": np.round(expected_deal_value, 0),
        }
    )
    return df


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def train_and_save() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_samples=2500, seed=108)
    df.to_csv(DATA_DIR / "marketing_leads_dataset.csv", index=False)

    X = df[FEATURE_COLUMNS]
    y_cls = df["converted"]
    y_reg = df["expected_deal_value"]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.20, random_state=42, stratify=y_cls
    )

    cls_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=180,
                    learning_rate=0.06,
                    max_depth=4,
                    subsample=0.9,
                    random_state=42,
                ),
            ),
        ]
    )
    cls_pipeline.fit(X_train, y_cls_train)

    cls_preds = cls_pipeline.predict(X_test)
    cls_probs = cls_pipeline.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(cls_pipeline, X, y_cls, cv=cv, scoring="roc_auc")

    reg_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=160,
                    max_depth=12,
                    min_samples_leaf=3,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    reg_pipeline.fit(X_train, y_reg_train)
    reg_preds = reg_pipeline.predict(X_test)

    ohe = cls_pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    encoded_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES)) + NUMERIC_FEATURES
    raw_importances = cls_pipeline.named_steps["classifier"].feature_importances_

    grouped: dict[str, float] = {}
    for name, val in zip(encoded_names, raw_importances):
        if name.startswith("industry_"):
            base = "industry"
        elif name.startswith("company_size_"):
            base = "company_size"
        elif name.startswith("lead_source_"):
            base = "lead_source"
        else:
            base = name
        grouped[base] = grouped.get(base, 0.0) + float(val)

    sorted_imp = [
        {"feature": k, "importance": round(v * 100, 2)}
        for k, v in sorted(grouped.items(), key=lambda x: x[1], reverse=True)
    ]

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": "backend/data/marketing_leads_dataset.csv",
            "rows": int(len(df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features_count": len(FEATURE_COLUMNS),
            "conversion_rate_pct": round(float(df["converted"].mean() * 100), 2),
            "avg_deal_value_usd": round(float(df["expected_deal_value"].mean()), 2),
        },
        "lead_classifier": {
            "algorithm": "GradientBoostingClassifier (Scikit-Learn)",
            "accuracy": round(float(accuracy_score(y_cls_test, cls_preds)), 4),
            "precision": round(float(precision_score(y_cls_test, cls_preds)), 4),
            "recall": round(float(recall_score(y_cls_test, cls_preds)), 4),
            "f1_score": round(float(f1_score(y_cls_test, cls_preds)), 4),
            "roc_auc": round(float(roc_auc_score(y_cls_test, cls_probs)), 4),
            "cv_5fold_roc_auc_mean": round(float(cv_auc.mean()), 4),
            "cv_5fold_roc_auc_std": round(float(cv_auc.std()), 4),
            "feature_importances_pct": sorted_imp,
        },
        "deal_value_regressor": {
            "algorithm": "RandomForestRegressor (Scikit-Learn)",
            "r2_score": round(float(r2_score(y_reg_test, reg_preds)), 4),
            "mae": round(float(mean_absolute_error(y_reg_test, reg_preds)), 2),
            "rmse": round(float(root_mean_squared_error(y_reg_test, reg_preds)), 2),
        },
    }

    joblib.dump(cls_pipeline, MODELS_DIR / "lead_classifier.joblib")
    joblib.dump(reg_pipeline, MODELS_DIR / "deal_regressor.joblib")
    with open(MODELS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("Trained GrowthPulse AI models successfully.")
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_save()
