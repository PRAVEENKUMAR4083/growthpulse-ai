"""ML lead scoring and deal-value inference service for GrowthPulse AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from ml.train_models import FEATURE_COLUMNS, train_and_save

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

_lead_classifier = None
_deal_regressor = None
_model_metrics: dict[str, Any] = {}


def load_models() -> None:
    global _lead_classifier, _deal_regressor, _model_metrics
    cls_path = MODELS_DIR / "lead_classifier.joblib"
    reg_path = MODELS_DIR / "deal_regressor.joblib"
    metrics_path = MODELS_DIR / "model_metrics.json"

    if not (cls_path.exists() and reg_path.exists() and metrics_path.exists()):
        _model_metrics = train_and_save()

    _lead_classifier = joblib.load(cls_path)
    _deal_regressor = joblib.load(reg_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        _model_metrics = json.load(f)


def get_model_metrics() -> dict[str, Any]:
    if not _model_metrics:
        load_models()
    return _model_metrics


def predict_lead_score(features: dict[str, Any]) -> dict[str, Any]:
    if _lead_classifier is None or _deal_regressor is None:
        load_models()

    row = {col: features.get(col) for col in FEATURE_COLUMNS}
    df = pd.DataFrame([row])

    prob = float(_lead_classifier.predict_proba(df)[0][1])
    conv_pct = round(prob * 100, 1)
    deal_val = round(float(_deal_regressor.predict(df)[0]), 0)

    if conv_pct >= 72:
        tier = "Hot"
        next_action = "Assign AE immediately & trigger personalized demo booking sequence within 2 hours."
    elif conv_pct >= 42:
        tier = "Warm"
        next_action = "Enroll in 3-step value-case study drip & invite to live product walkthrough."
    else:
        tier = "Cold"
        next_action = "Keep in low-touch educational newsletter & retargeting social audience."

    pricing = int(row["pricing_page_views"])
    demo = int(row["demo_requested"])
    budget = float(row["budget_fit_score"])
    days = int(row["days_since_last_touch"])
    clicks = int(row["email_clicks"])
    dm = int(row["decision_maker_role"])

    drivers = [
        {
            "factor": "Demo Request Intent",
            "value": "Requested" if demo else "Not yet",
            "delta": 18.0 if demo else -6.0,
        },
        {
            "factor": "Pricing Page Depth",
            "value": f"{pricing} views",
            "delta": round((pricing - 1.5) * 4.5, 1),
        },
        {
            "factor": "Budget Fit Score",
            "value": f"{budget:.0f}/100",
            "delta": round((budget - 60.0) * 0.42, 1),
        },
        {
            "factor": "Recency (Days Since Touch)",
            "value": f"{days} days ago",
            "delta": round((7 - days) * 1.4, 1),
        },
        {
            "factor": "Decision-Maker Authority",
            "value": "Yes" if dm else "Influencer/IC",
            "delta": 9.5 if dm else -4.0,
        },
        {
            "factor": "Email Engagement Clicks",
            "value": f"{clicks} clicks",
            "delta": round((clicks - 1.5) * 3.2, 1),
        },
    ]

    return {
        "conversion_probability": conv_pct,
        "expected_deal_value": deal_val,
        "lead_tier": tier,
        "next_best_action": next_action,
        "drivers": sorted(drivers, key=lambda d: abs(d["delta"]), reverse=True),
    }
