"""End-to-end FastAPI test suite for GrowthPulse AI."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402


def run_all_tests() -> None:
    with TestClient(app) as client:
        r = client.get("/api/health")
        assert r.status_code == 200 and r.json()["status"] == "ok"

        r = client.get("/api/dashboard/summary")
        assert r.status_code == 200
        assert r.json()["kpis"]["total_leads"] >= 6

        r = client.post(
            "/api/ml/score-lead",
            json={
                "industry": "SaaS & Cloud",
                "company_size": "Enterprise (500+)",
                "lead_source": "Product Trial",
                "website_visits": 15,
                "email_opens": 8,
                "email_clicks": 4,
                "pricing_page_views": 5,
                "demo_requested": 1,
                "days_since_last_touch": 1,
                "budget_fit_score": 88.0,
                "decision_maker_role": 1,
                "social_engagement_score": 80.0,
            },
        )
        assert r.status_code == 200
        score = r.json()
        assert score["conversion_probability"] >= 50
        assert score["expected_deal_value"] > 5000

        r = client.post(
            "/api/followups/generate",
            json={
                "lead_name": "Neha Kapoor",
                "company_name": "CloudNova Systems",
                "industry": "SaaS & Cloud",
                "lead_tier": "Hot",
                "channel": "Email",
                "tone": "Consultative",
                "goal": "Book a demo",
                "context_notes": "5 pricing page views",
            },
        )
        assert r.status_code == 200 and len(r.json()["steps"]) == 3

        r = client.post(
            "/api/campaigns/generate",
            json={
                "campaign_name": "Q4 Launch",
                "product_name": "GrowthPulse AI",
                "target_audience": "B2B CMOs",
                "value_proposition": "Automate lead scoring and marketing campaigns.",
                "goal": "Qualified Demos",
                "budget_usd": 5000,
                "tone": "Bold",
            },
        )
        assert r.status_code == 200 and len(r.json()["ad_variants"]) >= 3

        r = client.post(
            "/api/content/generate",
            json={
                "content_type": "SEO Blog Post",
                "topic": "Predictive AI Lead Scoring",
                "target_audience": "Growth Teams",
                "keywords": "AI lead scoring, SaaS",
                "tone": "Authoritative",
            },
        )
        assert r.status_code == 200 and r.json()["seo_score"] >= 70

        r = client.post(
            "/api/social/generate",
            json={
                "platform": "LinkedIn",
                "day_label": "Fri · Week 2",
                "topic": "Automated Lead Scoring",
                "product_context": "GrowthPulse AI",
                "tone": "Insightful",
            },
        )
        assert r.status_code == 200 and r.json()["id"] > 0

    print("ALL GROWTHPULSE API INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    run_all_tests()
