"""FastAPI application entrypoint for GrowthPulse AI (SVC Buildathon 2026 - PS 02)."""

from __future__ import annotations

import json
import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.ai_service import (
    fetch_fx_rates,
    gemini_status,
    generate_campaign_blueprint,
    generate_followup_sequence,
    generate_marketing_content,
    generate_social_post,
)
from app.database import get_connection, init_db, seed_initial_data
from app.ml_service import get_model_metrics, load_models, predict_lead_score
from app.schemas import (
    CampaignRequest,
    ContentAssistRequest,
    FollowUpRequest,
    LeadCreate,
    LeadFeatures,
    LeadStageUpdate,
    SocialGenerateRequest,
    SocialStatusUpdate,
)

app = FastAPI(
    title="GrowthPulse AI — Business Growth & Marketing Automation API",
    description="SVC Buildathon 2026 (Problem Statement 02) Backend API",
    version="1.0.0",
)

cors_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    load_models()
    seed_initial_data(predict_lead_score)


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "GrowthPulse AI",
        **gemini_status(),
    }


@app.get("/api/dashboard/summary")
def dashboard_summary() -> dict[str, Any]:
    conn = get_connection()
    leads = [dict(r) for r in conn.execute("SELECT * FROM leads ORDER BY id DESC").fetchall()]
    campaigns = [dict(r) for r in conn.execute("SELECT * FROM campaigns ORDER BY id DESC LIMIT 5").fetchall()]
    followups = [dict(r) for r in conn.execute("SELECT * FROM followup_sequences ORDER BY id DESC LIMIT 5").fetchall()]
    social_posts = [dict(r) for r in conn.execute("SELECT * FROM social_posts ORDER BY id DESC").fetchall()]
    conn.close()

    total_leads = len(leads)
    hot_leads = sum(1 for l in leads if l["lead_tier"] == "Hot")
    avg_conv = round(sum(l["conversion_probability"] for l in leads) / max(total_leads, 1), 1)
    total_pipeline = round(sum(l["expected_deal_value"] for l in leads), 0)

    source_map: dict[str, list[float]] = {}
    for l in leads:
        source_map.setdefault(l["lead_source"], []).append(l["conversion_probability"])

    channel_performance = [
        {
            "source": src,
            "avg_score": round(sum(vals) / len(vals), 1),
            "leads": len(vals),
        }
        for src, vals in source_map.items()
    ]

    tier_counts = [
        {"tier": "Hot", "count": sum(1 for l in leads if l["lead_tier"] == "Hot")},
        {"tier": "Warm", "count": sum(1 for l in leads if l["lead_tier"] == "Warm")},
        {"tier": "Cold", "count": sum(1 for l in leads if l["lead_tier"] == "Cold")},
    ]

    return {
        "kpis": {
            "total_leads": total_leads,
            "hot_leads": hot_leads,
            "avg_conversion_prob": avg_conv,
            "projected_pipeline_usd": total_pipeline,
            "active_campaigns": len(campaigns),
            "scheduled_social_posts": len(social_posts),
            "followup_sequences": len(followups),
        },
        "channel_performance": channel_performance,
        "tier_counts": tier_counts,
        "top_leads": sorted(leads, key=lambda x: x["conversion_probability"], reverse=True)[:5],
        "model_metrics": get_model_metrics(),
    }


@app.get("/api/ml/metrics")
def ml_metrics() -> dict[str, Any]:
    return get_model_metrics()


@app.post("/api/ml/score-lead")
def ml_score_lead(payload: LeadFeatures) -> dict[str, Any]:
    return predict_lead_score(payload.model_dump())


@app.get("/api/leads")
def list_leads(search: str = "", tier: str = "") -> list[dict[str, Any]]:
    conn = get_connection()
    rows = [dict(r) for r in conn.execute("SELECT * FROM leads ORDER BY id DESC").fetchall()]
    conn.close()

    if search.strip():
        q = search.strip().lower()
        rows = [
            r
            for r in rows
            if q in r["contact_name"].lower()
            or q in r["company_name"].lower()
            or q in r["industry"].lower()
            or q in r["lead_code"].lower()
        ]
    if tier.strip() and tier != "All":
        rows = [r for r in rows if r["lead_tier"] == tier]
    return rows


@app.post("/api/leads")
def create_lead(payload: LeadCreate) -> dict[str, Any]:
    data = payload.model_dump()
    pred = predict_lead_score(data)

    conn = get_connection()
    next_num = conn.execute("SELECT COALESCE(MAX(id), 0) + 1 FROM leads").fetchone()[0]
    lead_code = f"GP-2026-{next_num:03d}"

    cur = conn.execute(
        """
        INSERT INTO leads (
            lead_code, contact_name, company_name, email, industry, company_size,
            lead_source, stage, website_visits, email_opens, email_clicks,
            pricing_page_views, demo_requested, days_since_last_touch,
            budget_fit_score, decision_maker_role, social_engagement_score,
            conversion_probability, expected_deal_value, lead_tier
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            lead_code,
            data["contact_name"],
            data["company_name"],
            data["email"],
            data["industry"],
            data["company_size"],
            data["lead_source"],
            data["stage"],
            data["website_visits"],
            data["email_opens"],
            data["email_clicks"],
            data["pricing_page_views"],
            data["demo_requested"],
            data["days_since_last_touch"],
            data["budget_fit_score"],
            data["decision_maker_role"],
            data["social_engagement_score"],
            pred["conversion_probability"],
            pred["expected_deal_value"],
            pred["lead_tier"],
        ),
    )
    conn.commit()
    row = dict(conn.execute("SELECT * FROM leads WHERE id = ?", (cur.lastrowid,)).fetchone())
    conn.close()
    return {"lead": row, "prediction": pred}


@app.patch("/api/leads/{lead_id}/stage")
def update_lead_stage(lead_id: int, payload: LeadStageUpdate) -> dict[str, Any]:
    conn = get_connection()
    cur = conn.execute("UPDATE leads SET stage = ? WHERE id = ?", (payload.stage, lead_id))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Lead not found")
    return {"updated": True, "id": lead_id, "stage": payload.stage}


@app.delete("/api/leads/{lead_id}")
def delete_lead(lead_id: int) -> dict[str, Any]:
    conn = get_connection()
    cur = conn.execute("DELETE FROM leads WHERE id = ?", (lead_id,))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Lead not found")
    return {"deleted": True, "id": lead_id}


@app.post("/api/followups/generate")
def create_followup(payload: FollowUpRequest) -> dict[str, Any]:
    res = generate_followup_sequence(
        lead_name=payload.lead_name,
        company_name=payload.company_name,
        industry=payload.industry,
        lead_tier=payload.lead_tier,
        channel=payload.channel,
        tone=payload.tone,
        goal=payload.goal,
        context_notes=payload.context_notes,
    )
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO followup_sequences (lead_name, company_name, channel, tone, goal, steps_json, ai_provider)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload.lead_name,
            payload.company_name,
            payload.channel,
            payload.tone,
            payload.goal,
            json.dumps(res["steps"]),
            res["ai_provider"],
        ),
    )
    conn.commit()
    res["id"] = cur.lastrowid
    conn.close()
    return res


@app.get("/api/followups")
def list_followups() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM followup_sequences ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["steps"] = json.loads(d.pop("steps_json", "[]"))
        out.append(d)
    return out


@app.post("/api/campaigns/generate")
def create_campaign(payload: CampaignRequest) -> dict[str, Any]:
    blueprint = generate_campaign_blueprint(
        campaign_name=payload.campaign_name,
        product_name=payload.product_name,
        target_audience=payload.target_audience,
        value_proposition=payload.value_proposition,
        goal=payload.goal,
        budget_usd=payload.budget_usd,
        tone=payload.tone,
    )
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO campaigns (campaign_name, product_name, target_audience, goal, budget_usd, blueprint_json, ai_provider)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            payload.campaign_name,
            payload.product_name,
            payload.target_audience,
            payload.goal,
            payload.budget_usd,
            json.dumps(blueprint),
            blueprint["ai_provider"],
        ),
    )
    conn.commit()
    blueprint["id"] = cur.lastrowid
    blueprint["campaign_name"] = payload.campaign_name
    blueprint["budget_usd"] = payload.budget_usd
    conn.close()
    return blueprint


@app.get("/api/campaigns")
def list_campaigns() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = conn.execute("SELECT * FROM campaigns ORDER BY id DESC LIMIT 10").fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["blueprint"] = json.loads(d.pop("blueprint_json", "{}"))
        out.append(d)
    return out


@app.post("/api/content/generate")
def create_content(payload: ContentAssistRequest) -> dict[str, Any]:
    return generate_marketing_content(
        content_type=payload.content_type,
        topic=payload.topic,
        target_audience=payload.target_audience,
        keywords=payload.keywords,
        tone=payload.tone,
    )


@app.get("/api/social/posts")
def list_social_posts() -> list[dict[str, Any]]:
    conn = get_connection()
    rows = [dict(r) for r in conn.execute("SELECT * FROM social_posts ORDER BY id DESC").fetchall()]
    conn.close()
    return rows


@app.post("/api/social/generate")
def create_social_post(payload: SocialGenerateRequest) -> dict[str, Any]:
    post = generate_social_post(
        platform=payload.platform,
        day_label=payload.day_label,
        topic=payload.topic,
        product_context=payload.product_context,
        tone=payload.tone,
    )
    conn = get_connection()
    cur = conn.execute(
        """
        INSERT INTO social_posts (platform, day_label, topic, caption, hashtags, best_time, status, engagement_score)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            post["platform"],
            post["day_label"],
            post["topic"],
            post["caption"],
            post["hashtags"],
            post["best_time"],
            post["status"],
            post["engagement_score"],
        ),
    )
    conn.commit()
    post["id"] = cur.lastrowid
    conn.close()
    return post


@app.patch("/api/social/posts/{post_id}")
def update_social_status(post_id: int, payload: SocialStatusUpdate) -> dict[str, Any]:
    conn = get_connection()
    cur = conn.execute("UPDATE social_posts SET status = ? WHERE id = ?", (payload.status, post_id))
    conn.commit()
    conn.close()
    if cur.rowcount == 0:
        raise HTTPException(status_code=404, detail="Post not found")
    return {"updated": True, "id": post_id, "status": payload.status}


@app.get("/api/integrations/fx/{base}")
async def fx_rates(base: str = "USD") -> dict[str, Any]:
    return await fetch_fx_rates(base)
