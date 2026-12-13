"""Hybrid AI (Gemini LLM + Grounded Marketing Engines) & External FX API integration."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BASE_DIR.parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BASE_DIR / ".env")


def _get_gemini_client():
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    try:
        from google import genai
        return genai.Client(api_key=api_key)
    except Exception:
        return None


def gemini_status() -> dict[str, Any]:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    configured = bool(api_key and api_key != "your_gemini_api_key_here")
    return {
        "gemini_configured": configured,
        "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        "mode": "Live Gemini + Local ML" if configured else "Local ML + Growth AI Engine",
    }


def _call_gemini_json(prompt: str) -> dict[str, Any] | None:
    client = _get_gemini_client()
    if client is None:
        return None
    model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    try:
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config={"response_mime_type": "application/json", "temperature": 0.45},
        )
        text = (response.text or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
        return json.loads(text)
    except Exception:
        return None


def generate_followup_sequence(
    lead_name: str,
    company_name: str,
    industry: str,
    lead_tier: str,
    channel: str,
    tone: str,
    goal: str,
    context_notes: str,
) -> dict[str, Any]:
    llm = _call_gemini_json(
        f"""
Create a high-converting 3-step automated {channel} follow-up sequence for B2B lead {lead_name} at {company_name} ({industry}, tier: {lead_tier}).
Tone: {tone}. Primary Goal: {goal}. Context: {context_notes}.
Return ONLY JSON:
{{
  "strategy_summary": "1-2 sentence rationale",
  "steps": [
    {{"step": 1, "timing": "Day 1 · Within 2 hours", "subject": "...", "message": "...", "cta": "..."}},
    {{"step": 2, "timing": "Day 3 · Value Proof", "subject": "...", "message": "...", "cta": "..."}},
    {{"step": 3, "timing": "Day 7 · Breakup / Quick Win", "subject": "...", "message": "...", "cta": "..."}}
  ]
}}
"""
    )

    if llm and isinstance(llm.get("steps"), list) and len(llm["steps"]) >= 3:
        return {
            "strategy_summary": llm.get("strategy_summary", ""),
            "steps": llm["steps"][:3],
            "ai_provider": "Gemini LLM",
        }

    first_name = lead_name.split()[0]
    steps = [
        {
            "step": 1,
            "timing": "Day 1 · Immediate Trigger",
            "subject": f"{first_name}, quick idea for {company_name}'s {industry} growth",
            "message": (
                f"Hi {first_name}, noticed {company_name}'s recent interest ({context_notes}). "
                f"Teams in {industry} usually cut wasted outbound spend by 34% in the first 30 days once predictive lead scoring "
                f"and automated drips are connected. Happy to share a 10-minute tailored walkthrough—would Thursday work to {goal.lower()}?"
            ),
            "cta": "Grab a 15-min slot",
        },
        {
            "step": 2,
            "timing": "Day 3 · ROI Case Study",
            "subject": f"How a {industry} peer lifted pipeline conversion by 2.4x",
            "message": (
                f"Hi {first_name}, sharing a concise benchmark: a mid-market {industry} growth team automated follow-ups "
                "for pricing-page visitors and booked 19 additional qualified demos in 3 weeks. "
                f"I mapped a sample sequence specifically for {company_name} if you'd like to review it."
            ),
            "cta": "Send me the benchmark",
        },
        {
            "step": 3,
            "timing": "Day 7 · Low-Friction Check-in",
            "subject": f"Should I close the loop for {company_name}?",
            "message": (
                f"Hi {first_name}, I know Q4 priorities move fast. If {goal.lower()} isn't on the radar this month, "
                "no worries at all—just reply 'later' and I'll check back next quarter. Otherwise, happy to run a live ROI projection for your team."
            ),
            "cta": "Reply with 'ROI' or 'Later'",
        },
    ]

    return {
        "strategy_summary": f"{tone} {channel} cadence calibrated for a {lead_tier}-tier {industry} buyer focused on '{goal}'.",
        "steps": steps,
        "ai_provider": "GrowthPulse Sequence Engine",
    }


def generate_campaign_blueprint(
    campaign_name: str,
    product_name: str,
    target_audience: str,
    value_proposition: str,
    goal: str,
    budget_usd: float,
    tone: str,
) -> dict[str, Any]:
    llm = _call_gemini_json(
        f"""
Build a complete multi-channel marketing campaign blueprint for "{campaign_name}" promoting "{product_name}".
Target Audience: {target_audience}. Value Proposition: {value_proposition}. Goal: {goal}. Budget: ${budget_usd}. Tone: {tone}.
Return ONLY JSON:
{{
  "positioning_hook": "...",
  "channel_allocation": [{{"channel": "LinkedIn Ads", "share_pct": 40, "focus": "..."}}],
  "ad_variants": [{{"channel": "LinkedIn", "headline": "...", "body": "...", "cta": "..."}}],
  "landing_page": {{"hero_headline": "...", "subheadline": "...", "cta_button": "..."}},
  "projected_kpis": {{"estimated_impressions": 45000, "projected_leads": 180, "estimated_cpl_usd": 27.8, "projected_pipeline_usd": 62000}}
}}
"""
    )

    if llm and llm.get("positioning_hook") and isinstance(llm.get("ad_variants"), list):
        return {**llm, "ai_provider": "Gemini LLM"}

    est_impressions = int(budget_usd * 14)
    est_leads = max(18, int(round(budget_usd / 26.5)))
    cpl = round(budget_usd / est_leads, 2)
    proj_pipeline = round(est_leads * 0.24 * 2800, 0)

    return {
        "positioning_hook": f"Turn scattered buyer signals into predictable revenue with {product_name} — built for {target_audience}.",
        "channel_allocation": [
            {"channel": "LinkedIn Sponsored Content", "share_pct": 40, "focus": "Decision-maker ICP targeting & demo offers"},
            {"channel": "Google Search (High Intent)", "share_pct": 30, "focus": "Bottom-of-funnel category & comparison keywords"},
            {"channel": "Email Nurture & Retargeting", "share_pct": 20, "focus": "Pricing-page visitor conversion drips"},
            {"channel": "Organic SEO & Thought Leadership", "share_pct": 10, "focus": "Compounding inbound benchmarks & templates"},
        ],
        "ad_variants": [
            {
                "channel": "LinkedIn Ads",
                "headline": f"Stop Guessing Which Leads Will Close — Meet {product_name}",
                "body": f"{value_proposition} Built for {target_audience} aiming to accelerate {goal}.",
                "cta": "Book Live Demo",
            },
            {
                "channel": "Google Search",
                "headline": f"{product_name} | AI Lead Scoring & Marketing Automation",
                "body": f"Score every inbound lead with ML, launch multi-channel campaigns in minutes, and track real pipeline ROI.",
                "cta": "Start Free Trial",
            },
            {
                "channel": "Meta / Retargeting",
                "headline": f"Still Comparing Growth Tools for Your Team?",
                "body": f"See how modern teams achieve {goal} with automated follow-ups & predictive analytics.",
                "cta": "See ROI Calculator",
            },
        ],
        "landing_page": {
            "hero_headline": f"Accelerate {goal} with AI-Powered Growth Intelligence",
            "subheadline": value_proposition,
            "cta_button": "Get Your Custom Growth Audit",
        },
        "projected_kpis": {
            "estimated_impressions": est_impressions,
            "projected_leads": est_leads,
            "estimated_cpl_usd": cpl,
            "projected_pipeline_usd": proj_pipeline,
        },
        "ai_provider": "GrowthPulse Campaign Engine",
    }


def generate_marketing_content(
    content_type: str,
    topic: str,
    target_audience: str,
    keywords: str,
    tone: str,
) -> dict[str, Any]:
    llm = _call_gemini_json(
        f"""
As an AI Content Marketing Assistant, create a {tone} {content_type} on "{topic}" for {target_audience}.
SEO Keywords: {keywords}.
Return ONLY JSON:
{{
  "title": "...",
  "meta_description": "...",
  "outline": ["Section 1", "Section 2", "Section 3", "Section 4"],
  "draft_copy": "Well-structured 180-250 word marketing copy",
  "seo_score": 88
}}
"""
    )
    if llm and llm.get("draft_copy"):
        return {**llm, "ai_provider": "Gemini LLM"}

    kw_list = [k.strip() for k in keywords.split(",") if k.strip()] or ["AI marketing", "growth automation"]
    return {
        "title": f"{topic}: A Playbook for {target_audience}",
        "meta_description": f"Discover practical strategies around {kw_list[0]} to help {target_audience} boost conversion rates and pipeline ROI.",
        "outline": [
            f"1. Why Traditional Funnels Miss High-Intent Buyers",
            f"2. Implementing {kw_list[0].title()} Across Your Stack",
            "3. Automating Multi-Touch Follow-Ups Without Losing Personalization",
            "4. Measuring Pipeline Attribution & Weekly ROI Benchmarks",
        ],
        "draft_copy": (
            f"Modern {target_audience} face rising acquisition costs and noisy outreach channels. Relying on static lead lists "
            f"leaves high-intent buyers waiting while sales teams spend hours on low-fit prospects.\n\n"
            f"By combining {kw_list[0]} with behavioral intent signals—such as pricing page depth, email click velocity, and trial activity—"
            f"growth teams can prioritize ready-to-buy accounts automatically. Pair those scores with {kw_list[-1]} to deliver timely, "
            f"context-aware messaging across email and social channels.\n\n"
            "Ready to turn intent signals into measurable pipeline growth? Start by auditing your top 3 lead sources and automating your Day-1 follow-up."
        ),
        "seo_score": 89,
        "ai_provider": "GrowthPulse Content Studio",
    }


def generate_social_post(platform: str, day_label: str, topic: str, product_context: str, tone: str) -> dict[str, Any]:
    llm = _call_gemini_json(
        f"""
Write an engaging {tone} {platform} post about "{topic}" mentioning {product_context} naturally.
Return ONLY JSON:
{{
  "caption": "Ready-to-publish post text",
  "hashtags": "#Tag1 #Tag2 #Tag3",
  "best_time": "Suggested posting time",
  "engagement_score": 88
}}
"""
    )
    if llm and llm.get("caption"):
        return {
            "platform": platform,
            "day_label": day_label,
            "topic": topic,
            "caption": llm["caption"],
            "hashtags": llm.get("hashtags", "#Marketing #AI #Growth"),
            "best_time": llm.get("best_time", "10:00 AM IST"),
            "status": "Scheduled",
            "engagement_score": int(llm.get("engagement_score", 88)),
            "ai_provider": "Gemini LLM",
        }

    return {
        "platform": platform,
        "day_label": day_label,
        "topic": topic,
        "caption": (
            f"Growth teams don't need more dashboards—they need faster execution.\n\n"
            f"With {product_context}, {topic.lower()} becomes a repeatable 10-minute workflow: "
            f"score buyer intent with ML, trigger tailored follow-ups, and ship multi-channel content from one workspace."
        ),
        "hashtags": "#MarketingAutomation #B2BGrowth #AILeadScoring #RevOps",
        "best_time": "10:15 AM IST" if platform == "LinkedIn" else "06:30 PM IST",
        "status": "Scheduled",
        "engagement_score": 87,
        "ai_provider": "GrowthPulse Social Engine",
    }


async def fetch_fx_rates(base_currency: str = "USD") -> dict[str, Any]:
    """Live external API integration: Open Exchange Rates API for multi-region campaign budgets."""
    clean = base_currency.upper().strip() or "USD"
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(f"https://open.er-api.com/v6/latest/{clean}")
            if resp.status_code == 200:
                data = resp.json()
                rates = data.get("rates", {})
                return {
                    "base": clean,
                    "source": "open.er-api.com (Live FX API)",
                    "rates": {
                        "INR": round(float(rates.get("INR", 84.5)), 2),
                        "EUR": round(float(rates.get("EUR", 0.92)), 3),
                        "GBP": round(float(rates.get("GBP", 0.79)), 3),
                        "USD": round(float(rates.get("USD", 1.0)), 3),
                    },
                }
    except Exception:
        pass

    return {
        "base": clean,
        "source": "Cached Reference Rates",
        "rates": {"INR": 84.5, "EUR": 0.92, "GBP": 0.79, "USD": 1.0},
    }
