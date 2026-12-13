"""Pydantic request schemas for GrowthPulse AI."""

from __future__ import annotations

from pydantic import BaseModel, Field


class LeadFeatures(BaseModel):
    industry: str = Field(default="SaaS & Cloud")
    company_size: str = Field(default="Mid-Market (51-500)")
    lead_source: str = Field(default="Product Trial")
    website_visits: int = Field(default=10, ge=0, le=50)
    email_opens: int = Field(default=6, ge=0, le=40)
    email_clicks: int = Field(default=3, ge=0, le=30)
    pricing_page_views: int = Field(default=3, ge=0, le=20)
    demo_requested: int = Field(default=1, ge=0, le=1)
    days_since_last_touch: int = Field(default=2, ge=0, le=90)
    budget_fit_score: float = Field(default=78.0, ge=0.0, le=100.0)
    decision_maker_role: int = Field(default=1, ge=0, le=1)
    social_engagement_score: float = Field(default=75.0, ge=0.0, le=100.0)


class LeadCreate(LeadFeatures):
    contact_name: str = Field(..., min_length=2, max_length=100)
    company_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=120)
    stage: str = Field(default="Qualified")


class LeadStageUpdate(BaseModel):
    stage: str


class FollowUpRequest(BaseModel):
    lead_name: str = Field(default="Neha Kapoor")
    company_name: str = Field(default="CloudNova Systems")
    industry: str = Field(default="SaaS & Cloud")
    lead_tier: str = Field(default="Hot")
    channel: str = Field(default="Email")
    tone: str = Field(default="Consultative")
    goal: str = Field(default="Book a 15-minute discovery demo")
    context_notes: str = Field(default="Visited pricing page 5 times and started a product trial.")


class CampaignRequest(BaseModel):
    campaign_name: str = Field(default="Q4 Enterprise AI Launch")
    product_name: str = Field(default="GrowthPulse AI Suite")
    target_audience: str = Field(default="B2B SaaS Founders, CMOs & RevOps Leads")
    value_proposition: str = Field(default="Automate lead scoring, personalized follow-ups, and multi-channel campaigns in one platform.")
    goal: str = Field(default="Demo Bookings & Qualified Pipeline")
    budget_usd: float = Field(default=5000.0, ge=100.0, le=500000.0)
    tone: str = Field(default="Bold & Data-Driven")


class ContentAssistRequest(BaseModel):
    content_type: str = Field(default="SEO Blog Post")
    topic: str = Field(default="How Predictive AI Lead Scoring Increases SaaS Conversion Rates")
    target_audience: str = Field(default="Growth Marketers & Sales Leaders")
    keywords: str = Field(default="AI lead scoring, marketing automation, pipeline ROI")
    tone: str = Field(default="Authoritative")


class SocialGenerateRequest(BaseModel):
    platform: str = Field(default="LinkedIn")
    day_label: str = Field(default="Tue · Week 2")
    topic: str = Field(default="5 Marketing Automations Every Lean Growth Team Needs")
    product_context: str = Field(default="GrowthPulse AI")
    tone: str = Field(default="Insightful")


class SocialStatusUpdate(BaseModel):
    status: str
