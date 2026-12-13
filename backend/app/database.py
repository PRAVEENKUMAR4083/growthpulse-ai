"""SQLite persistence layer for GrowthPulse AI."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "growthpulse.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS leads (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_code TEXT UNIQUE NOT NULL,
            contact_name TEXT NOT NULL,
            company_name TEXT NOT NULL,
            email TEXT NOT NULL,
            industry TEXT NOT NULL,
            company_size TEXT NOT NULL,
            lead_source TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT 'Qualified',
            website_visits INTEGER NOT NULL,
            email_opens INTEGER NOT NULL,
            email_clicks INTEGER NOT NULL,
            pricing_page_views INTEGER NOT NULL,
            demo_requested INTEGER NOT NULL,
            days_since_last_touch INTEGER NOT NULL,
            budget_fit_score REAL NOT NULL,
            decision_maker_role INTEGER NOT NULL,
            social_engagement_score REAL NOT NULL,
            conversion_probability REAL DEFAULT 0.0,
            expected_deal_value REAL DEFAULT 0.0,
            lead_tier TEXT DEFAULT 'Warm',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS followup_sequences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lead_name TEXT NOT NULL,
            company_name TEXT NOT NULL,
            channel TEXT NOT NULL,
            tone TEXT NOT NULL,
            goal TEXT NOT NULL,
            steps_json TEXT NOT NULL,
            ai_provider TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS campaigns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            campaign_name TEXT NOT NULL,
            product_name TEXT NOT NULL,
            target_audience TEXT NOT NULL,
            goal TEXT NOT NULL,
            budget_usd REAL NOT NULL,
            blueprint_json TEXT NOT NULL,
            ai_provider TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS social_posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            platform TEXT NOT NULL,
            day_label TEXT NOT NULL,
            topic TEXT NOT NULL,
            caption TEXT NOT NULL,
            hashtags TEXT NOT NULL,
            best_time TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Scheduled',
            engagement_score INTEGER NOT NULL DEFAULT 82,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    conn.commit()
    conn.close()


def seed_initial_data(predict_fn) -> None:
    conn = get_connection()

    if conn.execute("SELECT COUNT(*) FROM leads").fetchone()[0] == 0:
        starter_leads: list[dict[str, Any]] = [
            {
                "lead_code": "GP-2026-001",
                "contact_name": "Neha Kapoor",
                "company_name": "CloudNova Systems",
                "email": "neha.kapoor@cloudnova.io",
                "industry": "SaaS & Cloud",
                "company_size": "Enterprise (500+)",
                "lead_source": "Product Trial",
                "stage": "Proposal",
                "website_visits": 16,
                "email_opens": 9,
                "email_clicks": 5,
                "pricing_page_views": 5,
                "demo_requested": 1,
                "days_since_last_touch": 1,
                "budget_fit_score": 88.0,
                "decision_maker_role": 1,
                "social_engagement_score": 82.0,
            },
            {
                "lead_code": "GP-2026-002",
                "contact_name": "Arjun Malhotra",
                "company_name": "PayStream FinTech",
                "email": "arjun.m@paystream.in",
                "industry": "FinTech",
                "company_size": "Mid-Market (51-500)",
                "lead_source": "Referral",
                "stage": "Qualified",
                "website_visits": 12,
                "email_opens": 7,
                "email_clicks": 4,
                "pricing_page_views": 4,
                "demo_requested": 1,
                "days_since_last_touch": 3,
                "budget_fit_score": 81.0,
                "decision_maker_role": 1,
                "social_engagement_score": 74.0,
            },
            {
                "lead_code": "GP-2026-003",
                "contact_name": "Meera Iyer",
                "company_name": "ShopCraft Retail",
                "email": "meera@shopcraft.com",
                "industry": "E-Commerce",
                "company_size": "Mid-Market (51-500)",
                "lead_source": "Webinar",
                "stage": "Nurture",
                "website_visits": 8,
                "email_opens": 5,
                "email_clicks": 2,
                "pricing_page_views": 2,
                "demo_requested": 0,
                "days_since_last_touch": 7,
                "budget_fit_score": 66.0,
                "decision_maker_role": 1,
                "social_engagement_score": 68.0,
            },
            {
                "lead_code": "GP-2026-004",
                "contact_name": "Vikram Desai",
                "company_name": "MedPulse Clinics",
                "email": "vikram@medpulse.org",
                "industry": "Healthcare Tech",
                "company_size": "Startup (1-50)",
                "lead_source": "Cold Outbound",
                "stage": "New",
                "website_visits": 3,
                "email_opens": 1,
                "email_clicks": 0,
                "pricing_page_views": 0,
                "demo_requested": 0,
                "days_since_last_touch": 19,
                "budget_fit_score": 44.0,
                "decision_maker_role": 0,
                "social_engagement_score": 38.0,
            },
            {
                "lead_code": "GP-2026-005",
                "contact_name": "Siddharth Rao",
                "company_name": "LearnSphere Labs",
                "email": "sid@learnsphere.edu",
                "industry": "EdTech",
                "company_size": "Mid-Market (51-500)",
                "lead_source": "LinkedIn Ads",
                "stage": "Proposal",
                "website_visits": 14,
                "email_opens": 8,
                "email_clicks": 4,
                "pricing_page_views": 3,
                "demo_requested": 1,
                "days_since_last_touch": 2,
                "budget_fit_score": 79.0,
                "decision_maker_role": 1,
                "social_engagement_score": 85.0,
            },
            {
                "lead_code": "GP-2026-006",
                "contact_name": "Divya Krishnan",
                "company_name": "ForgeWorks Robotics",
                "email": "divya@forgeworks.ai",
                "industry": "Manufacturing",
                "company_size": "Enterprise (500+)",
                "lead_source": "Organic Search",
                "stage": "Qualified",
                "website_visits": 9,
                "email_opens": 4,
                "email_clicks": 2,
                "pricing_page_views": 2,
                "demo_requested": 0,
                "days_since_last_touch": 5,
                "budget_fit_score": 73.0,
                "decision_maker_role": 1,
                "social_engagement_score": 61.0,
            },
        ]

        for l in starter_leads:
            pred = predict_fn(l)
            conn.execute(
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
                    l["lead_code"],
                    l["contact_name"],
                    l["company_name"],
                    l["email"],
                    l["industry"],
                    l["company_size"],
                    l["lead_source"],
                    l["stage"],
                    l["website_visits"],
                    l["email_opens"],
                    l["email_clicks"],
                    l["pricing_page_views"],
                    l["demo_requested"],
                    l["days_since_last_touch"],
                    l["budget_fit_score"],
                    l["decision_maker_role"],
                    l["social_engagement_score"],
                    pred["conversion_probability"],
                    pred["expected_deal_value"],
                    pred["lead_tier"],
                ),
            )

    if conn.execute("SELECT COUNT(*) FROM social_posts").fetchone()[0] == 0:
        starter_posts = [
            (
                "LinkedIn",
                "Mon · Week 1",
                "AI Lead Scoring ROI Breakdown",
                "Most B2B teams waste 60% of sales bandwidth chasing cold leads. Here is how behavioral ML scoring surfaces high-intent buyers 3x faster—with zero manual guesswork.",
                "#B2BGrowth #AILeadScoring #RevOps #MarketingAutomation",
                "09:30 AM IST",
                "Published",
                91,
            ),
            (
                "X (Twitter)",
                "Wed · Week 1",
                "3 Signals That Predict Demo Conversion",
                "1) 3+ pricing page visits in 7 days\n2) Trial workspace activation\n3) Decision-maker email click-through\n\nCombine all three with automated follow-ups and watch pipeline velocity jump.",
                "#SaaSGrowth #DemandGen #AI",
                "06:00 PM IST",
                "Scheduled",
                86,
            ),
            (
                "Instagram",
                "Fri · Week 1",
                "Before vs After AI Campaign Automation",
                "Swipe to see how one 5-minute product brief turns into LinkedIn ads, SEO blog outlines, and a 7-day nurture sequence inside GrowthPulse AI.",
                "#MarketingTips #GrowthMarketing #StartupIndia #AITools",
                "12:30 PM IST",
                "Draft",
                84,
            ),
        ]
        for row in starter_posts:
            conn.execute(
                """
                INSERT INTO social_posts (platform, day_label, topic, caption, hashtags, best_time, status, engagement_score)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                row,
            )

    conn.commit()
    conn.close()
