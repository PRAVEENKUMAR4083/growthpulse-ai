# GrowthPulse AI — Business Growth & Marketing Automation Platform

> **SVC Buildathon 2026 Submission — Problem Statement 02**  
> An AI-powered Revenue & Marketing Operating System combining Intelligent Lead Management, Scikit-Learn AI Lead Scoring & Deal Forecasting, Automated Multi-Touch Follow-ups, AI Content Marketing, Social Media Planning, Marketing Campaign Generation, and Business Analytics.

---

## Key Modules

1. **Business Analytics Dashboard**: Real-time projected pipeline KPIs, hot-lead indicators, channel acquisition quality charts, ML feature importance ranking, and verified Model Card.
2. **AI Lead Scoring & Intelligent CRM**:
   - Trains a **GradientBoostingClassifier** for lead conversion probability (`Hot` / `Warm` / `Cold`) and a **RandomForestRegressor** for expected deal ARR on a 2,500-lead dataset.
   - Interactive propensity simulator with explainable score drivers, CRM stage pipeline management, and CSV export.
3. **Automated Follow-Up Assistant**: Generates 3-step personalized Email, LinkedIn DM, and WhatsApp outreach sequences linked directly to CRM lead intent signals.
4. **AI Marketing Campaign Generator**: Synthesizes multi-channel budget allocations, ad copy variants (LinkedIn, Google Search, Meta), landing page hero copy, and projected CPL/pipeline ROI with live FX conversion (`open.er-api.com`).
5. **AI Content Marketing Assistant**: Drafts SEO-scored blog posts, case studies, newsletters, and metadata.
6. **Social Media Content Planner**: Platform-specific post generator and interactive `Draft → Scheduled → Published` calendar persisted in SQLite.

---

## Quick Start

### 1. Environment Setup
```bash
cp .env.example .env
```
*(Optional: add `GEMINI_API_KEY` for live Gemini generative enrichment. The platform also runs 100% locally via its Scikit-Learn models and deterministic Growth AI engine.)*

### 2. Backend (`backend/`)
```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python ml/train_models.py
uvicorn app.main:app --reload --port 8001
```

### 3. Frontend (`frontend/`)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5174` in your browser.
