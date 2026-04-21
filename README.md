# Churn Signal Agent — AI Agent

> AI PM Portfolio Project · Built by Mark

An AI agent that identifies at-risk users from behavioral signals and generates personalized re-engagement strategies — before they cancel.

**[🚀 Live Demo →](https://churn-agent-erurmaqxypgybzrgvpq4lb.streamlit.app/)**

---

## What It Does

1. Reads user behavioral data from any CSV
2. Scores each user on a 0–100 churn risk scale using 5 behavioral signals
3. Segments users into Critical / High / Medium / Low risk tiers
4. Sends at-risk users to LLM (Groq or GPT-4o) for personalized re-engagement strategies
5. Outputs a 3-sheet Excel report ready for the retention team

## Output

| Sheet | Contents |
|-------|----------|
| 📊 Dashboard | All users ranked by churn score with risk tier |
| 🎯 Re-engagement Playbook | AI-generated hypothesis, action, channel, and draft message per at-risk user |
| 📋 Raw Data | All users with scores and signals |

## Churn Scoring Signals

| Signal | Weight |
|--------|--------|
| Days since last session (≥21d) | 35 pts |
| Session frequency decline (≥60%) | 30 pts |
| Skip rate (≥75%) | 20 pts |
| Zero playlist saves | 10 pts |
| Zero search queries | 5 pts |

## Run Locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=gsk_...

# Web app
streamlit run app.py

# CLI
python churn_agent.py sample_users.csv --provider groq
```

## Input CSV Format

Required columns: `user_id`, `subscription_months`, `plan`, `platform`,
`days_since_last_session`, `sessions_last_30d`, `sessions_prev_30d`,
`avg_skip_rate`, `playlist_saves_last_30d`, `search_queries_last_30d`, `top_genre`

## Cost

~$0.01–0.05 per run with Groq (free tier). Runs in under 15 seconds.

## Tech Stack

- **Python** — scoring logic and agent orchestration
- **Groq (Llama 3.3-70B) / OpenAI GPT-4o** — re-engagement strategy generation
- **openpyxl** — Excel report generation
- **Streamlit** — web interface

---

*Part of my AI PM portfolio. See also: [FinSight.ai](https://finsight-ai-tawny.vercel.app) · [Feedback Synthesizer](https://feedback-synthesizergit-paqd5xqee53zstpuuvgzdc.streamlit.app)*
