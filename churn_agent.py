"""
Churn Signal Agent
Scores users by churn risk using behavioral signals, then calls
OpenAI / Groq to generate personalized re-engagement strategies.
"""

import json
import os
import sys

import pandas as pd
from openai import OpenAI

# ── PROVIDERS ──────────────────────────────────────────────────────────────────

PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "env_key": "GROQ_API_KEY",
    },
    "openai": {
        "base_url": None,
        "model": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
    },
}

# Users sent to the LLM per run: the riskiest first, sized for the free Groq tier.
AI_LIMIT = 12


# Groq retired llama-3.3-70b-versatile on 2026-08-16; gpt-oss-120b is its replacement.
# The free Groq tier allows 8K tokens per minute, so reasoning is kept short.
def _extra(provider: str) -> dict:
    if provider == "groq":
        return {"extra_body": {"reasoning_effort": "low", "max_completion_tokens": 4000}}
    return {}

# ── PROMPTS ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a senior product manager at a music streaming company.
You receive a list of at-risk users with their behavioral signals and churn scores.
For each user, generate a personalized re-engagement strategy.

Return ONLY valid JSON in this exact shape:
{
  "strategies": [
    {
      "user_id": "USR0001",
      "risk_tier": "Critical",
      "churn_score": 82,
      "top_signals": ["21 days inactive", "skip rate 88%", "0 playlist saves"],
      "hypothesis": "One-sentence explanation of WHY this user is likely churning",
      "action": "Specific re-engagement action to trigger (be concrete, not generic)",
      "channel": "push_notification | email | in-app",
      "message": "Draft of the actual message to send to the user (personalized, 1-2 sentences)"
    }
  ]
}
"""

USER_PROMPT = """Analyze these {n} at-risk users and generate re-engagement strategies.

Users:
{users_json}

Rules:
- hypothesis must reference their specific signals, not generic text
- action must be a concrete product or marketing action (e.g. "surface a new {{genre}} playlist", "offer 1-month discount", "send Wrapped preview")
- message must feel personal — reference their top genre or listening behavior
- channel: pick the most appropriate one based on recency and engagement level
"""

# ── SCORING ────────────────────────────────────────────────────────────────────

def score_user(row: dict) -> tuple[int, list[str]]:
    """Return (churn_score 0-100, list of triggered signal labels)."""
    score = 0
    signals = []

    # 1. Recency
    days = row["days_since_last_session"]
    if days >= 21:
        score += 35
        signals.append(f"{days} days inactive")
    elif days >= 14:
        score += 22
        signals.append(f"{days} days inactive")
    elif days >= 7:
        score += 10
        signals.append(f"{days} days since last session")

    # 2. Session frequency trend
    prev = row["sessions_prev_30d"]
    curr = row["sessions_last_30d"]
    if prev > 0:
        decline = (prev - curr) / prev
        if decline >= 0.60:
            score += 30
            signals.append(f"sessions dropped {round(decline*100)}% vs prior month")
        elif decline >= 0.30:
            score += 15
            signals.append(f"sessions down {round(decline*100)}% vs prior month")

    # 3. Skip rate
    skip = row["avg_skip_rate"]
    if skip >= 0.75:
        score += 20
        signals.append(f"skip rate {round(skip*100)}%")
    elif skip >= 0.55:
        score += 10
        signals.append(f"skip rate {round(skip*100)}%")

    # 4. Playlist saves
    saves = row["playlist_saves_last_30d"]
    if saves == 0:
        score += 10
        signals.append("0 playlist saves this month")
    elif saves <= 1:
        score += 5
        signals.append("almost no playlist saves")

    # 5. Search queries
    searches = row["search_queries_last_30d"]
    if searches == 0:
        score += 5
        signals.append("no searches this month")

    return min(score, 100), signals


def risk_tier(score: int) -> str:
    if score >= 70:
        return "Critical"
    if score >= 50:
        return "High"
    if score >= 30:
        return "Medium"
    return "Low"


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    results = [score_user(row) for row in df.to_dict("records")]
    df = df.copy()
    df["churn_score"] = [r[0] for r in results]
    df["top_signals"] = [r[1] for r in results]
    df["risk_tier"] = df["churn_score"].apply(risk_tier)
    df = df.sort_values("churn_score", ascending=False).reset_index(drop=True)
    return df


# ── LLM ANALYSIS ───────────────────────────────────────────────────────────────

def build_client(api_key: str, provider: str = "groq") -> tuple:
    cfg = PROVIDERS.get(provider, PROVIDERS["groq"])
    kwargs = {"api_key": api_key}
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    return OpenAI(**kwargs), cfg["model"]


def analyze_at_risk_users(df: pd.DataFrame, api_key: str, provider: str = "groq") -> list[dict]:
    """Send Critical + High users to LLM for personalized strategies."""
    at_risk = df[df["risk_tier"].isin(["Critical", "High"])].head(AI_LIMIT)

    if at_risk.empty:
        return []

    users_payload = []
    for _, row in at_risk.iterrows():
        users_payload.append({
            "user_id": row["user_id"],
            "churn_score": int(row["churn_score"]),
            "risk_tier": row["risk_tier"],
            "top_signals": row["top_signals"],
            "subscription_months": int(row["subscription_months"]),
            "plan": row["plan"],
            "platform": row["platform"],
            "top_genre": row["top_genre"],
            "days_since_last_session": int(row["days_since_last_session"]),
            "sessions_last_30d": int(row["sessions_last_30d"]),
            "avg_skip_rate": float(row["avg_skip_rate"]),
        })

    client, model = build_client(api_key, provider)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(
                n=len(users_payload),
                users_json=json.dumps(users_payload),
            )},
        ],
        temperature=0.3,
        response_format={"type": "json_object"},
        **_extra(provider),
    )

    result = json.loads(response.choices[0].message.content or "{}")
    return result.get("strategies", [])


# ── EXCEL OUTPUT ───────────────────────────────────────────────────────────────

def build_excel(df: pd.DataFrame, strategies: list[dict], output_path: str):
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
    from openpyxl.utils import get_column_letter

    wb = Workbook()

    INDIGO = "4F46E5"
    WHITE  = "FFFFFF"
    CRITICAL_BG = "FEE2E2"
    HIGH_BG     = "FEF3C7"
    MEDIUM_BG   = "DBEAFE"
    LOW_BG      = "DCFCE7"
    TIER_COLORS = {"Critical": CRITICAL_BG, "High": HIGH_BG, "Medium": MEDIUM_BG, "Low": LOW_BG}

    thin = Border(
        left=Side(style="thin", color="E5E7EB"),
        right=Side(style="thin", color="E5E7EB"),
        top=Side(style="thin", color="E5E7EB"),
        bottom=Side(style="thin", color="E5E7EB"),
    )

    def header_cell(ws, row, col, value):
        c = ws.cell(row=row, column=col, value=value)
        c.font = Font(bold=True, color=WHITE, size=11)
        c.fill = PatternFill("solid", fgColor=INDIGO)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = thin
        return c

    def data_cell(ws, row, col, value, bg=None, bold=False, wrap=False):
        c = ws.cell(row=row, column=col, value=value)
        c.font = Font(bold=bold, size=10)
        if bg:
            c.fill = PatternFill("solid", fgColor=bg)
        c.alignment = Alignment(horizontal="left", vertical="center", wrap_text=wrap)
        c.border = thin
        return c

    # ── Sheet 1: Dashboard ─────────────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "📊 Dashboard"
    ws1.row_dimensions[1].height = 40

    counts = df["risk_tier"].value_counts()
    total = len(df)
    critical = counts.get("Critical", 0)
    high = counts.get("High", 0)
    avg_score = round(df["churn_score"].mean(), 1)

    ws1["A1"] = "Churn Signal Agent — Risk Dashboard"
    ws1["A1"].font = Font(bold=True, size=14, color=INDIGO)

    summary_headers = ["Total Users", "Critical", "High Risk", "Avg Churn Score"]
    summary_values  = [total, critical, high, avg_score]
    for i, (h, v) in enumerate(zip(summary_headers, summary_values), start=1):
        header_cell(ws1, 3, i, h)
        data_cell(ws1, 4, i, v, bold=True)

    headers = ["User ID", "Plan", "Platform", "Top Genre", "Days Inactive",
               "Sessions (30d)", "Skip Rate", "Saves", "Churn Score", "Risk Tier"]
    for i, h in enumerate(headers, start=1):
        header_cell(ws1, 6, i, h)

    for r_idx, (_, row) in enumerate(df.iterrows(), start=7):
        tier = row["risk_tier"]
        bg = TIER_COLORS.get(tier)
        vals = [
            row["user_id"], row["plan"], row["platform"], row["top_genre"],
            row["days_since_last_session"], row["sessions_last_30d"],
            f"{round(row['avg_skip_rate']*100)}%", row["playlist_saves_last_30d"],
            int(row["churn_score"]), tier,
        ]
        for c_idx, v in enumerate(vals, start=1):
            bold = c_idx in (9, 10)
            data_cell(ws1, r_idx, c_idx, v, bg=bg, bold=bold)

    for i in range(1, 11):
        ws1.column_dimensions[get_column_letter(i)].width = 16

    # ── Sheet 2: Re-engagement Playbook ───────────────────────────────────────
    ws2 = wb.create_sheet("🎯 Re-engagement Playbook")
    ws2.row_dimensions[1].height = 40

    ws2["A1"] = "AI-Generated Re-engagement Strategies — Critical & High Risk Users"
    ws2["A1"].font = Font(bold=True, size=13, color=INDIGO)

    strat_headers = ["User ID", "Risk Tier", "Churn Score", "Top Signals",
                     "Churn Hypothesis", "Recommended Action", "Channel", "Draft Message"]
    for i, h in enumerate(strat_headers, start=1):
        header_cell(ws2, 3, i, h)

    strat_map = {s["user_id"]: s for s in strategies}

    at_risk = df[df["risk_tier"].isin(["Critical", "High"])]
    for r_idx, (_, row) in enumerate(at_risk.iterrows(), start=4):
        uid = row["user_id"]
        tier = row["risk_tier"]
        bg = TIER_COLORS.get(tier)
        s = strat_map.get(uid, {})
        signals_str = "; ".join(row["top_signals"]) if row["top_signals"] else "—"
        vals = [
            uid, tier, int(row["churn_score"]), signals_str,
            s.get("hypothesis", "—"), s.get("action", "—"),
            s.get("channel", "—"), s.get("message", "—"),
        ]
        for c_idx, v in enumerate(vals, start=1):
            wrap = c_idx in (4, 5, 6, 8)
            bold = c_idx in (2, 3)
            data_cell(ws2, r_idx, c_idx, v, bg=bg, bold=bold, wrap=wrap)

    col_widths = [12, 12, 13, 36, 40, 40, 18, 50]
    for i, w in enumerate(col_widths, start=1):
        ws2.column_dimensions[get_column_letter(i)].width = w
        ws2.row_dimensions[r_idx].height = 60 if r_idx >= 4 else 20

    # ── Sheet 3: Raw Data ──────────────────────────────────────────────────────
    ws3 = wb.create_sheet("📋 Raw Data")
    raw_cols = ["user_id", "subscription_months", "plan", "platform",
                "days_since_last_session", "sessions_last_30d", "sessions_prev_30d",
                "avg_skip_rate", "playlist_saves_last_30d", "search_queries_last_30d",
                "top_genre", "churn_score", "risk_tier"]
    for i, h in enumerate(raw_cols, start=1):
        header_cell(ws3, 1, i, h.replace("_", " ").title())

    for r_idx, (_, row) in enumerate(df.iterrows(), start=2):
        for c_idx, col in enumerate(raw_cols, start=1):
            val = row[col]
            if col == "top_signals":
                val = "; ".join(val) if isinstance(val, list) else val
            data_cell(ws3, r_idx, c_idx, val)

    for i in range(1, len(raw_cols) + 1):
        ws3.column_dimensions[get_column_letter(i)].width = 18

    wb.save(output_path)


# ── CLI ENTRY ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Churn Signal Agent")
    parser.add_argument("csv_path", help="Path to users CSV")
    parser.add_argument("--provider", default="groq", choices=["groq", "openai"])
    parser.add_argument("--output", default="churn_report.xlsx")
    args = parser.parse_args()

    provider_cfg = PROVIDERS[args.provider]
    api_key = os.environ.get(provider_cfg["env_key"])
    if not api_key:
        print(f"Error: set {provider_cfg['env_key']} environment variable")
        sys.exit(1)

    df = pd.read_csv(args.csv_path)
    print(f"Loaded {len(df)} users")

    df = score_dataframe(df)
    print(f"Scored. Critical: {(df.risk_tier=='Critical').sum()}, High: {(df.risk_tier=='High').sum()}")

    print(f"Calling {args.provider} for re-engagement strategies...")
    strategies = analyze_at_risk_users(df, api_key, args.provider)
    print(f"Got {len(strategies)} strategies")

    build_excel(df, strategies, args.output)
    print(f"Report saved to {args.output}")
