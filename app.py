"""
Churn Signal Agent — Streamlit Web App
Upload a CSV of user behavioral data → AI identifies at-risk users → personalized re-engagement strategies
"""

import io
import os
import tempfile

import pandas as pd
import streamlit as st

from churn_agent import score_dataframe, analyze_at_risk_users, build_excel, PROVIDERS, AI_LIMIT


def demo_key(provider: str) -> str:
    """Key stored in Streamlit secrets, so visitors can try the demo without their own."""
    name = "GROQ_API_KEY" if provider == "groq" else "OPENAI_API_KEY"
    try:
        return st.secrets.get(name, "")
    except Exception:
        return ""

# ── PAGE CONFIG ────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Churn Signal Agent",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── STYLES ─────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  .block-container { padding-top: 2rem; max-width: 1200px; }
  h1 { color: #4F46E5 !important; letter-spacing: -1px; }
  h2 { color: #1E1B4B !important; }
  .metric-box {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    border-radius: 10px;
    padding: 16px 20px;
    text-align: center;
  }
  .metric-val { font-size: 28px; font-weight: 800; color: #4F46E5; }
  .metric-lbl { font-size: 11px; color: #6B7280; text-transform: uppercase; letter-spacing: 0.5px; }
  .tier-critical { background:#FEE2E2; color:#DC2626; border-radius:6px; padding:2px 10px; font-weight:700; font-size:12px; }
  .tier-high     { background:#FEF3C7; color:#D97706; border-radius:6px; padding:2px 10px; font-weight:700; font-size:12px; }
  .tier-medium   { background:#DBEAFE; color:#2563EB; border-radius:6px; padding:2px 10px; font-weight:700; font-size:12px; }
  .tier-low      { background:#DCFCE7; color:#16A34A; border-radius:6px; padding:2px 10px; font-weight:700; font-size:12px; }
  .signal-pill {
    display: inline-block;
    background: #F3F4F6;
    color: #374151;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 11px;
    margin: 2px;
  }
</style>
""", unsafe_allow_html=True)

# ── SIDEBAR ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.divider()

    provider = st.radio(
        "AI Provider",
        options=["groq", "openai"],
        format_func=lambda x: "🟢 Groq (Free)" if x == "groq" else "🔵 OpenAI (GPT-4o)",
        index=0,
    )

    key_label = "Groq API Key" if provider == "groq" else "OpenAI API Key"
    key_placeholder = "gsk_..." if provider == "groq" else "sk-..."
    key_help = "Free at console.groq.com" if provider == "groq" else "Requires billing at platform.openai.com"

    api_key = st.text_input(key_label, type="password", placeholder=key_placeholder, help=key_help)
    if not api_key and demo_key(provider):
        api_key = demo_key(provider)
        st.success("Demo key is connected: you can leave this field empty.")

    if provider == "groq":
        st.markdown("👉 Get free key at [console.groq.com](https://console.groq.com)")

    st.divider()
    st.markdown("### 📋 Required CSV Columns")
    st.markdown("""
- `user_id` — unique identifier
- `subscription_months` — tenure
- `plan` — free / premium
- `platform` — iOS / Android / Web
- `days_since_last_session`
- `sessions_last_30d`
- `sessions_prev_30d`
- `avg_skip_rate` — 0.0 to 1.0
- `playlist_saves_last_30d`
- `search_queries_last_30d`
- `top_genre`
""")

    sample_path = os.path.join(os.path.dirname(__file__), "sample_users.csv")
    if os.path.exists(sample_path):
        st.download_button(
            "⬇️ Download Sample CSV",
            data=open(sample_path, "rb").read(),
            file_name="sample_users.csv",
            mime="text/csv",
        )

    st.divider()
    st.markdown("<small>Built by **Mark** · AI PM Portfolio Project</small>", unsafe_allow_html=True)

# ── HEADER ─────────────────────────────────────────────────────────────────────

st.title("📡 Churn Signal Agent")
st.markdown(
    "Upload user behavioral data → AI scores churn risk → get personalized **re-engagement strategies** for at-risk users."
)
st.divider()

# ── FILE UPLOAD ────────────────────────────────────────────────────────────────

uploaded = st.file_uploader(
    "Upload your users CSV",
    type=["csv"],
    help="Must include columns listed in the sidebar",
)

if st.button("▶️ Try with sample data (100 users)"):
    st.session_state["use_sample"] = True

if uploaded:
    df_raw = pd.read_csv(uploaded)
elif st.session_state.get("use_sample") and os.path.exists(sample_path):
    df_raw = pd.read_csv(sample_path)
else:
    st.info("👆 Upload a CSV or click «Try with sample data» to get started.")
    st.stop()

# ── LOAD & VALIDATE ────────────────────────────────────────────────────────────

required = {
    "user_id", "subscription_months", "plan", "platform",
    "days_since_last_session", "sessions_last_30d", "sessions_prev_30d",
    "avg_skip_rate", "playlist_saves_last_30d", "search_queries_last_30d", "top_genre",
}
missing = required - set(df_raw.columns)
if missing:
    st.error(f"Missing columns: {', '.join(sorted(missing))}")
    st.stop()

with st.expander(f"📄 Preview — {len(df_raw)} users loaded", expanded=False):
    st.dataframe(df_raw.head(10), use_container_width=True)

# ── SCORE LOCALLY (no API needed) ──────────────────────────────────────────────

df_scored = score_dataframe(df_raw)

counts   = df_scored["risk_tier"].value_counts()
critical = int(counts.get("Critical", 0))
high     = int(counts.get("High", 0))
medium   = int(counts.get("Medium", 0))
low      = int(counts.get("Low", 0))
avg_score = round(df_scored["churn_score"].mean(), 1)

st.subheader("📊 Risk Overview")
c1, c2, c3, c4, c5 = st.columns(5)
metrics = [
    ("Total Users", len(df_scored)),
    ("🔴 Critical", critical),
    ("🟠 High Risk", high),
    ("🔵 Medium", medium),
    ("Avg Churn Score", f"{avg_score}/100"),
]
for col, (lbl, val) in zip([c1, c2, c3, c4, c5], metrics):
    with col:
        st.markdown(f"""<div class="metric-box">
            <div class="metric-val">{val}</div>
            <div class="metric-lbl">{lbl}</div>
        </div>""", unsafe_allow_html=True)

# ── RISK TABLE ─────────────────────────────────────────────────────────────────

st.divider()
st.subheader("👥 User Risk Table")

tier_tag = {
    "Critical": '<span class="tier-critical">Critical</span>',
    "High":     '<span class="tier-high">High</span>',
    "Medium":   '<span class="tier-medium">Medium</span>',
    "Low":      '<span class="tier-low">Low</span>',
}

# Expander titles are plain text, so the tier is shown with an icon instead of HTML.
TIER_ICON = {"Critical": "🔴", "High": "🟠", "Medium": "🔵", "Low": "🟢"}

filter_tier = st.multiselect(
    "Filter by risk tier",
    options=["Critical", "High", "Medium", "Low"],
    default=["Critical", "High"],
)

df_filtered = df_scored[df_scored["risk_tier"].isin(filter_tier)] if filter_tier else df_scored

display_df = df_filtered[[
    "user_id", "plan", "platform", "top_genre",
    "days_since_last_session", "sessions_last_30d",
    "avg_skip_rate", "playlist_saves_last_30d", "churn_score", "risk_tier"
]].copy()
display_df["avg_skip_rate"] = display_df["avg_skip_rate"].apply(lambda x: f"{round(x*100)}%")

st.dataframe(display_df, use_container_width=True, height=300)

# ── AI RE-ENGAGEMENT ────────────────────────────────────────────────────────────

st.divider()
st.subheader("🤖 AI Re-engagement Strategies")

if not api_key:
    st.warning("Enter your API key in the sidebar to generate personalized re-engagement strategies.")
    st.stop()

run_btn = st.button(
    f"🚀 Generate Strategies for the Top {min(AI_LIMIT, critical + high)} At-Risk Users",
    type="primary",
    use_container_width=True,
    disabled=(critical + high == 0),
)

if critical + high == 0:
    st.success("✅ Great news — no Critical or High risk users found!")
    st.stop()

if not run_btn:
    st.stop()

model_name = "GPT-OSS 120B (Groq)" if provider == "groq" else "GPT-4o"
with st.spinner(f"Analyzing the top {min(AI_LIMIT, critical + high)} at-risk users with {model_name}…"):
    try:
        strategies = analyze_at_risk_users(df_scored, api_key, provider)
    except Exception as e:
        st.error(f"API error: {e}")
        st.stop()

strat_map = {s["user_id"]: s for s in strategies}

# ── STRATEGY CARDS ─────────────────────────────────────────────────────────────

at_risk_df = df_scored[df_scored["risk_tier"].isin(["Critical", "High"])].head(AI_LIMIT)

for i, (_, row) in enumerate(at_risk_df.iterrows(), 1):
    uid = row["user_id"]
    tier = row["risk_tier"]
    s = strat_map.get(uid, {})
    signals = row["top_signals"]

    with st.expander(
        f"{TIER_ICON.get(tier, '')} {tier} · {uid} · Score {int(row['churn_score'])} · {row['top_genre']} · {row['plan'].title()}",
        expanded=(i <= 3),
    ):
        col1, col2 = st.columns([2, 1])

        with col1:
            st.markdown(f"**💡 Hypothesis:** {s.get('hypothesis', '—')}")
            st.markdown(f"**🎯 Action:** {s.get('action', '—')}")
            st.markdown(f"**✉️ Draft Message:** *\"{s.get('message', '—')}\"*")

            if signals:
                pills = " ".join(f'<span class="signal-pill">{sig}</span>' for sig in signals)
                st.markdown(f"**Signals:** {pills}", unsafe_allow_html=True)

        with col2:
            st.markdown(f"**Risk Tier:** {tier_tag.get(tier, tier)}", unsafe_allow_html=True)
            st.markdown(f"**Churn Score:** {int(row['churn_score'])}/100")
            st.markdown(f"**Channel:** `{s.get('channel', '—')}`")
            st.markdown(f"**Days Inactive:** {row['days_since_last_session']}")
            st.markdown(f"**Skip Rate:** {round(row['avg_skip_rate']*100)}%")
            st.markdown(f"**Sessions (30d):** {row['sessions_last_30d']}")

# ── DOWNLOAD ───────────────────────────────────────────────────────────────────

st.divider()
st.subheader("⬇️ Download Full Report")

with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp:
    build_excel(df_scored, strategies, tmp.name)
    with open(tmp.name, "rb") as f:
        excel_bytes = f.read()

st.download_button(
    label="📥 Download Excel Report (3 sheets)",
    data=excel_bytes,
    file_name="churn_signal_report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    use_container_width=True,
    type="primary",
)

st.caption("Dashboard · Re-engagement Playbook · Raw Data with churn scores")
