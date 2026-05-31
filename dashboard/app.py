"""LLM Cost Autopilot — Streamlit dashboard.

Run:  streamlit run dashboard/app.py
      (or: python -m streamlit run dashboard/app.py)

Reads from AUDIT_DB_PATH env var (default: data/db/autopilot.sqlite).
Auto-refreshes every 30 seconds when live traffic is flowing.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import os
from pathlib import Path

import streamlit as st

from autopilot.audit.logger import read_recent
from autopilot.audit.metrics import SummaryStats, compute

DB_PATH = Path(os.environ.get("AUDIT_DB_PATH", "data/db/autopilot.sqlite"))
DAYS = 30

st.set_page_config(
    page_title="LLM Cost Autopilot",
    page_icon="🧭",
    layout="wide",
)


st.title("🧭 LLM Cost Autopilot")
st.caption(f"Last {DAYS} days · DB: `{DB_PATH}` · auto-refreshes every 30s")


if not DB_PATH.exists():
    st.warning(
        f"No audit database found at `{DB_PATH}`. "
        "Run some requests through the router first, or use "
        "`python -m scripts.seed_demo_data` to generate sample data."
    )
    st.stop()

rows = read_recent(DB_PATH, days=DAYS)
stats: SummaryStats = compute(rows)

if stats.n_requests == 0:
    st.info("Database exists but contains no requests yet.")
    st.stop()


c1, c2, c3, c4, c5 = st.columns(5)

c1.metric("Total requests", f"{stats.n_requests:,}")
c2.metric(
    "Actual spend",
    f"${stats.total_cost:.4f}",
    help="Sum of all model + judge calls",
)
c3.metric(
    "Baseline (GPT-4o) spend",
    f"${stats.baseline_cost:.4f}",
    help="What the same requests would cost routed to GPT-4o",
)
c4.metric(
    "💰 Savings",
    f"${stats.total_savings:.4f}",
    delta=f"{stats.savings_pct:.1f}% vs baseline",
    delta_color="normal",
)
c5.metric(
    "Escalation rate",
    f"{stats.escalation_rate:.1%}",
    help="Fraction of requests that escalated to a higher-tier model",
)

st.divider()

st.subheader("Daily spend vs baseline")

if stats.per_day:
    
    dates = [d.date for d in stats.per_day]
    actual = [d.total_cost for d in stats.per_day]
    baseline = [d.baseline_cost for d in stats.per_day]
    savings_daily = [d.savings for d in stats.per_day]

    chart_data = {
        "Date": dates,
        "Actual ($)": actual,
        "Baseline ($)": baseline,
        "Savings ($)": savings_daily,
    }

    col_left, col_right = st.columns(2)

    with col_left:
        st.caption("Actual vs baseline (daily $)")
        st.line_chart(
            {"Actual": dict(zip(dates, actual)),
             "Baseline": dict(zip(dates, baseline))},
        )

    with col_right:
        st.caption("Daily savings ($)")
        st.bar_chart(dict(zip(dates, savings_daily)))

st.divider()


col_tier, col_quality, col_esc = st.columns(3)

with col_tier:
    st.subheader("Tier distribution")
    if stats.per_tier:
        st.bar_chart(stats.per_tier)
    else:
        st.write("No data.")

with col_quality:
    st.subheader("Avg quality / day")
    if stats.per_day:
        quality_by_day = {
            d.date: d.avg_quality
            for d in stats.per_day
            if d.avg_quality is not None
        }
        if quality_by_day:
            st.line_chart(quality_by_day)
        else:
            st.write("No quality scores recorded yet.")

with col_esc:
    st.subheader("Escalation rate / day")
    if stats.per_day:
        esc_by_day = {d.date: d.escalation_rate for d in stats.per_day}
        st.line_chart(esc_by_day)

st.divider()


st.subheader("Per-model breakdown")

if stats.per_model:
    model_rows = [
        {
            "Model": m.model_key,
            "Requests": m.n_requests,
            "Total cost ($)": f"{m.total_cost:.6f}",
            "Avg quality": f"{m.avg_quality:.2f}" if m.avg_quality else "—",
            "Avg latency (ms)": f"{m.avg_latency_ms:.0f}",
        }
        for m in sorted(stats.per_model, key=lambda m: m.n_requests, reverse=True)
    ]
    st.table(model_rows)

st.divider()


with st.expander("Raw request log (last 100)"):
    if rows:
        log_rows = [
            {
                "ts": r["ts"],
                "tier": r["predicted_tier"],
                "primary": r["primary_model"],
                "final": r["final_model"],
                "esc": "✓" if r["escalated"] else "",
                "score": r["quality_score"],
                "cost ($)": f"{r['total_cost']:.6f}",
                "savings ($)": f"{r['savings']:.6f}",
                "preview": r["prompt_preview"][:60],
            }
            for r in reversed(rows[-100:])
        ]
        st.dataframe(log_rows, use_container_width=True)

st.caption("Auto-refresh every 30s")
st.markdown(
    "<script>setTimeout(()=>window.location.reload(), 30000)</script>",
    unsafe_allow_html=True,
)
