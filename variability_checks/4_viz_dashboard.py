# viz_dashboard.py
# Streamlit dashboard for:
#  - Executive strip (cards) + expander
#  - NVI timeline with replicate CI (search) + expander
#  - Frame share stacked area + expander
#  - Actor tone shift heatmap + expander
#  - Blame/Credit momentum (EMA + DoD) + expander
#  - Emergence tags + expander
#  - Two-phase isolation (search vs fixed-source) + expander

import os
import json
import pathlib
from typing import Dict, Any, List
from math import isfinite

import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

# Allow override via env (handy on servers)
METRICS_DIR = pathlib.Path(os.environ.get("METRICS_DIR", "data/metrics"))
LAST_SYNC_FILE = pathlib.Path(os.environ.get("LAST_SYNC_FILE", "data/.last_sync"))

st.set_page_config(page_title="Daily Narrative Shift Tracker", layout="wide")

# Cache with TTL so the background S3 sync is picked up automatically
@st.cache_data(ttl=60)
def load_topic_days(topic: str) -> List[str]:
    tdir = METRICS_DIR / topic
    if not tdir.exists():
        return []
    return sorted([p.stem for p in tdir.glob("*.json") if p.is_file()])

@st.cache_data(ttl=60)
def load_day(topic: str, day: str) -> Dict[str, Any]:
    p = METRICS_DIR / topic / f"{day}.json"
    return json.loads(p.read_text(encoding="utf-8"))

def list_topics() -> List[str]:
    if not METRICS_DIR.exists():
        return []
    return sorted([p.name for p in METRICS_DIR.iterdir() if p.is_dir()])

# Safer metric card (avoid showing NaN deltas)
def card(value, label, delta=None, help_txt=None):
    c1, c2 = st.columns([1, 3])
    with c1:
        st.metric(label, None)
    with c2:
        st.markdown(f"### **{value}**")
        if delta is not None and isinstance(delta, (int, float)) and isfinite(delta):
            st.caption(f"Δ vs 7-day avg: **{delta:+.3f}**")
        if help_txt:
            st.caption(help_txt)

def actor_tone_df(history: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for d in history:
        day = d.get("date")
        shift = (d.get("canonical") or {}).get("actor_tone_shift") or {}
        for a, v in shift.items():
            rows.append({"date": day, "actor": a, "delta": v})
    return pd.DataFrame(rows)

def frame_share_df(history: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for d in history:
        day = d.get("date")
        fs = (d.get("canonical") or {}).get("frame_share", {}) or {}
        s = sum(fs.values()) or 1.0
        for k, v in fs.items():
            rows.append({"date": day, "frame": k, "share": v / s})
    return pd.DataFrame(rows)

def emergence_lists(today: Dict[str, Any]) -> Dict[str, List[str]]:
    return (today.get("canonical") or {}).get("emergence_detail", {}) or {}

def ci_band(series: List[float]) -> Dict[str, float]:
    a = np.array(series, dtype=float)
    if len(a) == 0:
        return {"q025": np.nan, "q975": np.nan, "mean": np.nan}
    return {
        "q025": float(np.quantile(a, 0.025)),
        "q975": float(np.quantile(a, 0.975)),
        "mean": float(np.mean(a)),
    }

# ---------- Sidebar: Refresh ----------
st.sidebar.header("Refresh")

# Last sync indicator (if your sync timer writes this file)
if LAST_SYNC_FILE.exists():
    try:
        st.sidebar.caption(f"Last sync: {LAST_SYNC_FILE.read_text(encoding='utf-8').strip()}")
    except Exception:
        st.sidebar.caption("Last sync: —")

# Manual force reload (clears caches & reruns)
colA, colB = st.sidebar.columns([1, 1])
if colA.button("Force reload"):
    load_topic_days.clear()
    load_day.clear()
    st.rerun()

# Portable auto-refresh (works on older Streamlit): HTML meta refresh
auto = colB.toggle("Auto-refresh", value=False, help="Reload the page periodically to pick up new S3 data")
every = st.sidebar.slider("Every (sec)", 10, 300, 60, 10, disabled=not auto)
if auto:
    st.markdown(f"<meta http-equiv='refresh' content='{every}'>", unsafe_allow_html=True)

st.title("📈 Daily Narrative Shift Tracker")

# ---------- Topic & day selection ----------
topics = list_topics()
if not topics:
    st.warning("No metrics yet. Run the pipelines first or sync from S3.")
    st.stop()

# Respect ?topic=... in the URL using new st.query_params API
qp_topic = st.query_params.get("topic")
if isinstance(qp_topic, list):
    qp_topic = qp_topic[0] if qp_topic else None
default_index = topics.index(qp_topic) if qp_topic in topics else 0

topic = st.sidebar.selectbox("Topic", topics, index=default_index)
st.query_params["topic"] = topic  # keep URL in sync

days = load_topic_days(topic)
hist = [load_day(topic, d) for d in days]
today = hist[-1] if hist else None
yesterday = hist[-2] if len(hist) >= 2 else None

st.sidebar.write(f"Days available: {len(days)}")
st.sidebar.write(f"Latest: {days[-1] if days else '—'}")

# ---------- Executive strip ----------
st.subheader(f"Executive overview — {topic}")
if today:
    can = today.get("canonical", {})
    last7 = hist[-7:] if len(hist) >= 7 else hist

    def mean_last7(key):
        vals = [h.get("canonical", {}).get(key) for h in last7]
        vals = [v for v in vals if isinstance(v, (int, float)) and isfinite(v)]
        return float(np.mean(vals)) if vals else float("nan")

    nvi = can.get("narrative_volatility_index")
    nfr = can.get("novel_fact_rate")
    emg = can.get("emergence_count")
    fkl = can.get("frame_mix_shift_kl")

    card(f"{nvi:.3f}" if isinstance(nvi, (int, float)) and isfinite(nvi) else "—", "NVI",
         delta=(nvi - mean_last7("narrative_volatility_index")) if isinstance(nvi, (int, float)) and isfinite(nvi) else None,
         help_txt="1 − Jaccard(top narratives vs yesterday)")
    card(f"{(nfr if nfr is not None else float('nan')):.3f}" if nfr is not None else "—", "Novel Fact Rate",
         delta=((nfr - mean_last7("novel_fact_rate")) if isinstance(nfr, (int, float)) and isfinite(nfr) else None))
    card(str(int(emg)) if isinstance(emg, (int, float)) and isfinite(emg) else "—", "Emergence Count",
         delta=((emg - mean_last7("emergence_count")) if isinstance(emg, (int, float)) and isfinite(emg) else None))
    card(f"{fkl:.3f}" if isinstance(fkl, (int, float)) and isfinite(fkl) else "—", "Frame Mix Shift (KL)",
         delta=((fkl - mean_last7("frame_mix_shift_kl")) if isinstance(fkl, (int, float)) and isfinite(fkl) else None))

    sr = ((today.get("replicates") or {}).get("search") or {}).get("stats", {})
    snr = today.get("snr_search", {}) or {}
    cols = st.columns(4)
    with cols[0]:
        ci = sr.get("narrative_volatility_index", {}) or {}
        q025 = ci.get("q025")
        q975 = ci.get("q975")
        ok = all(isinstance(x, (int, float)) and isfinite(x) for x in (q025, q975))
        st.caption(f"NVI 95% CI (rep/search): {q025:.3f} – {q975:.3f}" if ok else "NVI 95% CI (rep/search): —")
    with cols[1]:
        v = snr.get("narrative_volatility_index")
        st.caption(f"SNR (NVI): {v:.2f}" if isinstance(v, (int, float)) and isfinite(v) else "SNR (NVI): —")
    with cols[2]:
        rs = (today.get("retrieval_share_of_variance") or {}).get("narrative_volatility_index")
        st.caption(f"Retrieval share (NVI): {rs:.2f}" if isinstance(rs, (int, float)) and isfinite(rs) else "Retrieval share (NVI): —")
    with cols[3]:
        search_files = ((today.get("replicates") or {}).get("search") or {}).get("files", 0)
        fixed_files = ((today.get("replicates") or {}).get("fixed") or {}).get("files", 0)
        st.caption(f"Replicates today (search/fixed): {search_files}/{fixed_files}")

    with st.expander("What am I looking at?"):
        st.markdown(
            """
- **NVI (Narrative Volatility Index)**: `1 − Jaccard overlap` of today’s vs. yesterday’s narrative titles. Higher = bigger narrative shift.
- **Novel Fact Rate**: Share of today’s events that didn’t appear in the prior 3 days (deduped by domain + normalized headline).
- **Frame Mix Shift (KL)**: How much the frame distribution (economic security, inflation, etc.) changed vs. yesterday (KL divergence).
- **Emergence Count**: Number of **countries/sectors/actors** newly crossing a prominence threshold today (≥2 mentions) vs. prior 7 days.
- **95% CI** comes from **search-enabled replicates**; **SNR** compares canonical change vs. replicate SD.
- **Retrieval share** estimates how much variance comes from changing sources (search) vs. generation noise (fixed-source).
"""
        )

st.markdown("---")

# ---------- NVI timeline with CI ----------
st.subheader("Narrative Volatility (NVI) — timeline")
with st.expander("How to read this"):
    st.markdown(
        """
This line shows the **canonical NVI** each day. The faint band is the **95% CI from search-enabled replicates** for that day.
- **Spikes** indicate narrative reconfiguration (e.g., new dominant storylines).
- If the **canonical line sits outside the CI** compared to yesterday, it signals a move larger than within-day model noise.
"""
    )

rows = []
for h in hist:
    day = h.get("date")
    nvi = (h.get("canonical") or {}).get("narrative_volatility_index")
    rs = ((h.get("replicates") or {}).get("search") or {}).get("stats", {}).get(
        "narrative_volatility_index", {}
    )
    rows.append({"date": day, "NVI": nvi, "q025": rs.get("q025"), "q975": rs.get("q975")})
df_nvi = pd.DataFrame(rows)
if not df_nvi.empty:
    base = alt.Chart(df_nvi).encode(x=alt.X("date:T", title=None))
    band = base.mark_area(opacity=0.15).encode(y="q025:Q", y2="q975:Q")
    line = base.mark_line().encode(y="NVI:Q")
    st.altair_chart((band + line).properties(height=240), use_container_width=True)

# ---------- Frame shares (stacked area) ----------
st.subheader("Frame mix — stacked share")
with st.expander("How to read this"):
    st.markdown(
        """
Each day is normalized to 100% and split by **frame** (e.g., economic security, inflation, competitiveness).
- Rising bands show frames gaining salience; shrinking bands show frames receding.
- Use alongside **Frame Mix Shift (KL)** to quantify how different today’s mix is vs. yesterday.
"""
    )

dfs = frame_share_df(hist)
if not dfs.empty:
    chart = (
        alt.Chart(dfs)
        .mark_area()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("share:Q", stack="normalize"),
            color=alt.Color("frame:N"),
            tooltip=["date", "frame", "share"],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, use_container_width=True)

# ---------- Actor tone shift heatmap ----------
st.subheader("Actor tone shift (Δ vs 7-day avg)")
with st.expander("How to read this"):
    st.markdown(
        """
Heatmap of **Δ in tone** toward each actor vs. their **7-day average** (blue = more positive than usual, red = more negative).
- Focus on consistent shifts across several days to avoid over-reading one-offs.
- Use with **Blame/Credit momentum** to see whether tone shift aligns with responsibility/credit movement.
"""
    )

dat = actor_tone_df(hist)
if not dat.empty:
    top_actors = (
        dat.groupby("actor")["delta"].apply(lambda s: s.abs().sum())
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    dat2 = dat[dat["actor"].isin(top_actors)]
    heat = (
        alt.Chart(dat2)
        .mark_rect()
        .encode(
            x=alt.X("date:T", title=None),
            y=alt.Y("actor:N", sort=top_actors),
            color=alt.Color("delta:Q", scale=alt.Scale(scheme="redblue")),
            tooltip=["date", "actor", alt.Tooltip("delta:Q", format=".3f")],
        )
        .properties(height=300)
    )
    st.altair_chart(heat, use_container_width=True)

# ---------- Blame/Credit momentum ----------
st.subheader("Blame/Credit momentum (3-day EMA) with DoD)")
with st.expander("How to read this"):
    st.markdown(
        """
For each actor, we show a **3-day EMA** of blame/credit (line). Day-over-day change (**DoD**) is baked into the narration (compare timepoints).
- Above zero ≈ **credit**; below zero ≈ **blame**.
- **Inflections** often follow new events; check **Emergence** and **Events** for causality.
"""
    )

rows = []
for h in hist:
    day = h.get("date")
    ema = (h.get("canonical") or {}).get("blame_credit_ema", {}) or {}
    dod = (h.get("canonical") or {}).get("blame_credit_dod", {}) or {}
    for a, v in ema.items():
        rows.append({"date": day, "actor": a, "ema": v, "dod": dod.get(a, 0.0)})
df_bc = pd.DataFrame(rows)
if not df_bc.empty:
    top_actors = (
        df_bc.groupby("actor")["ema"].apply(lambda s: s.abs().max())
        .sort_values(ascending=False)
        .head(8)
        .index.tolist()
    )
    df_bc2 = df_bc[df_bc["actor"].isin(top_actors)]
    line = (
        alt.Chart(df_bc2)
        .mark_line()
        .encode(x=alt.X("date:T", title=None), y="ema:Q", color="actor:N")
        .properties(height=240)
    )
    st.altair_chart(line, use_container_width=True)

# ---------- Emergence tags ----------
st.subheader("Emergence today")
with st.expander("How to read this"):
    st.markdown(
        """
Lists **countries**, **sectors**, and **actors** that **crossed a prominence threshold today** (≥2 mentions) but **weren’t prominent** in the prior 7 days.
- Use this to spot **new players** and **fresh angles** entering the narrative.
"""
    )

if today:
    em = emergence_lists(today)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.caption("Countries")
        st.write(", ".join(em.get("countries", [])) or "—")
    with c2:
        st.caption("Sectors")
        st.write(", ".join(em.get("sectors", [])) or "—")
    with c3:
        st.caption("Actors")
        st.write(", ".join(em.get("actors", [])) or "—")

st.markdown("---")

# ---------- Two-phase isolation ----------
st.subheader("Two-phase isolation: search vs fixed-source replicates")
with st.expander("How to read this"):
    st.markdown(
        """
We run **two replicate sets** each day:
- **Search-enabled**: the model fetches fresh sources (captures **retrieval** volatility + generation variance).
- **Fixed-source**: we freeze canonical URLs and feed their excerpts to the model (captures **generation** variance only).

**Retrieval share of variance** `≈ max(0, 1 − var_fixed / var_search)`  
- Near **1.0** → movement driven mostly by **changing sources**.  
- Near **0.0** → movement driven by **generation noise** given the same sources.
"""
    )

if today:
    def metric_row(key, label):
        sr = ((today.get("replicates") or {}).get("search") or {}).get("stats", {}).get(key, {}) or {}
        fr = ((today.get("replicates") or {}).get("fixed") or {}).get("stats", {}).get(key, {}) or {}
        rsh = (today.get("retrieval_share_of_variance") or {}).get(key)
        st.markdown(f"**{label}**")
        cols = st.columns(3)
        with cols[0]:
            st.caption("Search-enabled replicates (95% CI)")
            q025, q975 = sr.get("q025"), sr.get("q975")
            ok = all(isinstance(x, (int, float)) and isfinite(x) for x in (q025, q975))
            st.write(f"{q025:.3f} – {q975:.3f}" if ok else "—")
        with cols[1]:
            st.caption("Fixed-source replicates (95% CI)")
            q025, q975 = fr.get("q025"), fr.get("q975")
            ok = all(isinstance(x, (int, float)) and isfinite(x) for x in (q025, q975))
            st.write(f"{q025:.3f} – {q975:.3f}" if ok else "—")
        with cols[2]:
            st.caption("Retrieval share of variance")
            st.write(f"{rsh:.2f}" if isinstance(rsh, (int, float)) and isfinite(rsh) else "—")
        st.divider()

    metric_row("narrative_volatility_index", "NVI")
    metric_row("novel_fact_rate", "Novel Fact Rate")
    metric_row("frame_mix_shift_kl", "Frame Mix Shift (KL)")
    metric_row("emergence_count", "Emergence Count")

st.caption(
    "Tip: high retrieval share means most volatility comes from shifting sources; "
    "low share means generation noise dominates (given fixed sources)."
)
