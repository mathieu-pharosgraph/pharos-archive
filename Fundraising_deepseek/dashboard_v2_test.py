# src/visualization/dashboard.py
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime, date
import importlib.util

import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------- Page setup ----------------
SRC_ROOT = Path(__file__).resolve().parents[1]  # /.../apps/fundraising/src
LOGO = SRC_ROOT / "pharos_logo.png"

st.set_page_config(
    page_title="Fundraising Command Center",
    page_icon=str(LOGO) if LOGO.exists() else "📈",
    layout="wide",
)

if LOGO.exists():
    col_logo, col_title = st.columns([1, 6])
    with col_logo:
        st.image(str(LOGO), width=140)
    with col_title:
        st.markdown("# Fundraising Command Center")

# ---------------- Data root ----------------
# Tree: <root>/<candidate_slug>/data/YYYY-MM-DD/<files.json>  +  <root>/<candidate_slug>/config.py
DATA_ROOT = Path(
    os.environ.get("FUNDRAISING_DATA_ROOT", "src/Fundraising_deepseek/multi/candidates")
).expanduser()

REQUIRED_FILES = [
    "current_topics.json",
    "topic_scores.json",
    "donor_affinities.json",
    "geo_channel_targets.json",
]
OPTIONAL_FILES = [
    "fundraising_messaging.json",
    "messaging_by_channel.json",
]

def _safe_date(s: str) -> Optional[date]:
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except Exception:
        return None

@st.cache_data(show_spinner=False)
def read_candidate_config(cand_dir: Path) -> Dict[str, Any]:
    """
    Load <cand_dir>/config.py and call load_config() if present.
    Safe-ish dynamic import for local files.
    """
    cfg_path = cand_dir / "config.py"
    out: Dict[str, Any] = {}
    if not cfg_path.exists():
        return out

    try:
        spec = importlib.util.spec_from_file_location(f"{cand_dir.name}_config", cfg_path)
        if spec and spec.loader:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)  # type: ignore[attr-defined]
            if hasattr(mod, "load_config"):
                cfg = mod.load_config()  # type: ignore[call-arg]
                if isinstance(cfg, dict):
                    out.update(cfg)
    except Exception as e:
        # Don't crash the app if a config is malformed; just skip extras.
        out["_config_error"] = str(e)
    return out

def make_display_label(cfg: Dict[str, Any], fallback_slug: str) -> str:
    name = cfg.get("CANDIDATE_NAME") or fallback_slug
    party = cfg.get("CANDIDATE_PARTY")
    office = cfg.get("RACE_OFFICE")
    state = cfg.get("RACE_STATE")
    bits = [name]
    meta = []
    if party: meta.append(party)
    if office and state: meta.append(f"{office} {state}")
    elif office: meta.append(office)
    elif state: meta.append(state)
    if meta:
        bits.append(f"({', '.join(meta)})")
    return " ".join(bits)

@st.cache_data(show_spinner=False)
def build_index(root: Path) -> Tuple[
    Dict[str, Dict[date, Path]],          # ix: slug -> {date: data_dir}
    Dict[str, Dict[str, Any]],            # meta: slug -> config dict
    Dict[str, str]                        # labels: display_name -> slug
]:
    """
    Walk: <root>/<slug>/data/YYYY-MM-DD/
    """
    ix: Dict[str, Dict[date, Path]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    labels: Dict[str, str] = {}
    if not root.exists():
        return ix, meta, labels

    for data_dir in sorted(root.glob("*/data/*")):  # <slug>/data/2025-08-21
        if not data_dir.is_dir():
            continue
        slug = data_dir.parents[1].name
        d = _safe_date(data_dir.name)
        if not d:
            continue
        ix.setdefault(slug, {})[d] = data_dir

    # read configs + build display labels
    for slug in ix.keys():
        cdir = root / slug
        cfg = read_candidate_config(cdir)
        meta[slug] = cfg
        label = make_display_label(cfg, slug)
        # ensure uniqueness if two labels collide
        if label in labels:
            label = f"{label} [{slug}]"
        labels[label] = slug

    return ix, meta, labels

@st.cache_data(show_spinner=False)
def load_json_dir(dirpath: Path, filename: str) -> Optional[Any]:
    p = dirpath / filename
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))

def _title_of(topic: Dict[str, Any]) -> str:
    return topic.get("title") or topic.get("topic_title") or "N/A"

def _score(item: Dict[str, Any], key: str, default: float = 0.0) -> float:
    return float(item.get("scores", {}).get(key, default))

# ---------------- App ----------------
def main() -> None:
    st.sidebar.header("📁 Data")

    ix, meta, labels = build_index(DATA_ROOT)
    if not ix:
        st.sidebar.error(f"No candidates found under `{DATA_ROOT}`")
        st.stop()

    # Candidate selector shows display names from config.py
    display_names = sorted(labels.keys())
    chosen_label = st.sidebar.selectbox("👤 Candidate", display_names)
    slug = labels[chosen_label]

    # Date selector (for that candidate)
    dates_for_slug = sorted(ix[slug].keys())
    if not dates_for_slug:
        st.sidebar.error(f"No dated folders for {chosen_label}.")
        st.stop()
    chosen_date = st.sidebar.selectbox("📅 Date", dates_for_slug, index=len(dates_for_slug) - 1)

    base_dir = ix[slug][chosen_date]
    st.sidebar.caption(f"Using: `{base_dir}`")

    # Quick meta panel
    cfg = meta.get(slug, {})
    with st.sidebar.expander("ℹ️ Candidate config", expanded=False):
        if cfg:
            st.json({k: v for k, v in cfg.items() if not k.startswith("_")})
        else:
            st.caption("No config.py found or it returned no values.")

    # Load JSONs for this candidate/date
    topics_j  = load_json_dir(base_dir, "current_topics.json")
    scores_j  = load_json_dir(base_dir, "topic_scores.json")
    aff_j     = load_json_dir(base_dir, "donor_affinities.json")
    geo_j     = load_json_dir(base_dir, "geo_channel_targets.json")
    bychan_j  = load_json_dir(base_dir, "messaging_by_channel.json")  # optional

    # Presence report
    for name, present in [
        ("current_topics.json", topics_j is not None),
        ("topic_scores.json", scores_j is not None),
        ("donor_affinities.json", aff_j is not None),
        ("geo_channel_targets.json", geo_j is not None),
        ("messaging_by_channel.json", bychan_j is not None),
    ]:
        (st.sidebar.success if present else st.sidebar.error)(f"{'✅' if present else '❌'} {name}")

    # Normalize
    topics: List[Dict[str, Any]] = topics_j.get("topics", topics_j or []) if topics_j else []
    scores: List[Dict[str, Any]] = scores_j or []
    affinities: List[Dict[str, Any]] = aff_j or []
    geo_targets: List[Dict[str, Any]] = geo_j or []
    org_msg: Dict[str, Any] = bychan_j or {}

    # Tabs
    tab_names = ["📊 Overview"]
    if topics and scores:
        tab_names += ["🔥 Topic Analysis", "🎯 Donor Insights", "🗺️ Geo-Targeting", "💡 Campaign Strategy"]
    if org_msg:
        tab_names += ["💬 Messaging"]

    tabs = st.tabs(tab_names)

    # ---------- Tab 1: Overview ----------
    with tabs[0]:
        st.header("Executive Summary")
        if topics and scores:
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                hi = sum(1 for s in scores if s.get("activation_score", 0) > 75)
                st.metric("High-Impact Topics", hi)
            with col2:
                avg = (sum(s.get("activation_score", 0) for s in scores) / len(scores)) if scores else 0
                st.metric("Avg Activation", f"{avg:.1f}/100")
            with col3:
                channels = {ch for a in affinities for ch in a.get("recommended_channels", [])}
                st.metric("Recommended Channels", len(channels))
            with col4:
                st.metric("Geo Markets", len(geo_targets))

            rows = [{
                "Topic": _title_of(t),
                "Activation Score": s.get("activation_score", 0),
                "Urgency": _score(s, "urgency", 0),
                "Emotion": _score(s, "emotion", 0),
                "Scope": t.get("scope", "N/A"),
            } for t, s in zip(topics, scores)]
            if rows:
                df = pd.DataFrame(rows).sort_values("Activation Score", ascending=False).head(10)
                st.dataframe(df, use_container_width=True)
            else:
                st.info("No rows to display for this candidate/date.")
        else:
            st.info("No data available for this candidate/date.")

    # ---------- Tab 2: Topic Analysis ----------
    if len(tabs) > 1:
        with tabs[1]:
            st.header("Topic Performance Analysis")
            if topics and scores:
                df = pd.DataFrame([{
                    "title": _title_of(t),
                    "activation_score": s.get("activation_score", 0),
                    "urgency": _score(s, "urgency", 0),
                    "emotion": _score(s, "emotion", 0),
                } for t, s in zip(topics, scores)])
                if not df.empty:
                    st.plotly_chart(
                        px.bar(df.sort_values("activation_score", ascending=False).head(8),
                               x="title", y="activation_score", title="Top Topic Activation"),
                        use_container_width=True,
                    )
                    st.plotly_chart(
                        px.scatter(df, x="urgency", y="emotion", size="activation_score",
                                   hover_name="title", title="Urgency vs Emotion"),
                        use_container_width=True,
                    )
                else:
                    st.info("Nothing to chart for this selection.")
            else:
                st.info("No analysis data for this selection.")

    # ---------- Tab 3: Donor Insights ----------
    if len(tabs) > 2:
        with tabs[2]:
            st.header("Donor Affinity Insights")
            if not affinities:
                st.info("No donor insights for this selection.")
            else:
                for a in affinities:
                    with st.expander(f"🎯 {_title_of(a)}"):
                        c1, c2 = st.columns(2)
                        with c1:
                            if a.get("clusters"):
                                st.write("**Clusters:**", ", ".join(a["clusters"][:3]))
                            if a.get("interests"):
                                st.write("**Interests:**", ", ".join(a["interests"][:5]))
                        with c2:
                            if a.get("recommended_channels"):
                                st.write("**Channels:**", ", ".join(a["recommended_channels"]))

    # ---------- Tab 4: Geo-Targeting ----------
    if len(tabs) > 3:
        with tabs[3]:
            st.header("Geographic Targeting")
            if not geo_targets:
                st.info("No geo targets for this selection.")
            else:
                for g in geo_targets:
                    with st.expander(f"📍 {g.get('topic_title', 'Unknown')}"):
                        c1, c2 = st.columns(2)
                        with c1:
                            inst = g.get("in_state") or []
                            if inst:
                                st.write("**In-State:**", ", ".join(inst[:3]))
                        with c2:
                            hubs = g.get("out_of_state_hubs") or []
                            if hubs:
                                st.write("**Out-of-State:**", ", ".join(hubs[:3]))

    # ---------- Tab 5: Campaign Strategy ----------
    if len(tabs) > 4:
        with tabs[4]:
            st.header("Campaign Strategy")
            if not scores:
                st.info("No strategy rows for this selection.")
            else:
                top3 = sorted(scores, key=lambda x: x.get("activation_score", 0), reverse=True)[:3]
                for i, s in enumerate(top3, 1):
                    title = s.get("topic_title") or s.get("title") or "Unknown"
                    with st.expander(f"{i}. {title} (Score: {s.get('activation_score', 0)}/100)", expanded=True):
                        st.markdown(
                            f"**Urgency:** {_score(s, 'urgency', 0)}/100  \n"
                            f"**Emotion:** {_score(s, 'emotion', 0)}/100  \n\n"
                            "**Recommended action:** Launch a focused appeal within 48 hours."
                        )
                metrics = {
                    "Metric": ["Total Topics", "High-Potential Topics", "Avg Score", "Unique Channels", "Geo Markets"],
                    "Value": [
                        len(topics),
                        sum(1 for x in scores if x.get("activation_score", 0) > 75),
                        f"{(sum(x.get('activation_score', 0) for x in scores) / len(scores)):.1f}" if scores else "0",
                        len({ch for a in affinities for ch in a.get("recommended_channels", [])}),
                        len(geo_targets),
                    ],
                }
                st.dataframe(pd.DataFrame(metrics), use_container_width=True)

    # ---------- Tab 6: Messaging ----------
    if len(tabs) > 5:
        with tabs[5]:
            st.header("💬 Messaging")
            if not org_msg:
                st.info("No messaging_by_channel.json present for this selection.")
            else:
                chans = sorted(org_msg.keys())
                channel = st.selectbox("Channel", chans)
                donor_type = st.radio("Donor Type", ["in_state", "out_of_state"])
                messages = org_msg.get(channel, {}).get(donor_type, [])
                for i, msg in enumerate(messages, 1):
                    with st.expander(f"✉️ {i}: {msg.get('headline', 'No headline')}"):
                        st.write("**Body:**", msg.get("body", ""))
                        st.write("**CTA:**", msg.get("call_to_action", ""))
                for chan in chans:
                    st.download_button(
                        f"Download {chan} messages",
                        json.dumps(org_msg[chan], indent=2),
                        file_name=f"{chan}_messages.json",
                    )

if __name__ == "__main__":
    main()
