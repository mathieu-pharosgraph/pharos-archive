import streamlit as st
import pandas as pd
import json
import altair as alt
from wordcloud import WordCloud
import re
from pathlib import Path
import numpy as np
import warnings
import yaml
from typing import Optional
import plotly.graph_objects as go


# Optional heavy deps (comment out if not used)
# import geopandas as gpd
# import pydeck as pdk
# from shapely import wkb

warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)
st.set_page_config(layout="wide")

# --------------------------------------------------------------------------------------
# Constants & Helpers (define BEFORE calling)
# --------------------------------------------------------------------------------------
OUT_ROOT = Path("out/new_race_pipes")
CONF_PATH = Path("src/new_race_pipes/configs/races.yaml")

@st.cache_data
def load_races() -> dict:
    with open(CONF_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return {r["id"]: r for r in cfg.get("races", [])}

def list_run_stamps(race_id: str) -> list[str]:
    base = OUT_ROOT / race_id
    if not base.exists():
        return []
    # stamps are YYYYMMDD_HHMMSS
    stamps = [p.name for p in base.iterdir() if p.is_dir() and re.match(r"^\d{8}_\d{6}$", p.name)]
    return sorted(stamps)

def latest_run_dir(race_id: str) -> Optional[Path]:
    stamps = list_run_stamps(race_id)
    return (OUT_ROOT / race_id / stamps[-1]) if stamps else None

def pick_run_dir(race_id: str, stamp: Optional[str]) -> Optional[Path]:
    if stamp and (OUT_ROOT / race_id / stamp).exists():
        return OUT_ROOT / race_id / stamp
    return latest_run_dir(race_id)

# Loaders are run-aware. Every tab should use these.
@st.cache_data
def load_looker_export(run_dir: Path) -> pd.DataFrame:
    pqt = run_dir / "looker_export.parquet"
    csv = run_dir / "looker_export.csv"
    if pqt.exists(): return pd.read_parquet(pqt)
    if csv.exists(): return pd.read_csv(csv)
    return pd.DataFrame()

@st.cache_data
def load_structured(run_dir: Path) -> pd.DataFrame:
    """Load step-6 structured results for the dashboard.
       Prefers run_dir/structured_flat.parquet; otherwise parses JSONL/JSON variants."""
    # 1) Preferred flat parquet (if present)
    flat = run_dir / "structured_flat.parquet"
    if flat.exists():
        df = pd.read_parquet(flat)
        if "candidate" in df.columns:
            df["candidate"] = df["candidate"].astype(str).str.strip().str.title()
        # normalize prompt_type just in case
        if "prompt_type" in df.columns:
            df["prompt_type"] = df["prompt_type"].astype(str).str.strip().str.lower()
        return df

    # 2) Fallback to JSON/JSONL (support legacy names)
    candidates = [
        run_dir / "structured_insights.jsonl",
        run_dir / "structured_insights.json",
        run_dir / "enriched_structured_insights.jsonl",
        run_dir / "enriched_structured_insights_ark_2nd.jsonl",
    ]
    src = next((p for p in candidates if p.exists()), None)
    if not src:
        return pd.DataFrame()

    text = src.read_text(encoding="utf-8")
    lines = text.splitlines() if src.suffix == ".jsonl" else [text]

    rows = []
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue

        pt = str(rec.get("prompt_type", "")).strip().lower()
        if pt not in {"voter_pov", "moral", "contrastive", "salience"}:
            # keep only the four structured prompt families used in the tabs
            continue

        payload = rec.get("structured")
        if isinstance(payload, str):
            try:
                payload = json.loads(payload.strip().replace("```json", "").replace("```", ""))
            except Exception:
                payload = {}
        elif not isinstance(payload, dict):
            payload = {}

        rows.append({
            "candidate": rec.get("candidate"),
            "issue": rec.get("issue"),
            "prompt_type": pt,
            "response": rec.get("response", ""),  # keep original response even if payload is thin
            "strengths":             payload.get("strengths", []),
            "concerns":              payload.get("concerns", []),
            "demographic_appeal":    payload.get("demographic_appeal", []),
            "moral_values":          payload.get("moral_values", []),
            "top_known_policies":    payload.get("top_known_policies", []),
            "misconceptions":        payload.get("misconceptions", []),
            "aligned_with_party_on": payload.get("aligned_with_party_on", []),
            "differs_from_party_on": payload.get("differs_from_party_on", []),
            "persuasiveness_score":  payload.get("persuasiveness_score"),
            "issue_clarity":         payload.get("issue_clarity"),
            "media_visibility_score": payload.get("media_visibility_score"),
            "contrast_score":        payload.get("contrast_score"),
        })

    df = pd.DataFrame(rows)

    # coerce lists
    list_cols = [
        "strengths","concerns","demographic_appeal","moral_values",
        "top_known_policies","misconceptions","aligned_with_party_on","differs_from_party_on",
    ]
    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda v: v if isinstance(v, list) else ([] if v in [None, "", "NA"] else [str(v)]))

    # coerce numerics
    for col in ["persuasiveness_score","issue_clarity","media_visibility_score","contrast_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "candidate" in df.columns:
        df["candidate"] = df["candidate"].astype(str).str.strip().str.title()

    return df


    df = pd.DataFrame(rows)

    # Coerce lists / numerics for safe plotting
    list_cols = ["strengths","concerns","demographic_appeal","moral_values",
                 "top_known_policies","misconceptions","aligned_with_party_on","differs_from_party_on"]
    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda v: v if isinstance(v, list) else ([] if v in [None,"","NA"] else [str(v)]))
    for col in ["persuasiveness_score","issue_clarity","media_visibility_score","contrast_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "candidate" in df.columns:
        df["candidate"] = df["candidate"].astype(str).str.strip().str.title()
    return df


    df = pd.DataFrame(rows)
    # numeric coercions
    for col in ["persuasiveness_score", "issue_clarity", "media_visibility_score", "contrast_score"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # list coercions (in case something came as string)
    list_cols = [
        "strengths","concerns","demographic_appeal","moral_values",
        "top_known_policies","misconceptions","aligned_with_party_on","differs_from_party_on",
    ]
    for col in list_cols:
        if col in df.columns:
            df[col] = df[col].apply(lambda v: v if isinstance(v, list) else ([] if v in [None, "NA", ""] else [str(v)]))
    return df

@st.cache_data
def load_framing_polarity(run_dir: Path) -> pd.DataFrame:
    fp = run_dir / "framing_polarity.jsonl"
    if not fp.exists(): return pd.DataFrame()
    rows = [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)

@st.cache_data
def load_ranked_top_issues(run_dir: Path) -> pd.DataFrame:
    ranked = run_dir / "selected_issues_ranked.json"
    simple = run_dir / "selected_issues.json"
    if ranked.exists():
        obj = json.loads(ranked.read_text())
        return pd.DataFrame(obj.get("ranked_issues", []))
    if simple.exists():
        obj = json.loads(simple.read_text())
        lst = obj.get("top_issues", [])
        return pd.DataFrame({"issue": lst, "rank": list(range(1, 1 + len(lst)))})
    return pd.DataFrame()

@st.cache_data
def load_moral_foundations(run_dir: Path) -> pd.DataFrame:
    """
    Load step-16 outputs into a flat DF with columns:
    candidate, group, foundation, score, justification.
    Tries flat parquet first, then JSON.
    """
    flat_pqt = run_dir / "candidate_moral_foundation_matrix_by_group_flat.parquet"
    if flat_pqt.exists():
        return pd.read_parquet(flat_pqt)

    js = run_dir / "candidate_moral_foundation_matrix_by_group.json"
    if not js.exists():
        return pd.DataFrame()

    data = json.loads(js.read_text(encoding="utf-8"))
    rows = []
    for item in data:
        cand = item.get("candidate")
        group = item.get("group")
        scores = item.get("scores") or {}
        # scores is a dict like {"care":{"score":..,"justification":".."}, ...}
        for foundation, obj in scores.items():
            try:
                score = float(obj.get("score", 0))
            except Exception:
                score = None
            rows.append({
                "candidate": cand,
                "group": group,
                "foundation": foundation.title(),
                "score": score,
                "justification": obj.get("justification", "")
            })
    return pd.DataFrame(rows)


@st.cache_data
def load_top_issues_legacy_from_responses(run_dir: Path) -> list[dict]:
    """Return raw records with prompt_type == 'top_issues' from responses.jsonl (if present)."""
    rp = run_dir / "responses.jsonl"
    if not rp.exists(): return []
    out = []
    for line in rp.read_text().splitlines():
        if not line.strip(): continue
        rec = json.loads(line)
        if rec.get("prompt_type") == "top_issues":
            out.append(rec)
    return out

@st.cache_data
def load_narratives(run_dir: Path) -> pd.DataFrame:
    fp = run_dir / "framing_narratives_enriched.jsonl"
    if not fp.exists(): return pd.DataFrame()
    rows = [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    return df[df.get("prompt_type", "") == "framing"].reset_index(drop=True)

@st.cache_data
def load_candidate_positions(run_dir: Path) -> pd.DataFrame:
    pqt = run_dir / "candidate_position_scores_flat.parquet"
    return pd.read_parquet(pqt) if pqt.exists() else pd.DataFrame()

@st.cache_data
def load_ideology_positions(run_dir: Path) -> pd.DataFrame:
    pqt = run_dir / "candidate_ideology_positions.parquet"
    return pd.read_parquet(pqt) if pqt.exists() else pd.DataFrame()

@st.cache_data
def load_issue_position_clusters_map(run_dir: Path) -> dict:
    """
    Returns {issue: {cluster_label: cluster_summary}} from issue_position_clusters.json if available,
    else tries to reconstruct from candidate_ideology_positions.parquet.
    """
    js = run_dir / "issue_position_clusters.json"
    if js.exists():
        raw = json.loads(js.read_text())
        out = {}
        if isinstance(raw, dict):
            for issue, clusters in raw.items():
                m = {}
                if isinstance(clusters, list):
                    for c in clusters:
                        if isinstance(c, dict) and "cluster_label" in c:
                            m[c["cluster_label"]] = c.get("cluster_summary", "")
                elif isinstance(clusters, dict):
                    m = {k: str(v) for k, v in clusters.items()}
                out[issue] = m
        return out
    # fallback: try ideology parquet
    pqt = run_dir / "candidate_ideology_positions.parquet"
    if pqt.exists():
        df = pd.read_parquet(pqt)
        if not df.empty and {"issue", "position_label", "justification"}.issubset(df.columns):
            # no cluster_summary available here, but keep a thin map of justifications if useful
            out = {}
            for issue, grp in df.groupby("issue"):
                m = {row["position_label"]: row.get("justification", "") for _, row in grp.iterrows()}
                out[issue] = m
            return out
    return {}

def _join_list(x):
    return ", ".join(x) if isinstance(x, list) and x else "N/A"

# --------------------------------------------------------------------------------------
# Header & Race selectors
# --------------------------------------------------------------------------------------
st.image("src/pharos_logo.png", width=180)

races = load_races()
race_ids = list(races.keys()) or ["ark_2nd"]
race_id = st.selectbox("Select race:", race_ids, index=max(0, race_ids.index("nyc_2025_mayor") if "nyc_2025_mayor" in race_ids else 0))
stamps = list_run_stamps(race_id)
stamp = st.selectbox("Data snapshot:", stamps, index=len(stamps)-1 if stamps else 0, help="Most recent run is pre-selected.") if stamps else None
RUN_DIR = pick_run_dir(race_id, stamp)
st.markdown(f"# Narrative Intelligence Dashboard — **{races.get(race_id, {}).get('label', race_id)}**")
if RUN_DIR is None:
    st.warning("No processed outputs found for this race yet.")
    st.stop()

# --------------------------------------------------------------------------------------
# Load data for this run
# --------------------------------------------------------------------------------------
df   = load_looker_export(RUN_DIR)
sdf  = load_structured(RUN_DIR)
fdf  = load_framing_polarity(RUN_DIR)
ranked_issues_df = load_ranked_top_issues(RUN_DIR)
top_issues_raw = load_top_issues_legacy_from_responses(RUN_DIR)

with st.expander("🔧 Snapshot diagnostics"):
    st.write("RUN_DIR:", RUN_DIR)
    st.write("structured_insights.jsonl exists:", (RUN_DIR / "structured_insights.jsonl").exists())
    st.write("structured_flat.parquet exists:", (RUN_DIR / "structured_flat.parquet").exists())
    if not sdf.empty:
        st.write("structured rows:", len(sdf))
        st.write("prompt_types:", sorted(sdf["prompt_type"].dropna().unique()))

# Normalize structured fields: drop any 'structured.' prefix
if not sdf.empty and any(c.startswith("structured.") for c in sdf.columns):
    sdf = sdf.rename(columns={c: c.split("structured.", 1)[1] for c in sdf.columns if c.startswith("structured.")})

# Coerce list-like fields in structured_df
_list_cols = ["strengths","concerns","demographic_appeal","moral_values","top_known_policies","misconceptions","aligned_with_party_on","differs_from_party_on"]
def _to_list(v):
    import numpy as _np
    import pandas as _pd
    if v is None or (_pd.isna(v) if isinstance(v, (float, _np.floating)) else False):
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) if not isinstance(x, str) else x for x in v if not (_pd.isna(x) if isinstance(x, (float, _np.floating)) else False)]
    if isinstance(v, _np.ndarray):
        return [str(x) if not isinstance(x, str) else x for x in v.tolist() if not (_pd.isna(x) if isinstance(x, (float, _np.floating)) else False)]
    if isinstance(v, str):
        s = v.strip()
        if not s or s.upper() == "NA": return []
        if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list): return [str(x) if not isinstance(x, str) else x for x in parsed]
                if isinstance(parsed, dict): return [f"{k}: {parsed[k]}" for k in parsed]
            except Exception:
                pass
        return [s]
    return [str(v)]

if not sdf.empty:
    for col in _list_cols:
        if col in sdf.columns:
            sdf[col] = sdf[col].apply(_to_list)

# Coerce numerics
for col in ["persuasiveness_score","issue_clarity","media_visibility_score","contrast_score","framing_polarity_score","salience_score","salience_mentions"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if col in sdf.columns:
        sdf[col] = pd.to_numeric(sdf[col], errors="coerce")

# Normalize candidate casing
for frame in [df, sdf, fdf]:
    if not frame.empty and "candidate" in frame.columns:
        frame["candidate"] = frame["candidate"].astype(str).str.strip().str.title()

# --------------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------------
tabs = st.tabs([
    "Roles",
    "Framing Polarity",
    "Top Issues",
    "Top Issues (Ranked)",
    "Framing Wordclouds",
    "Narrative Insights",
    "Voter Persuasion Insights",
    "Candidate Issue Positions",
    "Moral Foundations",
    "Change Over Time",
])

candidates = sorted(df["candidate"].dropna().unique()) if "candidate" in df.columns else []

# -------------------------------- Tab 0: Roles ---------------------------------------
with tabs[0]:
    st.header("🦸 Narrative Roles")
    if df.empty or "refined_role_label" not in df.columns:
        st.info("No role data available for this snapshot.")
    else:
        selected = st.multiselect("Filter candidates:", candidates, default=candidates)
        filtered = df[df["candidate"].isin(selected)]
        with st.expander("ℹ️ What does this chart show?"):
            st.markdown("""
            This chart shows the **distribution of narrative roles** for each candidate, as assigned by the LLM.

            - **Hero**: Framed positively, with agency and alignment to valued goals.
            - **Villain**: Framed negatively, responsible for harm or conflict.
            - **Neutral**: Described without clear moral or narrative positioning.

            The percentages reflect how often each candidate was framed in that role across analyzed content.
            """)

        role_counts = filtered.groupby(["candidate", "refined_role_label"]).size().reset_index(name="count")
        total_counts = role_counts.groupby("candidate")["count"].transform("sum")
        role_counts["percentage"] = (role_counts["count"] / total_counts * 100).round(1)

        chart = alt.Chart(role_counts).mark_bar().encode(
            x=alt.X("candidate:N", sort="-y"),
            y="count:Q",
            color=alt.Color("refined_role_label:N", scale=alt.Scale(
                domain=["Hero", "Neutral", "Villain"],
                range=["#00C853", "#B0BEC5", "#E53935"]
            )),
            tooltip=["candidate","refined_role_label","count","percentage"]
        )
        st.altair_chart(chart, use_container_width=True)

# ----------------------------- Tab 1: Framing Polarity -------------------------------
with tabs[1]:
    st.header("🪞 Framing Polarity")
    if fdf.empty or "framing_polarity_score" not in fdf.columns:
        st.info("No framing polarity data for this snapshot.")
    else:
        framing_df = fdf[fdf.get("prompt_type","") == "framing"].copy()
        framing_df["framing_polarity_score"] = pd.to_numeric(framing_df["framing_polarity_score"], errors="coerce")
        framing_df = framing_df[framing_df["framing_polarity_score"].notnull()]

        with st.expander("ℹ️ What does the framing polarity chart show?"):
            st.markdown("""
            This matrix shows how **positively or negatively** each candidate is framed on different issues.

            - **Green = Positive framing**, **Red = Negative framing**, **Gray = Neutral**
            - Score range: **-1 (highly negative)** to **+1 (highly positive)**.
            """)

        chart = alt.Chart(framing_df).mark_circle(size=250).encode(
            x="issue:N", y="candidate:N",
            color=alt.Color("framing_polarity_score:Q",
                            scale=alt.Scale(domain=[-1,0,1], range=["#FF0051","#F0F0F0","#00B050"])),
            tooltip=["candidate","issue",alt.Tooltip("framing_polarity_score:Q", format=".2f")]
        )
        st.altair_chart(chart, use_container_width=True)

# ----------------------------- Tab 2: Top Issues (legacy) ----------------------------
with tabs[2]:
    st.header("📋 Top Issues by Candidate")
    with st.expander("ℹ️ What does this view show?"):
        st.markdown("""
        If **candidate-level** top issues were asked (older runs), this lists the parsed issue bullets
        from `responses.jsonl` where `prompt_type == "top_issues"`. Newer runs rely on **ranked race-level**
        issues (see the next tab).
        """)

    def _parse_top_issues_text(text: str) -> list[str]:
        if not isinstance(text, str): return []
        s = text.strip()
        if not s or s.upper() == "NA": return []
        try:
            obj = json.loads(s)
            if isinstance(obj, list): return [str(x).strip() for x in obj if str(x).strip()]
            if isinstance(obj, dict):
                ans = obj.get("answer")
                if isinstance(ans, list): return [str(x).strip() for x in ans if str(x).strip()]
                if isinstance(ans, str): return [p.strip() for p in ans.split(",") if p.strip()]
        except Exception:
            pass
        lines = [ln.strip().strip('"').strip("'") for ln in s.splitlines() if ln.strip()]
        for ln in lines:
            ln_norm = re.sub(r'^\s*(\d+\.\s*|[-•]\s*)', '', ln, flags=re.IGNORECASE)
            m = re.match(r'(?i)^answer\s*:\s*(.+)$', ln_norm)
            if m:
                return [p.strip() for p in m.group(1).split(",") if p.strip()]
        m = re.search(r'(?im)^\s*answer\s*:\s*(.+)$', s)
        if m:
            return [p.strip() for p in m.group(1).split(",") if p.strip()]
        items = re.findall(r'(?m)^\s*\d+\.\s+(.+)$', s) or re.findall(r'(?m)^\s*[-•]\s+(.+)$', s)
        if items:
            cleaned = []
            for it in items:
                it = it.strip().strip('"').strip("'")
                if re.match(r'(?i)^(confidence|evidence_refs)\s*:', it):
                    continue
                if it.lower().startswith("answer:"):
                    it = it.split(":", 1)[1].strip()
                    cleaned.extend([p.strip() for p in it.split(",") if p.strip()])
                else:
                    cleaned.append(it)
            return cleaned
        if "," in s: return [p.strip() for p in s.split(",") if p.strip()]
        return [ln for ln in lines if not re.match(r'(?i)^(confidence|evidence_refs)\s*:', ln)]

    issue_map = {}
    for r in top_issues_raw:
        cand = str(r.get("candidate", "")).strip().title()
        items = _parse_top_issues_text(r.get("response", ""))
        if items:
            issue_map[cand] = items[:10]

    if not issue_map:
        st.info("No candidate-level top-issues found in this snapshot.")
    else:
        selected = st.multiselect("Select candidates", sorted(issue_map.keys()), default=list(sorted(issue_map.keys()))[:4])
        cols = st.columns(max(len(selected), 1))
        for i, cand in enumerate(selected or []):
            cols[i].markdown(f"**{cand}**")
            for j, issue in enumerate(issue_map.get(cand, []), 1):
                cols[i].markdown(f"{j}. {issue}")

# ----------------------------- Tab 3: Top Issues (Ranked) ----------------------------
with tabs[3]:
    st.header("🏁 Ranked Top Issues for the Race")
    with st.expander("ℹ️ How are these ranks computed?"):
        st.markdown("""
        This list comes from **Step 0** of the pipeline, where the LLM is asked to
        pick and **rank** the most important issues (up to *k*) for the race — with a short rationale
        that references current salience, events, and policy context. We save both a ranked object
        (`selected_issues_ranked.json`) and an ordered list (`selected_issues.json`).
        """)
    if ranked_issues_df.empty:
        st.info("No ranked issues found yet for this snapshot.")
    else:
        show_cols = ["rank","issue","score","rationale"]
        for c in show_cols:
            if c not in ranked_issues_df.columns: ranked_issues_df[c] = None
        st.dataframe(
            ranked_issues_df[show_cols].sort_values("rank").reset_index(drop=True),
            use_container_width=True, hide_index=True
        )

# --------------------------- Tab 4: Framing Wordclouds -------------------------------
with tabs[4]:
    st.header("🧩 Narrative Tags & Wordclouds")
    with st.expander("ℹ️ What do the Narrative Tags and Wordclouds show?"):
        st.markdown("""
        This view displays **common narrative elements** used to describe each candidate on key issues.

        Tags include **Traits**, **Themes**, **Criticisms**, **Archetypes**, and **Alignments**.
        The word clouds give a visual summary of recurring narrative language—larger words appear more often.
        """)

    narratives = load_narratives(RUN_DIR)
    if narratives.empty:
        st.info("No narrative tags for this snapshot.")
    else:
        cand_opt = sorted(narratives["candidate"].dropna().unique())
        candidate_filter = st.selectbox("Select a candidate:", cand_opt, key="distinct_candidate")
        issue_opt = sorted(narratives["issue"].dropna().unique())
        issue_filter = st.multiselect("Select issue(s):", issue_opt, default=issue_opt, key="distinct_issues")
        filtered = narratives[(narratives["candidate"] == candidate_filter) & (narratives["issue"].isin(issue_filter))]

        def display_wordcloud(title, field):
            st.subheader(title)
            tokens = []
            for items in filtered.get(field, pd.Series(dtype=object)).dropna():
                if isinstance(items, str):
                    try: items = json.loads(items)
                    except Exception: items = []
                if isinstance(items, (list, np.ndarray)):
                    tokens.extend(items)
            if tokens:
                wc = WordCloud(width=800, height=300, background_color="white").generate(" ".join(tokens))
                st.image(wc.to_image())
            else:
                st.info("No data to display.")

        display_wordcloud("Traits", "traits")
        display_wordcloud("Themes", "themes")
        display_wordcloud("Criticisms", "criticisms")
        display_wordcloud("Archetypes", "archetypes")
        display_wordcloud("Alignments", "alignments")

# ------------------------ Tab 5: Structured Narrative Insights -----------------------
with tabs[5]:
    st.header("🔍 Narrative Insights")
    with st.expander("ℹ️ What are Structured Narrative Insights?"):
        st.markdown("""
        This view summarizes how each **candidate frames key issues** based on structured LLM prompts:
        **Contrastive**, **Moral**, **Salience**, and **Voter POV**.
        """)

    if sdf.empty or "prompt_type" not in sdf.columns:
        st.warning("Structured insights not loaded — no data in this snapshot.")
    else:
        pt = st.selectbox("Prompt Type", sorted(sdf["prompt_type"].dropna().unique()))
        cand = st.selectbox("Candidate", sorted(sdf["candidate"].dropna().unique()), key="structured_cand")
        sub = sdf[(sdf["prompt_type"] == pt) & (sdf["candidate"] == cand)]

        if pt == "voter_pov":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row.get('issue','—')}**")
                st.markdown("- Strengths: " + _join_list(row.get("strengths", [])))
                st.markdown("- Concerns: " + _join_list(row.get("concerns", [])))
                st.markdown(f"**Persuasiveness Score:** {row.get('persuasiveness_score', 'N/A')}")
                st.divider()
        elif pt == "moral":
            tokens = []
            for _, row in sub.iterrows():
                tokens.extend(row.get("moral_values", []))
            if tokens:
                wc = WordCloud(width=800, height=300, background_color="white").generate(" ".join(tokens))
                st.image(wc.to_image())
            else:
                st.info("No moral values found.")
        elif pt == "salience":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row.get('issue','—')}**")
                st.markdown("- Top Known Policies: " + _join_list(row.get("top_known_policies", [])))
                st.markdown("- Misconceptions: " + _join_list(row.get("misconceptions", [])))
                st.markdown(f"**Visibility Score:** {row.get('media_visibility_score', 'N/A')}")
                st.divider()
        elif pt == "contrastive":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row.get('issue','—')}**")
                st.markdown("- Aligned With Party On: " + _join_list(row.get("aligned_with_party_on", [])))
                st.markdown("- Differs From Party On: " + _join_list(row.get("differs_from_party_on", [])))
                st.markdown(f"**Contrast Score:** {row.get('contrast_score', 'N/A')}")
                st.divider()

# ------------------------ Tab 6: Voter Persuasion Insights ---------------------------
with tabs[6]:
    st.header("🧠 Voter Persuasion Insights")
    with st.expander("ℹ️ How to interpret Persuasion and Clarity scores"):
        st.markdown("""
        **Persuasion** reflects compelling/emotional resonance; **Clarity** reflects ease of understanding and structure.
        Use this to spot candidates who are inspiring but vague, or clear but less persuasive.
        """)

    if sdf.empty:
        st.info("No voter perception data available.")
    else:
        voter_df = sdf[sdf["prompt_type"].str.lower() == "voter_pov"].copy()
        if voter_df.empty:
            st.info("No voter perception data available.")
        else:
            all_candidates = sorted(voter_df["candidate"].dropna().unique())
            selected_candidates = st.multiselect("Select candidates to compare", all_candidates, default=all_candidates[:3])

            bubble_df = voter_df[voter_df["candidate"].isin(selected_candidates)].copy()
            bubble_df["persuasiveness_score"] = pd.to_numeric(bubble_df["persuasiveness_score"], errors="coerce")
            bubble_df["issue_clarity"] = pd.to_numeric(bubble_df["issue_clarity"], errors="coerce")
            bubble_df = bubble_df.dropna(subset=["persuasiveness_score","issue_clarity"])

            if not bubble_df.empty:
                # jitter for readability
                rng = np.random.default_rng(42)
                bubble_df["clarity_jitter"] = bubble_df["issue_clarity"] + rng.uniform(-0.05, 0.05, size=len(bubble_df))
                bubble_df["persuasion_jitter"] = bubble_df["persuasiveness_score"] + rng.uniform(-0.05, 0.05, size=len(bubble_df))

                x_min, x_max = 0, 5
                y_min, y_max = 0, 1

                scatter = alt.Chart(bubble_df).mark_circle(size=200).encode(
                    x=alt.X("clarity_jitter:Q", title="Clarity Score", scale=alt.Scale(domain=[x_min, x_max])),
                    y=alt.Y("persuasion_jitter:Q", title="Persuasiveness Score", scale=alt.Scale(domain=[y_min, y_max])),
                    color=alt.Color("candidate:N", title="Candidate"),
                    tooltip=["candidate","issue","persuasiveness_score","issue_clarity"]
                )
                st.altair_chart(scatter, use_container_width=True)
            else:
                st.info("No data available for selected candidates.")

            # Heatmaps
            st.subheader("🎯 Persuasiveness by Candidate & Issue")
            pscore = voter_df.dropna(subset=["persuasiveness_score"])
            pscore["persuasiveness_score"] = pd.to_numeric(pscore["persuasiveness_score"], errors="coerce")
            st.altair_chart(
                alt.Chart(pscore).mark_circle(size=150).encode(
                    x=alt.X("candidate:N"), y=alt.Y("issue:N", sort="ascending"),
                    color=alt.Color("persuasiveness_score:Q", scale=alt.Scale(scheme="greens")),
                    size="persuasiveness_score:Q",
                    tooltip=["candidate","issue",alt.Tooltip("persuasiveness_score:Q", format=".2f")]
                ).properties(height=400),
                use_container_width=True
            )

            st.subheader("📏 Clarity by Candidate & Issue")
            clarity = voter_df.dropna(subset=["issue_clarity"])
            clarity["issue_clarity"] = pd.to_numeric(clarity["issue_clarity"], errors="coerce")
            st.altair_chart(
                alt.Chart(clarity).mark_circle(size=150).encode(
                    x=alt.X("candidate:N"), y=alt.Y("issue:N", sort="ascending"),
                    color=alt.Color("issue_clarity:Q", scale=alt.Scale(scheme="blues")),
                    size="issue_clarity:Q",
                    tooltip=["candidate","issue",alt.Tooltip("issue_clarity:Q", format=".1f")]
                ).properties(height=400),
                use_container_width=True
            )

# --------------------- Tab 7: Candidate Issue Positions ------------------------------
with tabs[7]:
    st.header("🧭 Ideological Consistency Across Issues")
    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        A connected dot plot of each candidate’s **dominant** issue position scored against an
        ideological axis (**Left = -1** to **Right = +1**). It helps spot consistency or topic-dependent shifts.
        """)

    positions_df = load_candidate_positions(RUN_DIR)
    ideology_df  = load_ideology_positions(RUN_DIR)

    # unify expected cols
    if not positions_df.empty:
        if "label" in positions_df.columns and "position_label" not in positions_df.columns:
            positions_df = positions_df.rename(columns={"label":"position_label"})
        if "score" in positions_df.columns and "position_score" not in positions_df.columns:
            positions_df = positions_df.rename(columns={"score":"position_score"})

    if positions_df.empty or not {"issue","candidate","position_label","position_score"}.issubset(positions_df.columns):
        st.info("No candidate position scores yet.")
        st.stop()

    merged = positions_df.merge(
        ideology_df[["issue","position_label","ideology_score","justification"]] if not ideology_df.empty else
        pd.DataFrame(columns=["issue","position_label","ideology_score","justification"]),
        on=["issue","position_label"], how="left"
    )
    merged["position_score"] = pd.to_numeric(merged["position_score"], errors="coerce")
    merged["ideology_score"] = pd.to_numeric(merged["ideology_score"], errors="coerce")
    merged = merged.dropna(subset=["position_score","ideology_score"])

    selected_candidates = st.multiselect("Select candidates",
        sorted(merged["candidate"].unique()),
        default=sorted(merged["candidate"].unique())[:3],
        key="ideology_consistency_candidates")

    filtered = (
        merged[merged["candidate"].isin(selected_candidates)]
        .sort_values(["candidate","issue","position_score"], ascending=[True,True,False])
        .drop_duplicates(subset=["candidate","issue"])
        .copy()
    )
    if filtered.empty:
        st.info("No dominant positions found for the selected candidates.")
    else:
        issue_order = filtered.groupby("issue")["ideology_score"].mean().sort_values().index.tolist()
        filtered["issue"] = pd.Categorical(filtered["issue"], categories=issue_order, ordered=True)
        chart = alt.Chart(filtered).mark_line(point=True).encode(
            x=alt.X("ideology_score:Q", scale=alt.Scale(domain=[-1,1]), title="Left (←) vs Right (→)"),
            y=alt.Y("issue:N", sort=issue_order, title="Issue"),
            color=alt.Color("candidate:N"),
            detail="candidate:N",
            tooltip=["candidate","issue","position_label",alt.Tooltip("ideology_score:Q"),"justification"]
        ).properties(height=700)
        st.altair_chart(chart, use_container_width=True)

        # wide table of dominant positions and summaries
        cluster_map = load_issue_position_clusters_map(RUN_DIR)
        issues = sorted(filtered["issue"].unique())
        cand_list = sorted(filtered["candidate"].unique())
        rows = []
        for issue in issues:
            row = {"issue": issue}
            for cand in cand_list:
                match = filtered[(filtered["issue"] == issue) & (filtered["candidate"] == cand)]
                if not match.empty:
                    label = match.iloc[0]["position_label"]
                    desc = cluster_map.get(issue, {}).get(label, "")
                    row[cand] = f"**{label}**\n{desc}"
                else:
                    row[cand] = "—"
            rows.append(row)
        table_df = pd.DataFrame(rows).set_index("issue")
        st.dataframe(table_df, use_container_width=True)

# ---------------------------- Tab 8: Moral Foundations (Spider) -----------------------
with tabs[8]:
    st.header("🧭 Moral Foundations Explorer")
    with st.expander("ℹ️ What does this view show?"):
        st.markdown("""
        Compare candidates on the ten core moral foundations with a radar (spider) chart.
        Hover to see exact values. The table at right explains each foundation.
        """)

    dfm = load_moral_foundations(RUN_DIR)
    if dfm.empty:
        st.info("No moral foundations data found for this snapshot. Make sure step 16 ran for this timestamp.")
    else:
        # tidy names
        if "candidate" in dfm.columns:
            dfm["candidate"] = dfm["candidate"].astype(str).str.strip().str.title()

        # canonical foundation order for the spider
        F_ORDER = ["Care","Harm","Fairness","Cheating","Loyalty","Betrayal","Authority","Subversion","Sanctity","Degradation"]

        # aggregate mean score per candidate × foundation
        agg_df = (
            dfm.groupby(["candidate","foundation"], as_index=False)["score"]
               .mean()
               .dropna(subset=["score"])
        )
        if agg_df.empty:
            st.info("No foundation scores available after aggregation.")
        else:
            # layout: spider on left, explainer table on right
            left, right = st.columns([2, 1], gap="large")

            # candidate multi-select
            cand_opts = sorted(agg_df["candidate"].unique())
            sel_cands = left.multiselect(
                "Select candidates to compare on moral foundations:",
                options=cand_opts,
                default=cand_opts[:3]
            )

            # build Plotly radar/spider
            fig = go.Figure()
            for cand in (sel_cands or []):
                ser = (
                    agg_df[agg_df["candidate"] == cand]
                    .set_index("foundation")["score"]
                    .reindex(F_ORDER)
                )
                # fill missing with 0 so the trace is closed
                ser = ser.fillna(0)

                fig.add_trace(go.Scatterpolar(
                    r=ser.values.tolist(),
                    theta=F_ORDER,
                    mode="lines",
                    fill="toself",
                    name=cand,
                    hovertemplate="<b>%{text}</b><br>%{theta}: %{r:.2f}<extra></extra>",
                    text=[cand]*len(F_ORDER),
                ))

            fig.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True)
                ),
                showlegend=True,
                title="Moral Foundation Profiles (Hover for Details)"
            )

            if sel_cands:
                left.plotly_chart(fig, use_container_width=True)
            else:
                left.info("Select at least one candidate to render the spider chart.")

            # explainer table
            FOUNDATION_DESCRIPTIONS = {
                "Care": "Concern for the well-being of others; compassion and empathy.",
                "Harm": "Avoidance of cruelty or suffering; focus on protecting others.",
                "Fairness": "Desire for justice, equality, and proportionality.",
                "Cheating": "Violation of fairness or dishonest behavior.",
                "Loyalty": "Support for in-group members and shared identity.",
                "Betrayal": "Disloyalty or perceived treason against one's group.",
                "Authority": "Respect for tradition, order, and legitimate hierarchy.",
                "Subversion": "Rejection or disruption of established authority.",
                "Sanctity": "Concern for purity, sacredness, or moral cleanliness.",
                "Degradation": "Violation of purity norms or moral desecration.",
            }
            right.markdown("### 🧠 Foundation Descriptions")
            desc_df = pd.DataFrame(
                [{"Foundation": k, "Description": v} for k, v in FOUNDATION_DESCRIPTIONS.items()]
            )
            right.dataframe(desc_df, use_container_width=True, hide_index=True)

        # ---- optional: per-group breakdown below the spider ----
        st.markdown("### Group breakdown")
        sf_opts = sorted(dfm["foundation"].dropna().unique())
        if sf_opts:
            sc_opts = sorted(dfm["candidate"].dropna().unique())
            sc = st.selectbox("Candidate", sc_opts, key="mf_candidate_breakdown")
            sf = st.selectbox("Moral foundation", sf_opts, key="mf_foundation_breakdown")
            sub = dfm[(dfm["candidate"] == sc) & (dfm["foundation"] == sf)].copy()
            if sub.empty:
                st.info("No socio-demographic breakdown available for this candidate/foundation.")
            else:
                global_min, global_max = float(dfm["score"].min()), float(dfm["score"].max())
                chart = (
                    alt.Chart(sub)
                    .mark_bar()
                    .encode(
                        x=alt.X("group:N", sort="-y", title="Socio-Demographic Group"),
                        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[global_min, global_max])),
                        tooltip=["group", alt.Tooltip("score:Q", format=".2f"), "justification"]
                    )
                    .properties(height=400)
                )
                st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No foundation list available to render group breakdown.")


# ------------------------------ Tab 9: Change Over Time ------------------------------
with tabs[9]:
    st.header("⏱️ Change Over Time")

    stamps_all = list_run_stamps(race_id)
    if not stamps_all:
        st.info("No historical snapshots available yet.")
    else:
        # Ranked issues bump chart
        records = []
        for s in stamps_all:
            rd = pick_run_dir(race_id, s)
            f = rd / "selected_issues_ranked.json"
            if f.exists():
                obj = json.loads(f.read_text())
                for it in obj.get("ranked_issues", []):
                    records.append({"stamp": s, "issue": it.get("issue"), "rank": it.get("rank", None)})
        if records:
            hist = pd.DataFrame(records).dropna(subset=["issue","rank"])
            hist["stamp_dt"] = pd.to_datetime(hist["stamp"], format="%Y%m%d_%H%M%S")
            sel_issues = st.multiselect("Filter issues (optional)", sorted(hist["issue"].unique()))
            if sel_issues:
                hist = hist[hist["issue"].isin(sel_issues)]
            st.altair_chart(
                alt.Chart(hist).mark_line(point=True).encode(
                    x=alt.X("stamp_dt:T", title="Run Timestamp"),
                    y=alt.Y("rank:Q", title="Rank (1 = highest)", scale=alt.Scale(reverse=False)),
                    color="issue:N",
                    tooltip=["issue","stamp","rank"]
                ).properties(height=350),
                use_container_width=True
            )
        else:
            st.info("No ranked issue history found.")

        # Optional: polarity trend by issue
        pol_records = []
        for s in stamps_all:
            rd = pick_run_dir(race_id, s)
            fp = rd / "framing_polarity.jsonl"
            if fp.exists():
                rows = [json.loads(line) for line in fp.read_text().splitlines() if line.strip()]
                dfp = pd.DataFrame(rows)
                if not dfp.empty and "framing_polarity_score" in dfp.columns:
                    dfp["stamp"] = s
                    pol_records.append(dfp[["issue","framing_polarity_score","stamp"]])
        if pol_records:
            pol = pd.concat(pol_records, ignore_index=True)
            pol["stamp_dt"] = pd.to_datetime(pol["stamp"], format="%Y%m%d_%H%M%S")
            agg = pol.groupby(["issue","stamp_dt"], as_index=False)["framing_polarity_score"].mean()
            st.subheader("📈 Mean Framing Polarity by Issue Over Time")
            st.altair_chart(
                alt.Chart(agg).mark_line(point=True).encode(
                    x="stamp_dt:T",
                    y=alt.Y("framing_polarity_score:Q", scale=alt.Scale(domain=[-1,1])),
                    color="issue:N",
                    tooltip=["issue",alt.Tooltip("framing_polarity_score:Q", format=".2f"),"stamp_dt:T"]
                ).properties(height=350),
                use_container_width=True
            )
        # ---------------- Roles over time (Hero/Neutral/Villain) ----------------
        st.subheader("🧪 Roles over time (share per candidate)")
        role_rows = []
        for s in stamps_all:
            rd = pick_run_dir(race_id, s)
            d = load_looker_export(rd)
            if d.empty or "refined_role_label" not in d.columns or "candidate" not in d.columns:
                continue
            d = d[["candidate", "refined_role_label"]].dropna()
            if d.empty:
                continue
            g = (
                d.groupby(["candidate", "refined_role_label"])
                 .size()
                 .reset_index(name="n")
            )
            totals = g.groupby("candidate")["n"].transform("sum")
            g["share"] = g["n"] / totals
            g["stamp"] = s
            role_rows.append(g)
        if role_rows:
            roles = pd.concat(role_rows, ignore_index=True)
            roles["stamp_dt"] = pd.to_datetime(roles["stamp"], format="%Y%m%d_%H%M%S")
            # choose candidate(s) to display
            cand_opts = sorted(roles["candidate"].unique())
            sel_cands = st.multiselect("Candidates (roles over time)", cand_opts, default=cand_opts[:3], key="roles_over_time_cands")
            roles_f = roles[roles["candidate"].isin(sel_cands)] if sel_cands else roles
            base = (
                alt.Chart(roles_f)
                .mark_line(point=True)
                .encode(
                    x=alt.X("stamp_dt:T", title="Run Timestamp"),
                    y=alt.Y("share:Q", title="Share", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color("refined_role_label:N", title="Role", sort=["Hero", "Neutral", "Villain"]),
                    tooltip=["candidate","refined_role_label",alt.Tooltip("share:Q", format=".2%"),"stamp"]
                )
            )

            role_line = base.facet(column=alt.Column("candidate:N", title=None), columns=1)

            st.altair_chart(role_line, use_container_width=True)

        else:
            st.info("No role history available across stamps.")

        # ---------------- Voter persuasion & clarity over time -------------------
        st.subheader("🧠 Persuasion & Clarity over time (mean by issue)")
        pc_rows = []
        for s in stamps_all:
            rd = pick_run_dir(race_id, s)
            sdf_s = load_structured(rd)
            if sdf_s.empty:
                continue
            vp = sdf_s[sdf_s["prompt_type"].str.lower() == "voter_pov"][["candidate","issue","persuasiveness_score","issue_clarity"]].copy()
            if vp.empty:
                continue
            agg = (
                vp.groupby(["candidate","issue"], as_index=False)[["persuasiveness_score","issue_clarity"]]
                  .mean()
                  .assign(stamp=s)
            )
            pc_rows.append(agg)
        if pc_rows:
            pc = pd.concat(pc_rows, ignore_index=True)
            pc["stamp_dt"] = pd.to_datetime(pc["stamp"], format="%Y%m%d_%H%M%S")
            cand_opts = sorted(pc["candidate"].unique())
            sel_cand = st.selectbox("Candidate (persuasion/clarity over time)", cand_opts, key="pc_cand")
            issue_opts = sorted(pc[pc["candidate"] == sel_cand]["issue"].unique())
            sel_issue = st.selectbox("Issue", issue_opts, key="pc_issue")
            pc_f = pc[(pc["candidate"] == sel_cand) & (pc["issue"] == sel_issue)]
            if pc_f.empty:
                st.info("No persuasion/clarity records for this selection.")
            else:
                line1 = (
                    alt.Chart(pc_f)
                    .mark_line(point=True)
                    .encode(
                        x="stamp_dt:T",
                        y=alt.Y("persuasiveness_score:Q", title="Persuasiveness (0–1)", scale=alt.Scale(domain=[0,1])),
                        tooltip=["stamp", alt.Tooltip("persuasiveness_score:Q", format=".2f")]
                    )
                    .properties(title="Persuasiveness over time")
                )
                line2 = (
                    alt.Chart(pc_f)
                    .mark_line(point=True, color="orange")
                    .encode(
                        x="stamp_dt:T",
                        y=alt.Y("issue_clarity:Q", title="Clarity (1–5)", scale=alt.Scale(domain=[0,5])),
                        tooltip=["stamp", alt.Tooltip("issue_clarity:Q", format=".2f")]
                    )
                    .properties(title="Clarity over time")
                )
                st.altair_chart((line1 | line2), use_container_width=True)
        else:
            st.info("No persuasion/clarity history across stamps.")

        # ---------------- Moral foundations over time ----------------------------
        st.subheader("🧭 Moral foundations over time (mean by foundation)")
        mf_rows = []
        for s in stamps_all:
            rd = pick_run_dir(race_id, s)
            mf = load_moral_foundations(rd)
            if mf.empty:
                continue
            # average per candidate × foundation
            mf_agg = mf.groupby(["candidate","foundation"], as_index=False)["score"].mean()
            mf_agg["stamp"] = s
            mf_rows.append(mf_agg)
        if mf_rows:
            mft = pd.concat(mf_rows, ignore_index=True)
            mft["stamp_dt"] = pd.to_datetime(mft["stamp"], format="%Y%m%d_%H%M%S")
            cand_opts = sorted(mft["candidate"].unique())
            sel_cand = st.selectbox("Candidate (moral over time)", cand_opts, key="mf_cand_over_time")
            mft_f = mft[mft["candidate"] == sel_cand]
            if mft_f.empty:
                st.info("No moral foundation history for this candidate.")
            else:
                base = (
                    alt.Chart(mft_f)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("stamp_dt:T", title="Run Timestamp"),
                        y=alt.Y("score:Q"),
                        color=alt.Color("foundation:N", title="Foundation"),
                        tooltip=["foundation","stamp",alt.Tooltip("score:Q", format=".2f")]
                    )
                    .properties(height=280)
                )

                grid = base.facet(column=alt.Column("foundation:N", title=None), columns=3)

                st.altair_chart(grid, use_container_width=True)

        else:
            st.info("No moral foundation history across stamps.")
