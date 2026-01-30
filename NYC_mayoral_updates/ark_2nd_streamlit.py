import streamlit as st
import pandas as pd
import json
import altair as alt
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import re
from pathlib import Path
import geopandas as gpd
import pydeck as pdk
from hashlib import md5
import os
import numpy as np
import warnings
import time
import ast
from shapely import wkb


warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

st.set_page_config(layout="wide")

# --- Logo and Header ---
st.image("src/pharos_logo.png", width=180)
st.markdown("# 2026 Arkansas 2nd Congressional District Election Narrative Intelligence Dashboard")

# --- Load Data Functions ---
@st.cache_data
def load_main():
    try:
        df = pd.read_parquet("looker_export_ark_2nd.parquet")
    except:
        df = pd.read_csv("looker_export_ark_2nd.csv")
    for col in [
        "issue_topic_affinities", "matched_moral_foundations_semantic_scores",
        "framing_polarity_score", "positive_frame", "negative_frame",
        "framing_role_positive", "framing_role_negative"
    ]:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: json.loads(x) if pd.notnull(x) and isinstance(x, str) and x.startswith("{") else x)
    return df




@st.cache_data
def load_framing():
    return pd.read_parquet("framing_contrast_ark_2nd.parquet")

@st.cache_data
def load_top_issues():
    try:
        df = pd.read_parquet("responses_deepseek_ark_2nd.parquet")
        return df[df["prompt_type"] == "top_issues"].to_dict("records")
    except:
        with open("responses_deepseek_ark_2nd.jsonl") as f:
            return [json.loads(line) for line in f if json.loads(line).get("prompt_type") == "top_issues"]

@st.cache_data
def load_structured():
    return pd.read_parquet("structured_flat_ark_2nd.parquet")



def _join_list(x):
    return ", ".join(x) if isinstance(x, list) and x else "N/A"


# --- Load Data ---
df = load_main()
sdf = load_structured()
fdf = load_framing()
top_issues_raw = load_top_issues()

# --- Normalize structured fields coming from 'structured_flat_ark_2nd.parquet' ---
# 1) Drop the 'structured.' prefix (e.g., 'structured.persuasiveness_score' -> 'persuasiveness_score')
if any(c.startswith("structured.") for c in sdf.columns):
    sdf = sdf.rename(columns={c: c.split("structured.", 1)[1] for c in sdf.columns if c.startswith("structured.")})

# 2) Coerce list-like fields (they may be lists or stringified JSON)
_list_cols = [
    "strengths",
    "concerns",
    "demographic_appeal",
    "moral_values",
    "top_known_policies",
    "misconceptions",
    "aligned_with_party_on",
    "differs_from_party_on",
]
for col in _list_cols:
    if col in sdf.columns:
        # 2) Coerce list-like fields (they may be lists, ndarrays, or stringified JSON)
        _list_cols = [
            "strengths",
            "concerns",
            "demographic_appeal",
            "moral_values",
            "top_known_policies",
            "misconceptions",
            "aligned_with_party_on",
            "differs_from_party_on",
        ]

        def _to_list(v):
            import numpy as _np
            import pandas as _pd
            # null-ish
            if v is None or (_pd.isna(v) if isinstance(v, (float, _np.floating)) else False):
                return []
            # already list/tuple
            if isinstance(v, (list, tuple)):
                return [str(x) if not isinstance(x, str) else x for x in v if not (_pd.isna(x) if isinstance(x, (float, _np.floating)) else False)]
            # numpy array
            if isinstance(v, _np.ndarray):
                return [str(x) if not isinstance(x, str) else x for x in v.tolist() if not (_pd.isna(x) if isinstance(x, (float, _np.floating)) else False)]
            # string: maybe JSON
            if isinstance(v, str):
                s = v.strip()
                if not s or s.upper() == "NA":
                    return []
                if (s.startswith("[") and s.endswith("]")) or (s.startswith("{") and s.endswith("}")):
                    try:
                        parsed = json.loads(s)
                        if isinstance(parsed, list):
                            return [str(x) if not isinstance(x, str) else x for x in parsed]
                        if isinstance(parsed, dict):
                            # turn dict into simple list for display (optional)
                            return [f"{k}: {parsed[k]}" for k in parsed]
                    except Exception:
                        pass
                return [s]  # plain string token
            # anything else (e.g., ints/bools)
            return [str(v)]

        for col in _list_cols:
            if col in sdf.columns:
                sdf[col] = sdf[col].apply(_to_list)


# 3) Coerce numeric fields
_num_cols = ["persuasiveness_score", "issue_clarity", "media_visibility_score", "contrast_score", "framing_polarity_score"]
for col in _num_cols:
    if col in sdf.columns:
        sdf[col] = pd.to_numeric(sdf[col], errors="coerce")

# Normalize candidate names once
df["candidate"] = df["candidate"].str.strip().str.title()
sdf["candidate"] = sdf["candidate"].str.strip().str.title()
fdf["candidate"] = fdf["candidate"].str.strip().str.title()


for col in ["salience_score", "salience_mentions", "framing_polarity_score"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")



# --- Tabs ---
tabs = st.tabs([
    "Roles", 
    "Framing Polarity", "Top Issues", "Framing Wordclouds", "Narrative Insights", "Voter Persuasion Insights", "Candidate Issue Positions",  "Moral Foundations", 
])

candidates = sorted(df["candidate"].dropna().unique())



# --- Tab 0: Roles ---
with tabs[0]:
    st.header("🦸 Narrative Roles")
    selected = st.multiselect("Filter candidates:", candidates, default=candidates)
    filtered = df[df["candidate"].isin(selected)]
    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        This chart shows the **distribution of narrative roles** for each candidate, as assigned by the LLM.

        - **Hero**: Framed positively, with agency and alignment to valued goals.
        - **Villain**: Framed negatively, responsible for harm or conflict.
        - **Neutral**: Described without clear moral or narrative positioning.

        The percentages reflect **how often each candidate was framed in that role** across the underlying media content.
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
        tooltip=[
            alt.Tooltip("candidate:N"),
            alt.Tooltip("refined_role_label:N", title="Role"),
            alt.Tooltip("count:Q", title="Count"),
            alt.Tooltip("percentage:Q", title="% of Candidate", format=".1f")
        ]
    )

    placeholder = st.empty()
    with placeholder.container():
        st.altair_chart(chart, use_container_width=True)



# --- Tab 1: Framing Polarity ---
with tabs[1]:
    st.header("🪞 Framing Polarity")
    framing_df = fdf[fdf["prompt_type"] == "framing"]
    framing_df["framing_polarity_score"] = pd.to_numeric(framing_df["framing_polarity_score"], errors="coerce")
    framing_df = framing_df[framing_df["framing_polarity_score"].notnull()]
    with st.expander("ℹ️ What does the framing polarity chart show?"):
        st.markdown("""
        This matrix shows how **positively or negatively** each candidate is framed on different issues.

        - **Green = Positive framing** (e.g., praised, aligned with solution)
        - **Red = Negative framing** (e.g., blamed, criticized, associated with harm)
        - **Gray = Neutral framing**

        The polarity score ranges from **-1 (highly negative)** to **+1 (highly positive)** and is based on LLM analysis of narrative tone and implications.
        """)

    st.subheader("Candidate × Issue Matrix")
    
    chart = alt.Chart(framing_df).mark_circle(size=250).encode(
        x="issue:N", y="candidate:N",
        color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(domain=[-1, 0, 1], range=["#FF0051", "#F0F0F0", "#00FF00"])),
        tooltip=[
            alt.Tooltip("candidate:N"),
            alt.Tooltip("issue:N"),
            alt.Tooltip("framing_polarity_score:Q", title="Polarity Score", format=".2f")
        ]
    )
    placeholder = st.empty()
    with placeholder.container():
        st.altair_chart(chart, use_container_width=True)

# --- Tab 2: Top Issues ---
with tabs[2]:
    with st.expander("ℹ️ What does the Top Issues view show?"):
        st.markdown("""
        This view lists the **top priority issues** for each candidate, based on how they present themselves to voters.
        """)

    st.header("📋 Top Issues by Candidate")

    def _parse_top_issues_text(text: str) -> list[str]:
        """Return a list of issue strings only (no confidence/evidence)."""
        if not isinstance(text, str):
            return []
        s = text.strip()
        if not s or s.upper() == "NA":
            return []

        # Try JSON first
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()]
            if isinstance(obj, dict):
                ans = obj.get("answer")
                if isinstance(ans, list):
                    return [str(x).strip() for x in ans if str(x).strip()]
                if isinstance(ans, str):
                    parts = [p.strip() for p in ans.split(",") if p.strip()]
                    return parts
        except Exception:
            pass

        # Normalize by lines and strip quotes/numbering
        lines = [ln.strip().strip('"').strip("'") for ln in s.splitlines() if ln.strip()]

        # Prefer an explicit 'answer:' line (even if prefixed by numbering or hyphen)
        for ln in lines:
            # remove leading "1. ", "- ", "• "
            ln_norm = re.sub(r'^\s*(\d+\.\s*|[-•]\s*)', '', ln, flags=re.IGNORECASE)
            m = re.match(r'(?i)^answer\s*:\s*(.+)$', ln_norm)
            if m:
                ans = m.group(1).strip()
                return [p.strip() for p in ans.split(",") if p.strip()]

        # Otherwise, if the whole string starts with answer: grab it
        m = re.search(r'(?im)^\s*answer\s*:\s*(.+)$', s)
        if m:
            ans = m.group(1).strip()
            return [p.strip() for p in ans.split(",") if p.strip()]

        # If we do have numbered/hyphen bullets, filter out confidence/evidence lines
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

        # Fallback: split by commas
        if "," in s:
            return [p.strip() for p in s.split(",") if p.strip()]

        # Or split by lines
        return [ln for ln in lines if not re.match(r'(?i)^(confidence|evidence_refs)\s*:', ln)]


    issue_map = {}
    for r in top_issues_raw:
        cand = str(r.get("candidate", "")).strip().title()
        items = _parse_top_issues_text(r.get("response", ""))
        if items:
            issue_map[cand] = items[:10]

    if not issue_map:
        st.info("No parsed top-issues yet. Make sure your `responses_deepseek_ark_2nd.*` has non-empty `top_issues` answers.")
    else:
        selected = st.multiselect(
            "Select candidates",
            sorted(issue_map.keys()),
            default=list(sorted(issue_map.keys()))[:4]
        )

        cols = st.columns(max(len(selected), 1))
        for i, cand in enumerate(selected or []):
            cols[i].markdown(f"**{cand}**")
            for j, issue in enumerate(issue_map.get(cand, []), 1):
                cols[i].markdown(f'{j}. "{issue}"')


# --- Tab 3: Framing Wordclouds ---
with tabs[3]:
    with st.expander("ℹ️ What do the Narrative Tags and Wordclouds show?"):
        st.markdown("""
        This view displays **common narrative elements** used to describe each candidate on key issues.

        - Tags include:
        - **Traits** (e.g., "decisive", "corrupt")
        - **Themes** (e.g., "economic freedom", "social justice")
        - **Criticisms**, **Archetypes**, and **Alignments**
        - These were extracted using LLMs from how the candidate is portrayed in public discourse.

        The word clouds give a **visual summary** of recurring narrative language—larger words appear more often.

        Use this view to explore how **framing, praise, and critique** vary across issues and candidates.
        """)

    st.header("🧩 Narrative Tags & Wordclouds")

    @st.cache_data
    def load_narratives():
        import pandas as pd
        path = "framing_narratives_enriched_ark_2nd.parquet"
        if not Path(path).exists():
            return pd.DataFrame()
        
        df = pd.read_parquet(path)
        return df[df["prompt_type"] == "framing"].reset_index(drop=True)

    
    narratives = load_narratives()
    candidate_filter = st.selectbox("Select a candidate:", sorted(narratives["candidate"].dropna().unique()), key="distinct_candidate")
    issue_filter = st.multiselect("Select issue(s):", sorted(narratives["issue"].dropna().unique()), default=narratives["issue"].dropna().unique(), key="distinct_issues")

    filtered = narratives[
        (narratives["candidate"] == candidate_filter) &
        (narratives["issue"].isin(issue_filter))
    ]

    def display_wordcloud(title, field):
        st.subheader(title)
        tokens = []
        for items in filtered[field].dropna():
            # If it’s a stringified list (e.g. from an earlier bug), still try to parse
            if isinstance(items, str):
                try:
                    items = json.loads(items)
                except Exception:
                    items = []
            # Accept both real lists and NumPy arrays
            if isinstance(items, (list, np.ndarray)):
                tokens.extend(items)
        if tokens:
            text = " ".join(tokens)
            wc = WordCloud(width=800, height=300, background_color="white").generate(text)
            st.image(wc.to_image())
        else:
            st.info("No data to display.")

    # Wordclouds to show
    placeholder = st.empty()
    with placeholder.container():
        display_wordcloud("Traits", "traits")
        display_wordcloud("Themes", "themes")
        display_wordcloud("Criticisms", "criticisms")
        display_wordcloud("Archetypes", "archetypes")
        display_wordcloud("Alignments", "alignments")

# --- Tab 4: Structured Narrative Insights ---
with tabs[4]:
    
    st.header("🔍 Narrative Insights")
    with st.expander("ℹ️ What are Structured Narrative Insights?"):
        st.markdown("""
        This view summarizes how each **candidate frames key issues** using structured LLM prompts. Each cell reflects a **short narrative extract** generated by the model, aligned with four lenses:

        - **Contrastive**: How the candidate differentiates their position from others in their party.
        - **Moral**: The moral values or ethical language used (e.g. fairness, harm, liberty).
        - **Salience**: What is the candidate best known for in the context of an issue and what misconceptions exist.
        - **Voter POV**: Strong/weak points for the candidate from the **perspective of swing voters**.

        Use this to compare how candidates not only state their views, but construct **meaningful narratives** around them.
        """)

    if sdf.empty:
        st.warning("Structured insights not loaded — waiting for data.")
    else:
        pt = st.selectbox("Prompt Type", sorted(sdf["prompt_type"].unique()))
        cand = st.selectbox("Candidate", sorted(sdf["candidate"].unique()), key="structured_cand")
        sub = sdf[(sdf["prompt_type"] == pt) & (sdf["candidate"] == cand)]

        if pt == "voter_pov":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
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
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Top Known Policies: " + _join_list(row.get("top_known_policies", [])))
                st.markdown("- Misconceptions: " + _join_list(row.get("misconceptions", [])))
                st.markdown(f"**Visibility Score:** {row.get('media_visibility_score', 'N/A')}")
                st.divider()
        elif pt == "contrastive":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Aligned With Party On: " + _join_list(row.get("aligned_with_party_on", [])))
                st.markdown("- Differs From Party On: " + _join_list(row.get("differs_from_party_on", [])))

                st.markdown(f"**Contrast Score:** {row.get('contrast_score', 'N/A')}")
                st.divider()

# --- Tab X: Voter Persuasion Insights ---
with tabs[5]:  # adjust index if needed
    st.header("🧠 Voter Persuasion Insights")
    with st.expander("ℹ️ How to interpret Persuasion and Clarity scores"):
        st.markdown("""
        This view summarizes how **persuasive** and **clear** each candidate's responses appear to voters.

        - **Persuasion Score**: Reflects how compelling and emotionally resonant the candidate’s arguments are.
        - High scores often reflect strong framing, vivid language, or motivational tone.
        - **Clarity Score**: Measures how easy the language is to follow and how clearly the core point is communicated.
        - High clarity often reflects concise sentences, minimal jargon, and a clear logical structure.
        
        **Use Case**: Spot candidates who may be inspiring but vague, or others who are clear but less emotionally persuasive. Look for balance in both dimensions.
        """)



    # Filter structured voter_pov entries
    voter_df = sdf[sdf["prompt_type"] == "voter_pov"]
    if voter_df.empty:
        st.info("No voter perception data available.")
    else:
        st.subheader("🎯 Persuasion vs. Clarity by Issue (Multi-Candidate View)")
           
        # Filter candidate selection
        all_candidates = sorted(voter_df["candidate"].dropna().unique())
        selected_candidates = st.multiselect("Select candidates to compare", all_candidates, default=all_candidates[:3])

        bubble_df = voter_df[
            voter_df["candidate"].isin(selected_candidates)
        ].copy()

        bubble_df["persuasiveness_score"] = pd.to_numeric(bubble_df["persuasiveness_score"], errors="coerce")
        bubble_df["issue_clarity"] = pd.to_numeric(bubble_df["issue_clarity"], errors="coerce")
        bubble_df = bubble_df.dropna(subset=["persuasiveness_score", "issue_clarity"])

        if not bubble_df.empty:
            # Add jitter
            bubble_df["clarity_jitter"] = bubble_df["issue_clarity"] + np.random.uniform(-0.05, 0.05, size=len(bubble_df))
            bubble_df["persuasion_jitter"] = bubble_df["persuasiveness_score"] + np.random.uniform(-0.05, 0.05, size=len(bubble_df))

            # Fixed axis
            x_min, x_max = 0, 5
            y_min, y_max = 0, 1

            scatter = alt.Chart(bubble_df).mark_circle(size=200).encode(
                x=alt.X("clarity_jitter:Q", title="Clarity Score", scale=alt.Scale(domain=[x_min, x_max])),
                y=alt.Y("persuasion_jitter:Q", title="Persuasiveness Score", scale=alt.Scale(domain=[y_min, y_max])),
                color=alt.Color("candidate:N", title="Candidate"),
                tooltip=["candidate", "issue", "persuasiveness_score", "issue_clarity"]
            )

            guide_line = alt.Chart(pd.DataFrame({
                "x": [x_min, x_max],
                "y": [y_min, y_max]
            })).mark_line(strokeDash=[4, 4], color="gray").encode(
                x="x:Q",
                y="y:Q"
            )

            labels = alt.Chart(pd.DataFrame({
                "x": [0.5, 3.8],
                "y": [0.85, 0.1],
                "text": ["More persuasive than clear", "More clear than persuasive"]
            })).mark_text(align="left", dx=5, dy=-5, fontSize=12, color="gray").encode(
                x="x:Q",
                y="y:Q",
                text="text:N"
            )

            final_chart = (scatter + guide_line + labels).properties(
                width=700,
                height=500,
                title="Persuasiveness vs. Clarity by Issue"
            )

            st.altair_chart(final_chart, use_container_width=True)
        else:
            st.info("No data available for selected candidates.")

        
        st.subheader("🎯 Persuasiveness Score by Candidate & Issue")
        voter_df["persuasiveness_score"] = pd.to_numeric(voter_df["persuasiveness_score"], errors="coerce")
        pscore_chart = alt.Chart(voter_df.dropna(subset=["persuasiveness_score"])).mark_circle(size=150).encode(
            x=alt.X("candidate:N", title="Candidate"),
            y=alt.Y("issue:N", title="Issue", sort="ascending"),
            color=alt.Color("persuasiveness_score:Q", scale=alt.Scale(scheme="greens")),
            size="persuasiveness_score:Q",
            tooltip=["candidate", "issue", alt.Tooltip("persuasiveness_score:Q", format=".2f")]
        ).properties(height=400)
        st.altair_chart(pscore_chart, use_container_width=True)

        st.subheader("📏 Issue Clarity by Candidate & Issue")
        voter_df["issue_clarity"] = pd.to_numeric(voter_df["issue_clarity"], errors="coerce")
        clarity_chart = alt.Chart(voter_df.dropna(subset=["issue_clarity"])).mark_circle(size=150).encode(
            x=alt.X("candidate:N", title="Candidate"),
            y=alt.Y("issue:N", title="Issue", sort="ascending"),
            color=alt.Color("issue_clarity:Q", scale=alt.Scale(scheme="blues")),
            size="issue_clarity:Q",
            tooltip=["candidate", "issue", alt.Tooltip("issue_clarity:Q", format=".1f")]
        ).properties(height=400)
        st.altair_chart(clarity_chart, use_container_width=True)

        st.subheader("👥 Demographic Appeal Word Cloud")
        selected_candidate = st.selectbox("Select candidate", sorted(voter_df["candidate"].dropna().unique()), key="demo_wc_cand")
        issues_for_cand = voter_df[voter_df["candidate"] == selected_candidate]["issue"].dropna().unique().tolist()
        selected_issues = st.multiselect("Optional: Filter by issue(s)", issues_for_cand, default=issues_for_cand)

        demo_df = voter_df[
            (voter_df["candidate"] == selected_candidate) &
            (voter_df["issue"].isin(selected_issues))
        ]

        tokens = []
        for appeal in demo_df["demographic_appeal"].dropna():
            if isinstance(appeal, list):
                tokens.extend(appeal)

        if tokens:
            wc = WordCloud(width=800, height=300, background_color="white").generate(" ".join(tokens))
            st.image(wc.to_image())
        else:
            st.info("No demographic appeal data available.")


with tabs[6]:
    st.header("🧭 Ideological Consistency Across Issues")

    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        This connected dot plot shows how each candidate positions themselves **ideologically across issues**:

        - Each **horizontal line** represents one candidate's issue positions
        - **Left = progressive**, **Right = conservative**
        - Connected lines make it easy to spot consistency or contradiction

        > Use this to analyze whether a candidate is consistently left/right — or shifting ideologically depending on the topic.
        """)

    @st.cache_data
    def load_detailed_scores():
        positions = pd.read_parquet("candidate_position_scores_ark_2nd_flat.parquet").copy()

        # unify expected column names
        rename_pos = {}
        if "label" in positions.columns: rename_pos["label"] = "position_label"
        if "score" in positions.columns: rename_pos["score"] = "position_score"
        positions = positions.rename(columns=rename_pos)

        # NOTE: your current 'candidate_ideology_positions_ark_2nd.parquet' contains
        # issue/cluster_label/cluster_summary/includes (no ideology_score). Handle gently:
        ideologies = pd.read_parquet("candidate_ideology_positions_ark_2nd.parquet").copy()

        # If the expected columns aren't present, fabricate a minimal mapping so the tab still renders
        if not {"issue", "position_label", "ideology_score"}.issubset(set(ideologies.columns)):
            # Derive a thin table: use 'includes' as position_label (one row per include), set ideology_score to NaN
            if set(["issue", "includes"]).issubset(ideologies.columns):
                # explode includes
                tmp = ideologies[["issue", "includes"]].dropna().copy()
                tmp = tmp.explode("includes")
                tmp = tmp.rename(columns={"includes": "position_label"})
                tmp["ideology_score"] = pd.NA
                tmp["justification"] = ""
                ideologies = tmp
            else:
                # empty placeholder to avoid KeyErrors downstream
                ideologies = pd.DataFrame(columns=["issue", "position_label", "ideology_score", "justification"])

        return positions, ideologies


    positions_df, ideology_df = load_detailed_scores()

    # guard in case nothing usable
    if positions_df.empty or set(["issue","candidate","position_label","position_score"]).difference(positions_df.columns):
        st.info("No candidate position scores yet.")
        st.stop()

    # === Merge ideology scores onto each position ===
    merged = positions_df.merge(
        ideology_df[["issue", "position_label", "ideology_score", "justification"]],
        on=["issue", "position_label"],
        how="left"
    )

    # === Filter to selected candidates and valid scores ===
    merged["position_score"] = pd.to_numeric(merged["position_score"], errors="coerce")
    merged["ideology_score"] = pd.to_numeric(merged["ideology_score"], errors="coerce")
    merged = merged.dropna(subset=["position_score", "ideology_score"])

    selected_candidates = st.multiselect(
        "Select candidates", 
        sorted(merged["candidate"].unique()),
        default=sorted(merged["candidate"].unique())[:3],
        key="ideology_consistency_candidates"
    )

    # === Pick dominant position (highest score) per candidate × issue ===
    filtered = (
        merged[merged["candidate"].isin(selected_candidates)]
        .sort_values(["candidate", "issue", "position_score"], ascending=[True, True, False])
        .drop_duplicates(subset=["candidate", "issue"])
        .copy()
    )

    # ✅ Diagnostic (remove after validation)
    # st.dataframe(filtered[filtered["issue"].str.contains("Housing affordability")])

    # === Order issues vertically by average ideology score (optional) ===
    issue_order = (
        filtered.groupby("issue")["ideology_score"]
        .mean().sort_values().index.tolist()
    )
    filtered["issue"] = pd.Categorical(filtered["issue"], categories=issue_order, ordered=True)

    # === Plot: Ideological Consistency Chart ===
    chart = alt.Chart(filtered).mark_line(point=True).encode(
        x=alt.X("ideology_score:Q", scale=alt.Scale(domain=[-1, 1]), title="Left (←) vs Right (→)"),
        y=alt.Y("issue:N", sort=issue_order, title="Issue"),
        color=alt.Color("candidate:N", title="Candidate"),
        detail="candidate:N",
        tooltip=[
            alt.Tooltip("candidate:N"),
            alt.Tooltip("issue:N"),
            alt.Tooltip("position_label:N", title="Position"),
            alt.Tooltip("ideology_score:Q", title="Ideology Score"),
            alt.Tooltip("justification:N")
        ]
    ).properties(height=700)

    st.altair_chart(chart, use_container_width=True)


    with st.expander("ℹ️ What does this table show?"):
        st.markdown("""
        For each **candidate × issue** pair, this table shows:
        - Their **dominant narrative position** (e.g., Progressive, Centrist)
        - A **short description** of what that position means

        Use this to quickly compare how candidates are framing their stance on key issues.
        """)

    @st.cache_data
    def load_issue_positions():
        df = pd.read_parquet("candidate_position_scores_ark_2nd_flat.parquet").copy()

        # unify column names (parquet currently has label/score)
        if "label" in df.columns and "position_label" not in df.columns:
            df = df.rename(columns={"label": "position_label"})
        if "score" in df.columns and "position_score" not in df.columns:
            df = df.rename(columns={"score": "position_score"})

        required = {"candidate", "issue", "position_label", "position_score"}
        if not required.issubset(df.columns):
            # return empty to let caller handle gracefully
            return pd.DataFrame(columns=list(required))

        # ensure numeric
        df["position_score"] = pd.to_numeric(df["position_score"], errors="coerce")

        # dominant per (candidate, issue)
        df_sorted = df.sort_values(["candidate", "issue", "position_score"],
                                ascending=[True, True, False])
        dominant = df_sorted.drop_duplicates(subset=["candidate", "issue"])
        return dominant



    # Custom HTML table with wrapping and markdown rendering
    @st.cache_data
    def render_wrapped_table(df):
        headers = df.columns.tolist()
        html = "<style>td, th { padding: 10px; text-align: left; vertical-align: top; white-space: normal !important; word-wrap: break-word; max-width: 300px; }</style>"
        html += "<div style='overflow-x: auto;'><table><thead><tr>"
        html += "".join([f"<th>{col}</th>" for col in headers])
        html += "</tr></thead><tbody>"
        for _, row in df.iterrows():
            html += "<tr>" + "".join([f"<td>{row[col]}</td>" for col in headers]) + "</tr>"
        html += "</tbody></table></div>"
        st.markdown(html, unsafe_allow_html=True)

    @st.cache_data
    def load_position_summaries():
        """
        Return a dict: { issue: {cluster_label: cluster_summary, ...}, ... }
        Try JSON first (root or outputs/), else fall back to the parquet produced by the converter.
        """
        # 1) JSON (root)
        root_json = Path("issue_position_clusters_ark_2nd.json")
        if root_json.exists():
            with root_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)
            # ensure mapping shape
            if isinstance(raw, dict):
                # already {issue: [ {cluster_label, cluster_summary, includes}, ... ]}
                out = {}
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

        # 2) JSON (outputs/)
        out_json = Path("outputs/issue_position_clusters_ark_2nd.json")
        if out_json.exists():
            with out_json.open("r", encoding="utf-8") as f:
                raw = json.load(f)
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

        # 3) Parquet fallback built by converter
        pqt = Path("candidate_ideology_positions_ark_2nd.parquet")
        if pqt.exists():
            df = pd.read_parquet(pqt)
            # Expect columns: issue, cluster_label, cluster_summary, includes
            # Build {issue: {cluster_label: cluster_summary}}
            if not df.empty and {"issue", "cluster_label", "cluster_summary"}.issubset(df.columns):
                m = (
                    df.dropna(subset=["issue", "cluster_label"])
                    .groupby(["issue", "cluster_label"], as_index=False)["cluster_summary"]
                    .first()
                )
                out = {}
                for issue, grp in m.groupby("issue"):
                    out[issue] = {row["cluster_label"]: row.get("cluster_summary", "")
                                for _, row in grp.iterrows()}
                return out

        # 4) Default empty mapping (keeps the tab alive)
        return {}


    pos_df = load_issue_positions()
    if pos_df.empty:
        st.info("No candidate position scores yet.")
        st.stop()

    cluster_map = load_position_summaries()

    # Build wide table: index=issue, columns=candidates
    issues = sorted(pos_df["issue"].unique())
    candidates = sorted(pos_df["candidate"].unique())
    rows = []

    for issue in issues:
        row = {"issue": issue}
        for cand in candidates:
            match = pos_df[(pos_df["issue"] == issue) & (pos_df["candidate"] == cand)]
            if not match.empty:
                label = match.iloc[0]["position_label"]
                desc = cluster_map.get(issue, {}).get(label, "")
                row[cand] = f"**{label}**\n{desc}"
            else:
                row[cand] = "—"
        rows.append(row)

    display_df = pd.DataFrame(rows).set_index("issue")
    render_wrapped_table(display_df.reset_index())






with tabs[7]:

    import pandas as pd
    import altair as alt
    import plotly.graph_objects as go
    import numpy as np


    @st.cache_data
    def load_moral_data_flat():
        df = pd.read_parquet("candidate_moral_foundation_matrix_by_group_ark_2nd_flat.parquet")
        df["candidate"] = df["candidate"].str.strip().str.title()
        return df
    df = load_moral_data_flat()



    st.header("🧭 Moral Foundations Explorer")

    with st.expander("ℹ️ What does this view show?"):
        st.markdown("""
        This interactive view displays how each candidate **scores on core moral foundations** (e.g., Care, Harm, Fairness, Loyalty, etc.) across different **socio-demographic groups**.

        - The scores are derived from LLM justifications based on candidate positioning, messaging, and associated narratives.
        - The bar height shows **moral resonance**, while tooltips provide context-specific **LLM-generated justifications**.
        - Use this to explore **which groups associate candidates with moral narratives like fairness, harm, or cheating**.
        """)

    # === Compute aggregation
    agg_df = df.groupby(["candidate", "foundation"], as_index=False)["score"].mean()
    global_min, global_max = df["score"].min(), df["score"].max()

        # === Foundation Descriptions (used for tooltip)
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

    # === Multi-candidate selector
    selected_cands = st.multiselect(
        "Select candidates to compare on moral foundations:",
        options=sorted(agg_df["candidate"].unique()),
        default=sorted(agg_df["candidate"].unique())[:4]
    )

    # === Plotly spider chart with tooltips
    if selected_cands:
        fig = go.Figure()

        for cand in selected_cands:
            data = agg_df[agg_df["candidate"] == cand].copy()
            data = data.sort_values("foundation")  # consistent axis order
            foundations = data["foundation"].tolist()
            scores = data["score"].tolist()
            descriptions = [FOUNDATION_DESCRIPTIONS.get(f, "") for f in foundations]

            # Main radar line
            fig.add_trace(go.Scatterpolar(
                r=scores,
                theta=foundations,
                mode='lines',
                fill='toself',
                name=cand,
            ))

            # Add transparent markers with rich tooltip per point
            fig.add_trace(go.Scatterpolar(
                r=scores,
                theta=foundations,
                mode='markers',
                name=f"{cand} (hover)",
                marker=dict(size=8, color='rgba(0,0,0,0)'),
                hovertemplate="<b>%{text}</b><br>Score: %{r:.2f}<extra></extra>",
                text=[f"{cand} — {f}<br>{desc}" for f, desc in zip(foundations, descriptions)]
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[global_min, global_max])),
            showlegend=True,
            title="Moral Foundation Profiles (Hover for Details)",
            hovermode="closest"
        )

        # Layout: chart and foundation description table side-by-side
        chart_col, desc_col = st.columns([2, 1])

        with chart_col:
            st.plotly_chart(fig, use_container_width=True)

        with desc_col:
            st.markdown("### 🧠 Foundation Descriptions")
            desc_df = pd.DataFrame([
                {"Foundation": k, "Description": v}
                for k, v in FOUNDATION_DESCRIPTIONS.items()
            ])
            st.dataframe(desc_df, use_container_width=True, hide_index=True)




    # === Altair chart for a single foundation
    moral_candidates = sorted(df["candidate"].dropna().unique())
    selected_candidate = st.selectbox("Choose a candidate", moral_candidates)

    selected_foundation = st.selectbox("Choose a moral foundation", sorted(df["foundation"].unique()))

    filtered = df[(df["candidate"] == selected_candidate) & (df["foundation"] == selected_foundation)].copy()
    desc = FOUNDATION_DESCRIPTIONS.get(selected_foundation.title(), "")
    filtered["foundation_description"] = str(desc)

    st.subheader(f"{selected_foundation.title()} Scores for {selected_candidate.title()}")

    chart = alt.Chart(filtered).mark_bar().encode(
        x=alt.X("group:N", title="Socio-Demographic Group", sort="-y"),
        y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[global_min, global_max])),
        tooltip=[
            alt.Tooltip("group:N", title="Group"),
            alt.Tooltip("score:Q", title="Score"),
            alt.Tooltip("justification:N", title="LLM Justification"),
            alt.Tooltip("foundation:N", title="Foundation"),
            alt.Tooltip("foundation_description:N", title="Foundation Description")
        ]
    ).properties(width=700, height=400)

    filtered = df[(df["candidate"] == selected_candidate) &
                (df["foundation"] == selected_foundation)].copy()
    if filtered.empty:
        st.info("No socio-demographic breakdown available for this candidate/foundation.")
    else:
        st.altair_chart(chart, use_container_width=True)

    with st.expander("🔍 View underlying data table"):
        st.dataframe(filtered.sort_values("score", ascending=False), use_container_width=True)



