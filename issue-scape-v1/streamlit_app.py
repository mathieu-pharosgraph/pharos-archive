import streamlit as st
import pandas as pd
import json
import altair as alt
import plotly.express as px
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import io

st.set_page_config(layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("looker_export.csv")
    for col in [
        "issue_topic_affinities",
        "matched_moral_foundations_semantic_scores",
        "framing_polarity_score",
        "positive_frame",
        "negative_frame",
        "framing_role_positive",
        "framing_role_negative"
    ]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: json.loads(x) if pd.notnull(x) and x.startswith("{") else x
            )
    return df

df = load_data()

for col in ["salience_score", "salience_mentions", "framing_polarity_score"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# --- Tabs ---
tabs = st.tabs(["Roles", "Frames", "Topics", "Salience", "Framing Polarity","Top Issues"])

# --- Common filters ---
candidates = sorted(df["candidate"].dropna().unique())
issues = sorted(df["issue"].dropna().unique())

# --- Tab: Roles ---
with tabs[0]:
    st.header("🦸 Narrative Roles")
    selected = st.multiselect("Filter candidates:", candidates, default=candidates)
    filtered = df[df["candidate"].isin(selected)]

    role_counts = filtered.groupby(["candidate", "refined_role_label"]).size().reset_index(name="count")
    chart = alt.Chart(role_counts).mark_bar().encode(
        x=alt.X("candidate:N", sort="-y"),
        y=alt.Y("count:Q"),
        color="refined_role_label:N",
        tooltip=["candidate", "refined_role_label", "count"]
    )
    st.altair_chart(chart, use_container_width=True)

    for cand in selected:
        with st.expander(f"{cand} — Full Responses"):
            sub = filtered[filtered["candidate"] == cand][["issue", "prompt_type", "refined_role_label", "response"]]
            st.dataframe(sub)

# --- Tab: Frames ---
with tabs[1]:
    st.header("🧠 Semantic Frames")
    frame_rows = []
    for _, row in df.iterrows():
        try:
            parsed = json.loads(row.get("matched_frames_semantic_scores", "{}"))
            for frame, score in parsed.items():
                score = float(score)
                frame_rows.append({"candidate": row["candidate"], "frame": frame, "score": score})
        except:
            continue
    frame_df = pd.DataFrame(frame_rows)
    if not frame_df.empty:
        norm = frame_df.groupby("candidate").apply(
            lambda g: g.assign(norm_score=(g["score"] / g["score"].sum()) * 100)
        ).reset_index(drop=True)
        chart = alt.Chart(norm).mark_rect().encode(
            x="frame:N",
            y="candidate:N",
            color=alt.Color("norm_score:Q", scale=alt.Scale(scheme="greens")),
            tooltip=["candidate", "frame", "norm_score"]
        )
        st.altair_chart(chart, use_container_width=True)

# --- Tab: Topics ---
with tabs[2]:
    st.header("🧭 Issue Topic Affinities")
    topic_rows = []
    for _, row in df.iterrows():
        for topic, score in row.get("issue_topic_affinities", {}).items():
            topic_rows.append({"candidate": row["candidate"], "topic": topic, "score": score})
    topic_df = pd.DataFrame(topic_rows)
    if not topic_df.empty:
        pivot = topic_df.groupby(["candidate", "topic"])["score"].mean().reset_index()
        pivot["topic"] = pivot["topic"].apply(lambda x: str(x).replace(" ", "\\n") if isinstance(x, str) and len(x) > 30 else str(x))

        chart = alt.Chart(pivot).mark_rect().encode(
            x=alt.X("topic:N", sort="-y", title="Topic", axis=alt.Axis(labelAngle=-45, labelOverlap=False, labelLimit=400, labelFlush=False, labelExpr="datum")),
            y=alt.Y("candidate:N"),
            color=alt.Color("score:Q", scale=alt.Scale(scheme="blues")),
            tooltip=["candidate", "topic", "score"]
        )
        st.altair_chart(chart, use_container_width=True)

# --- Tab: Salience ---
with tabs[3]:
    st.header("📢 Salience Analysis")
    salient = df[df["salience_score"].notnull() & df["salience_mentions"].notnull()]

    if not salient.empty:
        scatter = alt.Chart(salient).mark_circle(size=60).encode(
            x=alt.X("salience_mentions:Q", title="Mentions"),
            y=alt.Y("salience_score:Q", title="Salience Score"),
            color="candidate:N",
            tooltip=["candidate", "issue", "salience_score", "salience_mentions"]
        )
        st.altair_chart(scatter, use_container_width=True)

    st.subheader("Moral Foundations by Candidate (Normalized)")
    moral_rows = []
    for _, row in df.iterrows():
        for moral, score in row.get("matched_moral_foundations_semantic_scores", {}).items():
            moral_rows.append({"candidate": row["candidate"], "moral": moral, "score": float(score)})
    moral_df = pd.DataFrame(moral_rows)
    if not moral_df.empty:
        norm = moral_df.groupby("candidate").apply(
            lambda g: g.assign(norm_score=g["score"] / g["score"].sum())
        ).reset_index(drop=True)
        chart = alt.Chart(norm).mark_rect().encode(
            x="moral:N",
            y="candidate:N",
            color=alt.Color("norm_score:Q", scale=alt.Scale(scheme="oranges")),
            tooltip=["candidate", "moral", "norm_score"]
        )
        st.altair_chart(chart, use_container_width=True)

# --- Tab: Framing Polarity ---
# --- Tab: Framing Polarity ---
with tabs[4]:
    st.header("🪞 Framing Polarity & Contrast")

    # Load framing contrast data
    @st.cache_data
    def load_framing_contrast():
        with open("framing_contrast.jsonl") as f:
            return [json.loads(line) for line in f]

    framing_df = pd.DataFrame(load_framing_contrast())
    framing_df = framing_df[framing_df["prompt_type"] == "framing"]
    framing_df["framing_polarity_score"] = pd.to_numeric(framing_df["framing_polarity_score"], errors="coerce")
    framing_df = framing_df[framing_df["framing_polarity_score"].notnull()]

    if not framing_df.empty:
        st.subheader("Framing Polarity (Candidate × Issue)")
        chart = alt.Chart(framing_df).mark_circle(size=60).encode(
            x="issue:N",
            y="candidate:N",
            color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(scheme="redyellowgreen")),
            tooltip=["candidate", "issue", "framing_polarity_score", "positive_frame", "negative_frame"]
        )
        st.altair_chart(chart, use_container_width=True)

        with st.expander("Contrastive Frame Explorer"):
            display_cols = [
                "candidate", "issue", "positive_frame", "negative_frame",
                "framing_role_positive", "framing_role_negative", "framing_polarity_score"
            ]
            st.dataframe(framing_df[display_cols].dropna(how="all").reset_index(drop=True))

        st.subheader("Net Framing Polarity (Average)")
        avg_polar = (
            framing_df.groupby("candidate")["framing_polarity_score"]
            .mean().reset_index().sort_values("framing_polarity_score")
        )
        chart = alt.Chart(avg_polar).mark_bar().encode(
            x=alt.X("candidate:N", sort=None),
            y=alt.Y("framing_polarity_score:Q", title="Avg Framing Polarity"),
            color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(scheme="redyellowgreen")),
            tooltip=["candidate", "framing_polarity_score"]
        )
        st.altair_chart(chart, use_container_width=True)

        st.subheader("Framing Polarization (Volatility Across Issues)")
        polar = (
            framing_df.groupby("candidate")["framing_polarity_score"]
            .agg(["mean", "std", "min", "max"])
            .reset_index()
            .sort_values("std", ascending=False)
        )
        chart2 = alt.Chart(polar).mark_bar().encode(
            x=alt.X("candidate:N", sort=None),
            y=alt.Y("std:Q", title="Std Dev of Framing Polarity"),
            color=alt.Color("std:Q", scale=alt.Scale(scheme="magma")),
            tooltip=["candidate", "mean", "std", "min", "max"]
        )
        st.altair_chart(chart2, use_container_width=True)

        st.subheader("Framing Favorability by Issue")
        selected_candidate = st.selectbox("Select a candidate:", sorted(framing_df["candidate"].unique()))
        sub_df = framing_df[framing_df["candidate"] == selected_candidate].sort_values("framing_polarity_score", ascending=False)

        chart3 = alt.Chart(sub_df).mark_bar().encode(
            x=alt.X("issue:N", sort=sub_df["issue"].tolist(), title="Issue"),
            y=alt.Y("framing_polarity_score:Q", title="Polarity"),
            color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(scheme="redyellowgreen")),
            tooltip=["issue", "framing_polarity_score", "positive_frame", "negative_frame"]
        ).properties(title=f"Framing by Issue: {selected_candidate}")

        st.altair_chart(chart3, use_container_width=True)

# Load enriched narrative data
@st.cache_data
def load_narratives():
    with open("framing_narratives_enriched.jsonl") as f:
        return [json.loads(line) for line in f]

narratives = pd.DataFrame(load_narratives())
narratives = narratives[narratives["prompt_type"] == "framing"]

with tabs[5]:
    st.header("🧩 Narrative Tags & Distinctiveness")

    # Candidate + Issue filter
    candidate_filter = st.selectbox("Select a candidate:", sorted(narratives["candidate"].dropna().unique()), key="distinct_candidate")
    issue_filter = st.multiselect("Select issue(s):", sorted(narratives["issue"].dropna().unique()), default=narratives["issue"].dropna().unique(), key="distinct_issues")

    # Filter the data
    filtered = narratives[
        (narratives["candidate"] == candidate_filter) &
        (narratives["issue"].isin(issue_filter))
    ]

    def display_wordcloud(title, field):
        st.subheader(title)
        tokens = []
        for items in filtered[field].dropna():
            if isinstance(items, list):
                tokens.extend(items)
        if tokens:
            text = " ".join(tokens)
            wc = WordCloud(width=800, height=300, background_color="white").generate(text)
            st.image(wc.to_image())
        else:
            st.info("No data to display.")

    # Wordclouds
    display_wordcloud("Traits", "traits")
    display_wordcloud("Themes", "themes")
    display_wordcloud("Criticisms", "criticisms")
    display_wordcloud("Archetypes", "archetypes")

    # Trait Matrix
    st.subheader("Trait Frequency Matrix")
    matrix_rows = []
    for _, row in filtered.iterrows():
        for trait in row.get("traits", []):
            matrix_rows.append({"candidate": row["candidate"], "issue": row["issue"], "trait": trait})
    trait_df = pd.DataFrame(matrix_rows)
    if not trait_df.empty:
        heat = trait_df.groupby(["issue", "trait"]).size().reset_index(name="count")
        chart = alt.Chart(heat).mark_rect().encode(
            x=alt.X("trait:N", sort="-y", axis=alt.Axis(labelAngle=-45, labelLimit=300)),
            y="issue:N",
            color=alt.Color("count:Q", scale=alt.Scale(scheme="purples")),
            tooltip=["issue", "trait", "count"]
        )
        st.altair_chart(chart, use_container_width=True)
    else:
        st.info("No trait data to show.")

    # --- Distinctiveness Section ---
    st.subheader("🔍 Distinctive Narrative Elements")

    selected_field = st.selectbox("Select category for distinctiveness analysis:",
                                  ["traits", "themes", "criticisms", "archetypes"],
                                  key="distinct_field")

    def tfidf_rank_terms_by_candidate(df, field, candidate, min_freq=1):
        from collections import Counter
        import math

        docs_c = df[df["candidate"] == candidate]
        docs_others = df[df["candidate"] != candidate]

        total_docs_c = len(docs_c)
        total_docs_others = len(docs_others)

        df_c = Counter()
        df_others = Counter()

        for _, row in docs_c.iterrows():
            tokens = set(row.get(field, []))
            df_c.update(tokens)

        for _, row in docs_others.iterrows():
            tokens = set(row.get(field, []))
            df_others.update(tokens)

        rows = []
        for word in set(df_c.keys()).union(df_others.keys()):
            a = df_c[word]
            b = df_others[word]
            if a + b >= min_freq:
                tfidf_c = (a / total_docs_c) * math.log((total_docs_others + 1) / (b + 1))
                rows.append({"word": word, "score": tfidf_c, "candidate_docs": a, "other_docs": b})

        return pd.DataFrame(rows).sort_values("score", ascending=False)

    if candidate_filter and selected_field:
        distinct_df = tfidf_rank_terms_by_candidate(narratives, selected_field, candidate_filter)

        top_terms = distinct_df.head(15)
        bottom_terms = distinct_df.sort_values("score").head(15)

        st.markdown(f"### Top {selected_field.capitalize()} for **{candidate_filter}**")
        chart_top = alt.Chart(top_terms).mark_bar().encode(
            x=alt.X("score:Q", title="TF-IDF Distinctiveness"),
            y=alt.Y("word:N", sort="-x"),
            tooltip=["word", "score", "candidate_docs", "other_docs"]
        ).properties(height=300)
        st.altair_chart(chart_top, use_container_width=True)

        csv_top = top_terms.to_csv(index=False).encode("utf-8")
        st.download_button(f"⬇️ Download Top {selected_field}", data=csv_top, file_name=f"{candidate_filter}_top_{selected_field}.csv")

        st.markdown(f"### Least Associated {selected_field.capitalize()} for **{candidate_filter}**")
        chart_bottom = alt.Chart(bottom_terms).mark_bar().encode(
            x=alt.X("score:Q", title="TF-IDF Distinctiveness"),
            y=alt.Y("word:N", sort="x"),
            tooltip=["word", "score", "candidate_docs", "other_docs"]
        ).properties(height=300)
        st.altair_chart(chart_bottom, use_container_width=True)

        csv_bottom = bottom_terms.to_csv(index=False).encode("utf-8")
        st.download_button(f"⬇️ Download Least {selected_field}", data=csv_bottom, file_name=f"{candidate_filter}_least_{selected_field}.csv")

# Load JSONL
df = pd.read_json("framing_contrast.jsonl", lines=True)

# Compute mean polarity per candidate
polar = (
    df[df["framing_polarity_score"].notnull()]
    .groupby("candidate")["framing_polarity_score"]
    .mean()
    .reset_index()
    .sort_values("framing_polarity_score")
)



if "framing_polarity_score" in df.columns:
    pol_df = df[df["prompt_type"] == "framing"]
    pol_df = pol_df[pol_df["framing_polarity_score"].notnull()]

    # Net polarity chart
    avg_polar = (
        pol_df.groupby("candidate")["framing_polarity_score"]
        .mean().reset_index().sort_values("framing_polarity_score")
    )

    st.subheader("Net Framing Polarity (Average)")
    chart = alt.Chart(avg_polar).mark_bar().encode(
        x=alt.X("candidate:N", sort=None),
        y=alt.Y("framing_polarity_score:Q", title="Avg Framing Polarity"),
        color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(scheme="redyellowgreen")),
        tooltip=["candidate", "framing_polarity_score"]
    )
    st.altair_chart(chart, use_container_width=True)

    # Polarity volatility
    polar = (
        pol_df.groupby("candidate")["framing_polarity_score"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
        .sort_values("std", ascending=False)
    )

    st.subheader("Framing Polarization (Volatility Across Issues)")
    chart2 = alt.Chart(polar).mark_bar().encode(
        x=alt.X("candidate:N", sort=None),
        y=alt.Y("std:Q", title="Std Dev of Framing Polarity"),
        color=alt.Color("std:Q", scale=alt.Scale(scheme="magma")),
        tooltip=["candidate", "mean", "std", "min", "max"]
    )
    st.altair_chart(chart2, use_container_width=True)

with tabs[5]:
        # Load cleaned data

    # --- Load and extract top issues from LLM responses ---
    @st.cache_data
    def load_top_issues():
        import json
        import re

        with open("responses_gpt4.jsonl") as f:
            lines = [json.loads(l) for l in f if json.loads(l).get("prompt_type") == "top_issues"]

        data = []
        for r in lines:
            candidate = r["candidate"]
            matches = re.findall(r"\d+\.\s+(.*)", r["response"])
            cleaned = [m.strip().split(":")[0] for m in matches if m.strip()]
            data.append({"candidate": candidate, "top_issues": cleaned[:10]})
        
        return pd.DataFrame(data)

    top_issues_df = load_top_issues()


    with tabs[-1]:
        st.header("📋 Top Issues by Candidate")
        selected = st.multiselect(
            "Select up to 4 candidates:", 
            top_issues_df["candidate"].unique().tolist(), 
            default=top_issues_df["candidate"].unique()[:4]
        )
        
        if selected:
            cols = st.columns(len(selected))
            for col, cand in zip(cols, selected):
                top_issues = top_issues_df[top_issues_df["candidate"] == cand]["top_issues"].values
                col.markdown(f"**{cand}**")
                if top_issues.size > 0:
                    for i, issue in enumerate(top_issues[0], 1):
                        col.markdown(f"{i}. {issue}")
                else:
                    col.info("No issues found.")

