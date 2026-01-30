import streamlit as st
import pandas as pd
import json
import altair as alt
from wordcloud import WordCloud
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

@st.cache_data
def load_data():
    with open("enriched_structured_insights.jsonl") as f:
        lines = [json.loads(line) for line in f]
    return pd.DataFrame(lines)

df = load_data()
df = df[df["structured"].notnull()]

# Parse structured field
parsed_rows = []
for _, row in df.iterrows():
    try:
        parsed = json.loads(row["structured"])
        parsed.update({
            "candidate": row["candidate"],
            "issue": row.get("issue"),
            "prompt_type": row["prompt_type"],
        })
        parsed_rows.append(parsed)
    except Exception:
        continue

pdf = pd.DataFrame(parsed_rows)

st.title("🧠 LLM-Extracted Narrative Insights")
prompt_types = sorted(pdf["prompt_type"].unique())
tabs = st.tabs([pt.replace("_", " ").title() for pt in prompt_types])

for pt, tab in zip(prompt_types, tabs):
    with tab:
        st.header(f"{pt.replace('_', ' ').title()} Analysis")
        candidates = sorted(pdf["candidate"].dropna().unique())
        selected = st.selectbox("Select candidate:", candidates, key=f"{pt}_candidate")

        subset = pdf[(pdf["prompt_type"] == pt) & (pdf["candidate"] == selected)]

        if pt == "voter_pov":
            st.subheader("Strengths & Concerns")
            for _, row in subset.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Strengths:")
                st.markdown("  - " + "\n  - ".join(row.get("strengths", [])))
                st.markdown("- Concerns:")
                st.markdown("  - " + "\n  - ".join(row.get("concerns", [])))
                st.markdown(f"**Persuasiveness Score**: {row.get('persuasiveness_score', 'N/A')}")
                st.divider()

        elif pt == "salience":
            st.subheader("Top Known Policies & Misconceptions")
            for _, row in subset.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Known Policies: " + ", ".join(row.get("top_known_policies", [])))
                st.markdown("- Misconceptions: " + ", ".join(row.get("misconceptions", [])))
                st.markdown(f"**Media Visibility Score**: {row.get('media_visibility_score', 'N/A')}")
                st.divider()

        elif pt == "moral":
            st.subheader("Moral Values Word Cloud")
            tokens = []
            for _, row in subset.iterrows():
                tokens.extend(row.get("moral_values", []))
            if tokens:
                wc = WordCloud(width=800, height=300, background_color="white").generate(" ".join(tokens))
                st.image(wc.to_image())
            else:
                st.info("No moral values found.")

        elif pt == "contrastive":
            st.subheader("Alignment & Differences with Party")
            for _, row in subset.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Aligned With Party On:")
                st.markdown("  - " + "\n  - ".join(row.get("aligned_with_party_on", [])))
                st.markdown("- Differs From Party On:")
                st.markdown("  - " + "\n  - ".join(row.get("differs_from_party_on", [])))
                st.markdown(f"**Contrast Score**: {row.get('contrast_score', 'N/A')}")
                st.divider()
