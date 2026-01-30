import pandas as pd
import altair as alt
import streamlit as st
import json

# Load JSONL
df = pd.read_json("framing_contrast_colorado.jsonl", lines=True)

# Compute mean polarity per candidate
polar = (
    df[df["framing_polarity_score"].notnull()]
    .groupby("candidate")["framing_polarity_score"]
    .mean()
    .reset_index()
    .sort_values("framing_polarity_score")
)

# Plot in Streamlit
chart = alt.Chart(polar).mark_bar().encode(
    x=alt.X("candidate:N", sort=None),
    y=alt.Y("framing_polarity_score:Q", title="Avg Framing Polarity"),
    color=alt.Color("framing_polarity_score:Q", scale=alt.Scale(scheme="redyellowgreen")),
    tooltip=["candidate", "framing_polarity_score"]
).properties(title="Average Framing Polarity by Candidate")

st.altair_chart(chart, use_container_width=True)
