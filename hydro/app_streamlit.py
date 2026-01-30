#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interactive demo dashboard for pediatric hydrocephalus shunt perceptions
- Loads latest Step 1 JSON + optional controversies JSON
- Cross-product comparisons + A/B compare
- CSV export buttons
- Explanatory expanders

Run: streamlit run src/hydro/app_streamlit.py
"""

from __future__ import annotations
import io, json
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd
import altair as alt
import streamlit as st
import plotly.graph_objects as go
from wordcloud import WordCloud, STOPWORDS
from io import BytesIO
from PIL import Image
import re
import os

# Base directory for all generated JSON/CSVs
DEFAULT_OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
BASE_DIR = Path(os.getenv("SHUNT_DATA_DIR", str(DEFAULT_OUTPUTS))).resolve()

OUTPUT_DIR = Path("outputs")
FOUNDATIONS = ["care","harm","fairness","cheating","loyalty","betrayal","authority","subversion","sanctity","degradation"]
STAKEHOLDER_ORDER = [
    "Parents of pediatric patients",
    "Patient advocacy groups",
    "Healthcare professionals (HCPs)",
    "Policymakers / Politicians",
]

def latest(pattern: str):
    files = sorted(BASE_DIR.glob(pattern))
    return files[-1] if files else None

@st.cache_data
def load_step1(path: Path) -> List[Dict[str,Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = [d for d in json.load(f) if isinstance(d, dict)]
    return data

@st.cache_data
def load_controversies(path: Path|None) -> List[Dict[str,Any]]:
    if not path: return []
    with open(path, "r", encoding="utf-8") as f:
        data = [d for d in json.load(f) if isinstance(d, dict)]
    return data

def normalize_step1(records: List[Dict[str,Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        mf = r.get("moral_foundations") or {}
        rows.append({
            "product": r.get("product"),
            "stakeholder": r.get("stakeholder"),
            "visibility": r.get("visibility_score"),
            **{k: mf.get(k) for k in FOUNDATIONS},
            "positives": r.get("positives") or [],
            "negatives": r.get("negatives") or [],
            "top_issues": r.get("top_issues") or [],
            "error": r.get("error", False),
        })
    df = pd.DataFrame(rows)
    if "stakeholder" in df:
        df["stakeholder"] = pd.Categorical(df["stakeholder"], categories=STAKEHOLDER_ORDER, ordered=True)
    return df

def explode_points(df: pd.DataFrame, col: str) -> pd.DataFrame:
    recs = []
    for _, row in df.iterrows():
        for item in row[col] if isinstance(row[col], list) else []:
            if isinstance(item, dict):
                point, why = item.get("point",""), item.get("why","")
            elif isinstance(item, (list, tuple)) and len(item)==2:
                point, why = item
            else:
                point, why = str(item), ""
            point = str(point).strip()
            if point:
                recs.append({"product": row["product"], "stakeholder": row["stakeholder"], "type": col[:-1], "point": point, "why": why})
    return pd.DataFrame(recs)

def radar_figure(mf_avg, products_to_plot, rmin=0.0, rmax=10.0):
    dims = FOUNDATIONS[:]
    fig = go.Figure()
    for p in products_to_plot:
        row = mf_avg[mf_avg["product"] == p]
        if row.empty: 
            continue
        vals = [float(row.iloc[0][d]) if pd.notnull(row.iloc[0][d]) else 0.0 for d in dims]
        vals += vals[:1]
        fig.add_trace(go.Scatterpolar(r=vals, theta=dims + [dims[0]], fill="toself", name=p))

    fig.update_layout(
        template="plotly_white",          # <- light template
        font=dict(color="black"),         # <- global font color
        paper_bgcolor="white",
        plot_bgcolor="white",
        polar=dict(
            bgcolor="white",
            angularaxis=dict(
                tickfont=dict(color="black"),  # <- axis labels in black
                gridcolor="lightgray",
                linecolor="black",
            ),
            radialaxis=dict(
                range=[rmin, rmax],
                tickfont=dict(color="black"),  # <- radial ticks in black
                gridcolor="lightgray",
                linecolor="black",
            ),
        ),
        showlegend=True,
        margin=dict(l=10, r=10, t=30, b=10),
        height=450,
    )
    return fig


CUSTOM_STOP = {
    "valve","shunt","system","device","hydrocephalus","pediatric","csf","vp","lp",
    "pressure","programmable","unit","mm","h2o","mini","ultra","kit","model",
    "miethke","strata","codman","hakim","medtronic","bactiseal","progav","sophy",
    "certas","psv","prosa"  # add brand tokens you want to suppress
}

def build_wordcloud_image(texts: list[str], max_words: int = 80) -> bytes:
    sw = STOPWORDS.union(CUSTOM_STOP)
    text = " ".join([re.sub(r"[^A-Za-z0-9\s\-]+", " ", t) for t in texts])
    wc = WordCloud(width=900, height=600, background_color="white",
                   stopwords=sw, max_words=max_words).generate(text)
    buf = BytesIO()
    img = wc.to_image()
    img.save(buf, format="PNG")
    return buf.getvalue()


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")

def apply_light_radar_layout(fig, rmin, rmax):
    # lock a light theme + black ticks (prevents Streamlit dark theme from overriding)
    fig.update_layout(
        template="plotly_white",
        font=dict(color="black"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=30, b=10),
        height=460,
        showlegend=True,
    )
    fig.update_polars(
        bgcolor="white",
        angularaxis=dict(
            tickfont=dict(color="black"),
            gridcolor="lightgray",
            linecolor="black",
        ),
        radialaxis=dict(
            range=[rmin, rmax],
            tickfont=dict(color="black"),
            gridcolor="lightgray",
            linecolor="black",
        ),
    )
    return fig

@st.cache_data
def load_social(path: Path | None) -> list[dict]:
    if not path: 
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [d for d in json.load(f) if isinstance(d, dict)]

def normalize_social(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """returns (topics_df, links_df)"""
    topics_rows, links_rows = [], []
    for rec in records:
        prod = rec.get("product")
        for t in rec.get("topics", []):
            row = {
                "product": prod,
                "label": t.get("label", ""),
                "who": (t.get("who", "mixed") or "mixed"),
                "sentiment": float(t.get("sentiment", 0.0)),
                "summary": t.get("summary", ""),
            }
            mi = (t.get("moral_impact") or {})
            for k in FOUNDATIONS:
                row[f"m_{k}"] = mi.get(k)
            topics_rows.append(row)
        for s in rec.get("top_links", []):
            links_rows.append({
                "product": prod,
                "title": s.get("title", ""),
                "subreddit": s.get("subreddit", ""),
                "score": s.get("score", 0),
                "url": s.get("url", ""),
            })
    return pd.DataFrame(topics_rows), pd.DataFrame(links_rows)


def main():
    st.set_page_config(page_title="Shunt LLM Demo", layout="wide")
    st.title("Pediatric Hydrocephalus Shunt — LLM Perception Demo")
    st.caption("Heuristic LLM-based summaries for demo purposes only. Not medical advice.")

    step1 = latest("shunt_llm_analysis_*.json")
    cont = latest("controversies/controversies_*.json")
    if not step1:
        st.error("No Step 1 JSON found in outputs/. Run pipeline_step1_query_llms.py first.")
        st.stop()

    data_raw = load_step1(step1)
    df = normalize_step1(data_raw)
    products = sorted(df["product"].dropna().unique().tolist())

    # --- Sidebar filters (REPLACE THIS BLOCK) ---
    st.sidebar.header("Filters")

    # load full set of products
    all_products = sorted(df["product"].dropna().unique().tolist())

    # small helper buttons
    col_a, col_b = st.sidebar.columns(2)
    if col_a.button("Select all", use_container_width=True):
        st.session_state["_sel_products"] = all_products
    if col_b.button("Clear all", use_container_width=True):
        st.session_state["_sel_products"] = []

    # default to all products unless user already chose something
    default_selection = st.session_state.get("_sel_products", all_products)

    selected = st.sidebar.multiselect(
        "Products",
        options=all_products,
        default=default_selection,
    )

    # persist latest selection
    st.session_state["_sel_products"] = selected

    st.sidebar.caption(f"Showing {len(selected)}/{len(all_products)} products")

    if not selected:
        st.warning("Select at least one product.")
        st.stop()

    df = df[df["product"].isin(selected)]


    tabs = st.tabs([
        "Summary", "Visibility", "Moral Foundations", "Positives/Negatives",
        "Compare (A vs B)", "Controversies", "Social"
    ])
    # --- Summary ---
    with tabs[0]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Summary** shows average *visibility* (0–100) per product and a heatmap of **moral dimensions** (0–10).
            All moral dimensions are **positively oriented** (higher = more favorable for the product on that aspect).
            Values are averaged across the selected stakeholders.
            """)

        vis_avg = (df.groupby("product", as_index=False)["visibility"].mean(numeric_only=True)
                   .rename(columns={"visibility":"visibility_avg"}))
        mf_avg = df.groupby("product", as_index=False)[FOUNDATIONS].mean(numeric_only=True)

        st.subheader("Average visibility by product")
        chart = alt.Chart(vis_avg).mark_bar().encode(
            x=alt.X("product:N", sort="-y", title="Product"),
            y=alt.Y("visibility_avg:Q", title="Visibility (0–100)"),
            tooltip=["product","visibility_avg"]
        )
        st.altair_chart(chart, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.download_button("⬇️ Download visibility CSV", data=df_to_csv_bytes(vis_avg), file_name="visibility_avg.csv", mime="text/csv")

        st.subheader("Moral foundations (heatmap, averaged across stakeholders)")
        mf_long = mf_avg.melt(id_vars="product", var_name="dimension", value_name="score")
        heat = alt.Chart(mf_long).mark_rect().encode(
            x=alt.X("dimension:N", title="", sort=FOUNDATIONS),
            y=alt.Y("product:N", title="", sort="-x"),
            color=alt.Color("score:Q", scale=alt.Scale(domain=[0,10])),
            tooltip=["product","dimension","score"]
        )
        st.altair_chart(heat, use_container_width=True)

        with right:
            st.download_button("⬇️ Download moral-foundations CSV", data=df_to_csv_bytes(mf_long), file_name="moral_foundations_heatmap.csv", mime="text/csv")

    # --- Visibility (heatmap) ---
    with tabs[1]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Visibility heatmap** shows each product's visibility (0–100) across stakeholders.
            Darker = higher visibility. Numbers are the exact scores from Step 1.
            """)

        vis = df[["product", "stakeholder", "visibility"]].copy()
        # ensure numeric and 1 row per (product, stakeholder)
        vis["visibility"] = pd.to_numeric(vis["visibility"], errors="coerce")
        vis = vis.dropna(subset=["visibility"])
        vis = vis.groupby(["product", "stakeholder"], as_index=False)["visibility"].mean()

        vis["stakeholder"] = pd.Categorical(vis["stakeholder"], categories=STAKEHOLDER_ORDER, ordered=True)

        prod_order = (
            vis.groupby("product", as_index=False)["visibility"]
            .mean(numeric_only=True)
            .sort_values("visibility", ascending=False)["product"].tolist()
        )

        heat = alt.Chart(vis).mark_rect().encode(
            x=alt.X("stakeholder:N", title="", sort=STAKEHOLDER_ORDER),
            y=alt.Y("product:N", title="", sort=prod_order),
            color=alt.Color("visibility:Q",
                            title="Visibility",
                            scale=alt.Scale(domain=[0, 100], clamp=True, scheme="blues")),
            tooltip=["product", "stakeholder", alt.Tooltip("visibility:Q", format=".0f")]
        )

        text = alt.Chart(vis).mark_text(baseline="middle").encode(
            x="stakeholder:N",
            y=alt.Y("product:N", sort=prod_order),
            text=alt.Text("visibility:Q", format=".0f"),
            color=alt.condition("datum.visibility >= 60", alt.value("black"), alt.value("white"))
        )

        st.altair_chart(heat + text, use_container_width=True)



    # --- Moral Foundations (radar) ---
    with tabs[2]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Spider (radar)** overlays products across ten positively oriented moral dimensions (0–10).
            Toggle **Relative** to see deviations from the portfolio average (0 = average; ± shows above/below).
            """)

        mf_avg_abs = df.groupby("product", as_index=False)[FOUNDATIONS].mean(numeric_only=True)

        overlay = st.multiselect(
            "Products to overlay on radar",
            options=sorted(mf_avg_abs["product"].tolist()),
            default=sorted(mf_avg_abs["product"].tolist())[: min(4, len(mf_avg_abs))]
        )

        relative = st.checkbox("Show relative (deviation from category mean)", value=True)

        if relative:
            # build relative (A - mean) per dimension
            mf_rel = mf_avg_abs.copy()
            for d in FOUNDATIONS:
                mf_rel[d] = mf_rel[d] - mf_rel[d].mean()

            dims = FOUNDATIONS[:]
            fig_rel = go.Figure()
            for p in overlay:
                row = mf_rel[mf_rel["product"] == p]
                if row.empty:
                    continue
                vals = [float(row.iloc[0][d]) if pd.notnull(row.iloc[0][d]) else 0.0 for d in dims]
                vals += vals[:1]  # close loop
                fig_rel.add_trace(go.Scatterpolar(r=vals, theta=dims + [dims[0]], fill="toself", name=p))

            fig_rel = apply_light_radar_layout(fig_rel, -3, 3)
            fig_rel.update_polars(radialaxis=dict(tickvals=[-3, -2, -1, 0, 1, 2, 3]))  # show ticks
            st.plotly_chart(fig_rel, use_container_width=True, theme=None)
            st.caption("Relative view: 0 = portfolio average; ± shows above/below average.")
        else:
            # absolute radar 0–10
            dims = FOUNDATIONS[:]
            fig_abs = go.Figure()
            for p in overlay:
                row = mf_avg_abs[mf_avg_abs["product"] == p]
                if row.empty:
                    continue
                vals = [float(row.iloc[0][d]) if pd.notnull(row.iloc[0][d]) else 0.0 for d in dims]
                vals += vals[:1]
                fig_abs.add_trace(go.Scatterpolar(r=vals, theta=dims + [dims[0]], fill="toself", name=p))

            fig_abs = apply_light_radar_layout(fig_abs, 0, 10)
            st.plotly_chart(fig_abs, use_container_width=True, theme=None)



    # --- Positives / Negatives ---
    with tabs[3]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Wordclouds** show the most frequent positive/negative phrases for a single product 
            (from Step 1 outputs, not web frequency). Use the controls to include the ‘why’ text and adjust max words.
            """)

        # choose a single product for the wordclouds (from your current selection)
        brand_wc = st.selectbox("Product for wordclouds", options=selected, index=0)
        include_whys = st.checkbox("Include the 'why' text", value=False)
        max_words = st.slider("Max words", 30, 200, 80, step=10)

        df_brand = df[df["product"] == brand_wc]
        pos_pts = explode_points(df_brand, "positives")
        neg_pts = explode_points(df_brand, "negatives")

        pos_texts = [p["point"] + (" " + p["why"] if include_whys and p["why"] else "") for _, p in pos_pts.iterrows()]
        neg_texts = [p["point"] + (" " + p["why"] if include_whys and p["why"] else "") for _, p in neg_pts.iterrows()]

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Positives wordcloud")
            if pos_texts:
                st.image(build_wordcloud_image(pos_texts, max_words=max_words))
            else:
                st.info("No positive points for this product yet.")
        with c2:
            st.subheader("Negatives wordcloud")
            if neg_texts:
                st.image(build_wordcloud_image(neg_texts, max_words=max_words))
            else:
                st.info("No negative points for this product yet.")

        st.divider()
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Top positives/negatives** aggregate repeated points across stakeholders.
            Counts reflect how often an item appeared in Step 1 outputs (not web frequency).
            """)
        pos = explode_points(df, "positives")
        neg = explode_points(df, "negatives")
        st.subheader("Top positives (by frequency across stakeholders)")
        pos_top = (pos.groupby(["product","point"], as_index=False)
                     .size().sort_values(["product","size"], ascending=[True, False]))
        st.dataframe(pos_top[pos_top["product"].isin(selected)].reset_index(drop=True), use_container_width=True)
        st.download_button("⬇️ Download positives CSV", data=df_to_csv_bytes(pos_top), file_name="positives_top.csv", mime="text/csv")

        st.subheader("Top negatives (by frequency across stakeholders)")
        neg_top = (neg.groupby(["product","point"], as_index=False)
                     .size().sort_values(["product","size"], ascending=[True, False]))
        st.dataframe(neg_top[neg_top["product"].isin(selected)].reset_index(drop=True), use_container_width=True)
        st.download_button("⬇️ Download negatives CSV", data=df_to_csv_bytes(neg_top), file_name="negatives_top.csv", mime="text/csv")

    # --- Compare (A vs B) ---
    with tabs[4]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **A/B comparison** shows the delta in moral dimensions and which positives/negatives are more frequently cited for each product.
            Deltas are A minus B (averaged across stakeholders).
            """)
        c1, c2 = st.columns(2)
        # --- Compare (A vs B) tab: replace the 2 selectboxes ---
        prodA = c1.selectbox("Product A", all_products, index=0, key="cmpA")
        prodB = c2.selectbox("Product B", all_products, index=min(1, max(0, len(all_products)-1)), key="cmpB")

        if prodA == prodB:
            st.info("Pick two different products to compare.")
        else:
            mf_avg = df.groupby("product", as_index=False)[FOUNDATIONS].mean(numeric_only=True)
            A = mf_avg[mf_avg["product"]==prodA].set_index("product")
            B = mf_avg[mf_avg["product"]==prodB].set_index("product")
            if not A.empty and not B.empty:
                delta = (A.loc[prodA, FOUNDATIONS] - B.loc[prodB, FOUNDATIONS]).reset_index()
                delta.columns = ["dimension","delta"]
                delta["sign"] = delta["delta"] > 0
                chart = alt.Chart(delta).mark_bar().encode(
                    x=alt.X("dimension:N", sort=FOUNDATIONS, title="Dimension"),
                    y=alt.Y("delta:Q", title=f"{prodA} – {prodB} (Δ, 0–10)"),
                    color=alt.Color("sign:N", legend=None, scale=alt.Scale(domain=[True, False], range=["#4c9", "#d66"])),
                    tooltip=["dimension","delta"]
                )
                st.altair_chart(chart, use_container_width=True)
                st.download_button("⬇️ Download moral deltas CSV",
                                   data=df_to_csv_bytes(pd.DataFrame(delta)),
                                   file_name=f"moral_deltas_{prodA}_vs_{prodB}.csv",
                                   mime="text/csv")

            # Pos/Neg diffs
            posA = explode_points(df[df["product"]==prodA], "positives")
            posB = explode_points(df[df["product"]==prodB], "positives")
            negA = explode_points(df[df["product"]==prodA], "negatives")
            negB = explode_points(df[df["product"]==prodB], "negatives")

            def diff_table(dfA: pd.DataFrame, dfB: pd.DataFrame, labelA: str, labelB: str):
                a = dfA.groupby("point", as_index=False).size().rename(columns={"size": f"count_{labelA}"})
                b = dfB.groupby("point", as_index=False).size().rename(columns={"size": f"count_{labelB}"})
                merged = a.merge(b, on="point", how="outer").fillna(0)
                merged["delta"] = merged[f"count_{labelA}"] - merged[f"count_{labelB}"]
                return merged.sort_values("delta", ascending=False)

            st.subheader("Positives — which side mentions them more?")
            pos_diff = diff_table(posA, posB, prodA, prodB)
            st.dataframe(pos_diff, use_container_width=True)
            st.download_button("⬇️ Download positives A–B diff CSV",
                               data=df_to_csv_bytes(pos_diff),
                               file_name=f"positives_diff_{prodA}_vs_{prodB}.csv", mime="text/csv")

            st.subheader("Negatives — which side mentions them more?")
            neg_diff = diff_table(negA, negB, prodA, prodB)
            st.dataframe(neg_diff, use_container_width=True)
            st.download_button("⬇️ Download negatives A–B diff CSV",
                               data=df_to_csv_bytes(neg_diff),
                               file_name=f"negatives_diff_{prodA}_vs_{prodB}.csv", mime="text/csv")

    # --- Controversies ---
    with tabs[5]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Controversies** aggregates links and extracts, then asks the LLM to summarize themes and assign
            a severity score (0–100). Moral-impact scores are again 0–10 (higher = more favorable).
            """)
        st.subheader("Controversies")
        cont_path = cont
        data_c = load_controversies(cont_path) if cont_path else []
        if not data_c:
            st.info("No controversies file found yet. Run: `python src/hydro/pipeline_step2_controversies.py`")
        else:
            rows = []
            for item in data_c:
                prod = item.get("product")
                if prod not in selected: continue
                for c in item.get("controversies", []):
                    rows.append({
                        "product": prod,
                        "label": c.get("label"),
                        "severity": c.get("severity_0_100"),
                        "issues": ", ".join(c.get("issues",[])[:5]),
                        "period": c.get("dates_or_period",""),
                        **{f"m_{k}": c.get("moral_impact",{}).get(k) for k in FOUNDATIONS},
                    })
            if rows:
                dfc = pd.DataFrame(rows).sort_values(["product","severity"], ascending=[True, False])
                st.dataframe(dfc, use_container_width=True)
                st.download_button("⬇️ Download controversies CSV", data=df_to_csv_bytes(dfc), file_name="controversies.csv", mime="text/csv")

            st.divider()
            st.caption("Sources")
            src_rows = []
            for item in data_c:
                prod = item.get("product")
                if prod not in selected: continue
                for s in item.get("sources", []):
                    src_rows.append({"product": prod, "title": s.get("title",""), "host": s.get("host",""), "url": s.get("url","")})
            if src_rows:
                src_df = pd.DataFrame(src_rows)
                for prod in selected:
                    tmp = src_df[src_df["product"]==prod]
                    if tmp.empty: continue
                    st.markdown(f"**{prod} — sources ({len(tmp)})**")
                    for _, r in tmp.iterrows():
                        st.markdown(f"- [{r['title'] or r['host']}]({r['url']})")

    # --- Social (Reddit) ---
    with tabs[6]:
        with st.expander("What am I looking at?", expanded=False):
            st.markdown("""
            **Social (Reddit)** summarizes posts/comments related to each product.
            - *Sentiment* is −1..+1 from LLM synthesis of posts/comments.
            - *Moral impact* uses the same 0–10 (higher = more favorable) orientation as elsewhere.
            Sources come from subreddits like r/Hydrocephalus, r/medicine, r/AskDocs, etc.
            """)

        soc_path = latest("controversies/social_reddit_*.json")
        data_soc = load_social(soc_path)
        if not data_soc:
            st.info("No social data yet. Run: `python src/hydro/pipeline_step2b_social_reddit.py`")
        else:
            topics_df, links_df = normalize_social(data_soc)
            topics_df = topics_df[topics_df["product"].isin(selected)]
            links_df  = links_df[links_df["product"].isin(selected)]

            # Filter by audience
            who_opts = ["parents", "hcp", "advocacy", "mixed"]
            who_sel = st.multiselect("Audience filter", options=who_opts, default=who_opts)
            topics_f = topics_df[topics_df["who"].isin(who_sel)]

            # 1) Sentiment by product (avg)
            st.subheader("Average social sentiment by product")
            sent = (topics_f.groupby("product", as_index=False)["sentiment"].mean()
                            .sort_values("sentiment", ascending=False))
            sent_chart = alt.Chart(sent).mark_bar().encode(
                x=alt.X("product:N", sort="-y", title="Product"),
                y=alt.Y("sentiment:Q", title="Avg sentiment (−1..+1)", scale=alt.Scale(domain=[-1, 1])),
                tooltip=["product", alt.Tooltip("sentiment:Q", format=".2f")]
            )
            st.altair_chart(sent_chart, use_container_width=True)
            st.download_button("⬇️ Download sentiment CSV", data=df_to_csv_bytes(sent),
                            file_name="social_sentiment.csv", mime="text/csv")

            # 2) Moral impact (heatmap, averaged from social topics)
            st.subheader("Social moral impact (heatmap, averaged across topics)")
            mcols = [f"m_{k}" for k in FOUNDATIONS]
            mf = (topics_f.groupby("product", as_index=False)[mcols].mean(numeric_only=True))
            if not mf.empty:
                mf_long = mf.melt(id_vars="product",
                                var_name="dimension", value_name="score")
                mf_long["dimension"] = mf_long["dimension"].str.replace("^m_", "", regex=True)
                heat = alt.Chart(mf_long).mark_rect().encode(
                    x=alt.X("dimension:N", title="", sort=FOUNDATIONS),
                    y=alt.Y("product:N", title="", sort="-x"),
                    color=alt.Color("score:Q", scale=alt.Scale(domain=[0, 10])),
                    tooltip=["product", "dimension", alt.Tooltip("score:Q", format=".1f")]
                )
                st.altair_chart(heat, use_container_width=True)
                st.download_button("⬇️ Download social moral CSV", data=df_to_csv_bytes(mf_long),
                                file_name="social_moral_heatmap.csv", mime="text/csv")
            else:
                st.info("No moral-impact data extracted from social topics.")

            # 3) Topics table
            st.subheader("Top social topics")
            show_cols = ["product", "who", "label", "sentiment", "summary"]
            st.dataframe(topics_f[show_cols].sort_values(["product","sentiment"], ascending=[True, False]),
                        use_container_width=True, height=320)
            st.download_button("⬇️ Download topics CSV", data=df_to_csv_bytes(topics_f[show_cols]),
                            file_name="social_topics.csv", mime="text/csv")

            # 4) Links
            st.divider()
            st.caption("Reddit links")
            if links_df.empty:
                st.write("No links.")
            else:
                for prod in sorted(links_df["product"].unique()):
                    if prod not in selected: 
                        continue
                    tmp = links_df[links_df["product"] == prod].sort_values("score", ascending=False)
                    st.markdown(f"**{prod} — top threads ({len(tmp)})**")
                    for _, r in tmp.iterrows():
                        st.markdown(f"- [{r['title']} ({r['subreddit']}, ▲{int(r['score'])})]({r['url']})")


if __name__ == "__main__":
    main()
