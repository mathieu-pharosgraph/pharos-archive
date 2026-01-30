# -*- coding: utf-8 -*-
import json, os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# Optional geo stack
GEO_OK = True
try:
    import geopandas as gpd  # optional
except Exception:
    GEO_OK = False
try:
    import pydeck as pdk
except Exception:
    GEO_OK = False


# -------------------------
# Helpers (cached loaders)
# -------------------------
@st.cache_data
def find_waves(base="outputs/waves"):
    base = Path(base)
    if not base.exists():
        return []
    return sorted([p.name for p in base.iterdir() if p.is_dir()])

@st.cache_data
def load_party_probs(fp="outputs/ps/ps_party_probs_cells.parquet"):
    return pd.read_parquet(fp) if Path(fp).exists() else None

@st.cache_data
def load_constraints(wave_date: str):
    fp = Path(f"outputs/waves/{wave_date}/constraints.json")
    return json.loads(fp.read_text())

@st.cache_data
def load_projections(wave_date: str):
    base = Path(f"outputs/projections/{wave_date}")
    out = {}
    for level in ["bg", "tract", "county"]:
        pq = base / f"{level}_approval.parquet"
        cs = base / f"{level}_approval.csv"
        if pq.exists():
            out[level] = pd.read_parquet(pq)
        elif cs.exists():
            out[level] = pd.read_csv(cs)
    return out

@st.cache_data
def load_priors_cells(fp="data/priors/priors_cells.parquet"):
    return pd.read_parquet(fp) if Path(fp).exists() else None

@st.cache_data
def load_ps_cells(fp="outputs/ps/ps_cells_party_bg.parquet"):
    return pd.read_parquet(fp) if Path(fp).exists() else None

def _to_prob(x):
    if x is None: return None
    try:
        f = float(x);  return f/100.0 if f > 1 else f
    except Exception:
        return None

def logit(p): return np.log(p/(1-p))
def inv(x): return 1/(1+np.exp(-x))

def _pad_s(x, w):
    try:    return str(int(float(x))).zfill(w)
    except: return "".zfill(w)
def make_geoid(state, county, tract, bg):
    return _pad_s(state,2)+_pad_s(county,3)+_pad_s(tract,6)+_pad_s(bg,1)


# -------------------------
# Calibration (party-only)
# -------------------------
def calibrate_by_party(priors_cells: pd.DataFrame, constraints: dict, party_probs: pd.DataFrame):
    """Return calibrated per-party approvals dict and the deltas."""
    pri = priors_cells.copy()
    nat = _to_prob((constraints.get("national") or {}).get("approve_pct"))

    by_party = {}
    for k, v in (constraints.get("by_party") or {}).items():
        if isinstance(v, dict):
            p = _to_prob(v.get("approve_pct"))
            if p is not None:
                lk = k.strip().lower()
                if lk.startswith("dem"): by_party["Democrats"] = p
                elif lk.startswith("rep") or "gop" in lk: by_party["Republicans"] = p
                elif lk.startswith("ind") or "american" in lk: by_party["Independents"] = p

    # national party weights from per-cell probs (expected party membership)
    totN = party_probs["n_pop"].sum()
    w_party = {
        "Democrats":    float((party_probs["n_pop"]*party_probs["prob_D"]).sum()/totN),
        "Republicans":  float((party_probs["n_pop"]*party_probs["prob_R"]).sum()/totN),
        "Independents": float((party_probs["n_pop"]*party_probs["prob_I"]).sum()/totN),
    }

    eps=1e-6
    deltas = {g:0.0 for g in ["Democrats","Republicans","Independents"]}
    if by_party:
        for g,tgt in by_party.items():
            mp = float(pri.loc[pri["party"]==g, "p_prior"].mean())
            deltas[g] = (logit(tgt) - logit(mp)) if (0<mp<1 and 0<tgt<1) else 0.0
    elif nat is not None and 0<nat<1:
        def mix(delta):
            s=0.0
            for g,wg in w_party.items():
                mp = float(pri.loc[pri["party"]==g,"p_prior"].mean())
                s += wg * inv(logit(mp)+delta)
            return s
        a,b=-6,6
        for _ in range(50):
            m=0.5*(a+b)
            if mix(m)<nat: a=m
            else: b=m
        delta=0.5*(a+b)
        for g in deltas: deltas[g]=delta

    calibrated = {
        "Democrats":   inv(logit(float(pri.loc[pri["party"]=="Democrats",  "p_prior"].mean())) + deltas["Democrats"]),
        "Republicans": inv(logit(float(pri.loc[pri["party"]=="Republicans","p_prior"].mean())) + deltas["Republicans"]),
        "Independents":inv(logit(float(pri.loc[pri["party"]=="Independents","p_prior"].mean())) + deltas["Independents"]),
    }
    return calibrated, deltas



# -------------------------
# Attempt to load geometry
# -------------------------
def try_load_geometry(level="bg"):
    """
    Looks for a geometry file for the requested level:
      data/tiger/{level}.parquet  (w/ 'GEOID' + shapely geometry)
      data/tiger/{level}.geojson
      data/tiger/{level}.shp
    Returns GeoDataFrame or None.
    """
    if not GEO_OK:
        return None
    candidates = [
        f"data/tiger/{level}.parquet",
        f"data/tiger/{level}.geojson",
        f"data/tiger/{level}.shp",
        f"data/tiger/{level}_2022.parquet",
        f"data/tiger/{level}_2022.geojson",
        f"data/tiger/{level}_2022.shp",
    ]
    for c in candidates:
        p = Path(c)
        if p.exists():
            try:
                if p.suffix == ".parquet":
                    gdf = gpd.read_parquet(p)
                elif p.suffix == ".geojson":
                    gdf = gpd.read_file(p)
                else:
                    gdf = gpd.read_file(p)
                # normalize GEOID col name
                geoid_col = next((col for col in gdf.columns if col.upper()=="GEOID"), None)
                if geoid_col is None:
                    # try 'GEOID20' style
                    geoid_col = next((col for col in gdf.columns if col.upper().startswith("GEOID")), None)
                if geoid_col:
                    gdf = gdf.rename(columns={geoid_col:"GEOID"})
                return gdf
            except Exception:
                continue
    return None

def make_geoid(state, county, tract, bg):
    s = str(state).zfill(2)
    c = str(county).zfill(3)
    t = str(tract).zfill(6)
    b = str(bg).zfill(1)
    return s+c+t+b


# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Poll → Geo (MRP) Explorer", layout="wide")
st.title("Poll → Geo (MRP) Explorer (party × sociodemo)")

waves = find_waves()
if not waves:
    st.error("No waves found under outputs/waves/.")
    st.stop()

wave = st.sidebar.selectbox("Wave", waves, index=max(0, len(waves)-1))
cons = load_constraints(wave)
projs = load_projections(wave)

def display_pct(v):
    if v is None:
        return "—"
    f = float(v)
    return f"{(f*100):.1f}%" if f <= 1 else f"{f:.1f}%"

col1, col2, col3, col4 = st.columns(4)
nat_app = (cons.get("national") or {}).get("approve_pct")
nat_dis = (cons.get("national") or {}).get("disapprove_pct")
col1.metric("Approve (nat)",    display_pct(nat_app))
col2.metric("Disapprove (nat)", display_pct(nat_dis))

bp = cons.get("by_party") or {}
for label, col in zip(["Democrats","Republicans","Independents"], [col3, col4, col1]):
    val = ((bp.get(label) or {}) if isinstance(bp.get(label), dict) else {}).get("approve_pct")
    col.metric(f"Approve ({label})", display_pct(val))


st.sidebar.markdown("**Files**")
st.sidebar.code(f"outputs/waves/{wave}/constraints.json")
for lvl in ["bg","tract","county"]:
    if lvl in projs:
        st.sidebar.code(f"outputs/projections/{wave}/{lvl}_approval.parquet")

fmt = lambda p: f"{(p*100):.1f}%" if p is not None else "—"

tab_maps, tab_demo, tab_tables = st.tabs(
    ["Maps", "Socio-demo breakdowns", "Tables & downloads"]
)
# 1) Topline & by-party cards
# ---- Maps ----
with tab_maps:
    st.subheader("Approval maps")

    if "bg" not in projs and "tract" not in projs and "county" not in projs:
        st.info("No projections found yet under outputs/projections/. Run step 30 to generate maps.")
    else:
        level = st.selectbox("Geography level", [lvl for lvl in ["bg","tract","county"] if lvl in projs])
        df = projs[level].copy()
        st.caption(f"{level.upper()} rows: {len(df):,} | states: {df['state'].nunique() if 'state' in df.columns else 'n/a'}")

        # BG mode: Vector tiles (nationwide) vs Polygons (state-only)
        use_mvt = False
        if level == "bg":
            mode = st.radio("BG mode", ["Polygons (state only)", "Vector tiles (nationwide)"],
                            index=1, horizontal=True)
            use_mvt = (mode == "Vector tiles (nationwide)")

        # ------------------------ BG via Vector Tiles (MVTLayer) ------------------------
        if level == "bg" and use_mvt:
            v  = df["approve"].clip(0, 1)
            lo = float(min(v.quantile(0.05), v.min()))
            hi = float(max(v.quantile(0.95), v.max()))
            rng = max(hi - lo, 1e-6)

            tile_url = f"http://localhost:8080/data/bg_{wave}" + "/{z}/{x}/{y}.pbf"

            # pure expression: no functions/arrow/assignments
            color_expr = f"""
            [
            255 * (1 - (
                ((properties.approve - {lo}) / {rng}) < 0 ? 0 :
                (((properties.approve - {lo}) / {rng}) > 1 ? 1 : ((properties.approve - {lo}) / {rng}))
            )),
            255 * (
                ((properties.approve - {lo}) / {rng}) < 0 ? 0 :
                (((properties.approve - {lo}) / {rng}) > 1 ? 1 : ((properties.approve - {lo}) / {rng}))
            ),
            40,
            185
            ]
            """

            layer = pdk.Layer(
                "MVTLayer",
                data=tile_url,
                pickable=True,
                get_fill_color=color_expr,
                get_line_color=[0, 0, 0, 30],
                line_width_min_pixels=0.5,
                opacity=0.9,
            )
            view_state = pdk.ViewState(latitude=39, longitude=-98, zoom=4.5)
            tooltip = {"html": "<b>BG {GEOID}</b><br/>Approve {approve_pct}%"}
            st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tooltip))
            st.caption("Rendering full-US block groups via vector tiles. Switch to Polygons mode for state outlines.")


        # ------------------------ Polygon path (BG state-only, or Tract/County) ------------------------
        # optional: state filter to improve contrast
        state_sel = None
        if "state" in df.columns and df["state"].nunique() > 1:
            states = ["(all)"] + sorted(df["state"].dropna().unique().tolist())
            state_sel = st.selectbox("Filter to state (optional)", states)
            if state_sel != "(all)":
                df = df[df["state"] == state_sel]

        # relative coloring toggle (polygons)
        rel = st.checkbox("Color by deviation from state mean (red=below, green=above)", value=False)

        gdf = try_load_geometry(level)
        if gdf is not None and "GEOID" in gdf.columns:
            # build GEOID in proj df
            if {"state","county","tract","block_group"}.issubset(df.columns) and level=="bg":
                df["GEOID"] = df.apply(lambda r: make_geoid(r["state"], r["county"], r["tract"], r["block_group"]), axis=1)
            elif {"state","county","tract"}.issubset(df.columns) and level=="tract":
                df["GEOID"] = df.apply(lambda r: make_geoid(r["state"], r["county"], r["tract"], 0)[:-1], axis=1)
            elif {"state","county"}.issubset(df.columns) and level=="county":
                df["GEOID"] = df.apply(lambda r: str(r["state"]).zfill(2)+str(r["county"]).zfill(3), axis=1)

            j = gdf.merge(df, on="GEOID", how="inner")
            if len(j) == 0:
                st.warning("Could not join geometry to data (GEOID mismatch). Showing table instead.")
                st.dataframe(df.head(500))
            else:
                j = j.to_crs(4326)
                j["approve_pct"] = (j["approve"] * 100).round(1)

                # value to color by (absolute or deviation vs state)
                if rel and "state" in j.columns:
                    state_mean = j.groupby("state")["approve"].transform("mean")
                    val = j["approve"] - state_mean
                    st.caption("Coloring by deviation from state mean (red=below, green=above).")
                else:
                    val = j["approve"]

                # contrast (quantile clip)
                q_lo, q_hi = st.slider("Color contrast (quantile clip)", 0.0, 0.5, (0.05, 0.95), step=0.01)
                lo, hi = float(val.quantile(q_lo)), float(val.quantile(q_hi))
                lo = min(lo, float(val.min()));  hi = max(hi, float(val.max()))
                rng = max(hi - lo, 1e-6)

                # red→green ramp (normalize to 0..1)
                v = ((val - lo) / rng).clip(0, 1)
                j["col_r"] = ((1 - v) * 255).round().astype(int)
                j["col_g"] = (v * 255).round().astype(int)
                j["col_b"] = 40

                # tooltips
                if rel and "state" in j.columns:
                    j["diff_pct"] = (val * 100).round(1)
                    tt = {"text": f"{level.upper()} {{GEOID}}\nΔ vs state {{diff_pct}} pp\nApprove {{approve_pct}}%"}
                else:
                    tt = {"text": f"{level.upper()} {{GEOID}}\nApprove {{approve_pct}}%"}

                # GeoJsonLayer (properties.* accessors)
                jjson = json.loads(j.to_json())
                layer = pdk.Layer(
                    "GeoJsonLayer",
                    jjson,
                    get_fill_color="[properties.col_r, properties.col_g, properties.col_b, 185]",
                    get_line_color=[0,0,0,25],
                    stroked=True,
                    pickable=True,
                )
                bounds = j.total_bounds
                view_state = pdk.ViewState(
                    latitude=(bounds[1]+bounds[3])/2,
                    longitude=(bounds[0]+bounds[2])/2,
                    zoom=6
                )
                st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view_state, tooltip=tt))
        else:
            st.warning("No geometry file found under data/tiger/. Showing table instead.")
            st.dataframe(df.head(1000), use_container_width=True)

    # ---- Socio-demo breakdowns ----
    with tab_demo:
        st.subheader("Calibrated approval by socio-demo")
        pri = load_priors_cells()
        pp  = load_party_probs()
        if pri is None or pp is None:
            st.info("Missing priors_cells or per-cell party probabilities. Run steps 11 and 21.")
        else:
            # 1) build weights per party at the cell level
            pp_w = pp[["age_band","sex","race_eth","edu","n_pop","prob_D","prob_I","prob_R"]].copy()
            pp_w["w_D"] = pp_w["n_pop"] * pp_w["prob_D"]
            pp_w["w_R"] = pp_w["n_pop"] * pp_w["prob_R"]
            pp_w["w_I"] = pp_w["n_pop"] * pp_w["prob_I"]
            cell_dims = ["age_band","sex","race_eth","edu"]

            # 2) per-party deltas by solving against wave by-party targets (if any)
            calibrated, deltas = {}, {}
            nat = _to_prob((cons.get("national") or {}).get("approve_pct"))
            by_party = {}
            for k, v in (cons.get("by_party") or {}).items():
                if isinstance(v, dict):
                    p = _to_prob(v.get("approve_pct"))
                    if p is not None:
                        lk = k.strip().lower()
                        if lk.startswith("dem"): by_party["Democrats"] = p
                        elif lk.startswith("rep") or "gop" in lk: by_party["Republicans"] = p
                        elif lk.startswith("ind") or "american" in lk: by_party["Independents"] = p

            eps=1e-6
            pri_cell = pri.merge(pp_w[cell_dims+["w_D","w_R","w_I"]], on=cell_dims, how="left")
            pri_cell["w_party"] = np.where(pri_cell["party"]=="Democrats",   pri_cell["w_D"],
                                np.where(pri_cell["party"]=="Republicans", pri_cell["w_R"],
                                            pri_cell["w_I"]))
            pclip = pri_cell["p_prior"].clip(eps,1-eps).values
            pri_cell["logit_p"] = np.log(pclip/(1-pclip))

            def solve_delta(logit_p, weights, q, iters=50):
                a,b=-10,10
                def mix(d):
                    return float(np.sum(weights*(1.0/(1.0+np.exp(-(logit_p+d))))) / (np.sum(weights)+1e-12))
                for _ in range(iters):
                    m=0.5*(a+b)
                    (a,b) = (m,b) if mix(m)<q else (a,m)
                return 0.5*(a+b)

            for g in ["Democrats","Republicans","Independents"]:
                if g in by_party:
                    sub = pri_cell.loc[pri_cell["party"]==g, ["logit_p","w_party"]].dropna()
                    deltas[g] = solve_delta(sub["logit_p"].values, sub["w_party"].values, by_party[g]) if len(sub) else 0.0
                else:
                    deltas[g] = 0.0

            # 3) calibrated cell-level party approvals and expected per-cell approval
            pri_cell["delta_party"] = pri_cell["party"].map(deltas)
            pri_cell["p_calib"] = 1.0/(1.0+np.exp(-(pri_cell["logit_p"] + pri_cell["delta_party"])))
            pri_w = (pri_cell.pivot_table(index=cell_dims, columns="party", values="p_calib")
                            .reset_index()
                            .rename(columns={"Democrats":"pcal_D","Republicans":"pcal_R","Independents":"pcal_I"}))
            ppj = pp.merge(pri_w, on=cell_dims, how="left")
            ppj["p_cell"] = (ppj["prob_D"]*ppj["pcal_D"].fillna(0.0) +
                            ppj["prob_R"]*ppj["pcal_R"].fillna(0.0) +
                            ppj["prob_I"]*ppj["pcal_I"].fillna(0.0))

            # 4) breakdown
            dims = ["age_band","sex","race_eth","edu"]
            dim = st.selectbox("Break down by", dims, index=1)
            grp = (ppj.groupby(dim, as_index=False)
                        .apply(lambda g: pd.Series({
                            "n_pop": float(g["n_pop"].sum()),
                            "approve": float(np.average(g["p_cell"], weights=g["n_pop"]))
                        }))).sort_values("approve", ascending=False)

            pretty = ", ".join([f"{k}: {float(v):+.2f}" for k,v in deltas.items()])
            st.caption(f"Party deltas (logit): {pretty}")

            chart = alt.Chart(grp).mark_bar().encode(
                x=alt.X(f"{dim}:N", sort='-y', title=dim.replace("_"," ")),
                y=alt.Y("approve:Q", title="Approve", scale=alt.Scale(domain=[0,1])),
                tooltip=[dim, alt.Tooltip("approve:Q", format=".3f"), alt.Tooltip("n_pop:Q", format=".0f")]
            )
            st.altair_chart(chart, use_container_width=True)

            grp_fmt = grp.copy()
            grp_fmt["n_pop"] = grp_fmt["n_pop"].round().astype("Int64")
            grp_fmt["approve"] = (grp_fmt["approve"] * 100).round(1)
            st.dataframe(grp_fmt, use_container_width=True)

# ---- Tables & downloads ----
def tidy(df):
    out = df.copy()
    if "n_pop" in out.columns:
        out["n_pop"] = out["n_pop"].round().astype("Int64")
    if "approve" in out.columns:
        out["approve"] = (out["approve"] * 100).round(1)  # percent value
    return out

with tab_tables:
    st.subheader("Raw projections & downloads")
    if projs:
        for lvl in ["bg","tract","county"]:
            if lvl in projs:
                st.markdown(f"**{lvl.upper()}**")
                show = tidy(projs[lvl].head(1000))
                st.dataframe(show, use_container_width=True)
                st.download_button(
                    label=f"Download {lvl}_approval.csv",
                    data=tidy(projs[lvl]).to_csv(index=False).encode("utf-8"),
                    file_name=f"{wave}_{lvl}_approval.csv",
                    mime="text/csv",
                )
    else:
        st.info("No projections found yet under outputs/projections/.")

