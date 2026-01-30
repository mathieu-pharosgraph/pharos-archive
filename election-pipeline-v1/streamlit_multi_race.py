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
from pathlib import Path
import yaml 

warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

st.set_page_config(layout="wide")

# --- Logo and Header ---
st.image("src/pharos_logo.png", width=180)
st.markdown("# Model Share: Election Narrative Intelligence Dashboard")

OUT_ROOT = Path("out/new_race_pipes")
CONFIG_DIR = Path("src/new_race_pipes/configs/races")

@st.cache_data(ttl=600)
def discover_races_and_stamps(out_root: Path, config_dir: Path, out_mtime: float):
    # Load all configs (yaml + yml)
    cfg_files = sorted(list(config_dir.glob("*.yaml")) + list(config_dir.glob("*.yml")))

    configs = []
    for fp in cfg_files:
        try:
            obj = yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
        except Exception:
            obj = {}
        rid = obj.get("id") or fp.stem
        label = obj.get("label") or rid
        base_id = obj.get("base_race_id") or rid  # base races have base_id == rid
        configs.append({"id": rid, "label": label, "base_id": base_id, "path": fp})

    # stamps_by_race for everything we might show
    stamps_by_race = {}
    for c in configs:
        rid = c["id"]
        race_dir = out_root / rid
        if race_dir.exists():
            stamps = [d.name for d in race_dir.iterdir() if d.is_dir()]
            stamps_by_race[rid] = sorted(stamps, reverse=True)
        else:
            stamps_by_race[rid] = []

    return configs, stamps_by_race

# --- Race / Run selection ---
out_mtime = os.stat(OUT_ROOT).st_mtime if OUT_ROOT.exists() else 0.0
configs, stamps_by_race = discover_races_and_stamps(OUT_ROOT, CONFIG_DIR, out_mtime)
race_ids = sorted([c["id"] for c in configs])

if not configs:
    st.error(f"No race configs found in {CONFIG_DIR}.")
    st.stop()

# --- Build tracks from configs ---
tracks = {}
for c in configs:
    tracks.setdefault(c["base_id"], {})[c["id"]] = c

track_ids = sorted(tracks.keys())
base_id = st.sidebar.selectbox("Select track (general race)", track_ids, index=0)

stage_options = [("General", base_id)]
dem_id = f"{base_id}_dem_primary"
gop_id = f"{base_id}_gop_primary"

if dem_id in tracks.get(base_id, {}):
    stage_options.append(("DEM primary", dem_id))
if gop_id in tracks.get(base_id, {}):
    stage_options.append(("GOP primary", gop_id))

stage_label = st.sidebar.selectbox(
    "Select stage",
    stage_options,
    format_func=lambda x: x[0],
    index=0
)
stage_race_id = stage_label[1]   # e.g. al_2026_senate_dem_primary

# Canonical IDs
BASE_ID  = base_id          # where outputs live
STAGE_ID = stage_race_id    # which config provides candidate list
RACE_ID  = base_id          # keep this name if you want to minimize edits later

# --- Stamp selection is ALWAYS from the base race outputs ---
available_stamps = stamps_by_race.get(base_id, [])
if not available_stamps:
    st.error(f"No runs found for base race {base_id} under {OUT_ROOT}.")
    st.stop()

stamp = st.sidebar.selectbox("Select run stamp", available_stamps, index=0)

RUN_DIR = OUT_ROOT / base_id / stamp
st.sidebar.markdown(f"**Run directory:** `{RUN_DIR}`")


@st.cache_data
def load_race_config(config_dir: Path, race_id: str):
    for ext in (".yaml", ".yml"):
        fp = config_dir / f"{race_id}{ext}"
        if fp.exists():
            return yaml.safe_load(fp.read_text(encoding="utf-8")) or {}
    return {}

race_cfg_base  = load_race_config(CONFIG_DIR, BASE_ID)
race_cfg_stage = load_race_config(CONFIG_DIR, STAGE_ID) if STAGE_ID != BASE_ID else race_cfg_base
# --- Stage candidate set (authoritative) ---
stage_candidates = race_cfg_stage.get("candidates") or []
stage_candidates = [str(c).strip() for c in stage_candidates]
stage_candidate_set = set(stage_candidates)
st.sidebar.caption(
    f"Stage candidates ({STAGE_ID}): {', '.join(stage_candidates)}"
)

cfg_default_cands = race_cfg_stage.get("default_candidates") or race_cfg_stage.get("default candidates") or []


def get_default_pair(cand_list):
    """Return (idx_a, idx_b) indices into cand_list based on config defaults."""
    if not cand_list:
        return (0, 0)
    # Config-provided names
    a_name = cfg_default_cands[0] if len(cfg_default_cands) >= 1 else None
    b_name = cfg_default_cands[1] if len(cfg_default_cands) >= 2 else None

    def idx_for(name, fallback_idx):
        if name and name in cand_list:
            return cand_list.index(name)
        if fallback_idx < len(cand_list):
            return fallback_idx
        return 0

    idx_a = idx_for(a_name, 0)
    idx_b = idx_for(b_name, 1 if len(cand_list) > 1 else 0)
    return idx_a, idx_b

def list_run_stamps_for_base(base_id: str):
    return stamps_by_race.get(base_id, [])


def pick_run_dir(base_id: str, stamp: str) -> Path:
    return OUT_ROOT / base_id / stamp


@st.cache_data
def load_looker_export(run_dir: Path) -> pd.DataFrame:
    return load_main(run_dir)

@st.cache_data
def load_moral_foundations(run_dir: Path) -> pd.DataFrame:
    path = run_dir / "candidate_moral_foundation_flat.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)

# --- Load Data Functions ---
@st.cache_data
def load_main(run_dir: Path):
    path = run_dir / "looker_export.parquet"
    if not path.exists():
        # fallback: CSV if you ever write it
        path_csv = run_dir / "looker_export.csv"
        if path_csv.exists():
            df = pd.read_csv(path_csv)
        else:
            return pd.DataFrame()
    else:
        df = pd.read_parquet(path)

    # JSON columns parsing unchanged:
    for col in [
        "issue_topic_affinities", "matched_moral_foundations_semantic_scores",
        "framing_polarity_score", "positive_frame", "negative_frame",
        "framing_role_positive", "framing_role_negative"
    ]:
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: json.loads(x) if pd.notnull(x) and isinstance(x, str) and x.startswith("{") else x
            )
    return df


@st.cache_data
def load_composite_summary(run_dir: Path):
    path = run_dir / "precinct_candidate_scores_composite.csv"
    if not path.exists():
        return pd.DataFrame()

    df = pd.read_csv(path)
    summary = df.groupby("candidate").agg(
        issue_alignment_score=("softmax_score", "mean"),
        socio_demo_score=("sociodemo_score", "mean"),
        moral_score=("moral_salience", "mean"),
        visibility=("visibility_score", "mean"),
    ).reset_index()

    return summary


@st.cache_data
def load_structured(run_dir: Path):
    """
    Load structured insights and expose key fields like:
      - voter_pov: strengths, concerns, demographic_appeal, issue_clarity, persuasiveness_score
      - salience: top_known_policies, misconceptions, media_visibility_score
      - moral:   moral_values, moral_foundation_keywords
      - contrastive: aligned_with_party_on, differs_from_party_on, contrast_score
    """
    path = run_dir / "structured_flat.parquet"
    if path.exists():
        df = pd.read_parquet(path)
    else:
        jsonl = run_dir / "structured_insights.jsonl"
        if not jsonl.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)

    # If we already have flat columns, just return
    if "persuasiveness_score" in df.columns or "issue_clarity" in df.columns:
        return df

    # Otherwise, unpack the nested `structured` JSON
    def unpack_row(row):
        s = row.get("structured", {})
        if not isinstance(s, dict):
            return {}
        ptype = str(row.get("prompt_type", "")).lower()
        out = {}

        if ptype == "voter_pov":
            out["strengths"] = s.get("strengths", [])
            out["concerns"] = s.get("concerns", [])
            out["demographic_appeal"] = s.get("demographic_appeal", [])
            out["issue_clarity"] = s.get("issue_clarity", None)
            out["persuasiveness_score"] = s.get("persuasiveness_score", None)

        elif ptype == "salience":
            out["top_known_policies"] = s.get("top_known_policies", [])
            out["misconceptions"] = s.get("misconceptions", [])
            out["media_visibility_score"] = s.get("media_visibility_score", None)

        elif ptype == "moral":
            out["moral_values"] = s.get("moral_values", [])
            out["moral_foundation_keywords"] = s.get("moral_foundation_keywords", [])

        elif ptype == "contrastive":
            out["aligned_with_party_on"] = s.get("aligned_with_party_on", [])
            out["differs_from_party_on"] = s.get("differs_from_party_on", [])
            out["contrast_score"] = s.get("contrast_score", None)

        return out

    if "structured" in df.columns:
        extra = df.apply(unpack_row, axis=1, result_type="expand")
        df = pd.concat([df, extra], axis=1)

    return df

@st.cache_data
def load_framing(run_dir: Path):
    # Preferred: flattened parquet from Step 32
    path = run_dir / "framing_polarity.parquet"
    if path.exists():
        return pd.read_parquet(path)
    # Fallback: build from JSONL
    jsonl = run_dir / "framing_polarity.jsonl"
    if not jsonl.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(rows)


@st.cache_data
def load_top_issues_from_profiles(run_dir: Path):
    path = run_dir / "candidate_profile_summaries.json"
    if not path.exists():
        return {}
    profiles = json.loads(path.read_text(encoding="utf-8"))
    issue_map = {}
    for p in profiles:
        cand = p["candidate"]
        top = p.get("top_issues") or []
        if top:
            issue_map[cand] = top
    return issue_map

issue_map = load_top_issues_from_profiles(RUN_DIR)


# --- Load Data ---
df = load_main(RUN_DIR)
sdf = load_structured(RUN_DIR)
fdf = load_framing(RUN_DIR)
# --- Apply stage candidate filter ---
if stage_candidate_set:
    if "candidate" in df.columns:
        df = df[df["candidate"].isin(stage_candidate_set)].copy()

    if not sdf.empty and "candidate" in sdf.columns:
        sdf = sdf[sdf["candidate"].isin(stage_candidate_set)].copy()

    if not fdf.empty and "candidate" in fdf.columns:
        fdf = fdf[fdf["candidate"].isin(stage_candidate_set)].copy()

# --- Candidate name mapping: display (from looker_export) → canonical (lowercase) ---
if "candidate" in df.columns:
    display_candidates = sorted(df["candidate"].dropna().unique())
    # Map pretty display labels to lowercase keys used in geo / downstream tables
    candidate_key_map = {disp: str(disp).strip().lower() for disp in display_candidates}
    candidate_label_map = {v: k for k, v in candidate_key_map.items()}
else:
    display_candidates = []
    candidate_key_map = {}

candidates = display_candidates  # used for most UI controls

if df.empty or "candidate" not in df.columns:
    st.error(
        f"No main narrative export found for this run.\n\n"
        f"Expected {RUN_DIR/'looker_export.parquet'} or looker_export.csv with a 'candidate' column.\n\n"
        f"Please check that Step 9 (9_prepare_looker_export.py) ran successfully for race_id={BASE_ID}, stamp={stamp}."
    )
    st.stop()

for col in ["salience_score", "salience_mentions", "framing_polarity_score"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")



# --- Tabs ---
tabs = st.tabs([
    "Roles", 
    "Framing Polarity", "Top Issues", "Framing Wordclouds", "Narrative Insights",
    "Voter Persuasion Insights", "State Tables", "Census Block Group Maps",
    "Census Block Group Tables", "Candidate Issue Positions", "Opposition Insights",
    "Moral Foundations", "Moral Foundations Gap Analysis", "Socio-Demo Resonance",
    "Candidate Performance Summary", "Change Over Time",
    "Rationales & Explanations",   # ✅ NEW
])

candidates = sorted(df["candidate"].dropna().unique())

@st.cache_data
def load_selected_issues_rationales(run_dir: Path) -> pd.DataFrame:
    p = run_dir / "selected_issues_ranked.json"
    if not p.exists():
        return pd.DataFrame()
    obj = json.loads(p.read_text(encoding="utf-8"))
    rows = obj.get("ranked_issues", []) or []
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # normalize
    for c in ["issue", "rank", "rationale", "score"]:
        if c not in df.columns:
            df[c] = None
    return df[["rank", "issue", "score", "rationale"]].sort_values("rank")


@st.cache_data
def load_role_justifications(run_dir: Path) -> pd.DataFrame:
    p = run_dir / "analyzed_with_roles.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # keep just the explanation-related columns
    cols = ["candidate", "issue", "prompt_type", "refined_role_label", "refined_role_justification", "response"]
    for c in cols:
        if c not in df.columns:
            df[c] = None
    df["response_excerpt"] = df["response"].fillna("").astype(str).str.replace("\n", " ").str.slice(0, 280)
    return df[["candidate", "issue", "prompt_type", "refined_role_label", "refined_role_justification", "response_excerpt"]]


@st.cache_data
def load_framing_cues_table(run_dir: Path) -> pd.DataFrame:
    # Prefer parquet from Step 32 if present
    p = run_dir / "framing_polarity.parquet"
    if p.exists():
        df = pd.read_parquet(p)
    else:
        j = run_dir / "framing_polarity.jsonl"
        if not j.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in j.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)

    if df.empty:
        return df
    for c in ["candidate", "issue", "prompt_type", "framing_polarity_score", "positive_cues", "negative_cues", "response"]:
        if c not in df.columns:
            df[c] = None

    # cues may be lists; stringify
    def _join(x):
        if isinstance(x, list):
            return "; ".join([str(i) for i in x])
        return "" if x is None else str(x)

    df["positive_cues_s"] = df["positive_cues"].apply(_join)
    df["negative_cues_s"] = df["negative_cues"].apply(_join)
    df["response_excerpt"] = df["response"].fillna("").astype(str).str.replace("\n", " ").str.slice(0, 280)

    return df[["candidate", "issue", "prompt_type", "framing_polarity_score", "positive_cues_s", "negative_cues_s", "response_excerpt"]]


@st.cache_data
def load_structured_insights_table(run_dir: Path) -> pd.DataFrame:
    # Prefer parquet from Step 32
    p = run_dir / "structured_insights.parquet"
    if p.exists():
        df = pd.read_parquet(p)
    else:
        j = run_dir / "structured_insights.jsonl"
        if not j.exists():
            return pd.DataFrame()
        rows = [json.loads(line) for line in j.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)

    if df.empty:
        return df

    # Keep a compact view; include raw JSON as a string column
    cols = ["candidate", "issue", "prompt_type"]
    for c in cols:
        if c not in df.columns:
            df[c] = None

    df["insights_json"] = df.apply(lambda r: json.dumps(r.to_dict(), ensure_ascii=False), axis=1).str.slice(0, 4000)
    return df[["candidate", "issue", "prompt_type", "insights_json"]]

@st.cache_data
def load_blockgroup_data(run_dir: Path):
    """
    Load blockgroup-level composite scores with geometry from
    blockgroup_candidate_scores.parquet, and return:

      - gdf: full GeoDataFrame with scores, turnout, candidate, etc.
      - shapes: unique (county_name, block_group, geometry) pairs
    """
    path = run_dir / "blockgroup_candidate_scores.parquet"
    if not path.exists():
        return gpd.GeoDataFrame(), gpd.GeoDataFrame()

    df = pd.read_parquet(path)

    # Ensure required columns
    if "block_group" not in df.columns:
        st.error(f"'block_group' column missing in {path}")
        return gpd.GeoDataFrame(), gpd.GeoDataFrame()

    # Normalize county name column
    if "county_name" not in df.columns:
        if "county" in df.columns:
            df["county_name"] = df["county"]
        else:
            df["county_name"] = "unknown"

    # Ensure totalvoters / turnout exist
    if "totalvoters" not in df.columns:
        for alt in ["total_votes", "totalvoters1", "total_voters"]:
            if alt in df.columns:
                df["totalvoters"] = df[alt]
                break
        if "totalvoters" not in df.columns:
            df["totalvoters"] = np.nan

    if "totalvoterturnout1" not in df.columns:
        for alt in ["turnout", "turnout_est", "turnout_rate"]:
            if alt in df.columns:
                df["totalvoterturnout1"] = df[alt]
                break
        if "totalvoterturnout1" not in df.columns:
            df["totalvoterturnout1"] = np.nan

    if "candidate" not in df.columns:
        st.error(f"'candidate' column missing in {path}")
        return gpd.GeoDataFrame(), gpd.GeoDataFrame()

    if "composite_score" not in df.columns:
        st.error(f"'composite_score' column missing in {path}")
        return gpd.GeoDataFrame(), gpd.GeoDataFrame()

    # geometry is WKT (as written in Step 31)
    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.GeoSeries.from_wkt(df["wkt"]),
        crs="EPSG:4326",
    )

    # 🔻 Simplify geometry to reduce payload and rendering cost
    gdf["geometry"] = gdf["geometry"].simplify(0.001, preserve_topology=True)

    shapes = gdf[["county_name", "block_group", "geometry"]].drop_duplicates().copy()
    return gdf, shapes


gdf, shapes = load_blockgroup_data(RUN_DIR)

def _norm_name(s: str) -> str:
    s = str(s).strip().lower()
    # normalize various hyphen characters to a plain hyphen
    return (
        s.replace("\u2010", "-")  # hyphen
         .replace("\u2011", "-")  # non-breaking hyphen
         .replace("\u2012", "-")
         .replace("\u2013", "-")
         .replace("\u2014", "-")
         .replace("\u2015", "-")
    )

if stage_candidate_set and not gdf.empty and "candidate" in gdf.columns:
    allowed = {_norm_name(c) for c in stage_candidate_set}
    gdf = gdf.assign(
        _cand_key=gdf["candidate"].apply(_norm_name)
    )
    before = len(gdf)
    gdf = gdf[gdf["_cand_key"].isin(allowed)].copy()
    gdf = gdf.drop(columns=["_cand_key"])
    # Optional: log if filter nuked everything
    if before > 0 and gdf.empty:
        st.warning(
            "No block group scores remain after filtering by DEM primary candidates. "
            "Check for candidate name mismatches between config and parquet."
        )


# If we have no geometry or scores for this run, keep gdf/shapes empty but safe
if gdf.empty:
    st.warning(
        "No block group geometry/scores found for this run. "
        "Map and Census Block Group tabs will be empty."
    )
    gdf = gpd.GeoDataFrame(
        columns=[
            "county_name", "block_group", "candidate",
            "composite_score", "score", "normalized_score",
            "totalvoters", "totalvoterturnout1", "geometry"
        ]
    )
    shapes = gpd.GeoDataFrame(columns=["county_name", "block_group", "geometry"])
else:
    # --- Normalize scores using shared block group pool across all candidates ---
    candidate_counts = gdf.groupby(["county_name", "block_group"])["candidate"].nunique().reset_index()
    shared_blocks = candidate_counts[candidate_counts["candidate"] > 1][["county_name", "block_group"]]

    gdf = gdf.merge(shared_blocks, on=["county_name", "block_group"], how="inner")

    min_score = gdf["composite_score"].min()
    max_score = gdf["composite_score"].max()
    gdf["normalized_score"] = (gdf["composite_score"] - min_score) / (max_score - min_score + 1e-6)
    gdf["score"] = gdf["composite_score"]
    gdf["score_norm"] = (gdf["score"] - min_score) / (max_score - min_score + 1e-6)





def name_to_rgb(name):
    h = md5(str(name).encode()).hexdigest()
    return [int(h[:2], 16), int(h[2:4], 16), int(h[4:6], 16), 200]


@st.cache_data
def to_geojson_cached(_df, key: str):
    return json.loads(_df.to_json())

def show_pydeck_map(gdf_map, value_col, candidate_name=None, other_score_col=None, second_name=None):
    if gdf_map.empty:
        st.info("No data to show on map.")
        return

    # 🔻 Hard cap: avoid trying to render absurdly large GeoJSONs
    MAX_FEATURES = 10000  # tune this; 10k–30k is sane
    if len(gdf_map) > MAX_FEATURES:
        st.warning(
            f"Map has {len(gdf_map):,} block groups; showing a sample of {MAX_FEATURES:,} "
            "to keep the app responsive."
        )
        gdf_map = gdf_map.sample(MAX_FEATURES, random_state=0)




        # Geometry validity
    if gdf_map["geometry"].isnull().any():

        return

    from shapely.geometry import Polygon, MultiPolygon
    invalid_geoms = ~gdf_map["geometry"].apply(lambda g: isinstance(g, (Polygon, MultiPolygon)))
    if invalid_geoms.any():
        return

    if gdf_map[value_col].isnull().all():

        return

    print("Sample geometry after reprojection:", gdf_map["geometry"].iloc[0])


        # Color logic
    # ✅ Only apply color logic if 'rgb' column is not already present
    if "rgb" not in gdf_map.columns:
        if pd.api.types.is_numeric_dtype(gdf_map[value_col]):
            if value_col == "net_score":
                max_abs = max(abs(gdf_map[value_col].min()), abs(gdf_map[value_col].max()))
                gdf_map["score_norm"] = (gdf_map[value_col] + max_abs) / (2 * max_abs + 1e-6)
                gdf_map["rgb"] = gdf_map["score_norm"].apply(lambda x: [
                    int(255 * (1 - x)),  # red
                    int(255 * x),        # green
                    50, 200
                ])
            else:
                # default gradient logic for positive-only values
                local_min = gdf_map[value_col].min()
                local_max = gdf_map[value_col].max()
                gdf_map["score_norm"] = (gdf_map[value_col] - local_min) / (local_max - local_min + 1e-6)
                gdf_map["rgb"] = gdf_map["score_norm"].apply(lambda x: [
                    int(255 * (1 - x)),  # red
                    int(255 * x),        # green
                    50, 200
                ])
        else:
            gdf_map["rgb"] = gdf_map[value_col].apply(name_to_rgb)

        # RGB validation
    bad_rgb = gdf_map["rgb"].apply(lambda x: not isinstance(x, list) or len(x) != 4)
    if bad_rgb.any():
        return

    gdf_map[["r", "g", "b", "a"]] = pd.DataFrame(gdf_map["rgb"].tolist(), index=gdf_map.index)

        # GeoJSON build
    try:
        geojson = to_geojson_cached(gdf_map, key=f"{value_col}_{candidate_name}_{gdf_map.shape[0]}")
    except Exception as e:
        st.error(f"❌ GeoJSON conversion failed: {e}")
        return

        # Tooltip
    if value_col == "net_score" and second_name:
        tooltip = f"""
            <b>{candidate_name}:</b> {{cand1_score}}<br>
            <b>{second_name}:</b> {{cand2_score}}<br>
            <b>Net Score:</b> {{net_score}}<br>
            <b>County:</b> {{county_name}}<br>
            <b>Block Group:</b> {{block_group}}
        """
    else:
        tooltip = f"""
            <b>Candidate:</b> {candidate_name if candidate_name else 'N/A'}<br>
            <b>County:</b> {{county_name}}<br>
            <b>Block Group:</b> {{block_group}}<br>
            <b>{value_col.title()}:</b> {{{value_col}}}
        """


    # Compute dynamic center from geometry bounds
    minx, miny, maxx, maxy = gdf_map.total_bounds
    center_lat = (miny + maxy) / 2
    center_lon = (minx + maxx) / 2

    view_state = pdk.ViewState(latitude=center_lat, longitude=center_lon, zoom=8)

    layer = pdk.Layer("GeoJsonLayer", data=geojson,
                    get_fill_color="[properties.r, properties.g, properties.b, properties.a]",
                    get_line_color=[0, 0, 0, 160], pickable=True, auto_highlight=True)

    st.pydeck_chart(pdk.Deck(
        map_style="mapbox://styles/mapbox/light-v9",
        initial_view_state=view_state,
        layers=[layer],
        tooltip={"html": tooltip, "style": {"backgroundColor": "black", "color": "white"}}
    ))

# --- Tab 0: Roles ---
with tabs[0]:
    st.header("🦸 Narrative Roles")
    selected = st.multiselect("Filter candidates:", candidates, default=candidates)
    filtered = df[df["candidate"].isin(selected)]
    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        This chart shows the **distribution of narrative roles** for each candidate, as assigned by the AI.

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

        The polarity score ranges from **-1 (highly negative)** to **+1 (highly positive)** and is based on AI analysis of narrative tone and implications.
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

        - These are extracted from AI-analyzed responses to prompts like:
        *"What are the top 10 issues this candidate is focused on?"*
        - The ordering reflects **how prominently** each issue appears in the candidate's communication.
        
        Use this view to compare **issue priorities** across candidates and see where their agendas align or diverge.
        """)

    st.header("📋 Top Issues by Candidate")

    issue_map = load_top_issues_from_profiles(RUN_DIR)



    selected = st.multiselect("Select candidates", sorted(issue_map.keys()), default=list(issue_map.keys())[:4])
    cols = st.columns(max(len(selected), 1))
    for i, cand in enumerate(selected):
        cols[i].markdown(f"**{cand}**")
        for j, issue in enumerate(issue_map.get(cand, []), 1):
            cleaned = re.sub(r"^\d+\.\s*", "", issue)  # correct regex
            cleaned = re.sub(r"^\d+\.\s*", "", issue).strip()
            cols[i].markdown(f"{j}. {cleaned}")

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
    def load_narratives(run_dir: Path):
        path = run_dir / "framing_narratives_enriched.parquet"
        if not path.exists():
            # fallback: build from JSONL
            jsonl = run_dir / "framing_narratives_enriched.jsonl"
            if not jsonl.exists():
                return pd.DataFrame()
            rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            df = pd.DataFrame(rows)
        else:
            df = pd.read_parquet(path)
        return df[df.get("prompt_type") == "framing"].reset_index(drop=True)

    narratives = load_narratives(RUN_DIR)

    # Ensure narrative tag columns exist even if some runs are missing them
    for col in ["traits", "themes", "criticisms", "archetypes", "alignments"]:
        if col not in narratives.columns:
            narratives[col] = [[] for _ in range(len(narratives))]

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
        cand_opts = sorted(sdf["candidate"].unique())
        cand_default_idx = 0
        cand = st.selectbox("Candidate", cand_opts, key="structured_cand", index=cand_default_idx)
        sub = sdf[(sdf["prompt_type"] == pt) & (sdf["candidate"] == cand)]

        if pt == "voter_pov":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Strengths: " + ", ".join(row.get("strengths", [])))
                st.markdown("- Concerns: " + ", ".join(row.get("concerns", [])))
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
                st.markdown("- Top Known Policies: " + ", ".join(row.get("top_known_policies", [])))
                st.markdown("- Misconceptions: " + ", ".join(row.get("misconceptions", [])))
                st.markdown(f"**Visibility Score:** {row.get('media_visibility_score', 'N/A')}")
                st.divider()
        elif pt == "contrastive":
            for _, row in sub.iterrows():
                st.markdown(f"**Issue: {row['issue']}**")
                st.markdown("- Aligned With Party On: " + ", ".join(row.get("aligned_with_party_on", [])))
                st.markdown("- Differs From Party On: " + ", ".join(row.get("differs_from_party_on", [])))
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
        cand_opts = sorted(voter_df["candidate"].dropna().unique())
        idx_default = 0
        selected_candidate = st.selectbox("Select candidate", cand_opts, index=idx_default, key="demo_wc_cand")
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

    st.header("📈 State Narrative Scores and Head-to-Head Matchups")

    with st.expander("ℹ️ What do the state-level scores mean?"):
        st.markdown("""
        **📊 State Score** – Weighted average narrative strength of each candidate, where each Census Block Group contributes:  
        **Raw Score × Number of Voters × Turnout**  
        normalized by total **Voters × Turnout** across Census Blocks with scores.
        Note: Turnout at the Census Block Group level is a proxy calculated by dividing the number of ballots cast by total population in the block group.

        This reflects **narrative alignment scaled by potential electoral impact**.
        """)

    valid = gdf[gdf["score"].notnull() & gdf["totalvoters"].notnull()].copy()

    # Ensure numeric before aggregating
    valid["normalized_score"] = pd.to_numeric(valid.get("normalized_score"), errors="coerce")
    valid["totalvoters"] = pd.to_numeric(valid["totalvoters"], errors="coerce")
    valid = valid.dropna(subset=["normalized_score", "totalvoters"])

    valid["weight"] = valid["totalvoters"]

    grouped = valid.groupby("candidate").agg(
        weighted_sum=("normalized_score", lambda x: (x * valid.loc[x.index, "weight"]).sum()),
        total_weight=("weight", "sum"),
    )

    # Force numeric and guard against zero
    grouped["weighted_sum"] = pd.to_numeric(grouped["weighted_sum"], errors="coerce")
    grouped["total_weight"] = pd.to_numeric(grouped["total_weight"], errors="coerce")

    mask = grouped["total_weight"] > 0
    grouped["State Score"] = np.nan
    grouped.loc[mask, "State Score"] = (
        grouped.loc[mask, "weighted_sum"] / grouped.loc[mask, "total_weight"]
    ).astype("float64").round(2)

    state_scores = grouped[["State Score"]].reset_index()

    st.subheader("🏅 State Score Rankings")
    st.dataframe(state_scores.sort_values("State Score", ascending=False), use_container_width=True)

    # Head-to-head filters
    st.subheader("🤜 Head-to-Head Analysis")
    col1, col2 = st.columns(2)
    cand_opts = candidates
    idx_a, idx_b = get_default_pair(cand_opts)

    # UI: pretty labels
    cand1_disp = col1.selectbox("Candidate A", cand_opts, index=idx_a)
    cand2_disp = col2.selectbox("Candidate B", cand_opts, index=idx_b)

    # Canonical keys for gdf/pivots
    cand1 = candidate_key_map.get(cand1_disp, str(cand1_disp).strip().lower())
    cand2 = candidate_key_map.get(cand2_disp, str(cand2_disp).strip().lower())


    if cand1 != cand2:
        subset = gdf[gdf["candidate"].isin([cand1, cand2])]
        if subset.empty:
            st.error("No data available for the selected candidates after filtering.")
            st.stop()

        # Pivot to wide format only once
        pivot = subset.pivot_table(
            index=["county_name", "block_group", "totalvoters", "totalvoterturnout1"],
            columns="candidate", values="score"
        ).reset_index()

        if cand1 not in pivot.columns or cand2 not in pivot.columns:
            st.error(f"❌ Pivot columns missing: {cand1} or {cand2}")
            st.stop()

        # Compute shared columns once
        pivot = pivot.dropna(subset=[cand1, cand2])
        pivot["weight"] = pivot["totalvoters"]
        pivot["margin"] = (pivot[cand1] - pivot[cand2]).clip(lower=0.01)

        # Vectorized scores
        pivot["protect_score"] = np.where(
            pivot[cand1] > pivot[cand2],
            pivot["weight"] / (1 + pivot["margin"]),
            0
        )
        pivot["opportunity_score"] = np.where(
            pivot[cand1] < pivot[cand2],
            (1 / (1 + pivot["margin"].abs())) * pivot["weight"],
            0
        )

        # Display Protect Table
        st.subheader(f"🛡️ Census Blocks to Protect for {cand1}")
        with st.expander("ℹ️ What do the Census Block Groups to protect scores mean?"):
            st.markdown("""
            **📊 Protect Score** – Considers only the Census Block Groups where the first candidate LEADS the second. Score is weighted by how *narrow* that lead is — closer leads have higher urgency.
            """)

        protect_table = (
            pivot[pivot["protect_score"] > 0][[
                "county_name", "block_group", cand1, cand2, "protect_score"
            ]]
            .rename(columns={
                cand1: f"{cand1_disp} Score",
                cand2: f"{cand2_disp} Score",
            })
            .sort_values("protect_score", ascending=False)
            .head(100)  # ✅ LIMIT TO TOP 100
        )
        st.dataframe(protect_table, use_container_width=True)

        # Display Opportunity Table
        st.subheader(f"🚀 Opportunity Census Block Groups for {cand1}")
        with st.expander("ℹ️ What do the Opportunity Census Block scores mean?"):
            st.markdown("""
            **📊 Opportunity Score** – Considers only the Census Blocks where the first candidate LAGS the second. Higher score = high voter base and narrow gap = strategic swing opportunity.
            """)

        opportunity_table = (
            pivot[pivot["opportunity_score"] > 0][[
                "county_name", "block_group", cand1, cand2, "opportunity_score"
            ]]
            .rename(columns={
                cand1: f"{cand1_disp} Score",
                cand2: f"{cand2_disp} Score",
            })
            .sort_values("opportunity_score", ascending=False)
            .head(200)  # ✅ LIMIT TO TOP 100
        )
        st.dataframe(opportunity_table, use_container_width=True)



with tabs[7]:
    with st.expander("ℹ️ What do the scores mean?"):
        st.markdown("""
    **🧠 Raw Score** – AI-detected narrative alignment in this Census Block Group for the selected candidate  
    **📉 Normalized Score** – Relative strength of support (0–100) within the candidate’s Census Block Group footprint  
    **⚖️ Net Score** – The difference in narrative strength between two candidates in a given Census Block Group 
    **🎯 Priority Score** – Weighted opportunity metric based on:  
    **Normalized Score × Voter Base × Turnout**

    > These scores are based on AI analysis of how each candidate is framed in the news — as a **hero or villain**, with specific **traits, archetypes, issue framing**, and alignment with **socio-demographic and political preferences**.
    """)
    st.header("🗺️ Census Block Group Score Maps")
    # UI uses pretty names; use config defaults to pick them
    map_cand_opts = ["All"] + candidates
    idx_a, idx_b = get_default_pair(candidates)

    cand1_disp = st.selectbox("Map Candidate A", map_cand_opts,
                            index=idx_a + 1 if len(map_cand_opts) > 1 else 0)
    cand2_disp = st.selectbox("Map Candidate B", map_cand_opts,
                            index=idx_b + 1 if len(map_cand_opts) > 2 else 0)

    cand1 = candidate_key_map.get(cand1_disp, str(cand1_disp).strip().lower()) if cand1_disp != "All" else "All"
    cand2 = candidate_key_map.get(cand2_disp, str(cand2_disp).strip().lower()) if cand2_disp != "All" else "All"



    filtered = gdf.copy()

    # Pivot table with all candidate scores for winner map later
    pivot_all = (
        gdf.pivot_table(
            index=["county_name", "block_group"],
            columns="candidate",
            values="score",
            aggfunc="mean",   # or "first", but mean is safer
        )
        .reset_index()
    )

    # --- Map for Candidate A ---
    if cand1 != "All":
        st.subheader(f"🗺️ Census Block Group Scores for {cand1_disp}")
        pivot1 = gdf[gdf["candidate"] == cand1][["county_name", "block_group", "score"]].copy()
        pivot1 = pivot1.rename(columns={"score": "cand1_score"})
        df1 = shapes.copy().merge(pivot1, on=["county_name", "block_group"], how="inner")
        df1 = df1.rename(columns={"cand1_score": "score"})
        show_pydeck_map(df1, "score", candidate_name=cand1)


    # --- Map for Candidate B ---
    if cand2 != "All":
        st.subheader(f"🗺️ Census Block Group Scores for {cand2_disp}")
        pivot2 = gdf[gdf["candidate"] == cand2][["county_name", "block_group", "score"]].copy()
        pivot2 = pivot2.rename(columns={"score": "cand2_score"})
        df2 = shapes.copy().merge(pivot2, on=["county_name", "block_group"], how="inner")
        df2 = df2.rename(columns={"cand2_score": "score"})
        show_pydeck_map(df2, "score", candidate_name=cand2_disp)






    if cand1 != "All" and cand2 != "All" and cand1 != cand2:
        wide = (
            filtered.pivot_table(
                index=["county_name", "block_group"],
                columns="candidate",
                values="score",
                aggfunc="mean",   # or "first" if you prefer
            )
            .reset_index()
        )

        # 👇 Fill missing scores with 0 so both candidates are always represented
        if cand1 not in wide.columns:
            wide[cand1] = 0.0
        if cand2 not in wide.columns:
            wide[cand2] = 0.0
        wide[[cand1, cand2]] = wide[[cand1, cand2]].fillna(0)

        wide["net_score"] = (wide[cand1] - wide[cand2]).round(2)
        wide["cand1_score"] = wide[cand1].round(2)
        wide["cand2_score"] = wide[cand2].round(2)
        geo_net = shapes[["county_name", "block_group", "geometry"]].merge(
            wide[["county_name", "block_group", "net_score", "cand1_score", "cand2_score"]],
            on=["county_name", "block_group"],
            how="inner"
        )

        st.subheader(f"Net Support: {cand1_disp} – {cand2_disp}")
        show_pydeck_map(geo_net, "net_score", candidate_name=cand1_disp, second_name=cand2_disp)


    # --- 🏆 Winner Map ---
    st.subheader("🏆 Winner Map (Top Score)")


    winner_df = gdf.copy()
    pivot = winner_df.pivot_table(index=["county_name", "block_group"], columns="candidate", values="score")
    available_candidates = [
        c for c in pivot.columns
        if c not in ("county_name", "block_group")
    ]

    if not available_candidates:
        st.warning("No candidate scores available for winner map.")
    else:
        score_only = pivot[available_candidates]
        pivot["winner"] = score_only.idxmax(axis=1)
        pivot["max_score"] = score_only.max(axis=1).round(2)


        winner_geo = shapes.merge(pivot.reset_index(), on=["county_name", "block_group"], how="inner")
        from collections import OrderedDict

        candidates_sorted = sorted(winner_geo["winner"].dropna().unique())

        # Purely automatic colors, but stable per candidate via hash
        color_map = OrderedDict(
            (cand, name_to_rgb(cand)) for cand in candidates_sorted
        )

        # Map fixed RGBs to GeoDF
        winner_geo["rgb"] = winner_geo["winner"].map(color_map)
        winner_geo[["r", "g", "b", "a"]] = pd.DataFrame(winner_geo["rgb"].tolist(), index=winner_geo.index)


        show_pydeck_map(winner_geo, "winner", candidate_name="Winner")


        st.markdown("### 🎨 Winner Legend")
        for cand, rgb in color_map.items():
            color_hex = f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:8px;'>"
                f"<div style='width:20px;height:20px;background-color:{color_hex};border-radius:3px;'></div>"
                f"{cand.title()}</div>", unsafe_allow_html=True
            )



with tabs[8]:
    st.header("📊 Census Block Group Tables")
    with st.expander("ℹ️ What do the scores mean?"):
        st.markdown("""
    **🧠 Raw Score** – AI-detected narrative alignment in this Census Block Group for the selected candidate  
    **📉 Normalized Score** – Relative strength of support (0–100) within the candidate’s Census Block Group footprint  
    **⚖️ Net Score** – The difference in narrative strength between two candidates in a given Census Block Group 
    **🎯 Priority Score** – Weighted opportunity metric based on:  
    **Normalized Score × Voter Base × Turnout**

    > These scores are based on AI analysis of how each candidate is framed in the news — as a **hero or villain**, with specific **traits, archetypes, issue framing**, and alignment with **socio-demographic and political preferences**.
    """)
    if gdf.empty:
        st.info("No Census Block Group scores available for this run / stage.")
        st.stop()
    # --- Winner calculation (run once) ---
    pivot_scores = gdf.pivot_table(index=["county_name", "block_group"], columns="candidate", values="score")

    available_candidates = [c for c in candidates if c in pivot_scores.columns]
    if not available_candidates:
        st.warning("⚠️ No candidate columns available in pivot_scores.")
        numeric_scores = pd.DataFrame()
    else:
        numeric_scores = pivot_scores[available_candidates]

    pivot_scores["precinct_winner"] = numeric_scores.idxmax(axis=1)
    pivot_scores["winner_score"] = numeric_scores.max(axis=1).round(2)
    winner_lookup = pivot_scores[["precinct_winner", "winner_score"]].reset_index()
    gdf = gdf.merge(winner_lookup, on=["county_name", "block_group"], how="left")

    # --- Preprocess for display ---
    gdf["normalized_score"] = pd.to_numeric(gdf["normalized_score"], errors="coerce")
    gdf["totalvoters"] = pd.to_numeric(gdf["totalvoters"], errors="coerce")

    gdf["priority"] = (gdf["normalized_score"] * gdf["totalvoters"]).round(0)
    gdf["totalvoters"] = gdf["totalvoters"].round(0).astype("Int64")  # cleaner display
    gdf["score"] = gdf["score"].round(2)
    gdf["normalized_score"] = gdf["normalized_score"].round(2)
    gdf["totalvoterturnout1"] = pd.to_numeric(gdf["totalvoterturnout1"], errors="coerce")

    # NEW: replace inf / -inf with NaN so they render as N/A
    gdf.loc[~np.isfinite(gdf["totalvoterturnout1"]), "totalvoterturnout1"] = np.nan

    # Format properly
    gdf["voter turnout"] = gdf["totalvoterturnout1"].apply(
        lambda x: f"{round(x * 100)}%" if pd.notnull(x) else "N/A"
    )

    # --- Individual candidate table ---
    table_opts = ["All"] + candidates
    default_idx = 1 if len(table_opts) > 1 else 0
    table_cand1 = st.selectbox("Table Candidate A", table_opts, index=default_idx)
    filtered_table = gdf if table_cand1 == "All" else gdf[gdf["candidate"] == table_cand1]

    filtered_table = filtered_table.copy()
    # Ensure voter turnout is numeric for sorting
    filtered_table["voter_turnout_numeric"] = pd.to_numeric(filtered_table["totalvoterturnout1"], errors="coerce")

    # NEW: replace inf / -inf with NaN
    filtered_table.loc[~np.isfinite(filtered_table["voter_turnout_numeric"]), "voter_turnout_numeric"] = np.nan

    filtered_table = filtered_table.copy()
    filtered_table["voter turnout"] = filtered_table["voter_turnout_numeric"].apply(
        lambda x: f"{int(round(x * 100))}%" if pd.notnull(x) else "N/A"
    )

    display_df = filtered_table.rename(columns={"totalvoters": "number of voters"})[[
        "county_name", "block_group", "candidate", "score", "normalized_score",
        "number of voters", "voter turnout", "priority", "precinct_winner", "winner_score", "voter_turnout_numeric"
    ]]
    # Sort using numeric column
    display_df = display_df.sort_values("voter_turnout_numeric", ascending=False).drop(columns=["voter_turnout_numeric"])


    display_df = filtered_table.rename(columns={"totalvoters": "number of voters"})[[
        "county_name", "block_group", "candidate", "score", "normalized_score",
        "number of voters", "voter turnout", "priority", "precinct_winner", "winner_score", "voter_turnout_numeric"
    ]]

    # Sort and display
    display_df = display_df.sort_values("voter_turnout_numeric", ascending=False).drop(columns=["voter_turnout_numeric"])
    st.dataframe(display_df, use_container_width=True)




    # --- Net score comparison ---
    st.subheader("🆚 Net Score Table")
    idx_a, idx_b = get_default_pair(candidates)
    cand_x = st.selectbox("Compare A", candidates, index=idx_a)
    cand_y = st.selectbox("Compare B", candidates, index=idx_b)
    cand_x_disp = cand_x
    cand_y_disp = cand_y
    cand_x_key = candidate_key_map.get(cand_x_disp, cand_x_disp.lower())
    cand_y_key = candidate_key_map.get(cand_y_disp, cand_y_disp.lower())



    if cand_x != cand_y:
        # Build net_df from gdf for the two selected candidates
        net_df = gdf[gdf["candidate"].isin([cand_x_key, cand_y_key])].pivot_table(
            index=["county_name", "block_group", "totalvoters", "totalvoterturnout1"],
            columns="candidate",
            values="score",
        ).dropna().reset_index()

        # Compute net score and prep fields
        net_df["net_score"] = (net_df[cand_x_key] - net_df[cand_y_key]).round(2)
        net_df["number of voters"] = net_df["totalvoters"]
        net_df = net_df.sort_values("totalvoterturnout1", ascending=False)

        # Ensure numeric turnout and kill infinities
        net_df["totalvoterturnout1"] = pd.to_numeric(net_df["totalvoterturnout1"], errors="coerce")
        net_df.loc[~np.isfinite(net_df["totalvoterturnout1"]), "totalvoterturnout1"] = np.nan

        net_df["voter turnout"] = net_df["totalvoterturnout1"].apply(
            lambda x: f"{int(round(x * 100))}%" if pd.notnull(x) else "N/A"
        )

        # Merge winner info
        net_df = net_df.merge(winner_lookup, on=["county_name", "block_group"], how="left")

        net_display = net_df.rename(columns={
            cand_x_key: f"{cand_x_disp} Score",
            cand_y_key: f"{cand_y_disp} Score",
            "winner_score": "Winner Score",
            "precinct_winner": "Precinct Winner",
        })[[
            "county_name", "block_group", f"{cand_x} Score", f"{cand_y} Score",
            "net_score", "Winner Score", "Precinct Winner",
            "number of voters", "voter turnout",
        ]]
        st.dataframe(net_display.sort_values("net_score", ascending=False), use_container_width=True)


with tabs[9]:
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
    def load_detailed_scores(run_dir: Path):
        positions = pd.read_parquet(run_dir / "candidate_position_scores_flat.parquet")
        ideologies = pd.read_parquet(run_dir / "candidate_ideology_positions.parquet")
        return positions, ideologies

    positions_df, ideology_df = load_detailed_scores(RUN_DIR)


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
    def load_issue_positions(run_dir: Path):
        df = pd.read_parquet(run_dir / "candidate_position_scores_flat.parquet")
        df_sorted = df.sort_values("position_score", ascending=False)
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
    def load_position_summaries(run_dir: Path):
        path = run_dir / "issue_position_clusters.json"
        if not path.exists():
            return {}
        raw = json.loads(path.read_text(encoding="utf-8"))
        cluster_map = {}
        for issue, clusters in raw.items():
            if isinstance(clusters, list):
                cluster_map[issue] = {
                    c["cluster_label"]: c.get("cluster_summary", "")
                    for c in clusters if "cluster_label" in c
                }
            elif isinstance(clusters, dict):
                cluster_map[issue] = clusters
        return cluster_map

    pos_df = load_issue_positions(RUN_DIR)
    cluster_map = load_position_summaries(RUN_DIR)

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




with tabs[10]:
    import pandas as pd

    st.header("🧠 Opposition Research: Census Block Group Alignment & Attack Angles")

    @st.cache_data
    def load_flat_opposition_data(run_dir: Path):
        alignment_df = pd.read_parquet(run_dir / "block_issue_alignment_flat.parquet")
        candidate_df = pd.read_parquet(run_dir / "candidate_position_scores_flat.parquet")
        attacks_df = pd.read_parquet(run_dir / "opposition_attack_lines_flat.parquet")
        return alignment_df, candidate_df, attacks_df

    alignment_flat, candidate_flat, attacks_flat = load_flat_opposition_data(RUN_DIR)


    st.subheader("📍 Dominant Issue by Census Block Group")
    top_n = st.selectbox("Number of top issues to display per Census Block Group", [1, 2, 3, 4, 5], index=0)

    issue_df = alignment_flat[alignment_flat["salience_rank"] <= top_n].copy()
    issue_df["salience_norm"] = (issue_df["salience"] / (issue_df["salience"].max() + 1e-6)) * 100
    issue_df["rgb"] = issue_df["issue"].apply(name_to_rgb)
    issue_df[["r", "g", "b", "a"]] = pd.DataFrame(issue_df["rgb"].tolist(), index=issue_df.index)

    # Key cleaning
    shapes["block_group"] = shapes["block_group"].astype(str).str.strip().str.zfill(12)
    shapes["county_name"] = shapes["county_name"].str.lower().str.strip()
    issue_df["precinct"] = issue_df["precinct"].astype(str).str.strip().str.zfill(12)
    issue_df["county"] = issue_df["county"].str.lower().str.strip()

    map_df = shapes.merge(
        issue_df.drop_duplicates(subset=["county", "precinct", "issue"]),
        left_on=["county_name", "block_group"],
        right_on=["county", "precinct"],
        how="inner"
    )

    st.write("🧪 map_df shape:", map_df.shape)

    placeholder = st.empty()
    with placeholder.container():
        show_pydeck_map(map_df, "issue", candidate_name="Top Issue", other_score_col="salience_norm")


    st.subheader("📌 Issue Position Map")
    pos_issue = st.selectbox("Select issue for position mapping", sorted(alignment_flat["issue"].unique()))

    if pos_issue:
        pos_df = alignment_flat[alignment_flat["issue"] == pos_issue].copy()
        dominant_pos_df = (
            pos_df.sort_values("cluster_support", ascending=False)
            .drop_duplicates(subset=["county", "precinct"])
            .rename(columns={"cluster_label": "dominant_position"})
        )

        dominant_pos_df["rgb"] = dominant_pos_df["dominant_position"].apply(name_to_rgb)
        dominant_pos_df[["r", "g", "b", "a"]] = pd.DataFrame(dominant_pos_df["rgb"].tolist(), index=dominant_pos_df.index)

        # Clean keys once
        dominant_pos_df["precinct"] = dominant_pos_df["precinct"].astype(str).str.strip().str.zfill(12)
        dominant_pos_df["county"] = dominant_pos_df["county"].astype(str).str.strip().str.lower()

        pos_geo = shapes.merge(
            dominant_pos_df,
            left_on=["county_name", "block_group"],
            right_on=["county", "precinct"],
            how="inner"
        )

        # ✅ FORCE RERENDER by tying key to selected issue
        placeholder = st.empty()
        with placeholder.container():
            show_pydeck_map(pos_geo, "dominant_position", candidate_name=f"Position: {pos_issue}")


    st.subheader("🆚 A vs B Opportunity/Protect Tables")
    cand_list = sorted(candidate_flat["candidate"].unique())
    c1, c2 = st.columns(2)
    idx_a, idx_b = get_default_pair(cand_list)
    cand1 = c1.selectbox("Candidate A (attacker)", cand_list, index=idx_a, key="ab_attack_c1")
    cand2 = c2.selectbox("Candidate B (target)",   cand_list, index=idx_b, key="ab_attack_c2")

    pivot = gdf.pivot_table(index=["county_name", "block_group"], columns="candidate", values="score").reset_index()
    turnout_map = gdf.groupby(["county_name", "block_group"])[["totalvoters", "totalvoterturnout1"]].first().reset_index()
    pivot = pivot.merge(turnout_map, on=["county_name", "block_group"], how="left")
    pivot["weight"] = pivot["totalvoters"].fillna(0)

    def display_enriched_table(mode):
        min_threshold = 0.01

        # Precompute efficient lookups
        cand_scores_dict = candidate_flat.set_index(["candidate", "issue", "position_label"])["position_score"].to_dict()
        pivot_dict = pivot.set_index(["county_name", "block_group"]).to_dict(orient="index")
        attack_dict = attacks_flat.set_index(["attacker", "target", "issue"])["attack_line"].to_dict()

        # Filter down dominant positions per issue × block
        # Pick, for each (county, precinct, issue), the cluster_label with highest cluster_support
        dominant = (
            alignment_flat
            .sort_values(["county", "precinct", "issue", "cluster_support"],
                        ascending=[True, True, True, False])
            .drop_duplicates(subset=["county", "precinct", "issue"])
        )

        records = []
        for _, row in dominant.iterrows():
            issue = row["issue"]
            dom_position = row["cluster_label"]  # <-- position label = cluster_label
            county = row["county"].strip().lower()
            precinct = str(row["precinct"]).strip().zfill(12)

            # Lookup candidate position scores (still keyed by position_label)
            score_a = cand_scores_dict.get((cand1, issue, dom_position), 0)
            score_b = cand_scores_dict.get((cand2, issue, dom_position), 0)
            advantage = round(score_a - score_b, 2)

            # Lookup block scores
            match = pivot_dict.get((county, precinct), {})
            s1 = match.get(cand1, 0)
            s2 = match.get(cand2, 0)
            w = match.get("weight", 0)

            margin = max(abs(s1 - s2), 0.005)
            protect_score = round(w / (1 + margin), 2) if s1 > s2 else 0.0
            opportunity_score = round((1 / (1 + margin)) * w, 2) if s1 < s2 else 0.0

            # Lookup attack line
            attack_line = attack_dict.get((cand1.lower(), cand2.lower(), issue.lower()), "—")

            # Attempt to clean malformed JSON if necessary
            if isinstance(attack_line, str) and attack_line.startswith("{") and "attack_line" in attack_line:
                try:
                    parsed = ast.literal_eval(attack_line)
                    if isinstance(parsed, dict):
                        attack_line = parsed.get("attack_line", attack_line)
                except Exception:
                    pass

            records.append({
                "county": county,
                "precinct": precinct,
                "issue": issue,
                f"{cand1}_pos": round(score_a, 2),
                f"{cand2}_pos": round(score_b, 2),
                "dominant_position": dom_position,
                "advantage": advantage,
                "protect_score": protect_score,
                "opportunity_score": opportunity_score,
                "attack_line": attack_line,
            })

            advantage = round(score_a - score_b, 2)

            # Lookup block scores
            match = pivot_dict.get((county, precinct), {})
            s1 = match.get(cand1, 0)
            s2 = match.get(cand2, 0)
            w = match.get("weight", 0)

            margin = max(abs(s1 - s2), 0.005)
            protect_score = round(w / (1 + margin), 2) if s1 > s2 else 0.0
            opportunity_score = round((1 / (1 + margin)) * w, 2) if s1 < s2 else 0.0

            # Lookup attack line
            attack_line = attack_dict.get((cand1.lower(), cand2.lower(), issue.lower()), "—")

            # Attempt to clean malformed JSON if necessary
            if isinstance(attack_line, str) and attack_line.startswith("{") and "attack_line" in attack_line:
                try:
                    parsed = ast.literal_eval(attack_line)
                    if isinstance(parsed, dict):
                        attack_line = parsed.get("attack_line", attack_line)
                except Exception:
                    pass


            records.append({
                "county": county,
                "precinct": precinct,
                "issue": issue,
                f"{cand1}_pos": round(score_a, 2),
                f"{cand2}_pos": round(score_b, 2),
                "dominant_position": dom_position,
                "advantage": advantage,
                "protect_score": protect_score,
                "opportunity_score": opportunity_score,
                "attack_line": attack_line
            })

        df = pd.DataFrame(records)
        if mode == "protect":
            df = df[df["protect_score"] >= min_threshold]
        else:
            df = df[df["opportunity_score"] >= min_threshold]

        if df.empty:
            st.info(f"No {mode.title()} blocks meet the threshold.")
        else:
            st.dataframe(df)
            st.download_button(f"Download {mode.title()} Table", df.to_csv(index=False), file_name=f"{cand1}_vs_{cand2}_{mode}.csv")


    st.markdown("### 🛡️ Protect Census Block Group")
    display_enriched_table("protect")

    st.markdown("### 🚀 Opportunity Census Block Group")
    display_enriched_table("opportunity")


with tabs[11]:

    import pandas as pd
    import altair as alt
    import plotly.graph_objects as go
    import numpy as np


    @st.cache_data
    def load_moral_data_flat(run_dir: Path):
        return pd.read_parquet(run_dir / "candidate_moral_foundation_flat.parquet")

    df = load_moral_data_flat(RUN_DIR)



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
        default=sorted(agg_df["candidate"].unique())[:2]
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
    selected_candidate = st.selectbox("Choose a candidate", candidates)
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

    st.altair_chart(chart, use_container_width=True)

    with st.expander("🔍 View underlying data table"):
        st.dataframe(filtered.sort_values("score", ascending=False), use_container_width=True)



with tabs[12]:
    st.header("🧠 Moral Foundation Gap Opportunities")

    with st.expander("ℹ️ What does this view show?"):
        st.markdown("""
        This view identifies **underperformance in moral foundations** for each candidate, across socio-demographic groups weighted by census voter data.

        - Gaps are compared against the **strongest-performing candidate** in each group + foundation
        - Larger weighted gaps mean **bigger strategic opportunities** (weights are based on the prevalence of the socio demographic among voters)
        - Severity is bucketed:
          - 🔴 High (≥ 30 gap)
          - 🟠 Medium (10–30 gap)
          - 🟢 Low (< 10 gap)

        Use the group filter to focus on specific subgroups like "High % Latino" or "Low Broadband Access".
        """)

    df = load_moral_data_flat(RUN_DIR)


    @st.cache_data
    def load_group_weights(run_dir: Path):
        df = pd.read_parquet(run_dir / "sociodemo_group_weights.parquet")
        # Align with moral data: we only need (group_label → group, weight)
        df = df.rename(columns={"group_label": "group"})
        return df[["group", "weight"]]


    weights_df = load_group_weights(RUN_DIR)

    foundation_max = df.groupby(["foundation", "group"])["score"].max().reset_index().rename(columns={"score": "max_score"})
    df_gap = df.merge(foundation_max, on=["foundation", "group"])
    df_gap["gap"] = df_gap["max_score"] - df_gap["score"]

    df_gap = df_gap.merge(weights_df, on="group", how="left")
    df_gap["weighted_gap"] = df_gap["gap"] * df_gap["weight"]
    # Optional: normalize to 0–1 (if scores were on 0–100 scale)
    df_gap["normalized_gap"] = df_gap["gap"] / 100.0
    df_gap["severity"] = pd.cut(
        df_gap["normalized_gap"],
        bins=[-1.0, 0.1, 0.3, 2.0],
        labels=["Low", "Medium", "High"]
)


    candidate_list = sorted(df["candidate"].unique())
    selected_cand = st.selectbox("Choose candidate", candidate_list)

    all_groups = sorted(df_gap["group"].dropna().unique())
    group_filter = st.multiselect("Filter by subgroup(s)", all_groups, default=[])

    subset = df_gap[df_gap["candidate"] == selected_cand].copy()
    if group_filter:
        subset = subset[subset["group"].isin(group_filter)]

    top = subset.sort_values("weighted_gap", ascending=False).head(15)
    top["weighted_gap"] = top["weighted_gap"].round(0).astype(int)
    st.dataframe(top[["foundation", "group", "score", "gap", "severity", "weighted_gap"]], use_container_width=True)

    st.download_button(
        "📥 Download Full Table",
        subset.to_csv(index=False),
        file_name=f"moral_gap_{selected_cand.replace(' ', '_')}.csv"
    )


# --- Tab 13: Socio-Demographic Resonance ---
with tabs[13]:
    st.header("👥 Socio-Demographic Resonance by Candidate")
    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        This chart shows **which voter subgroups** each candidate is most likely to resonate with, based on LLM analysis of their narrative and policy positions.

        - Each row is a demographic subgroup (e.g. high % Latino, rural voters, households on SNAP).
        - Each boxplot shows the **LLM-based score** across all Census Block Groups where that subgroup is present.
        - Higher scores suggest the candidate is more **narratively aligned** with the needs or values of that subgroup.

        This helps campaigns understand **who they are naturally resonating with** — and where gaps may exist.
        """)

    # === Load and flatten data ===
    @st.cache_data
    def load_sociodemo_alignment(run_dir: Path):
        path = run_dir / "sociodemo_scores_by_section.parquet"
        if not path.exists():
            # fallback: build from JSONL
            jsonl = run_dir / "sociodemo_scores_by_section.jsonl"
            if not jsonl.exists():
                return pd.DataFrame()
            rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
            df_nested = pd.DataFrame(rows)
        else:
            df_nested = pd.read_parquet(path)

        # flatten nested scores as you already do
        records = []
        for _, entry in df_nested.iterrows():
            candidate = entry["candidate"]
            section = entry["section"]
            scores = entry.get("scores", {})
            if isinstance(scores, dict):
                for var, subgroups in scores.items():
                    if isinstance(subgroups, dict):
                        for group, info in subgroups.items():
                            if isinstance(info, dict) and "score" in info:
                                records.append({
                                    "candidate": candidate,
                                    "section": section,
                                    "variable": var,
                                    "subgroup": group,
                                    "score": info["score"],
                                })
        return pd.DataFrame(records)



    soc_df = load_sociodemo_alignment(RUN_DIR)

    all_soc_cands = sorted(soc_df["candidate"].unique())
    default_cands = all_soc_cands[:2] if len(all_soc_cands) >= 2 else all_soc_cands

    selected_cands = st.multiselect(
        "Select candidate(s):", all_soc_cands,
        default=default_cands
    )

    filtered = soc_df[soc_df["candidate"].isin(selected_cands)]

    import seaborn as sns
    import matplotlib.pyplot as plt

    sns.set(style="whitegrid", font_scale=1.1)

    fig, ax = plt.subplots(figsize=(12, 18))

    sns.boxplot(
        data=filtered,
        y="subgroup", x="score", hue="candidate",
        ax=ax, showfliers=False
    )

    ax.set_title("Subgroup-Level LLM Scores by Candidate and Demographic Subgroup", fontsize=16)
    ax.set_xlabel("Score")
    ax.set_ylabel("Subgroup")
    plt.legend(title="Candidate", loc="lower right", bbox_to_anchor=(1.05, 0.5))

    st.pyplot(fig)

    st.download_button(
        "📥 Download Subgroup Scores as CSV",
        filtered.to_csv(index=False),
        file_name="sociodemo_subgroup_scores.csv"
    )


with tabs[14]:
    st.header("🌐 Candidate Performance Across Core Narrative Dimensions")

    with st.expander("ℹ️ What does this chart show?"):
        st.markdown("""
        This spider chart compares candidates across **four strategic axes**:
        - **Issue Alignment**: How well each candidate aligns with top voter issues
        - **Socio-Demo Resonance**: How well the narrative fits key demographic groups
        - **Moral Foundations**: Strength of narrative moral appeal
        - **Visibility**: Public/media presence (e.g., mentions, search volume)

        Use this to compare candidate strengths and blind spots.
        """)

    comp_df = load_composite_summary(RUN_DIR)

    selected = st.multiselect(
        "Select candidates to compare",
        sorted(comp_df["candidate"].unique()),
        default=sorted(comp_df["candidate"].unique())[:3],
        key="radar_comp_candidates"  # ✅ ADD THIS
    )

    if selected:
        fig = go.Figure()
        metrics = ["issue_alignment_score", "socio_demo_score", "moral_score", "visibility"]
        labels = ["Issue Alignment", "Socio-Demo Resonance", "Moral Score", "Visibility"]
        max_vals = {metric: comp_df[metric].max() for metric in metrics}

        for cand in selected:
            row = comp_df[comp_df["candidate"] == cand].iloc[0]
            scores = [row[m] for m in metrics]
            fig.add_trace(go.Scatterpolar(
                r=scores,
                theta=labels,
                fill='toself',
                name=cand,
                hovertemplate="%{theta}: %{r:.2f}<extra>%{fullData.name}</extra>"
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, max([v for v in max_vals.values()]) + 0.1])),
            showlegend=True,
            title="Candidate Comparison Across Strategic Narrative Dimensions"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least one candidate to display the chart.")

# ------------------------------ Tab 15: Change Over Time ------------------------------
with tabs[15]:
    st.header("⏱️ Change Over Time")

    stamps_all = list_run_stamps_for_base(BASE_ID)
    if not stamps_all:
        st.info("No historical snapshots available yet.")
    else:
        # 1) Ranked issues bump chart
        records = []
        for s in stamps_all:
            rd = pick_run_dir(BASE_ID, s)
            f = rd / "selected_issues_ranked.json"
            if f.exists():
                obj = json.loads(f.read_text(encoding="utf-8"))
                for it in obj.get("ranked_issues", []):
                    records.append({
                        "stamp": s,
                        "issue": it.get("issue"),
                        "rank": it.get("rank", None),
                    })
        if records:
            hist = pd.DataFrame(records).dropna(subset=["issue", "rank"])
            hist["stamp_dt"] = pd.to_datetime(hist["stamp"], format="%Y%m%d_%H%M%S", errors="coerce")
            sel_issues = st.multiselect("Filter issues (optional)", sorted(hist["issue"].unique()))
            if sel_issues:
                hist = hist[hist["issue"].isin(sel_issues)]
            st.altair_chart(
                alt.Chart(hist).mark_line(point=True).encode(
                    x=alt.X("stamp_dt:T", title="Run Timestamp"),
                    y=alt.Y("rank:Q", title="Rank (1 = highest)", scale=alt.Scale(reverse=False)),
                    color="issue:N",
                    tooltip=["issue", "stamp", "rank"],
                ).properties(height=350),
                use_container_width=True,
            )
        else:
            st.info("No ranked issue history found.")

        # 2) Mean framing polarity over time
        pol_records = []
        for s in stamps_all:
            rd = pick_run_dir(BASE_ID, s)
            fp = rd / "framing_polarity.jsonl"
            if fp.exists():
                rows = [
                    json.loads(line)
                    for line in fp.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                dfp = pd.DataFrame(rows)
                if not dfp.empty and "framing_polarity_score" in dfp.columns:
                    dfp["stamp"] = s
                    pol_records.append(dfp[["issue", "framing_polarity_score", "stamp"]])
        if pol_records:
            pol = pd.concat(pol_records, ignore_index=True)
            pol["stamp_dt"] = pd.to_datetime(pol["stamp"], format="%Y%m%d_%H%M%S", errors="coerce")
            agg = pol.groupby(["issue", "stamp_dt"], as_index=False)["framing_polarity_score"].mean()
            st.subheader("📈 Mean Framing Polarity by Issue Over Time")
            st.altair_chart(
                alt.Chart(agg).mark_line(point=True).encode(
                    x="stamp_dt:T",
                    y=alt.Y("framing_polarity_score:Q", scale=alt.Scale(domain=[-1, 1])),
                    color="issue:N",
                    tooltip=[
                        "issue",
                        alt.Tooltip("framing_polarity_score:Q", format=".2f"),
                        "stamp_dt:T",
                    ],
                ).properties(height=350),
                use_container_width=True,
            )

        # 3) Roles over time
        st.subheader("🧪 Roles over time (share per candidate)")
        role_rows = []
        for s in stamps_all:
            rd = pick_run_dir(BASE_ID, s)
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
            roles["stamp_dt"] = pd.to_datetime(roles["stamp"], format="%Y%m%d_%H%M%S", errors="coerce")
            cand_opts_roles = sorted(roles["candidate"].unique())
            sel_cands = st.multiselect(
                "Candidates (roles over time)",
                cand_opts_roles,
                default=cand_opts_roles[:3],
                key="roles_over_time_cands",
            )
            roles_f = roles[roles["candidate"].isin(sel_cands)] if sel_cands else roles
            base = (
                alt.Chart(roles_f)
                .mark_line(point=True)
                .encode(
                    x=alt.X("stamp_dt:T", title="Run Timestamp"),
                    y=alt.Y("share:Q", title="Share", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "refined_role_label:N",
                        title="Role",
                        sort=["Hero", "Neutral", "Villain"],
                    ),
                    tooltip=[
                        "candidate",
                        "refined_role_label",
                        alt.Tooltip("share:Q", format=".2%"),
                        "stamp",
                    ],
                )
            )
            role_line = base.facet(column=alt.Column("candidate:N", title=None), columns=1)
            st.altair_chart(role_line, use_container_width=True)
        else:
            st.info("No role history available across stamps.")

        # 4) Persuasion & clarity over time
        st.subheader("🧠 Persuasion & Clarity over time (mean by issue)")
        pc_rows = []
        for s in stamps_all:
            rd = pick_run_dir(BASE_ID, s)
            sdf_s = load_structured(rd)
            if sdf_s.empty or "prompt_type" not in sdf_s.columns:
                continue
            vp = sdf_s[sdf_s["prompt_type"].str.lower() == "voter_pov"][
                ["candidate", "issue", "persuasiveness_score", "issue_clarity"]
            ].copy()
            if vp.empty:
                continue
            agg_pc = (
                vp.groupby(["candidate", "issue"], as_index=False)[
                    ["persuasiveness_score", "issue_clarity"]
                ]
                .mean()
                .assign(stamp=s)
            )
            pc_rows.append(agg_pc)
        if pc_rows:
            pc = pd.concat(pc_rows, ignore_index=True)
            pc["stamp_dt"] = pd.to_datetime(pc["stamp"], format="%Y%m%d_%H%M%S", errors="coerce")
            cand_opts_pc = sorted(pc["candidate"].unique())
            sel_cand = st.selectbox(
                "Candidate (persuasion/clarity over time)",
                cand_opts_pc,
                key="pc_cand",
            )
            issue_opts_pc = sorted(pc[pc["candidate"] == sel_cand]["issue"].unique())
            sel_issue = st.selectbox("Issue", issue_opts_pc, key="pc_issue")
            pc_f = pc[(pc["candidate"] == sel_cand) & (pc["issue"] == sel_issue)]
            if pc_f.empty:
                st.info("No persuasion/clarity records for this selection.")
            else:
                line1 = (
                    alt.Chart(pc_f)
                    .mark_line(point=True)
                    .encode(
                        x="stamp_dt:T",
                        y=alt.Y(
                            "persuasiveness_score:Q",
                            title="Persuasiveness (0–1)",
                            scale=alt.Scale(domain=[0, 1]),
                        ),
                        tooltip=["stamp", alt.Tooltip("persuasiveness_score:Q", format=".2f")],
                    )
                    .properties(title="Persuasiveness over time")
                )
                line2 = (
                    alt.Chart(pc_f)
                    .mark_line(point=True, color="orange")
                    .encode(
                        x="stamp_dt:T",
                        y=alt.Y(
                            "issue_clarity:Q",
                            title="Clarity (1–5)",
                            scale=alt.Scale(domain=[0, 5]),
                        ),
                        tooltip=["stamp", alt.Tooltip("issue_clarity:Q", format=".2f")],
                    )
                    .properties(title="Clarity over time")
                )
                st.altair_chart((line1 | line2), use_container_width=True)
        else:
            st.info("No persuasion/clarity history across stamps.")

        # 5) Moral foundations over time
        st.subheader("🧭 Moral foundations over time (mean by foundation)")
        mf_rows = []
        for s in stamps_all:
            rd = pick_run_dir(BASE_ID, s)
            mf = load_moral_foundations(rd)
            if mf.empty:
                continue
            mf_agg = mf.groupby(["candidate", "foundation"], as_index=False)["score"].mean()
            mf_agg["stamp"] = s
            mf_rows.append(mf_agg)
        if mf_rows:
            mft = pd.concat(mf_rows, ignore_index=True)
            mft["stamp_dt"] = pd.to_datetime(mft["stamp"], format="%Y%m%d_%H%M%S", errors="coerce")
            cand_opts_mf = sorted(mft["candidate"].unique())
            sel_cand = st.selectbox(
                "Candidate (moral over time)",
                cand_opts_mf,
                key="mf_cand_over_time",
            )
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
                        tooltip=[
                            "foundation",
                            "stamp",
                            alt.Tooltip("score:Q", format=".2f"),
                        ],
                    )
                    .properties(height=280)
                )
                grid = base.facet(column=alt.Column("foundation:N", title=None), columns=3)
                st.altair_chart(grid, use_container_width=True)
        else:
            st.info("No moral foundation history across stamps.")

with tabs[16]:
    st.header("🧾 Rationales & Explanations")

    scope = st.radio(
        "Scope",
        ["This race + this stamp", "This race (all stamps)", "All races (latest stamp each)", "All races (all stamps)"],
        index=0,
        horizontal=True,
    )

    which = st.selectbox(
        "Which explanations table?",
        ["Top Issues rationales (Step 0)", "Role justifications (Step 7)", "Framing cues (Step 4)", "Structured insights (Step 6)"],
        index=0,
    )

    # Build list of (race_id, stamp, run_dir) we will scan
    items = []
    if scope == "This race + this stamp":
        items = [(BASE_ID, stamp, RUN_DIR)]
    elif scope == "This race (all stamps)":
        for s in stamps_by_race.get(BASE_ID, []):
            items.append((BASE_ID, s, OUT_ROOT / BASE_ID / s))
    elif scope == "All races (latest stamp each)":
        for rid in race_ids:
            stamps = stamps_by_race.get(rid, [])
            if stamps:
                s = stamps[0]
                items.append((rid, s, OUT_ROOT / rid / s))
    else:  # All races (all stamps)
        for rid in race_ids:
            for s in stamps_by_race.get(rid, []):
                items.append((rid, s, OUT_ROOT / rid / s))

    rows = []
    for rid, s, rd in items:
        if which.startswith("Top Issues"):
            df_x = load_selected_issues_rationales(rd)
        elif which.startswith("Role"):
            df_x = load_role_justifications(rd)
        elif which.startswith("Framing"):
            df_x = load_framing_cues_table(rd)
        else:
            df_x = load_structured_insights_table(rd)

        if df_x is None or df_x.empty:
            continue
        df_x = df_x.copy()
        df_x.insert(0, "stamp", s)
        df_x.insert(0, "race_id", rid)
        rows.append(df_x)

    if not rows:
        st.info("No records found for this selection.")
    else:
        out_df = pd.concat(rows, ignore_index=True)

        # Safety: big tables can get heavy in Streamlit
        max_rows = st.slider("Max rows to display", 200, 20000, 2000, step=200)
        st.dataframe(out_df.head(max_rows), use_container_width=True)

        st.download_button(
            "⬇️ Download as CSV",
            out_df.to_csv(index=False),
            file_name=f"explanations_{which.split('(')[0].strip().replace(' ','_').lower()}.csv",
        )
