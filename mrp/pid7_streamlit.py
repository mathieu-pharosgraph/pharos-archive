# tools/cbg_user_map.py
import io
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import pydeck as pdk

import geopandas as gpd

# Optional: Fiona only needed for in-memory ZIP read
try:
    import fiona
    from fiona.io import MemoryFile
except Exception:
    fiona = None

st.set_page_config(page_title="CBG Party/Ideology — Quick Check", layout="wide")
st.title("🗺️ CBG Party/Ideology Map — Quick Check")

st.caption(
    "Load your `pid7`/`*_shares.parquet` and a Block Group geometry to visually sanity-check joins and thematics. "
    "If you don’t have a BG geometry handy, use the ‘Download TIGER’ helper below."
)

# --- Paths / inputs
default_shares = Path("outputs/mrp/cbg_maestro.parquet")
if not default_shares.exists():
    default_shares = Path("outputs/mrp/cbg_estimates/pid7_shares.csv")
default_geom_hint = "Upload a zipped BG Shapefile (.zip) or a GeoPackage/GeoParquet. You can also fetch a TIGER/Line BG per-state below."

with st.sidebar:
    st.header("Inputs")
    shares_path = st.text_input("Path to shares table (.parquet or .csv)", str(default_shares))
    st.caption("Must contain a `cbg_id` column and your metrics (e.g. `p1..p7`, `pid7_mean`). If no geometry is loaded, include `lon` and `lat` columns for point map fallback.")

    st.markdown("---")
    st.subheader("Geometry")
    geom_upload = st.file_uploader("Upload BG geometry (.zip .gpkg .parquet)", type=["zip", "gpkg", "parquet"])
    st.caption(default_geom_hint)

    st.markdown("**Or fetch TIGER/Line BG (per state):**")
    st.text("2020 state FIPS (e.g. 06 for CA, 36 NY, 12 FL)")
    fips = st.text_input("State FIPS (2 digits)", value="06")
    if st.button("Download & load TIGER BG"):
        url = f"https://www2.census.gov/geo/tiger/TIGER2020/BG/tl_2020_{fips.zfill(2)}_bg.zip"
        st.info(f"Downloading {url} …")
        import requests, zipfile, tempfile

        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            data_dir = Path("data")
            data_dir.mkdir(parents=True, exist_ok=True)
            zpath = data_dir / f"tl_2020_{fips.zfill(2)}_bg.zip"
            zpath.write_bytes(resp.content)
            st.success(f"Saved to {zpath}")
            geom_upload = open(zpath, "rb")
        except Exception as e:
            st.error(f"Download failed: {e}")

# --- Load shares table
shares_df = None
if shares_path and Path(shares_path).exists():
    try:
        if shares_path.endswith(".parquet"):
            shares_df = pd.read_parquet(shares_path)
        else:
            shares_df = pd.read_csv(shares_path)
    except Exception as e:
        st.error(f"Failed to load shares table: {e}")

# quick derived metrics if present
if shares_df is not None:
    cols = {c.lower(): c for c in shares_df.columns}
    if {"p1", "p2", "p3"}.issubset({c.lower() for c in shares_df.columns}):
        shares_df["Dem"] = shares_df[cols["p1"]] + shares_df[cols["p2"]] + shares_df[cols["p3"]]
    if {"p5", "p6", "p7"}.sum():  # defensive
        if set(["p5", "p6", "p7"]).issubset(set(c.lower() for c in shares_df.columns)):
            # normalize actual column names with case:
            p5 = [c for c in shares_df.columns if c.lower() == "p5"][0]
            p6 = [c for c in shares_df.columns if c.lower() == "p6"][0]
            p7 = [c for c in shares_df.columns if c.lower() == "p7"][0]
            shares_df["GOP"] = shares_df[p5] + shares_df[p6] + shares_df[p7]

# --- Load geometry
def load_geo_from_upload(file_obj):
    name = getattr(file_obj, "name", "upload")
    suffix = Path(name).suffix.lower()
    try:
        if suffix == ".gpkg":
            return gpd.read_file(file_obj)
        if suffix == ".parquet":
            gdf = gpd.read_parquet(file_obj)
            return gdf
        if suffix == ".zip":
            if fiona is None:
                raise RuntimeError("`fiona` is required for in-memory .zip reads; please add it to requirements.")
            data = file_obj.read()
            with MemoryFile(data) as mem:
                with mem.open() as src:
                    return gpd.GeoDataFrame.from_features(src, crs=src.crs)
        # Try generic read_file for other formats (geojson etc.)
        return gpd.read_file(file_obj)
    except Exception as e:
        st.warning(f"Could not read geometry from {name}: {e}")
        return None

gdf = None
if geom_upload is not None:
    gdf = load_geo_from_upload(geom_upload)

# If no upload and you still want to hard-code a local path (optional)
if gdf is None:
    # Try a few common local defaults
    candidates = [
        "data/tl_2020_06_bg.zip",         # CA example
        "data/tl_2020_36_bg.zip",         # NY example
        "data/tl_2020_us_bg.zip",         # only if you actually have this file
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                gdf = gpd.read_file(c)
                st.info(f"Loaded geometry from {c}")
                break
            except Exception as e:
                st.warning(f"Found {c} but could not open: {e}")

# --- Join geometry + shares when possible
merged = None
if shares_df is None:
    st.warning("Load a shares table to continue.")
else:
    # Pick join keys
    g_cols = [c for c in (gdf.columns if gdf is not None else [])]
    geo_keys = [c for c in g_cols if "GEOID" in c.upper()]
    default_geo_key = next(iter(geo_keys), None)
    st.write("")  # spacing
    c1, c2, c3 = st.columns(3)
    with c1:
        metric = st.selectbox(
            "Metric to color",
            [c for c in shares_df.columns if c.lower() in {"p1","p2","p3","p4","p5","p6","p7","dem","gop","pid7_mean"}],
            index=0,
        )
    with c2:
        shares_key = st.selectbox("Shares key", options=[c for c in shares_df.columns], index=max(shares_df.columns.get_indexer(["cbg_id"])[0], 0))
    with c3:
        geo_key = st.selectbox("Geometry key", options=(["<none>"] + geo_keys), index=(0 if default_geo_key is None else (geo_keys.index(default_geo_key)+1)))

    # safe copies with normalized key dtype
    s = shares_df.copy()
    s[shares_key] = s[shares_key].astype(str)
    if gdf is not None and geo_key and geo_key != "<none>":
        g = gdf.copy()
        g[geo_key] = g[geo_key].astype(str)
        try:
            merged = g.merge(s, left_on=geo_key, right_on=shares_key, how="left")
        except Exception as e:
            st.warning(f"Join failed: {e}")
            merged = None

    # fallbacks
    if merged is None and {"lon", "lat"}.issubset(s.columns):
        merged = s

# --- Simple color ramp util (blue→white→red)
def value_to_color(x, vmin=None, vmax=None, alpha=180):
    if vmin is None:
        vmin = float(np.nanmin(x))
    if vmax is None:
        vmax = float(np.nanmax(x))
    rng = max(vmax - vmin, 1e-9)
    norm = np.clip((x - vmin) / rng, 0.0, 1.0)
    # blue -> white -> red
    r = (norm * 255).astype(np.int16)
    g = ((1 - np.abs(norm * 2 - 1)) * 255).astype(np.int16)
    b = ((1 - norm) * 255).astype(np.int16)
    return np.c_[r, g, b, np.full_like(r, alpha)]

# --- Map
if merged is not None and metric in merged.columns:
    st.success(f"Rendering {len(merged):,} features")
    # compute colors
    color_arr = value_to_color(merged[metric].to_numpy())
    merged = merged.copy()
    merged["color_r"] = color_arr[:, 0]
    merged["color_g"] = color_arr[:, 1]
    merged["color_b"] = color_arr[:, 2]
    merged["color_a"] = color_arr[:, 3]

    # Compute view state
    if "geometry" in merged and hasattr(merged, "geometry") and merged.geometry.notna().any():
        # centroid for initial view
        ctr = merged.to_crs(4326).geometry.centroid
        cx, cy = float(ctr.x.mean()), float(ctr.y.mean())
        layer_poly = pdk.Layer(
            "GeoJsonLayer",
            merged.dropna(subset=["geometry"]).__geo_interface__,
            stroked=True,
            get_line_color=[80, 80, 80],
            get_fill_color="[color_r, color_g, color_b, color_a]",
            lineWidthMinPixels=0.5,
            pickable=True,
            auto_highlight=True,
        )
        initial = pdk.ViewState(latitude=cy, longitude=cx, zoom=6, pitch=0)
        deck = pdk.Deck(layers=[layer_poly], map_style="mapbox://styles/mapbox/light-v10", initial_view_state=initial, tooltip={"text": "{"+metric+"}"})
        st.pydeck_chart(deck, use_container_width=True)

    else:
        # point fallback needs lon/lat
        need = {"lon", "lat"}
        if not need.issubset(merged.columns):
            st.error("No geometry loaded and shares file has no 'lon'/'lat' columns to draw points. Add lon/lat to your shares export or load a BG geometry.")
        else:
            cx, cy = merged["lon"].mean(), merged["lat"].mean()
            layer = pdk.Layer(
                "ScatterplotLayer",
                data=merged.dropna(subset=["lon", "lat"]),
                get_position="[lon, lat]",
                get_radius=80,
                get_fill_color="[color_r, color_g, color_b, 180]",
                pickable=True,
                radius_scale=1,
                radius_min_pixels=1,
                radius_max_pixels=1000,
            )
            deck = pdk.Deck(layers=[layer], map_style="mapbox://styles/mapbox/light-v10", initial_view_state=pdk.ViewState(latitude=cy, longitude=cx, zoom=6))
            st.pydeck_chart(deck, use_container_width=True)

    st.dataframe(merged[[c for c in merged.columns if c in (shares_key, metric, "Dem","GOP","Ind","pid7_mean","lon","lat")]].head(2000))

else:
    st.info("Load both a shares table and (optionally) a geometry file to render the map.")
